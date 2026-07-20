import {
	type ImageContent,
	type Message,
	type Model,
	type SimpleStreamOptions,
	streamSimple,
	type TextContent,
	type ThinkingBudgets,
	type Transport,
} from "@earendil-works/pi-ai/compat";
import { runAgentLoop, runAgentLoopContinue } from "./agent-loop.ts";
import type {
	AfterToolCallContext,
	AfterToolCallResult,
	AgentContext,
	AgentEvent,
	AgentLoopConfig,
	AgentLoopTurnUpdate,
	AgentMessage,
	AgentQueueApplyContext,
	AgentQueueDrainSource,
	AgentQueueEnqueueOptions,
	AgentQueueIdentity,
	AgentQueueItem,
	AgentQueueKind,
	AgentQueueLifecycleHooks,
	AgentQueueRunDispositionContext,
	AgentState,
	AgentTool,
	BeforeToolCallContext,
	BeforeToolCallResult,
	PrepareNextTurnContext,
	QueueMode,
	StreamFn,
	ToolExecutionMode,
} from "./types.ts";

export type { QueueMode } from "./types.ts";

function defaultConvertToLlm(messages: AgentMessage[]): Message[] {
	return messages.filter(
		(message) => message.role === "user" || message.role === "assistant" || message.role === "toolResult",
	);
}

const EMPTY_USAGE = {
	input: 0,
	output: 0,
	cacheRead: 0,
	cacheWrite: 0,
	totalTokens: 0,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

const DEFAULT_MODEL = {
	id: "unknown",
	name: "unknown",
	api: "unknown",
	provider: "unknown",
	baseUrl: "",
	reasoning: false,
	input: [],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 0,
	maxTokens: 0,
} satisfies Model<any>;

type MutableAgentState = Omit<AgentState, "isStreaming" | "streamingMessage" | "pendingToolCalls" | "errorMessage"> & {
	isStreaming: boolean;
	streamingMessage?: AgentMessage;
	pendingToolCalls: Set<string>;
	errorMessage?: string;
};

function createMutableAgentState(
	initialState?: Partial<Omit<AgentState, "pendingToolCalls" | "isStreaming" | "streamingMessage" | "errorMessage">>,
): MutableAgentState {
	let tools = initialState?.tools?.slice() ?? [];
	let messages = initialState?.messages?.slice() ?? [];

	return {
		systemPrompt: initialState?.systemPrompt ?? "",
		model: initialState?.model ?? DEFAULT_MODEL,
		thinkingLevel: initialState?.thinkingLevel ?? "off",
		get tools() {
			return tools;
		},
		set tools(nextTools: AgentTool<any>[]) {
			tools = nextTools.slice();
		},
		get messages() {
			return messages;
		},
		set messages(nextMessages: AgentMessage[]) {
			messages = nextMessages.slice();
		},
		isStreaming: false,
		streamingMessage: undefined,
		pendingToolCalls: new Set<string>(),
		errorMessage: undefined,
	};
}

/** Options for constructing an {@link Agent}. */
export interface AgentOptions<TMetadata = unknown> {
	initialState?: Partial<Omit<AgentState, "pendingToolCalls" | "isStreaming" | "streamingMessage" | "errorMessage">>;
	convertToLlm?: (messages: AgentMessage[]) => Message[] | Promise<Message[]>;
	transformContext?: (messages: AgentMessage[], signal?: AbortSignal) => Promise<AgentMessage[]>;
	streamFn?: StreamFn;
	getApiKey?: (provider: string) => Promise<string | undefined> | string | undefined;
	onPayload?: SimpleStreamOptions["onPayload"];
	onResponse?: SimpleStreamOptions["onResponse"];
	beforeToolCall?: (context: BeforeToolCallContext, signal?: AbortSignal) => Promise<BeforeToolCallResult | undefined>;
	afterToolCall?: (context: AfterToolCallContext, signal?: AbortSignal) => Promise<AfterToolCallResult | undefined>;
	prepareNextTurn?: (
		signal?: AbortSignal,
	) => Promise<AgentLoopTurnUpdate | undefined> | AgentLoopTurnUpdate | undefined;
	prepareNextTurnWithContext?: (
		context: PrepareNextTurnContext,
		signal?: AbortSignal,
	) => Promise<AgentLoopTurnUpdate | undefined> | AgentLoopTurnUpdate | undefined;
	steeringMode?: QueueMode;
	followUpMode?: QueueMode;
	sessionId?: string;
	thinkingBudgets?: ThinkingBudgets;
	transport?: Transport;
	maxRetryDelayMs?: number;
	toolExecution?: ToolExecutionMode;
	queueLifecycleHooks?: AgentQueueLifecycleHooks<TMetadata>;
}

type QueueEntry<TMetadata> = {
	readonly item: AgentQueueItem<TMetadata>;
	readonly token: symbol;
	claimGeneration: number;
	claim?: symbol;
	claimSettlement?: QueueClaimSettlement;
};

type QueueClaimSettlement = {
	readonly promise: Promise<void>;
	readonly resolve: () => void;
};

type QueueClaim<TMetadata> = {
	readonly entries: readonly QueueEntry<TMetadata>[];
	readonly claim: symbol;
	readonly generations: readonly number[];
};

type QueueDrainSelection<TMetadata> =
	| { readonly kind: "empty" }
	| { readonly kind: "blocked"; readonly settlement: Promise<void> }
	| { readonly kind: "claimed"; readonly claim: QueueClaim<TMetadata> };

class PendingMessageQueue<TMetadata = unknown> {
	private items: QueueEntry<TMetadata>[] = [];
	public mode: QueueMode;

	constructor(mode: QueueMode) {
		this.mode = mode;
	}

	enqueue(item: AgentQueueItem<TMetadata>): void {
		this.items.push({ item, token: Symbol(item.id), claimGeneration: 0 });
	}

	hasItems(): boolean {
		return this.items.length > 0;
	}

	drain(): AgentMessage[] {
		if (this.mode === "all") {
			const drained = this.items.slice();
			this.items = [];
			return drained.map((entry) => entry.item.message);
		}

		const first = this.items[0];
		if (!first) {
			return [];
		}
		this.items = this.items.slice(1);
		return [first.item.message];
	}

	clear(): void {
		for (const entry of this.items) this.invalidateClaim(entry);
		this.items = [];
	}

	selectAll(): AgentQueueItem<TMetadata>[] {
		return this.items.filter((entry) => !entry.claim).map((entry) => entry.item);
	}

	selectForDrain(): QueueDrainSelection<TMetadata> {
		const selected = this.mode === "all" ? this.items.slice() : this.items.slice(0, 1);
		if (selected.length === 0) return { kind: "empty" };
		const blocked = selected.flatMap((entry) => (entry.claimSettlement ? [entry.claimSettlement.promise] : []));
		if (blocked.length > 0) {
			return { kind: "blocked", settlement: Promise.all(blocked).then(() => {}) };
		}
		const claim = this.claimEntries(selected);
		if (!claim) throw new Error("Unclaimed queue selection could not be claimed.");
		return { kind: "claimed", claim };
	}

	claimForCancel(items: readonly AgentQueueItem<TMetadata>[]): QueueClaim<TMetadata> | undefined {
		const ids = new Set(items);
		return this.claimEntries(this.items.filter((entry) => ids.has(entry.item)));
	}

	isCurrent(claim: QueueClaim<TMetadata>): boolean {
		return claim.entries.every(
			(entry, index) =>
				this.items.includes(entry) &&
				entry.claim === claim.claim &&
				entry.claimGeneration === claim.generations[index],
		);
	}

	release(claim: QueueClaim<TMetadata>): void {
		for (let index = 0; index < claim.entries.length; index += 1) {
			const entry = claim.entries[index];
			if (entry && entry.claim === claim.claim && entry.claimGeneration === claim.generations[index]) {
				this.invalidateClaim(entry);
			}
		}
	}

	removeExact(claim: QueueClaim<TMetadata>): void {
		const tokens = new Set(claim.entries.map((entry) => entry.token));
		for (const entry of claim.entries) this.invalidateClaim(entry);
		this.items = this.items.filter((entry) => !tokens.has(entry.token));
	}

	waitForClaimSettlement(): Promise<void> | undefined {
		const settlements = this.items.flatMap((entry) => (entry.claimSettlement ? [entry.claimSettlement.promise] : []));
		return settlements.length > 0 ? Promise.all(settlements).then(() => {}) : undefined;
	}

	private claimEntries(entries: readonly QueueEntry<TMetadata>[]): QueueClaim<TMetadata> | undefined {
		if (entries.length === 0 || entries.some((entry) => entry.claim)) return undefined;
		const claim = Symbol("queue-claim");
		for (const entry of entries) {
			entry.claimGeneration += 1;
			entry.claim = claim;
			let resolve = () => {};
			const promise = new Promise<void>((resolvePromise) => {
				resolve = resolvePromise;
			});
			entry.claimSettlement = { promise, resolve };
		}
		return { entries, claim, generations: entries.map((entry) => entry.claimGeneration) };
	}

	private invalidateClaim(entry: QueueEntry<TMetadata>): void {
		entry.claim = undefined;
		entry.claimSettlement?.resolve();
		entry.claimSettlement = undefined;
	}
}

type ActiveRun<TMetadata> = {
	promise: Promise<void>;
	resolve: () => void;
	reject: (error: unknown) => void;
	abortController: AbortController;
	queueDisposition?: AgentQueueRunDispositionContext<TMetadata>;
	disposition?: AgentQueueRunDispositionContext<TMetadata>;
	dispositionReported?: boolean;
	settledReported?: boolean;
	appliedItems?: Set<AgentQueueItem<TMetadata>>;
};

type QueueReservation<TMetadata> = {
	readonly fingerprint: string;
	readonly item: AgentQueueItem<TMetadata>;
	readonly pending?: Promise<AgentQueueItem<TMetadata>>;
};

type RunOutcome = { readonly ok: true } | { readonly ok: false; readonly reason: unknown };

export class AgentQueueConflictError extends Error {
	readonly code: "missing_payload_digest" | "id_conflict";

	constructor(code: "missing_payload_digest" | "id_conflict", message: string) {
		super(message);
		this.code = code;
		this.name = "AgentQueueConflictError";
	}
}

/**
 * Stateful wrapper around the low-level agent loop.
 *
 * `Agent` owns the current transcript, emits lifecycle events, executes tools,
 * and exposes queueing APIs for steering and follow-up messages.
 */
export class Agent<TMetadata = unknown> {
	private _state: MutableAgentState;
	private readonly listeners = new Set<(event: AgentEvent, signal: AbortSignal) => Promise<void> | void>();
	private readonly steeringQueue: PendingMessageQueue<TMetadata>;
	private readonly followUpQueue: PendingMessageQueue<TMetadata>;
	private readonly queueLifecycleHooks?: AgentQueueLifecycleHooks<TMetadata>;
	private readonly queueReservations = new Map<string, QueueReservation<TMetadata>>();
	private resetAdmissionBarrier?: QueueClaimSettlement;
	private resetTask?: Promise<void>;
	private legacyQueueSequence = 0;

	public convertToLlm: (messages: AgentMessage[]) => Message[] | Promise<Message[]>;
	public transformContext?: (messages: AgentMessage[], signal?: AbortSignal) => Promise<AgentMessage[]>;
	public streamFn: StreamFn;
	public getApiKey?: (provider: string) => Promise<string | undefined> | string | undefined;
	public onPayload?: SimpleStreamOptions["onPayload"];
	public onResponse?: SimpleStreamOptions["onResponse"];
	public beforeToolCall?: (
		context: BeforeToolCallContext,
		signal?: AbortSignal,
	) => Promise<BeforeToolCallResult | undefined>;
	public afterToolCall?: (
		context: AfterToolCallContext,
		signal?: AbortSignal,
	) => Promise<AfterToolCallResult | undefined>;
	public prepareNextTurn?: (
		signal?: AbortSignal,
	) => Promise<AgentLoopTurnUpdate | undefined> | AgentLoopTurnUpdate | undefined;
	public prepareNextTurnWithContext?: (
		context: PrepareNextTurnContext,
		signal?: AbortSignal,
	) => Promise<AgentLoopTurnUpdate | undefined> | AgentLoopTurnUpdate | undefined;
	private activeRun?: ActiveRun<TMetadata>;
	private lastRunOutcome: Promise<void> = Promise.resolve();
	/** Session identifier forwarded to providers for cache-aware backends. */
	public sessionId?: string;
	/** Optional per-level thinking token budgets forwarded to the stream function. */
	public thinkingBudgets?: ThinkingBudgets;
	/** Preferred transport forwarded to the stream function. */
	public transport: Transport;
	/** Optional cap for provider-requested retry delays. */
	public maxRetryDelayMs?: number;
	/** Tool execution strategy for assistant messages that contain multiple tool calls. */
	public toolExecution: ToolExecutionMode;

	constructor(options: AgentOptions<TMetadata> = {}) {
		this._state = createMutableAgentState(options.initialState);
		this.convertToLlm = options.convertToLlm ?? defaultConvertToLlm;
		this.transformContext = options.transformContext;
		this.streamFn = options.streamFn ?? streamSimple;
		this.getApiKey = options.getApiKey;
		this.onPayload = options.onPayload;
		this.onResponse = options.onResponse;
		this.beforeToolCall = options.beforeToolCall;
		this.afterToolCall = options.afterToolCall;
		this.prepareNextTurn = options.prepareNextTurn;
		this.prepareNextTurnWithContext = options.prepareNextTurnWithContext;
		this.steeringQueue = new PendingMessageQueue<TMetadata>(options.steeringMode ?? "one-at-a-time");
		this.followUpQueue = new PendingMessageQueue<TMetadata>(options.followUpMode ?? "one-at-a-time");
		this.queueLifecycleHooks = options.queueLifecycleHooks;
		this.sessionId = options.sessionId;
		this.thinkingBudgets = options.thinkingBudgets;
		this.transport = options.transport ?? "auto";
		this.maxRetryDelayMs = options.maxRetryDelayMs;
		this.toolExecution = options.toolExecution ?? "parallel";
	}

	/**
	 * Subscribe to agent lifecycle events.
	 *
	 * Listener promises are awaited in subscription order and are included in
	 * the current run's settlement. Listeners also receive the active abort
	 * signal for the current run.
	 *
	 * `agent_end` is the final emitted event for a run, but the agent does not
	 * become idle until all awaited listeners for that event have settled.
	 */
	subscribe(listener: (event: AgentEvent, signal: AbortSignal) => Promise<void> | void): () => void {
		this.listeners.add(listener);
		return () => this.listeners.delete(listener);
	}

	/**
	 * Current agent state.
	 *
	 * Assigning `state.tools` or `state.messages` copies the provided top-level array.
	 */
	get state(): AgentState {
		return this._state;
	}

	/** Controls how queued steering messages are drained. */
	set steeringMode(mode: QueueMode) {
		this.steeringQueue.mode = mode;
	}

	get steeringMode(): QueueMode {
		return this.steeringQueue.mode;
	}

	/** Controls how queued follow-up messages are drained. */
	set followUpMode(mode: QueueMode) {
		this.followUpQueue.mode = mode;
	}

	get followUpMode(): QueueMode {
		return this.followUpQueue.mode;
	}

	/** Queue a message to be injected after the current assistant turn finishes. */
	steer(message: AgentMessage): void {
		this.assertSynchronousQueueMutationAllowed("steerAsync");
		this.steeringQueue.enqueue(this.createLegacyQueueItem("steer", message));
	}

	/** Queue a message to run only after the agent would otherwise stop. */
	followUp(message: AgentMessage): void {
		this.assertSynchronousQueueMutationAllowed("followUpAsync");
		this.followUpQueue.enqueue(this.createLegacyQueueItem("follow_up", message));
	}

	/** Queue a message after its durable enqueue hook has completed. */
	async enqueue(
		message: AgentMessage,
		options: AgentQueueEnqueueOptions<TMetadata>,
	): Promise<AgentQueueItem<TMetadata>> {
		if (!options.payloadDigest?.trim()) {
			throw new AgentQueueConflictError(
				"missing_payload_digest",
				"Durable queue items require a non-empty payloadDigest.",
			);
		}
		const item: AgentQueueItem<TMetadata> = { message, ...options };
		const fingerprint = this.queueFingerprint(item);
		while (true) {
			const existing = this.queueReservations.get(item.id);
			if (existing) {
				if (existing.fingerprint !== fingerprint) {
					throw new AgentQueueConflictError(
						"id_conflict",
						`Queue item id "${item.id}" is already reserved for different content.`,
					);
				}
				return existing.pending ? await existing.pending : existing.item;
			}

			const resetBarrier = this.resetAdmissionBarrier;
			if (resetBarrier) {
				await resetBarrier.promise;
				continue;
			}

			let resolvePending!: (queued: AgentQueueItem<TMetadata>) => void;
			let rejectPending!: (error: unknown) => void;
			const pending = new Promise<AgentQueueItem<TMetadata>>((resolve, reject) => {
				resolvePending = resolve;
				rejectPending = reject;
			});
			this.queueReservations.set(item.id, { item, fingerprint, pending });
			try {
				await this.queueLifecycleHooks?.onEnqueue({ item }, this.signal);
				this.queueForKind(options.kind).enqueue(item);
				this.queueReservations.set(item.id, { item, fingerprint });
				resolvePending(item);
				return item;
			} catch (error) {
				if (this.queueReservations.get(item.id)?.pending === pending) {
					this.queueReservations.delete(item.id);
				}
				rejectPending(error);
				void pending.catch(() => {});
				throw error;
			}
		}
	}

	/** Asynchronously queue a steering message with a stable host identity. */
	steerAsync(message: AgentMessage, identity: AgentQueueIdentity<TMetadata>): Promise<AgentQueueItem<TMetadata>> {
		return this.enqueue(message, { kind: "steer", ...identity });
	}

	/** Asynchronously queue a follow-up message with a stable host identity. */
	followUpAsync(message: AgentMessage, identity: AgentQueueIdentity<TMetadata>): Promise<AgentQueueItem<TMetadata>> {
		return this.enqueue(message, { kind: "follow_up", ...identity });
	}

	/** Remove all queued steering messages. */
	clearSteeringQueue(): void {
		this.assertSynchronousQueueMutationAllowed("clearSteeringQueueAsync");
		this.steeringQueue.clear();
	}

	/** Remove all queued follow-up messages. */
	clearFollowUpQueue(): void {
		this.assertSynchronousQueueMutationAllowed("clearFollowUpQueueAsync");
		this.followUpQueue.clear();
	}

	/** Remove all queued steering and follow-up messages. */
	clearAllQueues(): void {
		this.assertSynchronousQueueMutationAllowed("clearAllQueuesAsync");
		this.steeringQueue.clear();
		this.followUpQueue.clear();
	}

	/** Cancel all pending steering messages after the host confirms cancellation. */
	clearSteeringQueueAsync(reason?: string): Promise<AgentQueueItem<TMetadata>[]> {
		return this.cancelQueueItems(this.steeringQueue.selectAll(), reason);
	}

	/** Cancel all pending follow-up messages after the host confirms cancellation. */
	clearFollowUpQueueAsync(reason?: string): Promise<AgentQueueItem<TMetadata>[]> {
		return this.cancelQueueItems(this.followUpQueue.selectAll(), reason);
	}

	/** Cancel all pending messages after the host confirms cancellation. */
	clearAllQueuesAsync(reason?: string): Promise<AgentQueueItem<TMetadata>[]> {
		return this.cancelQueueItems([...this.steeringQueue.selectAll(), ...this.followUpQueue.selectAll()], reason);
	}

	/** Returns true when either queue still contains pending messages. */
	hasQueuedMessages(): boolean {
		return this.steeringQueue.hasItems() || this.followUpQueue.hasItems();
	}

	/** Active abort signal for the current run, if any. */
	get signal(): AbortSignal | undefined {
		return this.activeRun?.abortController.signal;
	}

	/** Abort the current run, if one is active. */
	abort(): void {
		this.activeRun?.abortController.abort();
	}

	/**
	 * Resolve when the current run and all awaited event listeners have finished.
	 *
	 * This resolves after `agent_end` listeners settle.
	 */
	waitForIdle(): Promise<void> {
		return this.activeRun?.promise ?? this.lastRunOutcome;
	}

	/** Clear transcript state, runtime state, and queued messages. */
	reset(): void {
		this.assertSynchronousQueueMutationAllowed("resetAsync");
		this.resetState();
		this.followUpQueue.clear();
		this.steeringQueue.clear();
	}

	/** Reset state after pending messages have been durably cancelled. */
	async resetAsync(reason?: string): Promise<void> {
		if (this.resetTask) return await this.resetTask;
		let resolveBarrier = () => {};
		const barrierPromise = new Promise<void>((resolve) => {
			resolveBarrier = resolve;
		});
		const barrier = { promise: barrierPromise, resolve: resolveBarrier };
		this.resetAdmissionBarrier = barrier;
		const task = this.performReset(reason).finally(() => {
			if (this.resetAdmissionBarrier === barrier) this.resetAdmissionBarrier = undefined;
			barrier.resolve();
			if (this.resetTask === task) this.resetTask = undefined;
		});
		this.resetTask = task;
		await task;
	}

	private async performReset(reason?: string): Promise<void> {
		const pendingAdmissions = [...this.queueReservations.values()].flatMap((reservation) =>
			reservation.pending ? [reservation.pending] : [],
		);
		await Promise.allSettled(pendingAdmissions);
		await this.cancelAllQueuesForReset(reason);
		this.resetState();
		this.queueReservations.clear();
	}

	private async cancelAllQueuesForReset(reason?: string): Promise<void> {
		while (this.hasQueuedMessages()) {
			const items = [...this.steeringQueue.selectAll(), ...this.followUpQueue.selectAll()];
			if (items.length > 0) {
				await this.cancelQueueItems(items, reason);
				continue;
			}
			const settlements = [
				this.steeringQueue.waitForClaimSettlement(),
				this.followUpQueue.waitForClaimSettlement(),
			].filter((settlement): settlement is Promise<void> => settlement !== undefined);
			if (settlements.length === 0) throw new Error("Queued reset work has no active claim settlement.");
			await Promise.race(settlements);
		}
	}

	private resetState(): void {
		this._state.messages = [];
		this._state.isStreaming = false;
		this._state.streamingMessage = undefined;
		this._state.pendingToolCalls = new Set<string>();
		this._state.errorMessage = undefined;
	}

	private createLegacyQueueItem(kind: AgentQueueKind, message: AgentMessage): AgentQueueItem<TMetadata> {
		this.legacyQueueSequence += 1;
		return { id: `legacy-${kind}-${this.legacyQueueSequence}`, kind, message };
	}

	private queueForKind(kind: AgentQueueKind): PendingMessageQueue<TMetadata> {
		return kind === "steer" ? this.steeringQueue : this.followUpQueue;
	}

	private async cancelQueueItems(
		items: AgentQueueItem<TMetadata>[],
		reason?: string,
	): Promise<AgentQueueItem<TMetadata>[]> {
		const steeringClaim = this.steeringQueue.claimForCancel(items);
		const followUpClaim = this.followUpQueue.claimForCancel(items);
		const claimedItems = [
			...(steeringClaim?.entries.map((entry) => entry.item) ?? []),
			...(followUpClaim?.entries.map((entry) => entry.item) ?? []),
		];
		if (claimedItems.length === 0) {
			return [];
		}
		try {
			await this.queueLifecycleHooks?.onCancel({ items: claimedItems, reason }, this.signal);
			if (steeringClaim && this.steeringQueue.isCurrent(steeringClaim)) {
				this.steeringQueue.removeExact(steeringClaim);
			}
			if (followUpClaim && this.followUpQueue.isCurrent(followUpClaim)) {
				this.followUpQueue.removeExact(followUpClaim);
			}
			for (const item of claimedItems) this.deleteQueueReservation(item);
			return claimedItems;
		} catch (error) {
			if (steeringClaim) this.steeringQueue.release(steeringClaim);
			if (followUpClaim) this.followUpQueue.release(followUpClaim);
			throw error;
		}
	}

	private deleteQueueReservation(item: AgentQueueItem<TMetadata>): void {
		if (this.queueReservations.get(item.id)?.item === item) this.queueReservations.delete(item.id);
	}

	private queueFingerprint(item: AgentQueueItem<TMetadata>): string {
		return JSON.stringify({
			kind: item.kind,
			idempotencyKey: item.idempotencyKey,
			payloadDigest: item.payloadDigest,
			correlationId: item.correlationId,
			logicalSequence: item.logicalSequence,
			metadata: item.metadata,
		});
	}

	private assertSynchronousQueueMutationAllowed(asyncMethod: string): void {
		if (this.queueLifecycleHooks) {
			throw new Error(`Queue lifecycle hooks require ${asyncMethod}().`);
		}
	}

	/** Start a new prompt from text, a single message, or a batch of messages. */
	async prompt(message: AgentMessage | AgentMessage[]): Promise<void>;
	async prompt(input: string, images?: ImageContent[]): Promise<void>;
	async prompt(input: string | AgentMessage | AgentMessage[], images?: ImageContent[]): Promise<void> {
		if (this.activeRun) {
			throw new Error(
				"Agent is already processing a prompt. Use steer() or followUp() to queue messages, or wait for completion.",
			);
		}
		const messages = this.normalizePromptInput(input, images);
		await this.runPromptMessages(messages);
	}

	/** Continue from the current transcript. The last message must be a user or tool-result message. */
	async continue(): Promise<void> {
		if (this.activeRun) {
			throw new Error("Agent is already processing. Wait for completion before continuing.");
		}

		const lastMessage = this._state.messages[this._state.messages.length - 1];
		if (!lastMessage) {
			throw new Error("No messages to continue from");
		}

		if (lastMessage.role === "assistant") {
			if (this.queueLifecycleHooks) {
				const kind = this.steeringQueue.hasItems()
					? "steer"
					: this.followUpQueue.hasItems()
						? "follow_up"
						: undefined;
				if (!kind) {
					throw new Error("Cannot continue from message role: assistant");
				}
				await this.runContinuation({ kind, source: "continue_assistant_tail" });
				return;
			}
			const queuedSteering = this.steeringQueue.drain();
			if (queuedSteering.length > 0) {
				await this.runPromptMessages(queuedSteering, { skipInitialSteeringPoll: true });
				return;
			}

			const queuedFollowUps = this.followUpQueue.drain();
			if (queuedFollowUps.length > 0) {
				await this.runPromptMessages(queuedFollowUps);
				return;
			}

			throw new Error("Cannot continue from message role: assistant");
		}

		await this.runContinuation();
	}

	private normalizePromptInput(
		input: string | AgentMessage | AgentMessage[],
		images?: ImageContent[],
	): AgentMessage[] {
		if (Array.isArray(input)) {
			return input;
		}

		if (typeof input !== "string") {
			return [input];
		}

		const content: Array<TextContent | ImageContent> = [{ type: "text", text: input }];
		if (images && images.length > 0) {
			content.push(...images);
		}
		return [{ role: "user", content, timestamp: Date.now() }];
	}

	private async runPromptMessages(
		messages: AgentMessage[],
		options: { skipInitialSteeringPoll?: boolean } = {},
	): Promise<void> {
		await this.runWithLifecycle(async (signal) => {
			await runAgentLoop(
				messages,
				this.createContextSnapshot(),
				this.createLoopConfig(options),
				(event) => this.processEvents(event),
				signal,
				this.streamFn,
			);
		});
	}

	private async runContinuation(initialQueue?: {
		kind: AgentQueueKind;
		source: AgentQueueDrainSource;
	}): Promise<void> {
		await this.runWithLifecycle(async (signal) => {
			await runAgentLoopContinue(
				this.createContextSnapshot(),
				this.createLoopConfig(),
				(event) => this.processEvents(event),
				signal,
				this.streamFn,
				initialQueue,
			);
		});
	}

	private createContextSnapshot(): AgentContext {
		return {
			systemPrompt: this._state.systemPrompt,
			messages: this._state.messages.slice(),
			tools: this._state.tools.slice(),
		};
	}

	private createLoopConfig(options: { skipInitialSteeringPoll?: boolean } = {}): AgentLoopConfig<TMetadata> {
		let skipInitialSteeringPoll = options.skipInitialSteeringPoll === true;
		return {
			model: this._state.model,
			reasoning: this._state.thinkingLevel === "off" ? undefined : this._state.thinkingLevel,
			sessionId: this.sessionId,
			onPayload: this.onPayload,
			onResponse: this.onResponse,
			transport: this.transport,
			thinkingBudgets: this.thinkingBudgets,
			maxRetryDelayMs: this.maxRetryDelayMs,
			toolExecution: this.toolExecution,
			beforeToolCall: this.beforeToolCall,
			afterToolCall: this.afterToolCall,
			prepareNextTurn:
				this.prepareNextTurnWithContext || this.prepareNextTurn
					? async (context) => {
							if (this.prepareNextTurnWithContext) {
								return await this.prepareNextTurnWithContext(context, this.signal);
							}
							return await this.prepareNextTurn?.(this.signal);
						}
					: undefined,
			convertToLlm: this.convertToLlm,
			transformContext: this.transformContext,
			getApiKey: this.getApiKey,
			getSteeringMessages: async () => {
				if (skipInitialSteeringPoll) {
					skipInitialSteeringPoll = false;
					return [];
				}
				return this.steeringQueue.drain();
			},
			getFollowUpMessages: async () => this.followUpQueue.drain(),
			queueAdapter: this.queueLifecycleHooks
				? {
						hasQueuedItems: (kind) => this.queueForKind(kind).hasItems(),
						applyQueuedItems: (context) => this.applyQueuedItems(context),
					}
				: undefined,
		};
	}

	private async applyQueuedItems(context: AgentQueueApplyContext<TMetadata>): Promise<number> {
		const queue = this.queueForKind(context.kind);
		let claim: QueueClaim<TMetadata>;
		while (true) {
			this.signal?.throwIfAborted();
			const selection = queue.selectForDrain();
			if (selection.kind === "empty") return 0;
			if (selection.kind === "blocked") {
				await this.waitForQueueBarrier(selection.settlement, this.signal);
				continue;
			}
			claim = selection.claim;
			break;
		}
		const items = claim.entries.map((entry) => entry.item);
		const batch = { items, mode: queue.mode, source: context.source } as const;
		let phase: "claimed" | "tentative" | "context_applied" = "claimed";
		let contextLength: number | undefined;
		let newMessagesLength: number | undefined;
		try {
			await this.queueLifecycleHooks?.onBeforeDrain(batch, this.signal);
			this.signal?.throwIfAborted();
			if (!queue.isCurrent(claim)) return 0;

			contextLength = context.context.messages.length;
			newMessagesLength = context.newMessages.length;
			const messages = items.map((item) => item.message);
			this.signal?.throwIfAborted();
			phase = "tentative";
			context.context.messages.push(...messages);
			context.newMessages.push(...messages);
			this.signal?.throwIfAborted();
			await this.queueLifecycleHooks?.onContextApplied({ batch, context: context.context.messages }, this.signal);
			phase = "context_applied";
			if (this.activeRun) {
				this.activeRun.queueDisposition = { disposition: "context_applied", batch };
				this.activeRun.appliedItems ??= new Set();
				for (const item of items) this.activeRun.appliedItems.add(item);
			}
			if (!queue.isCurrent(claim)) {
				throw new Error("Queue claim was replaced before context application completed.");
			}
			queue.removeExact(claim);
			for (const message of messages) {
				await context.emit({ type: "message_start", message });
				await context.emit({ type: "message_end", message });
			}
			await this.queueLifecycleHooks?.onApplied(batch, this.signal);
			if (this.activeRun) {
				this.activeRun.queueDisposition = undefined;
			}
			return items.length;
		} catch (error) {
			if (
				phase !== "context_applied" &&
				queue.isCurrent(claim) &&
				contextLength !== undefined &&
				newMessagesLength !== undefined
			) {
				context.context.messages.splice(contextLength);
				context.newMessages.splice(newMessagesLength);
			}
			if (phase !== "context_applied" && queue.isCurrent(claim)) queue.release(claim);
			throw error;
		}
	}

	private async waitForQueueBarrier(settlement: Promise<void>, signal?: AbortSignal): Promise<void> {
		signal?.throwIfAborted();
		if (!signal) {
			await settlement;
			return;
		}
		let rejectAborted: (reason: unknown) => void = () => {};
		const aborted = new Promise<never>((_resolve, reject) => {
			rejectAborted = reject;
		});
		const onAbort = () => rejectAborted(signal.reason);
		signal.addEventListener("abort", onAbort, { once: true });
		try {
			await Promise.race([settlement, aborted]);
		} finally {
			signal.removeEventListener("abort", onAbort);
		}
	}

	private async runWithLifecycle(executor: (signal: AbortSignal) => Promise<void>): Promise<void> {
		if (this.activeRun) {
			throw new Error("Agent is already processing.");
		}

		const abortController = new AbortController();
		let resolvePromise = () => {};
		let rejectPromise: (error: unknown) => void = () => {};
		const promise = new Promise<void>((resolve, reject) => {
			resolvePromise = resolve;
			rejectPromise = reject;
		});
		void promise.catch(() => {});
		this.activeRun = { promise, resolve: resolvePromise, reject: rejectPromise, abortController };
		this.lastRunOutcome = promise;

		this._state.isStreaming = true;
		this._state.streamingMessage = undefined;
		this._state.errorMessage = undefined;

		let outcome: RunOutcome = { ok: true };
		try {
			await executor(abortController.signal);
		} catch (error) {
			outcome = { ok: false, reason: error };
			if (this.activeRun && !this.activeRun.queueDisposition) {
				this.activeRun.queueDisposition = {
					disposition: abortController.signal.aborted ? "aborted" : "error",
					error,
				};
			}
			try {
				await this.handleRunFailure(error, abortController.signal.aborted);
			} catch (synthesisError) {
				const synthesisOutcome: RunOutcome = { ok: false, reason: synthesisError };
				if (outcome.ok) outcome = synthesisOutcome;
			}
		} finally {
			const finalizationOutcome = await this.finalizeRunLifecycle(outcome);
			if (outcome.ok && !finalizationOutcome.ok) outcome = finalizationOutcome;
			this.finishRun(outcome);
		}
		if (!outcome.ok && this.queueLifecycleHooks) throw outcome.reason;
	}

	private async handleRunFailure(error: unknown, aborted: boolean): Promise<void> {
		const failureMessage = {
			role: "assistant",
			content: [{ type: "text", text: "" }],
			api: this._state.model.api,
			provider: this._state.model.provider,
			model: this._state.model.id,
			usage: EMPTY_USAGE,
			stopReason: aborted ? "aborted" : "error",
			errorMessage: error instanceof Error ? error.message : String(error),
			timestamp: Date.now(),
		} satisfies AgentMessage;
		await this.processEvents({ type: "message_start", message: failureMessage });
		await this.processEvents({ type: "message_end", message: failureMessage });
		await this.processEvents({ type: "turn_end", message: failureMessage, toolResults: [] });
		await this.processEvents({ type: "agent_end", messages: [failureMessage] });
	}

	private async finalizeRunLifecycle(runOutcome: RunOutcome): Promise<RunOutcome> {
		const run = this.activeRun;
		if (!run || !this.queueLifecycleHooks) return { ok: true };
		let outcome: RunOutcome = { ok: true };
		try {
			if (!run.disposition) {
				run.disposition =
					run.queueDisposition ??
					({
						disposition: run.abortController.signal.aborted ? "aborted" : "error",
						error: runOutcome.ok ? undefined : runOutcome.reason,
					} satisfies AgentQueueRunDispositionContext<TMetadata>);
			}
			if (!run.dispositionReported) {
				run.dispositionReported = true;
				await this.queueLifecycleHooks.onRunDisposition(run.disposition, run.abortController.signal);
			}
		} catch (error) {
			outcome = { ok: false, reason: error };
		} finally {
			try {
				if (!run.settledReported && run.disposition) {
					run.settledReported = true;
					await this.queueLifecycleHooks.onSettled(run.disposition, run.abortController.signal);
				}
			} catch (error) {
				if (outcome.ok) outcome = { ok: false, reason: error };
			}
		}
		return outcome;
	}

	private finishRun(outcome: RunOutcome): void {
		const run = this.activeRun;
		this._state.isStreaming = false;
		this._state.streamingMessage = undefined;
		this._state.pendingToolCalls = new Set<string>();
		for (const item of run?.appliedItems ?? []) this.deleteQueueReservation(item);
		if (this.queueLifecycleHooks && !outcome.ok) {
			run?.reject(outcome.reason);
		} else {
			run?.resolve();
		}
		this.activeRun = undefined;
	}

	/**
	 * Reduce internal state for a loop event, then await listeners.
	 *
	 * `agent_end` only means no further loop events will be emitted. The run is
	 * considered idle later, after all awaited listeners for `agent_end` finish
	 * and `finishRun()` clears runtime-owned state.
	 */
	private async processEvents(event: AgentEvent): Promise<void> {
		if (event.type === "agent_end") {
			await this.reportRunDisposition(event);
		}
		switch (event.type) {
			case "message_start":
				this._state.streamingMessage = event.message;
				break;

			case "message_update":
				this._state.streamingMessage = event.message;
				break;

			case "message_end":
				this._state.streamingMessage = undefined;
				this._state.messages.push(event.message);
				break;

			case "tool_execution_start": {
				const pendingToolCalls = new Set(this._state.pendingToolCalls);
				pendingToolCalls.add(event.toolCallId);
				this._state.pendingToolCalls = pendingToolCalls;
				break;
			}

			case "tool_execution_end": {
				const pendingToolCalls = new Set(this._state.pendingToolCalls);
				pendingToolCalls.delete(event.toolCallId);
				this._state.pendingToolCalls = pendingToolCalls;
				break;
			}

			case "turn_end":
				if (event.message.role === "assistant" && event.message.errorMessage) {
					this._state.errorMessage = event.message.errorMessage;
				}
				break;

			case "agent_end":
				this._state.streamingMessage = undefined;
				break;
		}

		const signal = this.activeRun?.abortController.signal;
		if (!signal) {
			throw new Error("Agent listener invoked outside active run");
		}
		for (const listener of this.listeners) {
			await listener(event, signal);
		}
	}

	private async reportRunDisposition(event: Extract<AgentEvent, { type: "agent_end" }>): Promise<void> {
		const run = this.activeRun;
		if (!run || run.dispositionReported) {
			return;
		}
		run.dispositionReported = true;
		run.disposition = run.queueDisposition ?? this.inferRunDisposition(event);
		if (!this.queueLifecycleHooks) {
			return;
		}
		const disposition = run.disposition;
		await this.queueLifecycleHooks.onRunDisposition(disposition, run.abortController.signal);
	}

	private inferRunDisposition(
		event: Extract<AgentEvent, { type: "agent_end" }>,
	): AgentQueueRunDispositionContext<TMetadata> {
		for (let index = event.messages.length - 1; index >= 0; index -= 1) {
			const message = event.messages[index];
			if (message?.role !== "assistant") continue;
			if (message.stopReason === "aborted") return { disposition: "aborted" };
			if (message.stopReason === "error") return { disposition: "error" };
			break;
		}
		return { disposition: "completed" };
	}
}
