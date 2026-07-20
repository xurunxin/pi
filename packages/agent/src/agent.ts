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
export interface AgentOptions {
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
	queueLifecycleHooks?: AgentQueueLifecycleHooks;
}

class PendingMessageQueue {
	private items: AgentQueueItem[] = [];
	public mode: QueueMode;

	constructor(mode: QueueMode) {
		this.mode = mode;
	}

	enqueue(item: AgentQueueItem): void {
		this.items.push(item);
	}

	hasItems(): boolean {
		return this.items.length > 0;
	}

	drain(): AgentMessage[] {
		if (this.mode === "all") {
			const drained = this.items.slice();
			this.items = [];
			return drained.map((item) => item.message);
		}

		const first = this.items[0];
		if (!first) {
			return [];
		}
		this.items = this.items.slice(1);
		return [first.message];
	}

	clear(): void {
		this.items = [];
	}

	selectAll(): AgentQueueItem[] {
		return this.items.slice();
	}

	select(): AgentQueueItem[] {
		return this.mode === "all" ? this.items.slice() : this.items.slice(0, 1);
	}

	remove(items: readonly AgentQueueItem[]): void {
		const ids = new Set(items.map((item) => item.id));
		this.items = this.items.filter((item) => !ids.has(item.id));
	}
}

type ActiveRun = {
	promise: Promise<void>;
	resolve: () => void;
	abortController: AbortController;
	queueDisposition?: AgentQueueRunDispositionContext;
	disposition?: AgentQueueRunDispositionContext;
	dispositionReported?: boolean;
	settledReported?: boolean;
	lifecycleHookFailed?: boolean;
};

/**
 * Stateful wrapper around the low-level agent loop.
 *
 * `Agent` owns the current transcript, emits lifecycle events, executes tools,
 * and exposes queueing APIs for steering and follow-up messages.
 */
export class Agent {
	private _state: MutableAgentState;
	private readonly listeners = new Set<(event: AgentEvent, signal: AbortSignal) => Promise<void> | void>();
	private readonly steeringQueue: PendingMessageQueue;
	private readonly followUpQueue: PendingMessageQueue;
	private readonly queueLifecycleHooks?: AgentQueueLifecycleHooks;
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
	private activeRun?: ActiveRun;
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

	constructor(options: AgentOptions = {}) {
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
		this.steeringQueue = new PendingMessageQueue(options.steeringMode ?? "one-at-a-time");
		this.followUpQueue = new PendingMessageQueue(options.followUpMode ?? "one-at-a-time");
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
	async enqueue<TMetadata = unknown>(
		message: AgentMessage,
		options: AgentQueueEnqueueOptions<TMetadata>,
	): Promise<AgentQueueItem<TMetadata>> {
		const item: AgentQueueItem<TMetadata> = { message, ...options };
		await this.queueLifecycleHooks?.onEnqueue({ item }, this.signal);
		this.queueForKind(options.kind).enqueue(item);
		return item;
	}

	/** Asynchronously queue a steering message with a stable host identity. */
	steerAsync<TMetadata = unknown>(
		message: AgentMessage,
		identity: AgentQueueIdentity<TMetadata>,
	): Promise<AgentQueueItem<TMetadata>> {
		return this.enqueue(message, { kind: "steer", ...identity });
	}

	/** Asynchronously queue a follow-up message with a stable host identity. */
	followUpAsync<TMetadata = unknown>(
		message: AgentMessage,
		identity: AgentQueueIdentity<TMetadata>,
	): Promise<AgentQueueItem<TMetadata>> {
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
	clearSteeringQueueAsync(reason?: string): Promise<AgentQueueItem[]> {
		return this.cancelQueueItems(this.steeringQueue.selectAll(), reason);
	}

	/** Cancel all pending follow-up messages after the host confirms cancellation. */
	clearFollowUpQueueAsync(reason?: string): Promise<AgentQueueItem[]> {
		return this.cancelQueueItems(this.followUpQueue.selectAll(), reason);
	}

	/** Cancel all pending messages after the host confirms cancellation. */
	clearAllQueuesAsync(reason?: string): Promise<AgentQueueItem[]> {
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
		return this.activeRun?.promise ?? Promise.resolve();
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
		await this.clearAllQueuesAsync(reason);
		this.resetState();
	}

	private resetState(): void {
		this._state.messages = [];
		this._state.isStreaming = false;
		this._state.streamingMessage = undefined;
		this._state.pendingToolCalls = new Set<string>();
		this._state.errorMessage = undefined;
	}

	private createLegacyQueueItem(kind: AgentQueueKind, message: AgentMessage): AgentQueueItem {
		this.legacyQueueSequence += 1;
		return { id: `legacy-${kind}-${this.legacyQueueSequence}`, kind, message };
	}

	private queueForKind(kind: AgentQueueKind): PendingMessageQueue {
		return kind === "steer" ? this.steeringQueue : this.followUpQueue;
	}

	private async cancelQueueItems(items: AgentQueueItem[], reason?: string): Promise<AgentQueueItem[]> {
		if (items.length === 0) {
			return [];
		}
		await this.queueLifecycleHooks?.onCancel({ items, reason }, this.signal);
		this.steeringQueue.remove(items);
		this.followUpQueue.remove(items);
		return items;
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

	private createLoopConfig(options: { skipInitialSteeringPoll?: boolean } = {}): AgentLoopConfig {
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

	private async applyQueuedItems(context: AgentQueueApplyContext): Promise<number> {
		const queue = this.queueForKind(context.kind);
		this.signal?.throwIfAborted();
		const items = queue.select();
		if (items.length === 0) {
			return 0;
		}
		const batch = { items, mode: queue.mode, source: context.source } as const;
		await this.queueLifecycleHooks?.onBeforeDrain(batch, this.signal);

		const contextLength = context.context.messages.length;
		const newMessagesLength = context.newMessages.length;
		const messages = items.map((item) => item.message);
		context.context.messages.push(...messages);
		context.newMessages.push(...messages);
		try {
			await this.queueLifecycleHooks?.onContextApplied({ batch, context: context.context.messages }, this.signal);
		} catch (error) {
			context.context.messages.splice(contextLength);
			context.newMessages.splice(newMessagesLength);
			throw error;
		}

		queue.remove(items);
		for (const message of messages) {
			await context.emit({ type: "message_start", message });
			await context.emit({ type: "message_end", message });
		}
		if (this.activeRun) {
			this.activeRun.queueDisposition = { disposition: "context_applied", batch };
		}
		await this.queueLifecycleHooks?.onApplied(batch, this.signal);
		if (this.activeRun) {
			this.activeRun.queueDisposition = undefined;
		}
		return items.length;
	}

	private async runWithLifecycle(executor: (signal: AbortSignal) => Promise<void>): Promise<void> {
		if (this.activeRun) {
			throw new Error("Agent is already processing.");
		}

		const abortController = new AbortController();
		let resolvePromise = () => {};
		const promise = new Promise<void>((resolve) => {
			resolvePromise = resolve;
		});
		this.activeRun = { promise, resolve: resolvePromise, abortController };

		this._state.isStreaming = true;
		this._state.streamingMessage = undefined;
		this._state.errorMessage = undefined;

		try {
			await executor(abortController.signal);
		} catch (error) {
			if (this.activeRun?.lifecycleHookFailed) {
				throw error;
			}
			if (this.activeRun && !this.activeRun.queueDisposition) {
				this.activeRun.queueDisposition = {
					disposition: abortController.signal.aborted ? "aborted" : "error",
					error,
				};
			}
			await this.handleRunFailure(error, abortController.signal.aborted);
			if (this.queueLifecycleHooks) {
				throw error;
			}
		} finally {
			this.finishRun();
		}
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

	private finishRun(): void {
		this._state.isStreaming = false;
		this._state.streamingMessage = undefined;
		this._state.pendingToolCalls = new Set<string>();
		this.activeRun?.resolve();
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
		if (event.type === "agent_end") {
			await this.reportRunSettled();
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
		try {
			await this.queueLifecycleHooks.onRunDisposition(run.disposition, run.abortController.signal);
		} catch (error) {
			run.lifecycleHookFailed = true;
			throw error;
		}
	}

	private async reportRunSettled(): Promise<void> {
		const run = this.activeRun;
		if (!run || run.settledReported || !run.disposition || !this.queueLifecycleHooks) {
			return;
		}
		run.settledReported = true;
		try {
			await this.queueLifecycleHooks.onSettled(run.disposition, run.abortController.signal);
		} catch (error) {
			run.lifecycleHookFailed = true;
			throw error;
		}
	}

	private inferRunDisposition(event: Extract<AgentEvent, { type: "agent_end" }>): AgentQueueRunDispositionContext {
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
