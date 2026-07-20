import { readFileSync } from "node:fs";
import { type AssistantMessage, type AssistantMessageEvent, EventStream } from "@earendil-works/pi-ai/compat";
import { describe, expect, it, vi } from "vitest";
import {
	Agent,
	type AgentMessage,
	type AgentQueueConflictError,
	type AgentQueueItem,
	type AgentQueueLifecycleHooks,
} from "../src/index.ts";

function userMessage(text: string): AgentMessage {
	return { role: "user", content: text, timestamp: Date.now() };
}

class MockAssistantStream extends EventStream<AssistantMessageEvent, AssistantMessage> {
	constructor() {
		super(
			(event) => event.type === "done" || event.type === "error",
			(event) => {
				if (event.type === "done") return event.message;
				if (event.type === "error") return event.error;
				throw new Error("Unexpected event type");
			},
		);
	}
}

function assistantMessage(text: string): AssistantMessage {
	return {
		role: "assistant",
		content: [{ type: "text", text }],
		api: "openai-responses",
		provider: "openai",
		model: "mock",
		usage: {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason: "stop",
		timestamp: Date.now(),
	};
}

function successfulStream(onProvider?: () => void): () => MockAssistantStream {
	return () => {
		onProvider?.();
		const stream = new MockAssistantStream();
		queueMicrotask(() => {
			stream.push({ type: "done", reason: "stop", message: assistantMessage("done") });
		});
		return stream;
	};
}

function deferred(): { promise: Promise<void>; resolve: () => void } {
	let resolve = () => {};
	const promise = new Promise<void>((resolvePromise) => {
		resolve = resolvePromise;
	});
	return { promise, resolve };
}

async function allowAsyncWorkToAdvance(): Promise<void> {
	await new Promise((resolve) => setTimeout(resolve, 10));
}

function hooks(overrides: Partial<AgentQueueLifecycleHooks> = {}): AgentQueueLifecycleHooks {
	return {
		onEnqueue: () => {},
		onBeforeDrain: () => {},
		onContextApplied: () => {},
		onApplied: () => {},
		onCancel: () => {},
		onRunDisposition: () => {},
		onSettled: () => {},
		...overrides,
	};
}

describe("Agent durable queue lifecycle", () => {
	it("publishes stable envelopes only after awaited enqueue succeeds", async () => {
		const gate = deferred();
		const observed: AgentQueueItem[] = [];
		const agent = new Agent({
			queueLifecycleHooks: hooks({
				onEnqueue: async ({ item }) => {
					observed.push(item);
					await gate.promise;
				},
			}),
		});
		const identity = {
			id: "command-1",
			idempotencyKey: "request-1",
			payloadDigest: "sha256:payload",
			correlationId: "turn-1",
			logicalSequence: 7,
			metadata: { owner: "host" },
		};

		const pending = agent.steerAsync(userMessage("first"), identity);
		expect(agent.hasQueuedMessages()).toBe(false);
		expect(observed).toMatchObject([
			{
				id: "command-1",
				kind: "steer",
				idempotencyKey: "request-1",
				payloadDigest: "sha256:payload",
				correlationId: "turn-1",
				logicalSequence: 7,
				metadata: { owner: "host" },
			},
		]);

		gate.resolve();
		await expect(pending).resolves.toMatchObject({ id: "command-1", kind: "steer" });
		expect(agent.hasQueuedMessages()).toBe(true);
	});

	it("rejects enqueue hook failures without publishing an item", async () => {
		const failure = new Error("duplicate command id");
		const agent = new Agent({
			queueLifecycleHooks: hooks({ onEnqueue: () => Promise.reject(failure) }),
		});

		await expect(
			agent.followUpAsync(userMessage("same payload"), {
				id: "command-a",
				payloadDigest: "sha256:same",
			}),
		).rejects.toBe(failure);
		expect(agent.hasQueuedMessages()).toBe(false);
	});

	it.each([undefined, null, 0, false, ""])(
		"fans out exact falsy admission failure %# and permits a fresh retry",
		async (reason) => {
			const enqueueGate = deferred();
			const enqueueEntered = deferred();
			const unhandledRejections: unknown[] = [];
			const onUnhandledRejection = (error: unknown) => unhandledRejections.push(error);
			let rejectAdmission = true;
			const onEnqueue = vi.fn(async () => {
				enqueueEntered.resolve();
				await enqueueGate.promise;
				if (rejectAdmission) return await Promise.reject(reason);
			});
			const agent = new Agent({ queueLifecycleHooks: hooks({ onEnqueue }) });

			process.on("unhandledRejection", onUnhandledRejection);
			try {
				const identity = { id: "shared-failure", payloadDigest: "sha256:shared-failure" };
				const callers = [
					agent.steerAsync(userMessage("canonical"), identity),
					agent.steerAsync(userMessage("replay one"), identity),
					agent.steerAsync(userMessage("replay two"), identity),
				];
				const resultsPromise = Promise.allSettled(callers);
				await enqueueEntered.promise;
				enqueueGate.resolve();
				const results = await resultsPromise;

				expect(results).toEqual([
					{ status: "rejected", reason },
					{ status: "rejected", reason },
					{ status: "rejected", reason },
				]);
				expect(onEnqueue).toHaveBeenCalledTimes(1);
				expect(agent.hasQueuedMessages()).toBe(false);

				rejectAdmission = false;
				await expect(agent.steerAsync(userMessage("fresh"), identity)).resolves.toMatchObject({
					message: expect.objectContaining({ content: "fresh" }),
				});
				expect(onEnqueue).toHaveBeenCalledTimes(2);
				await new Promise((resolve) => setTimeout(resolve, 0));
				expect(unhandledRejections).toEqual([]);
				await agent.clearSteeringQueueAsync();
			} finally {
				process.off("unhandledRejection", onUnhandledRejection);
			}
		},
	);

	it("does not create a private unhandled rejection for an observed admission failure", async () => {
		const failure = new Error("enqueue unavailable");
		const unhandledRejections: unknown[] = [];
		const onUnhandledRejection = (error: unknown) => unhandledRejections.push(error);
		const agent = new Agent({ queueLifecycleHooks: hooks({ onEnqueue: () => Promise.reject(failure) }) });

		process.on("unhandledRejection", onUnhandledRejection);
		try {
			await expect(
				agent.steerAsync(userMessage("failed"), {
					id: "observed-failure",
					payloadDigest: "sha256:observed-failure",
				}),
			).rejects.toBe(failure);
			await new Promise((resolve) => setTimeout(resolve, 0));
			expect(unhandledRejections).toEqual([]);
		} finally {
			process.off("unhandledRejection", onUnhandledRejection);
		}
	});

	it("returns the first canonical item to concurrent successful admission callers", async () => {
		const enqueueGate = deferred();
		const enqueueEntered = deferred();
		const onEnqueue = vi.fn(async () => {
			enqueueEntered.resolve();
			await enqueueGate.promise;
		});
		const agent = new Agent({ queueLifecycleHooks: hooks({ onEnqueue }) });
		const identity = { id: "shared-success", payloadDigest: "sha256:shared-success" };
		const first = agent.steerAsync(userMessage("canonical"), identity);
		await enqueueEntered.promise;
		const replayOne = agent.steerAsync(userMessage("replay one"), identity);
		const replayTwo = agent.steerAsync(userMessage("replay two"), identity);

		enqueueGate.resolve();
		const canonical = await first;
		await expect(replayOne).resolves.toBe(canonical);
		await expect(replayTwo).resolves.toBe(canonical);
		expect(onEnqueue).toHaveBeenCalledTimes(1);
		await agent.clearSteeringQueueAsync();
	});

	it("lets reset await a failed pending admission without unwrapping its outcome", async () => {
		const enqueueGate = deferred();
		const enqueueEntered = deferred();
		const failure = new Error("pending admission failed");
		let rejectAdmission = true;
		const agent = new Agent({
			queueLifecycleHooks: hooks({
				onEnqueue: async () => {
					enqueueEntered.resolve();
					await enqueueGate.promise;
					if (rejectAdmission) throw failure;
				},
			}),
		});
		const identity = { id: "pending-reset-failure", payloadDigest: "sha256:pending-reset-failure" };
		const admission = agent.steerAsync(userMessage("failed"), identity);
		await enqueueEntered.promise;
		const reset = agent.resetAsync();

		enqueueGate.resolve();
		await expect(admission).rejects.toBe(failure);
		await expect(reset).resolves.toBeUndefined();
		rejectAdmission = false;
		await expect(agent.steerAsync(userMessage("fresh epoch"), identity)).resolves.toMatchObject({
			message: expect.objectContaining({ content: "fresh epoch" }),
		});
		await agent.clearSteeringQueueAsync();
	});

	it("preserves intentionally distinct ids for identical payloads", async () => {
		const enqueued: AgentQueueItem[] = [];
		const agent = new Agent({
			queueLifecycleHooks: hooks({
				onEnqueue: ({ item }) => {
					enqueued.push(item);
				},
			}),
		});
		const message = userMessage("identical");

		await agent.enqueue(message, { kind: "steer", id: "command-a", payloadDigest: "sha256:same" });
		await agent.enqueue(message, { kind: "steer", id: "command-b", payloadDigest: "sha256:same" });

		expect(enqueued.map((item) => item.id)).toEqual(["command-a", "command-b"]);
		expect(agent.hasQueuedMessages()).toBe(true);
	});

	it("cancels the selected ids only after the awaited cancel hook succeeds", async () => {
		const cancelled: string[][] = [];
		const agent = new Agent({
			queueLifecycleHooks: hooks({
				onCancel: ({ items }) => {
					cancelled.push(items.map((item) => item.id));
				},
			}),
		});
		await agent.steerAsync(userMessage("a"), { id: "steer-a", payloadDigest: "sha256:steer-a" });
		await agent.followUpAsync(userMessage("b"), { id: "follow-b", payloadDigest: "sha256:follow-b" });

		await expect(agent.clearSteeringQueueAsync("operator clear")).resolves.toMatchObject([{ id: "steer-a" }]);
		expect(cancelled).toEqual([["steer-a"]]);
		expect(agent.hasQueuedMessages()).toBe(true);
	});

	it("retains every selected item when the cancel hook fails", async () => {
		const agent = new Agent({
			queueLifecycleHooks: hooks({ onCancel: () => Promise.reject(new Error("cancel unavailable")) }),
		});
		await agent.steerAsync(userMessage("a"), { id: "steer-a", payloadDigest: "sha256:steer-a" });

		await expect(agent.clearSteeringQueueAsync()).rejects.toThrow("cancel unavailable");
		expect(agent.hasQueuedMessages()).toBe(true);
	});

	it("fails legacy synchronous mutation APIs before mutation when hooks are enabled", () => {
		const agent = new Agent({ queueLifecycleHooks: hooks() });

		expect(() => agent.steer(userMessage("a"))).toThrow("steerAsync");
		expect(() => agent.followUp(userMessage("b"))).toThrow("followUpAsync");
		expect(() => agent.clearSteeringQueue()).toThrow("clearSteeringQueueAsync");
		expect(() => agent.clearFollowUpQueue()).toThrow("clearFollowUpQueueAsync");
		expect(() => agent.clearAllQueues()).toThrow("clearAllQueuesAsync");
		expect(() => agent.reset()).toThrow("resetAsync");
		expect(agent.hasQueuedMessages()).toBe(false);
	});

	it("keeps legacy synchronous queue behavior when hooks are disabled", () => {
		const agent = new Agent();
		expect(() => agent.steer(userMessage("a"))).not.toThrow();
		expect(() => agent.followUp(userMessage("b"))).not.toThrow();
		expect(agent.hasQueuedMessages()).toBe(true);
		expect(() => agent.clearAllQueues()).not.toThrow();
		expect(agent.hasQueuedMessages()).toBe(false);
	});

	it("awaits durable application boundaries before provider transport", async () => {
		const order: string[] = [];
		const agent = new Agent({
			streamFn: successfulStream(() => order.push("provider")),
			queueLifecycleHooks: hooks({
				onBeforeDrain: (batch) => {
					order.push(`before:${batch.source}`);
					expect(agent.hasQueuedMessages()).toBe(true);
				},
				onContextApplied: ({ context }) => {
					order.push("context");
					expect(context).toContainEqual(expect.objectContaining({ role: "user", content: "queued" }));
				},
				onApplied: () => {
					order.push("applied");
				},
			}),
		});
		agent.subscribe((event) => {
			if (event.type === "message_start" && event.message.role === "user" && event.message.content === "queued") {
				order.push("message_start");
			}
			if (event.type === "message_end" && event.message.role === "user" && event.message.content === "queued") {
				order.push("message_end");
			}
		});
		await agent.steerAsync(userMessage("queued"), { id: "queued-1", payloadDigest: "sha256:queued-1" });

		await agent.prompt("initial");

		expect(order).toEqual(["before:initial_poll", "context", "message_start", "message_end", "applied", "provider"]);
		expect(agent.hasQueuedMessages()).toBe(false);
	});

	it("rolls back tentative context and retains selection when context confirmation fails", async () => {
		const provider = vi.fn();
		const agent = new Agent({
			streamFn: successfulStream(provider),
			queueLifecycleHooks: hooks({
				onContextApplied: () => Promise.reject(new Error("context store unavailable")),
			}),
		});
		await agent.steerAsync(userMessage("queued"), { id: "queued-1", payloadDigest: "sha256:queued-1" });

		await expect(agent.prompt("initial")).rejects.toThrow("context store unavailable");

		expect(provider).not.toHaveBeenCalled();
		expect(agent.hasQueuedMessages()).toBe(true);
		expect(agent.state.messages).not.toContainEqual(expect.objectContaining({ content: "queued" }));
	});

	it("commits exact selection without requeue when the applied hook fails", async () => {
		const provider = vi.fn();
		const dispositions: string[] = [];
		const agent = new Agent({
			streamFn: successfulStream(provider),
			queueLifecycleHooks: hooks({
				onApplied: () => Promise.reject(new Error("applied receipt unavailable")),
				onRunDisposition: ({ disposition }) => {
					dispositions.push(disposition);
				},
			}),
		});
		await agent.steerAsync(userMessage("queued"), { id: "queued-1", payloadDigest: "sha256:queued-1" });

		await expect(agent.prompt("initial")).rejects.toThrow("applied receipt unavailable");

		expect(provider).not.toHaveBeenCalled();
		expect(agent.hasQueuedMessages()).toBe(false);
		expect(agent.state.messages).toContainEqual(expect.objectContaining({ content: "queued" }));
		expect(dispositions).toEqual(["context_applied"]);
	});

	it("reports disposition before agent_end and settles after its listeners", async () => {
		const order: string[] = [];
		const gate = deferred();
		const agent = new Agent({
			streamFn: successfulStream(),
			queueLifecycleHooks: hooks({
				onRunDisposition: ({ disposition }) => {
					order.push(`disposition:${disposition}`);
				},
				onSettled: ({ disposition }) => {
					order.push(`settled:${disposition}`);
				},
			}),
		});
		agent.subscribe(async (event) => {
			if (event.type === "agent_end") {
				order.push("agent_end:start");
				await gate.promise;
				order.push("agent_end:end");
			}
		});

		const prompt = agent.prompt("initial");
		await vi.waitFor(() => expect(order).toContain("agent_end:start"));
		const idle = agent.waitForIdle();
		expect(order).toEqual(["disposition:completed", "agent_end:start"]);

		gate.resolve();
		await prompt;
		await idle;
		expect(order).toEqual(["disposition:completed", "agent_end:start", "agent_end:end", "settled:completed"]);
	});

	it("uses the durable primitive for assistant-tail continuation", async () => {
		const sources: string[] = [];
		const agent = new Agent({
			streamFn: successfulStream(),
			queueLifecycleHooks: hooks({
				onBeforeDrain: ({ source }) => {
					sources.push(source);
				},
			}),
		});
		agent.state.messages = [userMessage("initial"), assistantMessage("response")];
		await agent.followUpAsync(userMessage("queued"), { id: "follow-1", payloadDigest: "sha256:follow-1" });

		await agent.continue();

		expect(sources).toEqual(["continue_assistant_tail"]);
		expect(agent.hasQueuedMessages()).toBe(false);
	});

	it("excludes concurrent enqueues from an already selected batch", async () => {
		const selected = deferred();
		const release = deferred();
		const selectedIds: string[][] = [];
		const agent = new Agent({
			streamFn: successfulStream(),
			queueLifecycleHooks: hooks({
				onBeforeDrain: async ({ items }) => {
					const ids = items.map((item) => item.id);
					selectedIds.push(ids);
					if (ids[0] === "queued-1") {
						selected.resolve();
						await release.promise;
					}
				},
			}),
		});
		await agent.steerAsync(userMessage("first"), { id: "queued-1", payloadDigest: "sha256:queued-1" });

		const prompt = agent.prompt("initial");
		await selected.promise;
		await agent.steerAsync(userMessage("second"), { id: "queued-2", payloadDigest: "sha256:queued-2" });
		release.resolve();
		await prompt;

		expect(selectedIds).toEqual([["queued-1"], ["queued-2"]]);
		expect(agent.hasQueuedMessages()).toBe(false);
	});

	it("retains queued work when abort wins before selection", async () => {
		const turnStarted = deferred();
		const releaseTurn = deferred();
		const beforeDrain = vi.fn();
		const dispositions: string[] = [];
		const agent = new Agent({
			streamFn: successfulStream(),
			queueLifecycleHooks: hooks({
				onBeforeDrain: beforeDrain,
				onRunDisposition: ({ disposition }) => {
					dispositions.push(disposition);
				},
			}),
		});
		agent.subscribe(async (event) => {
			if (event.type === "turn_start") {
				turnStarted.resolve();
				await releaseTurn.promise;
			}
		});
		await agent.steerAsync(userMessage("queued"), { id: "queued-1", payloadDigest: "sha256:queued-1" });

		const prompt = agent.prompt("initial");
		await turnStarted.promise;
		agent.abort();
		releaseTurn.resolve();
		await expect(prompt).rejects.toThrow();

		expect(beforeDrain).not.toHaveBeenCalled();
		expect(agent.hasQueuedMessages()).toBe(true);
		expect(dispositions).toEqual(["aborted"]);
	});

	it("identifies every normal loop drain source", async () => {
		const postTurnSources: string[] = [];
		let addedPostTurnSteering = false;
		let postTurnAgent: Agent;
		postTurnAgent = new Agent({
			streamFn: successfulStream(),
			prepareNextTurn: async () => {
				if (!addedPostTurnSteering) {
					addedPostTurnSteering = true;
					await postTurnAgent.steerAsync(userMessage("post-turn"), {
						id: "post-turn-1",
						payloadDigest: "sha256:post-turn-1",
					});
				}
				return undefined;
			},
			queueLifecycleHooks: hooks({
				onBeforeDrain: ({ source }) => {
					postTurnSources.push(source);
				},
			}),
		});
		await postTurnAgent.prompt("initial");

		const followUpSources: string[] = [];
		const followUpAgent = new Agent({
			streamFn: successfulStream(),
			queueLifecycleHooks: hooks({
				onBeforeDrain: ({ source }) => {
					followUpSources.push(source);
				},
			}),
		});
		await followUpAgent.followUpAsync(userMessage("follow-up"), {
			id: "follow-up-1",
			payloadDigest: "sha256:follow-up-1",
		});
		await followUpAgent.prompt("initial");

		const continueSources: string[] = [];
		const continueAgent = new Agent({
			streamFn: successfulStream(),
			queueLifecycleHooks: hooks({
				onBeforeDrain: ({ source }) => {
					continueSources.push(source);
				},
			}),
		});
		continueAgent.state.messages = [userMessage("existing")];
		await continueAgent.steerAsync(userMessage("continue"), { id: "continue-1", payloadDigest: "sha256:continue-1" });
		await continueAgent.continue();

		expect(postTurnSources).toEqual(["post_turn"]);
		expect(followUpSources).toEqual(["follow_up"]);
		expect(continueSources).toEqual(["continue_existing_context"]);
	});

	it("claims a drain before awaiting and excludes concurrent cancellation", async () => {
		const beforeDrain = deferred();
		const entered = deferred();
		const provider = vi.fn();
		const agent = new Agent({
			streamFn: successfulStream(provider),
			queueLifecycleHooks: hooks({
				onBeforeDrain: async () => {
					entered.resolve();
					await beforeDrain.promise;
				},
			}),
		});
		await agent.steerAsync(userMessage("queued"), { id: "claim-1", payloadDigest: "sha256:claim-1" });

		const prompt = agent.prompt("initial");
		await entered.promise;
		await expect(agent.clearSteeringQueueAsync("operator clear")).resolves.toEqual([]);
		beforeDrain.resolve();
		await prompt;

		expect(provider).toHaveBeenCalledTimes(1);
		expect(agent.hasQueuedMessages()).toBe(false);
	});

	it("claims cancellation before awaiting so only one concurrent cancel owns the item", async () => {
		const cancelGate = deferred();
		const entered = deferred();
		const agent = new Agent({
			queueLifecycleHooks: hooks({
				onCancel: async () => {
					entered.resolve();
					await cancelGate.promise;
				},
			}),
		});
		await agent.steerAsync(userMessage("queued"), { id: "cancel-1", payloadDigest: "sha256:cancel-1" });

		const first = agent.clearSteeringQueueAsync();
		await entered.promise;
		await expect(agent.clearSteeringQueueAsync()).resolves.toEqual([]);
		cancelGate.resolve();
		await expect(first).resolves.toMatchObject([{ id: "cancel-1" }]);
		expect(agent.hasQueuedMessages()).toBe(false);
	});

	it("replays only identical durable ids and rejects conflicts or missing digests", async () => {
		const enqueued = vi.fn();
		const agent = new Agent({ queueLifecycleHooks: hooks({ onEnqueue: enqueued }) });
		const firstMessage = userMessage("canonical");
		const cyclicMetadata: { self?: unknown; count: bigint } = { count: 1n };
		cyclicMetadata.self = cyclicMetadata;
		const first = await agent.steerAsync(firstMessage, {
			id: "replay-1",
			idempotencyKey: "request-original",
			payloadDigest: "sha256:replay",
			correlationId: "turn-1",
			logicalSequence: 1,
			metadata: cyclicMetadata,
		});
		const replay = await agent.steerAsync(userMessage("replacement must be ignored"), {
			id: "replay-1",
			idempotencyKey: "request-replay",
			payloadDigest: "sha256:replay",
			correlationId: "turn-2",
			logicalSequence: 2,
			metadata: { value: 2n },
		});

		expect(replay).toBe(first);
		expect(replay.message).toBe(firstMessage);
		expect(replay).toMatchObject({
			idempotencyKey: "request-original",
			correlationId: "turn-1",
			logicalSequence: 1,
			metadata: cyclicMetadata,
		});
		expect(enqueued).toHaveBeenCalledTimes(1);
		await expect(
			agent.steerAsync(userMessage("different"), { id: "replay-1", payloadDigest: "sha256:different" }),
		).rejects.toMatchObject({ code: "id_conflict" } satisfies Partial<AgentQueueConflictError>);
		await expect(
			agent.followUpAsync(userMessage("different kind"), {
				id: "replay-1",
				payloadDigest: "sha256:replay",
			}),
		).rejects.toMatchObject({ code: "id_conflict" } satisfies Partial<AgentQueueConflictError>);
		await expect(agent.steerAsync(userMessage("missing"), { id: "missing-digest" })).rejects.toMatchObject({
			code: "missing_payload_digest",
		} satisfies Partial<AgentQueueConflictError>);
		for (const payloadDigest of ["", "   "]) {
			await expect(
				agent.steerAsync(userMessage("empty"), { id: `empty-${payloadDigest.length}`, payloadDigest }),
			).rejects.toMatchObject({ code: "missing_payload_digest" } satisfies Partial<AgentQueueConflictError>);
		}
	});

	it("compares payload digests as raw strings without traversing metadata", async () => {
		const enqueued = vi.fn();
		const agent = new Agent({ queueLifecycleHooks: hooks({ onEnqueue: enqueued }) });
		const first = await agent.steerAsync(userMessage("first"), {
			id: "raw-digest",
			payloadDigest: " sha256:payload ",
			metadata: new Map([["first", new Set([1n])]]),
		});

		await expect(
			agent.steerAsync(userMessage("same identity"), {
				id: "raw-digest",
				payloadDigest: " sha256:payload ",
				metadata: { first: 1, second: 2 },
			}),
		).resolves.toBe(first);
		await expect(
			agent.steerAsync(userMessage("same identity, reordered metadata"), {
				id: "raw-digest",
				payloadDigest: " sha256:payload ",
				metadata: { second: 2, first: 1 },
			}),
		).resolves.toBe(first);
		await expect(
			agent.steerAsync(userMessage("trimmed digest differs"), {
				id: "raw-digest",
				payloadDigest: "sha256:payload",
			}),
		).rejects.toMatchObject({ code: "id_conflict" } satisfies Partial<AgentQueueConflictError>);
		expect(enqueued).toHaveBeenCalledTimes(1);
	});

	it("rechecks abort after onBeforeDrain and retains the claimed work", async () => {
		const beforeDrain = deferred();
		const entered = deferred();
		const provider = vi.fn();
		const agent = new Agent({
			streamFn: successfulStream(provider),
			queueLifecycleHooks: hooks({
				onBeforeDrain: async () => {
					entered.resolve();
					await beforeDrain.promise;
				},
			}),
		});
		await agent.steerAsync(userMessage("queued"), { id: "abort-1", payloadDigest: "sha256:abort-1" });

		const prompt = agent.prompt("initial");
		await entered.promise;
		agent.abort();
		beforeDrain.resolve();
		await expect(prompt).rejects.toThrow();
		expect(provider).not.toHaveBeenCalled();
		expect(agent.hasQueuedMessages()).toBe(true);
	});

	it("keeps context_applied authoritative when a queue message listener fails", async () => {
		const dispositions: string[] = [];
		const settled: string[] = [];
		const listenerFailure = new Error("queue observer failed");
		const agent = new Agent({
			streamFn: successfulStream(),
			queueLifecycleHooks: hooks({
				onRunDisposition: ({ disposition }) => {
					dispositions.push(disposition);
				},
				onSettled: ({ disposition }) => {
					settled.push(disposition);
				},
			}),
		});
		agent.subscribe((event) => {
			if (event.type === "message_start" && event.message.role === "user" && event.message.content === "queued") {
				throw listenerFailure;
			}
		});
		await agent.steerAsync(userMessage("queued"), { id: "observer-1", payloadDigest: "sha256:observer-1" });

		await expect(agent.prompt("initial")).rejects.toBe(listenerFailure);
		expect(agent.hasQueuedMessages()).toBe(false);
		expect(dispositions).toEqual(["context_applied"]);
		expect(settled).toEqual(["context_applied"]);
	});

	it("runs settled in finally and gives waitForIdle the same hook failure", async () => {
		const appliedGate = deferred();
		const appliedEntered = deferred();
		const hookFailure = new Error("applied receipt unavailable");
		const settled: string[] = [];
		const agent = new Agent({
			streamFn: successfulStream(),
			queueLifecycleHooks: hooks({
				onApplied: async () => {
					appliedEntered.resolve();
					await appliedGate.promise;
					throw hookFailure;
				},
				onRunDisposition: () => Promise.reject(new Error("disposition observer failed")),
				onSettled: ({ disposition }) => {
					settled.push(disposition);
				},
			}),
		});
		await agent.steerAsync(userMessage("queued"), { id: "settled-1", payloadDigest: "sha256:settled-1" });

		const prompt = agent.prompt("initial");
		await appliedEntered.promise;
		const idle = agent.waitForIdle();
		appliedGate.resolve();
		await expect(prompt).rejects.toBe(hookFailure);
		await expect(idle).rejects.toBe(hookFailure);
		expect(settled).toEqual(["context_applied"]);
	});

	it("cancels durably before reset and preserves FIFO batches with steering priority", async () => {
		const cancelled: string[][] = [];
		const batches: string[][] = [];
		const agent = new Agent({
			streamFn: successfulStream(),
			steeringMode: "all",
			followUpMode: "all",
			queueLifecycleHooks: hooks({
				onBeforeDrain: ({ items }) => {
					batches.push(items.map((item) => item.id));
				},
				onCancel: ({ items }) => {
					cancelled.push(items.map((item) => item.id));
				},
			}),
		});
		await agent.steerAsync(userMessage("steer first"), { id: "fifo-s1", payloadDigest: "sha256:fifo-s1" });
		await agent.steerAsync(userMessage("steer second"), { id: "fifo-s2", payloadDigest: "sha256:fifo-s2" });
		await agent.followUpAsync(userMessage("follow up"), { id: "fifo-f1", payloadDigest: "sha256:fifo-f1" });

		await agent.prompt("initial");
		expect(batches).toEqual([["fifo-s1", "fifo-s2"], ["fifo-f1"]]);

		await agent.steerAsync(userMessage("reset"), { id: "reset-1", payloadDigest: "sha256:reset-1" });
		await agent.resetAsync("operator reset");
		expect(cancelled).toEqual([["reset-1"]]);
		expect(agent.hasQueuedMessages()).toBe(false);
		expect(agent.state.messages).toEqual([]);
	});

	it("reports an error disposition and settles when provider failure synthesizes an agent end", async () => {
		const dispositions: string[] = [];
		const settled: string[] = [];
		const providerFailure = new Error("provider unavailable");
		const agent = new Agent({
			streamFn: () => {
				throw providerFailure;
			},
			queueLifecycleHooks: hooks({
				onRunDisposition: ({ disposition }) => {
					dispositions.push(disposition);
				},
				onSettled: ({ disposition }) => {
					settled.push(disposition);
				},
			}),
		});

		await expect(agent.prompt("initial")).rejects.toBe(providerFailure);
		expect(dispositions).toEqual(["error"]);
		expect(settled).toEqual(["error"]);
	});

	it.each([undefined, null, 0, false, ""])(
		"preserves the exact falsy provider failure %# for prompt and idle",
		async (reason) => {
			const providerEntered = deferred();
			const providerGate = deferred();
			const agent = new Agent({
				streamFn: async () => {
					providerEntered.resolve();
					await providerGate.promise;
					return await Promise.reject(reason);
				},
				queueLifecycleHooks: hooks(),
			});

			const prompt = agent.prompt("initial");
			await providerEntered.promise;
			const idle = agent.waitForIdle();
			providerGate.resolve();

			await expect(prompt).rejects.toBe(reason);
			await expect(idle).rejects.toBe(reason);
			await expect(agent.waitForIdle()).rejects.toBe(reason);
			expect(agent.state.isStreaming).toBe(false);
		},
	);

	it.each([undefined, null, 0, false, ""])(
		"does not create a private unhandled rejection for falsy run failure %# without an idle waiter",
		async (reason) => {
			const unhandledRejections: unknown[] = [];
			const onUnhandledRejection = (error: unknown) => unhandledRejections.push(error);
			const agent = new Agent({
				streamFn: () => Promise.reject(reason),
				queueLifecycleHooks: hooks(),
			});

			process.on("unhandledRejection", onUnhandledRejection);
			try {
				await expect(agent.prompt("initial")).rejects.toBe(reason);
				await new Promise((resolve) => setTimeout(resolve, 0));
				expect(unhandledRejections).toEqual([]);
			} finally {
				process.off("unhandledRejection", onUnhandledRejection);
			}
		},
	);

	it.each([undefined, null, 0, false, ""])(
		"keeps falsy disposition failure %# ahead of settled while still settling",
		async (reason) => {
			const settled = vi.fn();
			const agent = new Agent({
				streamFn: successfulStream(),
				queueLifecycleHooks: hooks({
					onRunDisposition: () => Promise.reject(reason),
					onSettled: settled,
				}),
			});

			const prompt = agent.prompt("initial");
			const idle = agent.waitForIdle();
			await expect(prompt).rejects.toBe(reason);
			await expect(idle).rejects.toBe(reason);
			await expect(agent.waitForIdle()).rejects.toBe(reason);
			expect(settled).toHaveBeenCalledTimes(1);
		},
	);

	it("keeps the first executor failure ahead of synthesis, disposition, and settled failures", async () => {
		const primary = new Error("provider failed first");
		const synthesis = new Error("failure synthesis observer failed");
		const disposition = vi.fn(() => Promise.reject(new Error("disposition failed")));
		const settled = vi.fn(() => Promise.reject(new Error("settled failed")));
		const agent = new Agent({
			streamFn: () => {
				throw primary;
			},
			queueLifecycleHooks: hooks({ onRunDisposition: disposition, onSettled: settled }),
		});
		agent.subscribe((event) => {
			if (
				event.type === "message_start" &&
				event.message.role === "assistant" &&
				event.message.stopReason === "error"
			) {
				throw synthesis;
			}
		});

		const prompt = agent.prompt("initial");
		const idle = agent.waitForIdle();
		await expect(prompt).rejects.toBe(primary);
		await expect(idle).rejects.toBe(primary);
		expect(disposition).toHaveBeenCalledTimes(1);
		expect(settled).toHaveBeenCalledTimes(1);
	});

	it.each([undefined, null, 0, false, ""])(
		"keeps exact falsy primary failure %# ahead of later lifecycle failures",
		async (reason) => {
			const disposition = vi.fn(() => Promise.reject(new Error("disposition failed")));
			const settled = vi.fn(() => Promise.reject(new Error("settled failed")));
			const agent = new Agent({
				streamFn: () => Promise.reject(reason),
				queueLifecycleHooks: hooks({ onRunDisposition: disposition, onSettled: settled }),
			});
			agent.subscribe((event) => {
				if (
					event.type === "message_start" &&
					event.message.role === "assistant" &&
					event.message.stopReason === "error"
				) {
					throw new Error("synthesis failed");
				}
			});

			const prompt = agent.prompt("initial");
			const idle = agent.waitForIdle();
			await expect(prompt).rejects.toBe(reason);
			await expect(idle).rejects.toBe(reason);
			await expect(agent.waitForIdle()).rejects.toBe(reason);
			expect(disposition).toHaveBeenCalledTimes(1);
			expect(settled).toHaveBeenCalledTimes(1);
		},
	);

	it("contains no silent catch in durable-queue branch production sources", () => {
		const changedSources = ["agent.ts", "agent-loop.ts", "types.ts"];
		const forbidden = [
			/\bcatch\s*(?:\([^)]*\))?\s*\{\s*\}/g,
			/\.catch\s*\(\s*(?:async\s+)?(?:\([^)]*\)|[\w$]+)\s*=>\s*\{\s*\}\s*\)/g,
			/\.catch\s*\(\s*(?:async\s+)?(?:\([^)]*\)|[\w$]+)\s*=>\s*(?:undefined|null|void\b[^)]*)\)/g,
			/\.catch\s*\(\s*(?:async\s+)?(?:\([^)]*\)|[\w$]+)\s*=>\s*\{\s*return\s+(?:undefined|null|void\b[^;]*);?\s*\}\s*\)/g,
		];
		const violations = changedSources.flatMap((file) => {
			const source = readFileSync(new URL(`../src/${file}`, import.meta.url), "utf8");
			return forbidden.flatMap((pattern) => [...source.matchAll(pattern)].map((match) => `${file}: ${match[0]}`));
		});

		expect(violations).toEqual([]);
	});

	it.each(["message_start", "message_end", "onApplied"] as const)(
		"never rolls back committed context after %s failure",
		async (failurePoint) => {
			const failure = new Error(`${failurePoint} failed`);
			const provider = vi.fn();
			const dispositions: string[] = [];
			const settled: string[] = [];
			let committedContext: readonly AgentMessage[] | undefined;
			const enqueueCalls = vi.fn();
			const agent = new Agent({
				streamFn: successfulStream(provider),
				queueLifecycleHooks: hooks({
					onEnqueue: enqueueCalls,
					onContextApplied: ({ context }) => {
						committedContext = context;
					},
					onApplied: () => {
						if (failurePoint === "onApplied") throw failure;
					},
					onRunDisposition: ({ disposition }) => {
						dispositions.push(disposition);
					},
					onSettled: ({ disposition }) => {
						settled.push(disposition);
					},
				}),
			});
			agent.subscribe((event) => {
				if (failurePoint === "onApplied") return;
				if (event.type === failurePoint && event.message.role === "user" && event.message.content === "queued") {
					throw failure;
				}
			});
			await agent.steerAsync(userMessage("queued"), {
				id: `authority-${failurePoint}`,
				payloadDigest: `sha256:authority-${failurePoint}`,
			});

			await expect(agent.prompt("initial")).rejects.toBe(failure);

			expect(committedContext).toContainEqual(expect.objectContaining({ role: "user", content: "queued" }));
			if (failurePoint !== "message_start") {
				expect(agent.state.messages).toContainEqual(expect.objectContaining({ role: "user", content: "queued" }));
			}
			expect(agent.hasQueuedMessages()).toBe(false);
			expect(dispositions).toEqual(["context_applied"]);
			expect(settled).toEqual(["context_applied"]);
			expect(provider).not.toHaveBeenCalled();
			await agent.steerAsync(userMessage("fresh terminal reuse"), {
				id: `authority-${failurePoint}`,
				payloadDigest: `sha256:authority-${failurePoint}`,
			});
			expect(enqueueCalls).toHaveBeenCalledTimes(2);
			await agent.clearSteeringQueueAsync();
		},
	);

	it("replays a context-applied id only until the current run settles", async () => {
		const appliedEntered = deferred();
		const appliedGate = deferred();
		const enqueueCalls = vi.fn();
		const agent = new Agent({
			streamFn: successfulStream(),
			queueLifecycleHooks: hooks({
				onEnqueue: enqueueCalls,
				onApplied: async () => {
					appliedEntered.resolve();
					await appliedGate.promise;
				},
			}),
		});
		const identity = { id: "live-applied", payloadDigest: "sha256:live-applied" };
		const canonical = await agent.steerAsync(userMessage("canonical"), identity);

		const prompt = agent.prompt("initial");
		await appliedEntered.promise;
		await expect(agent.steerAsync(userMessage("live replay"), identity)).resolves.toBe(canonical);
		expect(enqueueCalls).toHaveBeenCalledTimes(1);
		appliedGate.resolve();
		await prompt;

		await agent.steerAsync(userMessage("fresh terminal reuse"), identity);
		expect(enqueueCalls).toHaveBeenCalledTimes(2);
		await agent.clearSteeringQueueAsync();
	});

	it("bounds reservations to pending, queued, cancellation, applied settlement, and reset epochs", async () => {
		let rejectEnqueue = true;
		let rejectCancel = false;
		let rejectApplied = false;
		const enqueueCalls = new Map<string, number>();
		const agent = new Agent({
			streamFn: successfulStream(),
			queueLifecycleHooks: hooks({
				onEnqueue: ({ item }) => {
					enqueueCalls.set(item.id, (enqueueCalls.get(item.id) ?? 0) + 1);
					if (item.id === "enqueue-failure" && rejectEnqueue) throw new Error("enqueue failed");
				},
				onCancel: () => {
					if (rejectCancel) throw new Error("cancel failed");
				},
				onApplied: () => {
					if (rejectApplied) throw new Error("applied failed");
				},
			}),
		});

		await expect(
			agent.steerAsync(userMessage("failed"), {
				id: "enqueue-failure",
				payloadDigest: "sha256:enqueue-failure",
			}),
		).rejects.toThrow("enqueue failed");
		rejectEnqueue = false;
		await agent.steerAsync(userMessage("fresh"), {
			id: "enqueue-failure",
			payloadDigest: "sha256:enqueue-failure",
		});
		expect(enqueueCalls.get("enqueue-failure")).toBe(2);
		await agent.clearSteeringQueueAsync();

		const cancelItem = await agent.steerAsync(userMessage("cancel"), {
			id: "cancel-terminal",
			payloadDigest: "sha256:cancel-terminal",
		});
		await expect(
			agent.steerAsync(userMessage("cancel replay"), {
				id: "cancel-terminal",
				payloadDigest: "sha256:cancel-terminal",
			}),
		).resolves.toBe(cancelItem);
		await agent.clearSteeringQueueAsync();
		await agent.steerAsync(userMessage("cancel fresh"), {
			id: "cancel-terminal",
			payloadDigest: "sha256:cancel-terminal",
		});
		expect(enqueueCalls.get("cancel-terminal")).toBe(2);
		await agent.clearSteeringQueueAsync();

		await agent.steerAsync(userMessage("applied"), {
			id: "applied-terminal",
			payloadDigest: "sha256:applied-terminal",
		});
		await agent.prompt("initial");
		await agent.steerAsync(userMessage("applied fresh"), {
			id: "applied-terminal",
			payloadDigest: "sha256:applied-terminal",
		});
		expect(enqueueCalls.get("applied-terminal")).toBe(2);
		await agent.clearSteeringQueueAsync();

		rejectApplied = true;
		await agent.steerAsync(userMessage("failed settlement"), {
			id: "applied-failure",
			payloadDigest: "sha256:applied-failure",
		});
		await expect(agent.prompt("initial")).rejects.toThrow("applied failed");
		rejectApplied = false;
		await agent.steerAsync(userMessage("fresh after failed settlement"), {
			id: "applied-failure",
			payloadDigest: "sha256:applied-failure",
		});
		expect(enqueueCalls.get("applied-failure")).toBe(2);
		await agent.clearSteeringQueueAsync();

		await agent.steerAsync(userMessage("reset"), { id: "reset-epoch", payloadDigest: "sha256:reset-epoch" });
		rejectCancel = true;
		await expect(agent.resetAsync()).rejects.toThrow("cancel failed");
		await expect(
			agent.steerAsync(userMessage("reset replay"), {
				id: "reset-epoch",
				payloadDigest: "sha256:reset-epoch",
			}),
		).resolves.toMatchObject({ message: expect.objectContaining({ content: "reset" }) });
		expect(enqueueCalls.get("reset-epoch")).toBe(1);
		rejectCancel = false;
		await agent.resetAsync();
		await agent.steerAsync(userMessage("new epoch"), {
			id: "reset-epoch",
			payloadDigest: "sha256:reset-epoch",
		});
		expect(enqueueCalls.get("reset-epoch")).toBe(2);
		await agent.clearSteeringQueueAsync();
	});

	it("waits for pending admissions and blocks unique admission during reset", async () => {
		const enqueueGate = deferred();
		const enqueueEntered = deferred();
		const cancelGate = deferred();
		const cancelEntered = deferred();
		const enqueued: string[] = [];
		const cancelled: string[] = [];
		const agent = new Agent({
			queueLifecycleHooks: hooks({
				onEnqueue: async ({ item }) => {
					enqueued.push(item.id);
					if (item.id === "pending-before-reset") {
						enqueueEntered.resolve();
						await enqueueGate.promise;
					}
				},
				onCancel: async ({ items }) => {
					cancelled.push(...items.map((item) => item.id));
					cancelEntered.resolve();
					await cancelGate.promise;
				},
			}),
		});

		const pending = agent.steerAsync(userMessage("pending"), {
			id: "pending-before-reset",
			payloadDigest: "sha256:pending-before-reset",
		});
		await enqueueEntered.promise;
		const pendingReplay = agent.steerAsync(userMessage("pending replay"), {
			id: "pending-before-reset",
			payloadDigest: "sha256:pending-before-reset",
		});
		const reset = agent.resetAsync();
		const afterReset = agent.steerAsync(userMessage("new epoch"), {
			id: "unique-during-reset",
			payloadDigest: "sha256:unique-during-reset",
		});
		expect(enqueued).toEqual(["pending-before-reset"]);
		enqueueGate.resolve();
		const canonical = await pending;
		await expect(pendingReplay).resolves.toBe(canonical);
		await cancelEntered.promise;
		expect(cancelled).toEqual(["pending-before-reset"]);
		expect(enqueued).toEqual(["pending-before-reset"]);
		cancelGate.resolve();
		await reset;
		await afterReset;
		expect(enqueued).toEqual(["pending-before-reset", "unique-during-reset"]);
	});

	it("does not retain many successfully cancelled terminal ids", async () => {
		const enqueueCalls = vi.fn();
		const agent = new Agent({ queueLifecycleHooks: hooks({ onEnqueue: enqueueCalls }) });
		for (let index = 0; index < 20; index += 1) {
			const identity = { id: `terminal-${index}`, payloadDigest: `sha256:terminal-${index}` };
			await agent.steerAsync(userMessage(`first-${index}`), identity);
			await agent.clearSteeringQueueAsync();
			await agent.steerAsync(userMessage(`fresh-${index}`), identity);
			await agent.clearSteeringQueueAsync();
		}
		expect(enqueueCalls).toHaveBeenCalledTimes(40);
		expect(agent.hasQueuedMessages()).toBe(false);
	});

	it("treats a cancellation-owned FIFO head as a barrier and retries after cancel failure", async () => {
		const cancelEntered = deferred();
		const cancelGate = deferred();
		const order: string[] = [];
		let cancelSettled = false;
		const provider = vi.fn(() => {
			if (!cancelSettled) throw new Error("provider bypassed cancellation barrier");
			order.push("provider");
		});
		const agent = new Agent({
			streamFn: successfulStream(provider),
			queueLifecycleHooks: hooks({
				onCancel: async () => {
					cancelEntered.resolve();
					await cancelGate.promise;
					throw new Error("cancel failed");
				},
				onContextApplied: ({ batch }) => {
					order.push(`apply:${batch.items.map((item) => item.id).join(",")}`);
				},
			}),
		});
		await agent.steerAsync(userMessage("head"), { id: "barrier-head", payloadDigest: "sha256:barrier-head" });
		const cancel = agent.clearSteeringQueueAsync();
		await cancelEntered.promise;
		const prompt = agent.prompt("initial");
		await allowAsyncWorkToAdvance();
		expect(provider).not.toHaveBeenCalled();
		cancelSettled = true;
		cancelGate.resolve();
		await expect(cancel).rejects.toThrow("cancel failed");
		await prompt;
		expect(order[0]).toBe("apply:barrier-head");
		expect(order[1]).toBe("provider");
	});

	it("retries the same poll after cancel success and applies the next FIFO item", async () => {
		const cancelEntered = deferred();
		const cancelGate = deferred();
		const order: string[] = [];
		let cancelSettled = false;
		const provider = vi.fn(() => {
			if (!cancelSettled) throw new Error("provider bypassed cancellation barrier");
			order.push("provider");
		});
		const agent = new Agent({
			streamFn: successfulStream(provider),
			queueLifecycleHooks: hooks({
				onCancel: async () => {
					cancelEntered.resolve();
					await cancelGate.promise;
				},
				onContextApplied: ({ batch }) => {
					order.push(`apply:${batch.items.map((item) => item.id).join(",")}`);
				},
			}),
		});
		await agent.steerAsync(userMessage("cancelled head"), {
			id: "cancelled-head",
			payloadDigest: "sha256:cancelled-head",
		});
		const cancel = agent.clearSteeringQueueAsync();
		await cancelEntered.promise;
		await agent.steerAsync(userMessage("next"), { id: "next-item", payloadDigest: "sha256:next-item" });
		const prompt = agent.prompt("initial");
		await allowAsyncWorkToAdvance();
		expect(provider).not.toHaveBeenCalled();
		cancelSettled = true;
		cancelGate.resolve();
		await cancel;
		await prompt;
		expect(order[0]).toBe("apply:next-item");
		expect(order[1]).toBe("provider");
	});

	it("all mode waits for every claimed member instead of bypassing it", async () => {
		const cancelEntered = deferred();
		const cancelGate = deferred();
		const batches: string[][] = [];
		let cancelSettled = false;
		const provider = vi.fn(() => {
			if (!cancelSettled) throw new Error("provider bypassed cancellation barrier");
		});
		const agent = new Agent({
			steeringMode: "all",
			streamFn: successfulStream(provider),
			queueLifecycleHooks: hooks({
				onCancel: async () => {
					cancelEntered.resolve();
					await cancelGate.promise;
					throw new Error("cancel failed");
				},
				onBeforeDrain: ({ items }) => {
					batches.push(items.map((item) => item.id));
				},
			}),
		});
		await agent.steerAsync(userMessage("head"), { id: "all-head", payloadDigest: "sha256:all-head" });
		await agent.steerAsync(userMessage("middle"), { id: "all-middle", payloadDigest: "sha256:all-middle" });
		const cancel = agent.clearSteeringQueueAsync();
		await cancelEntered.promise;
		await agent.steerAsync(userMessage("tail"), { id: "all-tail", payloadDigest: "sha256:all-tail" });
		const prompt = agent.prompt("initial");
		await allowAsyncWorkToAdvance();
		expect(provider).not.toHaveBeenCalled();
		expect(batches).toEqual([]);
		cancelSettled = true;
		cancelGate.resolve();
		await expect(cancel).rejects.toThrow("cancel failed");
		await prompt;
		expect(batches[0]).toEqual(["all-head", "all-middle", "all-tail"]);
	});

	it("does not let follow-up pass blocked steering and aborts barrier waits without provider calls", async () => {
		const cancelEntered = deferred();
		const cancelGate = deferred();
		let cancelSettled = false;
		const provider = vi.fn(() => {
			if (!cancelSettled) throw new Error("provider bypassed cancellation barrier");
		});
		const applied: string[] = [];
		const agent = new Agent({
			streamFn: successfulStream(provider),
			queueLifecycleHooks: hooks({
				onCancel: async () => {
					cancelEntered.resolve();
					await cancelGate.promise;
				},
				onContextApplied: ({ batch }) => {
					applied.push(...batch.items.map((item) => item.id));
				},
			}),
		});
		await agent.steerAsync(userMessage("blocked steering"), {
			id: "blocked-steer",
			payloadDigest: "sha256:blocked-steer",
		});
		await agent.followUpAsync(userMessage("follow-up"), {
			id: "blocked-follow",
			payloadDigest: "sha256:blocked-follow",
		});
		const cancel = agent.clearSteeringQueueAsync();
		await cancelEntered.promise;
		const prompt = agent.prompt("initial");
		await allowAsyncWorkToAdvance();
		expect(applied).toEqual([]);
		expect(provider).not.toHaveBeenCalled();
		agent.abort();
		await expect(prompt).rejects.toThrow();
		expect(applied).toEqual([]);
		expect(provider).not.toHaveBeenCalled();
		cancelSettled = true;
		cancelGate.resolve();
		await cancel;
		await agent.clearFollowUpQueueAsync();
		await agent.prompt("fresh after abort");
		expect(provider).toHaveBeenCalledTimes(1);
	});
});
