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
		const first = await agent.steerAsync(userMessage("same"), {
			id: "replay-1",
			payloadDigest: "sha256:replay",
			correlationId: "turn-1",
		});
		const replay = await agent.steerAsync(userMessage("same"), {
			id: "replay-1",
			payloadDigest: "sha256:replay",
			correlationId: "turn-1",
		});

		expect(replay).toBe(first);
		expect(enqueued).toHaveBeenCalledTimes(1);
		await expect(
			agent.steerAsync(userMessage("different"), { id: "replay-1", payloadDigest: "sha256:different" }),
		).rejects.toMatchObject({ code: "id_conflict" } satisfies Partial<AgentQueueConflictError>);
		await expect(agent.steerAsync(userMessage("missing"), { id: "missing-digest" })).rejects.toMatchObject({
			code: "missing_payload_digest",
		} satisfies Partial<AgentQueueConflictError>);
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
});
