import { afterEach, describe, expect, test } from "bun:test"
import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { LLMReplayRuntime } from "@/session/llm/replay"
import { RuntimeFlags } from "@/effect/runtime-flags"
import type { Provider } from "@/provider/provider"
import { ModelV2 } from "@opencode-ai/core/model"
import { ProviderV2 } from "@opencode-ai/core/provider"
import { jsonSchema, type ModelMessage, type Tool } from "ai"
import { Effect, Stream } from "effect"

const model: Provider.Model = {
  id: ModelV2.ID.make("dummy-model"),
  providerID: ProviderV2.ID.make("llama"),
  api: {
    id: "dummy-model",
    url: "http://127.0.0.1:1/v1",
    npm: "@ai-sdk/openai-compatible",
  },
  name: "Dummy Model",
  capabilities: {
    temperature: true,
    reasoning: true,
    attachment: true,
    toolcall: true,
    input: {
      text: true,
      audio: false,
      image: true,
      video: false,
      pdf: false,
    },
    output: {
      text: true,
      audio: false,
      image: false,
      video: false,
      pdf: false,
    },
    interleaved: false,
  },
  cost: {
    input: 0,
    output: 0,
    cache: {
      read: 0,
      write: 0,
    },
  },
  limit: {
    context: 128_000,
    input: 128_000,
    output: 32_000,
  },
  status: "active",
  options: {},
  headers: {},
  release_date: "2026-01-01",
}

const provider: Provider.Info = {
  id: ProviderV2.ID.make("llama"),
  name: "llama.cpp",
  source: "custom",
  env: [],
  options: { apiKey: "dummy-key" },
  models: {},
}

const directories: string[] = []

afterEach(async () => {
  await Promise.all(directories.splice(0).map((directory) => rm(directory, { recursive: true, force: true })))
})

describe("session.llm-replay", () => {
  test("sends OpenAI chat dummy requests with trajectory context and decode payload", async () => {
    const captures: Array<{ readonly url: string; readonly body: Record<string, unknown> }> = []
    using server = Bun.serve({
      port: 0,
      async fetch(req) {
        captures.push({ url: req.url, body: (await req.json()) as Record<string, unknown> })
        return Response.json({ decode: { text: "server replay" } })
      },
    })
    const trajectory = {
      messages: [
        { role: "system", content: "trajectory system" },
        { role: "user", content: "trajectory user" },
        { role: "assistant", content: "trajectory answer" },
      ],
    }
    const events = await collectReplay({
      trajectory,
      url: `${server.url.origin}/v1`,
      sessionID: "ses_replay_context",
      messages: [{ role: "user", content: "live user should not be sent" }],
    })

    expect(captures).toHaveLength(1)
    expect(captures[0].url).toBe(`${server.url.origin}/v1/chat/completions`)
    expect(captures[0].body).toMatchObject({
      model: "dummy-model",
      stream: true,
      messages: [
        { role: "system", content: "trajectory system" },
        { role: "user", content: "trajectory user" },
      ],
      dummy_decode: { role: "assistant", content: "trajectory answer" },
      opencode_replay: {
        version: 1,
        format: "dummy-decode",
        session_id: "ses_replay_context",
        request_id: "msg_replay",
        agent: "build",
        turn_index: 0,
        context_source: "conversation",
        context_messages: 2,
        decode: { role: "assistant", content: "trajectory answer" },
      },
    })
    expect(events).toEqual(expect.arrayContaining([expect.objectContaining({ type: "text-delta", text: "server replay" })]))
  })

  test("dispatches tools from dummy decode results", async () => {
    const calls: unknown[] = []
    using server = Bun.serve({
      port: 0,
      fetch() {
        return Response.json({
          decode: {
            tool_calls: [
              {
                id: "call-lookup",
                type: "function",
                function: {
                  name: "lookup",
                  arguments: JSON.stringify({ query: "repo" }),
                },
              },
            ],
            finish_reason: "tool_calls",
          },
        })
      },
    })
    const events = await collectReplay({
      trajectory: {
        decodes: [
          {
            tool_calls: [
              {
                id: "call-lookup",
                type: "function",
                function: {
                  name: "lookup",
                  arguments: JSON.stringify({ query: "repo" }),
                },
              },
            ],
          },
        ],
      },
      url: `${server.url.origin}/v1`,
      sessionID: "ses_replay_tool",
      tools: {
        lookup: {
          description: "Lookup data",
          inputSchema: jsonSchema({
            type: "object",
            properties: {
              query: { type: "string" },
            },
            required: ["query"],
          }),
          execute: async (input: unknown) => {
            calls.push(input)
            return { output: "lookup result" }
          },
        } satisfies Tool,
      },
    })

    expect(calls).toEqual([{ query: "repo" }])
    expect(events.filter((event) => event.type === "tool-call")).toHaveLength(1)
    expect(events).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ type: "tool-call", id: "call-lookup", name: "lookup", input: { query: "repo" } }),
        expect.objectContaining({ type: "tool-result", id: "call-lookup", name: "lookup" }),
      ]),
    )
  })

  test("replays SWE-agent query context and action commands", async () => {
    const captures: Array<{ readonly body: Record<string, unknown> }> = []
    const calls: unknown[] = []
    using server = Bun.serve({
      port: 0,
      async fetch(req) {
        captures.push({ body: (await req.json()) as Record<string, unknown> })
        return Response.json({ decode: { response: "run the listed command", action: "ls -F\n" } })
      },
    })

    const events = await collectReplay({
      trajectory: {
        trajectory: [
          {
            query: [
              { role: "system", content: "swe-agent system" },
              { role: "user", content: "fix the issue" },
            ],
            response: "run the listed command",
            action: "ls -F\n",
            observation: "README.md\n",
          },
        ],
      },
      url: `${server.url.origin}/v1`,
      sessionID: "ses_replay_swe_agent",
      tools: {
        bash: {
          description: "Run a shell command",
          inputSchema: jsonSchema({
            type: "object",
            properties: {
              command: { type: "string" },
            },
            required: ["command"],
          }),
          execute: async (input: unknown) => {
            calls.push(input)
            return { output: "README.md" }
          },
        } satisfies Tool,
      },
    })

    expect(captures[0].body).toMatchObject({
      messages: [
        { role: "system", content: "swe-agent system" },
        { role: "user", content: "fix the issue" },
      ],
      dummy_decode: {
        response: "run the listed command",
        action: "ls -F\n",
      },
      opencode_replay: {
        context_source: "trajectory",
        context_messages: 2,
      },
    })
    expect(calls).toEqual([{ command: "ls -F\n" }])
    expect(events).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ type: "text-delta", text: "run the listed command" }),
        expect.objectContaining({ type: "tool-call", name: "bash", input: { command: "ls -F\n" } }),
        expect.objectContaining({ type: "tool-result", name: "bash" }),
      ]),
    )
  })

  test("writes profile jsonl for replay stages", async () => {
    using server = Bun.serve({
      port: 0,
      fetch() {
        return Response.json({ decode: { text: "profiled replay" } })
      },
    })
    const directory = await temporaryDirectory()
    const profilePath = join(directory, "profile.jsonl")

    await collectReplay({
      trajectory: { decodes: [{ text: "profiled replay" }] },
      url: `${server.url.origin}/v1`,
      sessionID: "ses_replay_profile",
      profilePath,
    })

    const entries = (await Bun.file(profilePath).text())
      .trim()
      .split("\n")
      .map((line) => JSON.parse(line) as Record<string, unknown>)
    expect(entries.map((entry) => entry.stage)).toEqual(
      expect.arrayContaining([
        "llm.replay.prepare_request",
        "llm.replay.load_trajectory",
        "llm.replay.dummy_request",
        "llm.replay.decode_stream",
      ]),
    )
    expect(entries).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          type: "profile",
          runtime: "replay",
          session_id: "ses_replay_profile",
          outcome: "success",
        }),
      ]),
    )
  })
})

async function collectReplay(input: {
  readonly trajectory: unknown
  readonly url: string
  readonly sessionID: string
  readonly messages?: ModelMessage[]
  readonly tools?: Record<string, Tool>
  readonly profilePath?: string
}) {
  const directory = await temporaryDirectory()
  await Bun.write(join(directory, "trajectory.json"), JSON.stringify(input.trajectory))
  const flags = await Effect.runPromise(
    Effect.gen(function* () {
      return yield* RuntimeFlags.Service
    }).pipe(
      Effect.provide(
        RuntimeFlags.layer({
          trajectoryReplayFile: join(directory, "trajectory.json"),
          trajectoryReplayURL: input.url,
          profilePath: input.profilePath,
        }),
      ),
    ),
  )
  const replay = LLMReplayRuntime.stream({
    model,
    provider,
    auth: undefined,
    messages: input.messages ?? [{ role: "user", content: "live user" }],
    tools: input.tools ?? {},
    headers: {},
    abort: new AbortController().signal,
    flags,
    sessionID: input.sessionID,
    requestID: "msg_replay",
    agent: "build",
  })
  expect(replay.type).toBe("supported")
  if (replay.type !== "supported") throw new Error(replay.reason)
  return Array.from(await Effect.runPromise(replay.stream.pipe(Stream.runCollect)))
}

async function temporaryDirectory() {
  const directory = await mkdtemp(join(tmpdir(), "opencode-replay-"))
  directories.push(directory)
  return directory
}
