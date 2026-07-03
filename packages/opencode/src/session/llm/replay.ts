import type { Auth } from "@/auth"
import type { RuntimeFlags } from "@/effect/runtime-flags"
import type { Provider } from "@/provider/provider"
import { ProviderTransform } from "@/provider/transform"
import { isRecord } from "@/util/record"
import { Cause, Effect, FiberSet, Queue, Schema, Stream } from "effect"
import type { ModelMessage, Tool } from "ai"
import {
  LLMEvent,
  ToolRuntime,
  Usage,
  type FinishReason,
  type LLMRequest as NativeRequest,
} from "@opencode-ai/llm"
import { OpenAIChat } from "@opencode-ai/llm/protocols/openai-chat"
import { LLMNative } from "./native-request"
import { nativeTools } from "./native-runtime"
import { SessionProfile } from "../profile"

export type StreamResult =
  | { readonly type: "supported"; readonly stream: Stream.Stream<LLMEvent, unknown> }
  | { readonly type: "disabled"; readonly reason: string }

type StreamInput = {
  readonly model: Provider.Model
  readonly provider: Provider.Info
  readonly auth: Auth.Info | undefined
  readonly messages: ModelMessage[]
  readonly tools: Record<string, Tool>
  readonly toolChoice?: "auto" | "required" | "none"
  readonly temperature?: number
  readonly topP?: number
  readonly topK?: number
  readonly maxOutputTokens?: number
  readonly providerOptions?: Record<string, unknown>
  readonly messageTransformOptions?: Record<string, unknown>
  readonly headers: Record<string, string>
  readonly abort: AbortSignal
  readonly flags: RuntimeFlags.Info
  readonly sessionID: string
  readonly requestID: string
  readonly agent: string
  readonly small?: boolean
}

type Trajectory = {
  readonly file: string
  readonly raw: unknown
  readonly decodes: ReadonlyArray<DecodeEntry>
}

type DecodeEntry = {
  readonly index: number
  readonly raw: unknown
  readonly messages?: readonly ModelMessage[]
  readonly contextSource?: string
}

type ReplayRequest = {
  readonly body: Record<string, unknown>
  readonly url: string
  readonly request: NativeRequest
  readonly decode: DecodeEntry
}

type OpenAIParserState = {
  value: ReturnType<typeof OpenAIChat.protocol.stream.initial>
  seen: boolean
}

const decodeLLMEvent = Schema.decodeUnknownOption(LLMEvent as unknown as Schema.Decoder<LLMEvent>)
const decodeOpenAIEvent = Schema.decodeUnknownEffect(OpenAIChat.protocol.stream.event)
let loaded: Trajectory | undefined
const cursors = new Map<string, number>()

export function stream(input: StreamInput): StreamResult {
  if (!input.flags.trajectoryReplayFile) return { type: "disabled", reason: "trajectory replay file is not configured" }
  if (input.small || input.agent === "title") {
    return {
      type: "supported",
      stream: localSideRequest(input),
    }
  }
  return {
    type: "supported",
    stream: replayStream(input),
  }
}

const localSideRequest = (input: StreamInput) =>
  Stream.fromIterable([
    LLMEvent.stepStart({ index: 0 }),
    LLMEvent.textStart({ id: "replay-side-text" }),
    LLMEvent.textDelta({ id: "replay-side-text", text: input.agent === "title" ? "Trajectory Replay" : "" }),
    LLMEvent.textEnd({ id: "replay-side-text" }),
    LLMEvent.stepFinish({ index: 0, reason: "stop" }),
    LLMEvent.finish({ reason: "stop" }),
  ])

const replayStream = (input: StreamInput) =>
  Stream.scoped(
    Stream.unwrap(
      Effect.gen(function* () {
        const replay = yield* SessionProfile.time(
          input.flags,
          "llm.replay.prepare_request",
          profileMetadata(input),
          prepareReplayRequest(input),
        )
        const tools = nativeTools(input.tools, input)
        const provider = Stream.fromAsyncIterable(dummyEvents(input, replay), (error) =>
          error instanceof Error ? error : new Error(String(error)),
        )
        return provider.pipe(dispatchTools(input, tools))
      }),
    ),
  )

const dispatchTools =
  (input: StreamInput, tools: ReturnType<typeof nativeTools>) =>
  (provider: Stream.Stream<LLMEvent, unknown>) =>
  Stream.scoped(
    Stream.unwrap(
      Effect.gen(function* () {
        const settlements = yield* FiberSet.make<void>()
        const results = yield* Queue.unbounded<LLMEvent, Cause.Done>()
        return provider.pipe(
          Stream.flatMap((event) =>
            event.type !== "tool-call" || event.providerExecuted
              ? Stream.make(event)
              : Stream.make(event).pipe(
                  Stream.concat(
                    Stream.fromEffectDrain(
                      SessionProfile.time(
                        input.flags,
                        "llm.replay.tool_dispatch",
                        { ...profileMetadata(input), tool: event.name, call_id: event.id },
                        ToolRuntime.dispatch(tools, event),
                      ).pipe(
                        Effect.flatMap((dispatched) => Queue.offerAll(results, dispatched.events)),
                        Effect.catchCause((cause) => Queue.failCause(results, cause)),
                        Effect.asVoid,
                        FiberSet.run(settlements, { startImmediately: true }),
                      ),
                    ),
                  ),
                ),
          ),
          Stream.concat(
            Stream.fromEffectDrain(
              FiberSet.awaitEmpty(settlements).pipe(Effect.andThen(Queue.end(results)), Effect.asVoid),
            ),
          ),
          Stream.concat(Stream.fromQueue(results)),
        )
      }),
    ),
  )

const prepareReplayRequest = (input: StreamInput) =>
  Effect.gen(function* () {
    const trajectory = yield* loadTrajectory(input)
    const decode = nextDecode(input, trajectory)
    const messages = decode.messages ?? input.messages
    const contextSource = decode.messages ? (decode.contextSource ?? "trajectory") : "live"
    const request = LLMNative.request({
      model: input.model,
      apiKey: apiKey(input.provider),
      baseURL: baseURL(input),
      messages: ProviderTransform.message([...messages], input.model, input.messageTransformOptions ?? {}),
      tools: input.tools,
      toolChoice: input.toolChoice,
      temperature: input.temperature,
      topP: input.topP,
      topK: input.topK,
      maxOutputTokens: input.maxOutputTokens,
      providerOptions: ProviderTransform.providerOptions(input.model, input.providerOptions ?? {}),
      headers: { ...providerHeaders(input.provider.options.headers), ...input.headers },
    })
    const body = yield* OpenAIChat.protocol.body.from(request)
    return {
      body: {
        ...body,
        stream: true,
        dummy_decode: decode.raw,
        opencode_replay: {
          version: 1,
          format: "dummy-decode",
          session_id: input.sessionID,
          request_id: input.requestID,
          agent: input.agent,
          turn_index: decode.index,
          source: trajectory.file,
          context_source: contextSource,
          context_messages: messages.length,
          decode: decode.raw,
        },
      },
      url: endpoint(input),
      request,
      decode,
    } satisfies ReplayRequest
  })

const loadTrajectory = (input: StreamInput) =>
  SessionProfile.time(
    input.flags,
    "llm.replay.load_trajectory",
    profileMetadata(input),
    Effect.promise(async () => {
      const file = input.flags.trajectoryReplayFile!
      if (loaded?.file === file) return loaded
      const raw = await Bun.file(file).json()
      loaded = { file, raw, decodes: extractDecodes(raw) }
      if (loaded.decodes.length === 0) throw new Error(`Replay trajectory has no decode entries: ${file}`)
      cursors.clear()
      return loaded
    }),
  )

function nextDecode(input: StreamInput, trajectory: Trajectory) {
  const cursor = cursors.get(input.sessionID) ?? 0
  const decode = trajectory.decodes[cursor]
  if (!decode) {
    if (input.flags.trajectoryReplayStrict) throw new Error(`Replay trajectory exhausted after ${cursor} turn(s)`)
    return trajectory.decodes[trajectory.decodes.length - 1]!
  }
  cursors.set(input.sessionID, cursor + 1)
  return decode
}

async function* dummyEvents(input: StreamInput, replay: ReplayRequest): AsyncIterable<LLMEvent> {
  const response = await runDummyRequest(input, replay)
  const parser = parserState(replay.request)
  const start = performance.now()
  let emitted = false
  try {
    for await (const frame of responseFrames(response)) {
      const events = await normalizeFrame(frame, parser)
      if (events.length > 0) emitted = true
      for (const event of events) yield event
    }
    if (!emitted && !parser.seen) {
      for (const event of await normalizeFrame(replay.decode.raw, parser)) yield event
    }
    if (parser.seen && OpenAIChat.protocol.stream.onHalt) {
      for (const event of OpenAIChat.protocol.stream.onHalt(parser.value)) yield event
    }
  } finally {
    await Effect.runPromise(
      SessionProfile.record(input.flags, "llm.replay.decode_stream", performance.now() - start, {
        ...profileMetadata(input),
        turn_index: replay.decode.index,
      }),
    )
  }
}

async function runDummyRequest(input: StreamInput, replay: ReplayRequest) {
  const start = performance.now()
  const headers = new Headers()
  headers.set("accept", "text/event-stream, application/json")
  headers.set("content-type", "application/json")
  for (const [key, value] of Object.entries(authHeaders(input.provider))) headers.set(key, value)
  for (const [key, value] of Object.entries(providerHeaders(input.provider.options.headers) ?? {})) headers.set(key, value)
  for (const [key, value] of Object.entries(input.headers)) headers.set(key, value)
  const response = await fetch(replay.url, {
    method: "POST",
    signal: input.abort,
    headers,
    body: JSON.stringify(replay.body),
  })
  await Effect.runPromise(
    SessionProfile.record(input.flags, "llm.replay.dummy_request", performance.now() - start, {
      ...profileMetadata(input),
      turn_index: replay.decode.index,
      status: response.status,
      url: replay.url,
    }),
  )
  if (response.ok) return response
  throw new Error(`Replay dummy request failed with HTTP ${response.status}: ${await response.text()}`)
}

async function* responseFrames(response: Response): AsyncIterable<unknown> {
  const contentType = response.headers.get("content-type")?.toLowerCase() ?? ""
  if (!contentType.includes("text/event-stream")) {
    yield await response.json()
    return
  }
  if (!response.body) return
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ""
  while (true) {
    const next = await reader.read()
    buffer += decoder.decode(next.value, { stream: !next.done })
    buffer = buffer.replaceAll("\r\n", "\n").replaceAll("\r", "\n")
    if (next.done && buffer !== "") buffer += "\n\n"
    let boundary = buffer.indexOf("\n\n")
    while (boundary >= 0) {
      const block = buffer.slice(0, boundary)
      buffer = buffer.slice(boundary + 2)
      const data = block
        .split("\n")
        .flatMap((line) => (line.startsWith("data:") ? [line.slice(5).trimStart()] : []))
        .join("\n")
      if (data && data !== "[DONE]") yield JSON.parse(data)
      boundary = buffer.indexOf("\n\n")
    }
    if (next.done) return
  }
}

function parserState(request: NativeRequest): OpenAIParserState {
  return {
    value: OpenAIChat.protocol.stream.initial(request),
    seen: false,
  }
}

async function normalizeFrame(frame: unknown, parser: OpenAIParserState): Promise<LLMEvent[]> {
  const value = unwrapFrame(frame)
  if (isOpenAICompletion(value)) return normalizeDecode(openAIMessageDecode(value))
  if (isOpenAIChunk(value)) {
    parser.seen = true
    const event = await Effect.runPromise(decodeOpenAIEvent(JSON.stringify(value)))
    const [next, events] = await Effect.runPromise(OpenAIChat.protocol.stream.step(parser.value, event))
    parser.value = next
    return [...events]
  }
  return normalizeDecode(value)
}

function normalizeDecode(value: unknown): LLMEvent[] {
  const direct = decodeLLMEvent(value)
  if (direct._tag === "Some") return [direct.value]
  if (Array.isArray(value)) return value.flatMap(normalizeDecode)
  if (!isRecord(value)) return []

  const events = arrayField(value, "events") ?? arrayField(value, "llm_events") ?? arrayField(value, "opencode_events")
  if (events) return events.flatMap(normalizeDecode)

  const nested =
    value.decode ??
    value.Decode ??
    value.dummy_decode ??
    value.dummyDecode ??
    value.message ??
    value.Message ??
    value.assistant ??
    value.Assistant ??
    value.output ??
    value.Output ??
    value.result
  if ((isRecord(nested) || Array.isArray(nested)) && nested !== value) return normalizeDecode(nested)

  const toolCalls = toolCallsFrom(value)
  const text =
    stringField(value, "text") ??
    stringField(value, "Text") ??
    stringField(value, "content") ??
    stringField(value, "Content") ??
    textFrom(value.content) ??
    textFrom(value.Content) ??
    stringField(value, "message") ??
    stringField(value, "Message") ??
    stringField(value, "response") ??
    stringField(value, "Response") ??
    stringField(value, "output") ??
    stringField(value, "Output") ??
    stringField(value, "result")
  const reasoning =
    stringField(value, "reasoning") ??
    stringField(value, "Reasoning") ??
    stringField(value, "reasoning_content") ??
    stringField(value, "ReasoningContent") ??
    stringField(value, "thought") ??
    stringField(value, "Thought")
  const eventsOut: LLMEvent[] = [LLMEvent.stepStart({ index: numberField(value, "index") ?? 0 })]
  if (reasoning) {
    eventsOut.push(
      LLMEvent.reasoningStart({ id: "reasoning-0" }),
      LLMEvent.reasoningDelta({ id: "reasoning-0", text: reasoning }),
      LLMEvent.reasoningEnd({ id: "reasoning-0" }),
    )
  }
  if (text) {
    eventsOut.push(
      LLMEvent.textStart({ id: "text-0" }),
      LLMEvent.textDelta({ id: "text-0", text }),
      LLMEvent.textEnd({ id: "text-0" }),
    )
  }
  for (const toolCall of toolCalls) eventsOut.push(...toolCallEvents(toolCall))
  const reason = finishReason(value, toolCalls.length > 0)
  const usageValue = usage(value)
  eventsOut.push(
    LLMEvent.stepFinish({ index: 0, reason, usage: usageValue }),
    LLMEvent.finish({ reason, usage: usageValue }),
  )
  return eventsOut
}

function toolCallEvents(toolCall: { readonly id: string; readonly name: string; readonly input: unknown }) {
  const raw = typeof toolCall.input === "string" ? toolCall.input : JSON.stringify(toolCall.input)
  return [
    LLMEvent.toolInputStart({ id: toolCall.id, name: toolCall.name }),
    ...(raw ? [LLMEvent.toolInputDelta({ id: toolCall.id, name: toolCall.name, text: raw })] : []),
    LLMEvent.toolInputEnd({ id: toolCall.id, name: toolCall.name }),
    LLMEvent.toolCall({
      id: toolCall.id,
      name: toolCall.name,
      input: typeof toolCall.input === "string" ? parseToolInput(toolCall.input) : toolCall.input,
    }),
  ]
}

function toolCallsFrom(value: Record<string, unknown>) {
  const calls =
    arrayField(value, "tool_calls") ??
    arrayField(value, "toolCalls") ??
    arrayField(value, "ToolCalls") ??
    arrayField(value, "actions") ??
    arrayField(value, "Actions") ??
    singleField(value, "action") ??
    singleField(value, "Action") ??
    []
  const parsed = calls
    .map((item, index) => toolCallFrom(item, index))
    .filter((item): item is { id: string; name: string; input: unknown } => item !== undefined)
  const action = stringField(value, "action") ?? stringField(value, "Action")
  if (!action) return parsed
  return [
    ...parsed,
    {
      id: stringField(value, "id") ?? stringField(value, "call_id") ?? `action-${parsed.length}`,
      name: stringField(value, "tool") ?? stringField(value, "tool_name") ?? stringField(value, "toolName") ?? "bash",
      input: { command: action },
    },
  ]
}

function toolCallFrom(
  value: unknown,
  index: number,
): { readonly id: string; readonly name: string; readonly input: unknown } | undefined {
  if (!isRecord(value)) return undefined
  const fn = isRecord(value.function) ? value.function : undefined
  const name =
    stringField(value, "name") ??
    stringField(value, "tool") ??
    stringField(value, "tool_name") ??
    stringField(value, "toolName") ??
    (fn ? stringField(fn, "name") : undefined)
  if (!name) return undefined
  const input =
    value.input ??
    value.args ??
    value.arguments ??
    (fn ? fn.arguments : undefined) ??
    (isRecord(value.action) ? value.action.input : undefined) ??
    {}
  return {
    id: stringField(value, "id") ?? stringField(value, "call_id") ?? stringField(value, "toolCallId") ?? `call-${index}`,
    name,
    input,
  }
}

function extractDecodes(raw: unknown): DecodeEntry[] {
  const explicit = explicitDecodeItems(raw)
  if (explicit) return decodeEntries(explicit.items, contextMessages(raw), explicit.source)

  const conversation = conversationItems(raw)
  if (conversation) return decodeEntriesFromConversation(conversation)

  const items = Array.isArray(raw) ? raw : [raw]
  return decodeEntries(items, contextMessages(raw), "root")
}

function explicitDecodeItems(value: unknown): { readonly source: string; readonly items: unknown[] } | undefined {
  if (!isRecord(value)) return undefined
  return ["decodes", "turns", "steps", "trajectory", "records"]
    .map((key) => ({ source: key, items: arrayField(value, key) }))
    .find((item): item is { readonly source: string; readonly items: unknown[] } => item.items !== undefined)
}

function conversationItems(value: unknown): unknown[] | undefined {
  if (Array.isArray(value)) return value.some(isRoleMessage) ? value : undefined
  if (!isRecord(value)) return undefined
  return ["messages", "history", "conversation"]
    .map((key) => arrayField(value, key))
    .find((items): items is unknown[] => items !== undefined && items.some(isRoleMessage))
}

function decodeEntries(items: unknown[], fallbackMessages: readonly ModelMessage[] | undefined, source: string) {
  const assistant = items.filter(isAssistantMessage)
  return (assistant.length > 0 ? assistant : items.filter(isDecodeLike)).map((item, index) => {
    const messages = contextMessages(item) ?? fallbackMessages
    return {
      index,
      raw: item,
      messages: messages ? trimTrailingAssistant(messages) : undefined,
      contextSource: messages ? source : undefined,
    }
  })
}

function decodeEntriesFromConversation(items: unknown[]) {
  return items.reduce<{ readonly context: ModelMessage[]; readonly decodes: DecodeEntry[] }>(
    (state, item) => {
      const decode =
        isAssistantMessage(item) && isDecodeLike(item)
          ? [
              {
                index: state.decodes.length,
                raw: item,
                messages: state.context,
                contextSource: "conversation",
              },
            ]
          : []
      const message = modelMessage(item)
      return {
        context: message ? [...state.context, message] : state.context,
        decodes: [...state.decodes, ...decode],
      }
    },
    { context: [] as ModelMessage[], decodes: [] as DecodeEntry[] },
  ).decodes
}

function isAssistantMessage(value: unknown) {
  if (!isRecord(value)) return false
  return value.role === "assistant" || value.from === "assistant" || value.type === "assistant"
}

function isRoleMessage(value: unknown) {
  if (!isRecord(value)) return false
  return role(value) !== undefined
}

function contextMessages(value: unknown): ModelMessage[] | undefined {
  if (!isRecord(value)) return undefined
  return ["context", "query", "prompt", "input", "question", "messages", "history", "conversation"]
    .map((key) => contextMessagesFrom(value[key], key))
    .find((messages): messages is ModelMessage[] => messages !== undefined && messages.length > 0)
}

function contextMessagesFrom(value: unknown, key: string): ModelMessage[] | undefined {
  if (Array.isArray(value)) return normalizeMessages(value)
  if (typeof value === "string" && ["prompt", "input", "question"].includes(key)) {
    return [{ role: "user", content: value } as ModelMessage]
  }
  if (!isRecord(value) || !["context", "query", "messages", "history", "conversation"].includes(key)) return undefined
  const nested = contextMessages(value)
  if (nested) return nested
  const message = modelMessage(value)
  return message ? [message] : undefined
}

function normalizeMessages(value: unknown[]) {
  const messages = value.map(modelMessage).filter((message): message is ModelMessage => message !== undefined)
  return messages.length === 0 ? undefined : trimTrailingAssistant(messages)
}

function trimTrailingAssistant(messages: readonly ModelMessage[]) {
  const last = messages.at(-1)
  if (last?.role === "assistant") return messages.slice(0, -1)
  return [...messages]
}

function modelMessage(value: unknown): ModelMessage | undefined {
  if (!isRecord(value)) return undefined
  const normalized = role(value)
  if (!normalized) return undefined
  if (normalized === "system") return { role: "system", content: textContent(value) } as ModelMessage
  if (normalized === "user") return { role: "user", content: userContent(value) } as ModelMessage
  if (normalized === "assistant") return { role: "assistant", content: assistantContent(value) } as ModelMessage
  return {
    role: "tool",
    content: [
      {
        type: "tool-result",
        toolCallId: stringField(value, "tool_call_id") ?? stringField(value, "toolCallId") ?? "call-0",
        toolName: stringField(value, "name") ?? stringField(value, "toolName") ?? stringField(value, "tool_name") ?? "",
        output: { type: "text", value: textContent(value) },
      },
    ],
  } as ModelMessage
}

function role(value: Record<string, unknown>): "system" | "user" | "assistant" | "tool" | undefined {
  const raw = stringField(value, "role") ?? stringField(value, "from") ?? stringField(value, "type")
  if (raw === "system" || raw === "developer") return "system"
  if (raw === "human" || raw === "user") return "user"
  if (raw === "ai" || raw === "assistant") return "assistant"
  if (raw === "tool" || raw === "function" || raw === "observation") return "tool"
  return undefined
}

function userContent(value: Record<string, unknown>) {
  const raw = rawContent(value)
  if (!Array.isArray(raw)) return textContent(value)
  const parts = raw.flatMap(contentPart)
  return parts.length === 0 ? textContent(value) : parts
}

function assistantContent(value: Record<string, unknown>) {
  const raw = rawContent(value)
  const content = Array.isArray(raw) ? raw.flatMap(assistantPart) : textContent(value) ? [{ type: "text", text: textContent(value) }] : []
  return [
    ...content,
    ...toolCallsFrom(value).map((toolCall) => ({
      type: "tool-call",
      toolCallId: toolCall.id,
      toolName: toolCall.name,
      input: typeof toolCall.input === "string" ? parseToolInput(toolCall.input) : toolCall.input,
    })),
  ]
}

function rawContent(value: Record<string, unknown>) {
  return value.content ?? value.message ?? value.text ?? value.response ?? value.prompt ?? value.output ?? value.result
}

function textContent(value: Record<string, unknown>) {
  return textFrom(rawContent(value)) ?? ""
}

function textFrom(value: unknown): string | undefined {
  if (typeof value === "string") return value
  if (Array.isArray(value)) {
    const text = value.flatMap((item) => {
      if (typeof item === "string") return [item]
      if (!isRecord(item)) return []
      const part = stringField(item, "text") ?? stringField(item, "content")
      return part ? [part] : []
    })
    return text.length === 0 ? undefined : text.join("")
  }
  if (!isRecord(value)) return undefined
  return stringField(value, "text") ?? stringField(value, "content") ?? stringField(value, "value")
}

function contentPart(value: unknown): Array<Record<string, unknown>> {
  if (typeof value === "string") return [{ type: "text", text: value }]
  if (!isRecord(value)) return []
  if ((value.type === "text" || value.type === "input_text") && typeof value.text === "string") {
    return [{ type: "text", text: value.text }]
  }
  if (value.type === "file" && (typeof value.data === "string" || value.data instanceof Uint8Array)) {
    return [
      {
        type: "file",
        mediaType: typeof value.mediaType === "string" ? value.mediaType : "application/octet-stream",
        filename: typeof value.filename === "string" ? value.filename : undefined,
        data: value.data,
      },
    ]
  }
  if (value.type === "image_url" && isRecord(value.image_url) && typeof value.image_url.url === "string") {
    return [{ type: "text", text: `[image: ${value.image_url.url}]` }]
  }
  return []
}

function assistantPart(value: unknown): Array<Record<string, unknown>> {
  if (typeof value === "string") return [{ type: "text", text: value }]
  if (!isRecord(value)) return []
  if ((value.type === "text" || value.type === "output_text") && typeof value.text === "string") {
    return [{ type: "text", text: value.text }]
  }
  if (value.type === "reasoning" && typeof value.text === "string") return [{ type: "reasoning", text: value.text }]
  if (value.type === "tool-call" && typeof value.toolCallId === "string" && typeof value.toolName === "string") {
    return [{ type: "tool-call", toolCallId: value.toolCallId, toolName: value.toolName, input: value.input ?? {} }]
  }
  return []
}

function isDecodeLike(value: unknown) {
  if (!isRecord(value)) return true
  if (value.role && !isAssistantMessage(value)) return false
  return (
    value.decode !== undefined ||
    value.Decode !== undefined ||
    value.message !== undefined ||
    value.Message !== undefined ||
    value.assistant !== undefined ||
    value.Assistant !== undefined ||
    value.events !== undefined ||
    value.llm_events !== undefined ||
    value.opencode_events !== undefined ||
    value.text !== undefined ||
    value.Text !== undefined ||
    value.content !== undefined ||
    value.Content !== undefined ||
    value.response !== undefined ||
    value.Response !== undefined ||
    value.reasoning !== undefined ||
    value.Reasoning !== undefined ||
    value.reasoning_content !== undefined ||
    value.ReasoningContent !== undefined ||
    value.tool_calls !== undefined ||
    value.toolCalls !== undefined ||
    value.ToolCalls !== undefined ||
    value.actions !== undefined ||
    value.Actions !== undefined ||
    value.action !== undefined ||
    value.Action !== undefined ||
    value.choices !== undefined
  )
}

function unwrapFrame(value: unknown): unknown {
  if (!isRecord(value)) return value
  return value.decode ?? value.dummy_decode ?? value.dummyDecode ?? value.data ?? value
}

function isOpenAIChunk(value: unknown) {
  return isRecord(value) && Array.isArray(value.choices)
}

function isOpenAICompletion(value: unknown): value is Record<string, unknown> {
  if (!isRecord(value) || !Array.isArray(value.choices)) return false
  const choice = value.choices[0]
  return isRecord(choice) && isRecord(choice.message)
}

function openAIMessageDecode(value: Record<string, unknown>) {
  const choice = Array.isArray(value.choices) ? value.choices[0] : undefined
  if (!isRecord(choice) || !isRecord(choice.message)) return value
  return {
    ...choice.message,
    finish_reason: choice.finish_reason,
    usage: value.usage,
  }
}

function finishReason(value: Record<string, unknown>, hasToolCalls: boolean): FinishReason {
  const raw =
    stringField(value, "finish_reason") ??
    stringField(value, "finishReason") ??
    stringField(value, "FinishReason") ??
    stringField(value, "stop_reason") ??
    stringField(value, "StopReason")
  if (raw === "length" || raw === "max_tokens") return "length"
  if (raw === "content_filter") return "content-filter"
  if (raw === "tool_calls" || raw === "function_call") return "tool-calls"
  if (raw === "stop" || raw === "end_turn") return "stop"
  return hasToolCalls ? "tool-calls" : "stop"
}

function usage(value: Record<string, unknown>) {
  const raw = isRecord(value.usage) ? value.usage : isRecord(value.Usage) ? value.Usage : value
  const inputTokens = numberField(raw, "inputTokens") ?? numberField(raw, "prompt_tokens")
  const outputTokens = numberField(raw, "outputTokens") ?? numberField(raw, "completion_tokens")
  const reasoningTokens = numberField(raw, "reasoningTokens")
  const totalTokens = numberField(raw, "totalTokens") ?? numberField(raw, "total_tokens")
  if (
    inputTokens === undefined &&
    outputTokens === undefined &&
    reasoningTokens === undefined &&
    totalTokens === undefined
  ) {
    return undefined
  }
  return new Usage({
    inputTokens,
    outputTokens,
    reasoningTokens,
    totalTokens,
    providerMetadata: { replay: raw },
  })
}

function parseToolInput(value: string) {
  try {
    return value ? JSON.parse(value) : {}
  } catch {
    return { value }
  }
}

function endpoint(input: StreamInput) {
  const raw = input.flags.trajectoryReplayURL ?? baseURL(input)
  if (!raw) throw new Error("Replay dummy endpoint is not configured")
  const base = raw.replace(/\/+$/, "")
  return base.endsWith("/chat/completions") ? base : `${base}/chat/completions`
}

function baseURL(input: StreamInput) {
  if (input.flags.trajectoryReplayURL) return input.flags.trajectoryReplayURL
  if (typeof input.provider.options.baseURL === "string") return input.provider.options.baseURL
  return input.model.api.url || undefined
}

function apiKey(provider: Provider.Info) {
  return typeof provider.options.apiKey === "string" ? provider.options.apiKey : provider.key
}

function authHeaders(provider: Provider.Info) {
  const key = apiKey(provider)
  return key ? { authorization: `Bearer ${key}` } : {}
}

function providerHeaders(value: unknown): Record<string, string> | undefined {
  if (!isRecord(value)) return undefined
  return Object.fromEntries(
    Object.entries(value).filter((entry): entry is [string, string] => typeof entry[1] === "string"),
  )
}

function stringField(value: Record<string, unknown>, key: string) {
  return typeof value[key] === "string" ? value[key] : undefined
}

function numberField(value: Record<string, unknown>, key: string) {
  return typeof value[key] === "number" && Number.isFinite(value[key]) ? value[key] : undefined
}

function arrayField(value: Record<string, unknown>, key: string) {
  return Array.isArray(value[key]) ? value[key] : undefined
}

function singleField(value: Record<string, unknown>, key: string) {
  return value[key] === undefined ? undefined : [value[key]]
}

function profileMetadata(input: StreamInput) {
  return {
    runtime: "replay",
    session_id: input.sessionID,
    request_id: input.requestID,
    provider: input.model.providerID,
    model: input.model.id,
    agent: input.agent,
  }
}

export const LLMReplayRuntime = { stream } as const
