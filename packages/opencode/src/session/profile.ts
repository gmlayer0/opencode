import fs from "node:fs/promises"
import { Cause, Effect } from "effect"
import type { RuntimeFlags } from "@/effect/runtime-flags"

type Flags = Pick<RuntimeFlags.Info, "profile" | "profilePath">
type Metadata = Record<string, unknown>

const enabled = (flags: Flags) => flags.profile || flags.profilePath !== undefined

export const record = (flags: Flags, stage: string, durationMs: number, metadata: Metadata = {}) => {
  if (!enabled(flags)) return Effect.void
  const entry = {
    type: "profile",
    stage,
    duration_ms: Number(durationMs.toFixed(3)),
    time: Date.now(),
    ...metadata,
  }
  if (!flags.profilePath) return Effect.logInfo("profile", entry)
  return Effect.promise(() => fs.appendFile(flags.profilePath!, JSON.stringify(entry) + "\n")).pipe(
    Effect.catchCause((cause) =>
      Effect.logWarning("failed to write profile", {
        stage,
        error: Cause.pretty(cause),
      }),
    ),
  )
}

export const time = <A, E, R>(
  flags: Flags,
  stage: string,
  metadata: Metadata,
  effect: Effect.Effect<A, E, R>,
) =>
  Effect.suspend(() => {
    const start = performance.now()
    let outcome: "success" | "failure" | "interrupt" = "failure"
    return effect.pipe(
      Effect.tap(() =>
        Effect.sync(() => {
          outcome = "success"
        }),
      ),
      Effect.onInterrupt(() =>
        Effect.sync(() => {
          outcome = "interrupt"
        }),
      ),
      Effect.ensuring(Effect.suspend(() => record(flags, stage, performance.now() - start, { ...metadata, outcome }))),
    )
  })

export const SessionProfile = { record, time } as const
