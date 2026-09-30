import type { Hooks, PluginInput } from "@opencode-ai/plugin"
import { GenerationOptions, LLMRequest } from "@opencode/ai"
import { model as openaiModel } from "@opencode/ai/providers/openai"
import { protocol as responsesProtocol } from "@opencode/ai/protocols/openai-responses"
import { describe, expect, spyOn, test } from "bun:test"
import { Effect } from "effect"
import plugin from "../index"
import { isCodexEndpoint, resolveOutputBudget } from "../output-budget"
import { registerHooks } from "../v2/register-hooks"
import { createFakeContext, FAKE_DIRECTORY, type SessionContextInput } from "./fake-context"

type ChatParamsHook = NonNullable<Hooks["chat.params"]>

const CODEX_URL = "https://chatgpt.com/backend-api/codex"
const API_URL = "https://api.openai.com/v1"

describe("resolveOutputBudget", () => {
  test.each([
    ["caps an unset budget at 32000", undefined, 128_000, 32_000],
    ["respects a smaller model limit", undefined, 8_192, 8_192],
    ["defaults to 32000 without a model limit", undefined, undefined, 32_000],
    ["preserves a higher defined budget", 64_000, 128_000, undefined],
    ["preserves a lower defined budget", 1_000, 128_000, undefined],
  ] as const)("%s", (_name, current, modelLimit, expected) => {
    expect(resolveOutputBudget({ current, modelLimit })).toBe(expected)
  })
})

describe("isCodexEndpoint", () => {
  test.each([
    [CODEX_URL, true],
    [`${CODEX_URL}/`, true],
    [`${CODEX_URL}/responses?trace=1`, true],
    ["https://proxy.example/prefix/backend-api/codex", true],
    [API_URL, false],
    ["https://example.com/backend-api/codex-other", false],
    [`${API_URL}?redirect=${CODEX_URL}`, false],
    ["not a URL", false],
    [undefined, false],
    [null, false],
    [32_000, false],
  ])("classifies endpoint %p", (baseURL, expected) => {
    expect(isCodexEndpoint(baseURL)).toBe(expected)
  })
})

describe("v1 chat.params output budget", () => {
  test.each([
    ["preserves a seeded Corvus budget", "corvus-review-auto", 64_000, 64_000],
    ["defaults an unset Corvus budget", "corvus-review-auto", undefined, 32_000],
    ["leaves a non-Corvus agent untouched", "custom-agent", undefined, undefined],
  ] as const)("%s", async (_name, agent, current, expected) => {
    const hooks = await plugin({ directory: FAKE_DIRECTORY } as PluginInput)
    const hook = hooks["chat.params"]!
    const input = { agent, model: { limit: { output: 128_000 } } } as Parameters<ChatParamsHook>[0]
    const output: Parameters<ChatParamsHook>[1] = {
      temperature: 0.5,
      topP: 0.9,
      topK: 40,
      maxOutputTokens: current,
      options: { custom: true },
    }
    const before = structuredClone(output)

    await hook(input, output)

    expect(output).toEqual({ ...before, maxOutputTokens: expected })
  })
})

describe("v2 session context output budget", () => {
  test.each([
    ["openai", CODEX_URL, undefined],
    ["openai", API_URL, 32_000],
    ["custom-alias", CODEX_URL, undefined],
    ["custom-alias", "https://proxy.example/backend-api/codex/", undefined],
    ["anthropic", "https://api.anthropic.com", 32_000],
  ] as const)("uses the endpoint rather than provider ID %s", async (providerID, baseURL, expected) => {
    const fake = createFakeContext()
    fake.models[0].providerID = providerID
    fake.models[0].settings = { baseURL }
    const cleanup = await registerHooks(fake.ctx)
    try {
      const model = { id: "fake-model", providerID } as SessionContextInput["model"]
      expect((await fake.context({ agent: "pr-code-reviewer", model })).options).toEqual(
        expected === undefined ? {} : { maxTokens: expected },
      )
    } finally {
      await cleanup?.()
    }
  })

  test.each([
    [API_URL, CODEX_URL, undefined],
    [CODEX_URL, API_URL, 32_000],
  ] as const)("honors variant endpoint overrides", async (baseURL, variantURL, expected) => {
    const fake = createFakeContext()
    fake.models[0].settings = { baseURL }
    fake.models[0].variants = [{ id: "custom", settings: { baseURL: variantURL } }]
    const cleanup = await registerHooks(fake.ctx)
    try {
      const model = { id: "fake-model", providerID: "fake", variant: "custom" } as SessionContextInput["model"]
      const context = await fake.context({ agent: "security-reviewer", model })
      expect(context.options.maxTokens).toBe(expected)
    } finally {
      await cleanup?.()
    }
  })

  test("uses the matching model and provider, not the first registry entry", async () => {
    const fake = createFakeContext()
    fake.models[0].settings = { baseURL: API_URL }
    fake.models.push({ ...fake.models[0], providerID: "codex-alias", settings: { baseURL: CODEX_URL } })
    const cleanup = await registerHooks(fake.ctx)
    try {
      const model = { id: "fake-model", providerID: "codex-alias" } as SessionContextInput["model"]
      expect((await fake.context({ agent: "researcher", model })).options).toEqual({})
    } finally {
      await cleanup?.()
    }
  })

  test("rereads endpoint changes without restarting the plugin", async () => {
    const fake = createFakeContext()
    fake.models[0].settings = { baseURL: API_URL }
    const cleanup = await registerHooks(fake.ctx)
    try {
      expect((await fake.context({ agent: "pr-context-gatherer" })).options).toEqual({ maxTokens: 32_000 })
      fake.models[0].settings = { baseURL: CODEX_URL }
      expect((await fake.context({ agent: "pr-context-gatherer" })).options).toEqual({})
      fake.models[0].settings = { baseURL: API_URL }
      expect((await fake.context({ agent: "pr-context-gatherer" })).options).toEqual({ maxTokens: 32_000 })
    } finally {
      await cleanup?.()
    }
  })

  test.each(["missing", "failed"] as const)("leaves defaults unchanged when model metadata is %s", async (outcome) => {
    const fake = createFakeContext()
    const warning = spyOn(console, "warn").mockImplementation(() => {})
    const lookup = spyOn(fake.ctx.model, "list")
    if (outcome === "missing") fake.models.length = 0
    else lookup.mockRejectedValue(new Error("registry unavailable"))
    const cleanup = await registerHooks(fake.ctx)
    try {
      expect((await fake.context({ agent: "code-explorer" })).options).toEqual({})
      expect(warning).toHaveBeenCalledTimes(1)
    } finally {
      await cleanup?.()
      lookup.mockRestore()
      warning.mockRestore()
    }
  })

  test("preserves explicit Codex budgets and skips lookup for unaffected requests", async () => {
    const fake = createFakeContext()
    fake.models[0].settings = { baseURL: CODEX_URL }
    const lookup = spyOn(fake.ctx.model, "list")
    const cleanup = await registerHooks(fake.ctx)
    try {
      for (const maxTokens of [0, 1_000, 64_000]) {
        expect((await fake.context({ agent: "code-explorer", options: { maxTokens } })).options).toEqual({ maxTokens })
      }
      expect((await fake.context({ agent: "custom-agent" })).options).toEqual({})
      expect(lookup).not.toHaveBeenCalled()
    } finally {
      await cleanup?.()
      lookup.mockRestore()
    }
  })

  test.each([
    [CODEX_URL, undefined],
    [API_URL, 32_000],
  ] as const)("serializes the real Responses request for %s", async (baseURL, expected) => {
    const fake = createFakeContext()
    fake.models[0].settings = { baseURL }
    const cleanup = await registerHooks(fake.ctx)
    try {
      const context = await fake.context({ agent: "corvus-review" })
      const request = new LLMRequest({
        model: openaiModel("gpt-5.2", { baseURL }),
        system: [], messages: [], tools: [],
        generation: new GenerationOptions({ maxTokens: context.options.maxTokens }),
      })
      const body = await Effect.runPromise(responsesProtocol.body.from(request))
      const serialized = JSON.parse(JSON.stringify(body))
      if (expected === undefined) expect(serialized).not.toHaveProperty("max_output_tokens")
      else expect(serialized.max_output_tokens).toBe(expected)
    } finally {
      await cleanup?.()
    }
  })

  test.each([
    ["defaults unset Corvus options.maxTokens", "corvus-review-auto", undefined, { maxTokens: 32_000 }],
    ["preserves a higher seeded Corvus budget", "corvus-review-auto", 64_000, { maxTokens: 64_000 }],
    ["preserves a lower seeded Corvus budget", "corvus-review-auto", 1_000, { maxTokens: 1_000 }],
    ["preserves a defined zero Corvus budget", "corvus-review-auto", 0, { maxTokens: 0 }],
    ["leaves a non-Corvus agent untouched", "custom-agent", undefined, {}],
  ] as const)("%s", async (_name, agent, current, expected) => {
    const fake = createFakeContext()
    const options = {
      temperature: 0.5,
      customProviderOption: { enabled: true },
      ...(current === undefined ? {} : { maxTokens: current }),
    }
    const before = await fake.context({ agent, options })
    const cleanup = await registerHooks(fake.ctx)

    try {
      const context = await fake.context({ agent, options })

      expect(context).toEqual({ ...before, options: { ...options, ...expected } })
    } finally {
      await cleanup?.()
    }
  })

  test("a stable first-request context with empty options does not throw", async () => {
    const fake = createFakeContext()
    await fake.ctx.session.hook("title", () => {
      throw new Error("context requests must not invoke the title hook")
    })
    const agent = "corvus-review-auto"
    const before = await fake.context({ agent })
    expect(before.options).toEqual({})
    expect(Object.keys(before).sort()).toEqual([
      "agent", "messages", "model", "options", "sessionID", "system", "tools",
    ])
    const cleanup = await registerHooks(fake.ctx)
    try {
      const context = await fake.context({ agent })
      expect(context).toEqual({ ...before, options: { maxTokens: 32_000 } })
    } finally {
      await cleanup?.()
    }
  })

  test("disposal removes the context hook", async () => {
    const fake = createFakeContext()
    const cleanup = await registerHooks(fake.ctx)
    expect(fake.registrations).toEqual([{ kind: "session.hook", disposed: false }])
    expect((await fake.context({ agent: "corvus-review-auto" })).options).toEqual({ maxTokens: 32_000 })
    if (!cleanup) throw new Error("Expected an output-budget hook disposer")

    await cleanup()

    expect(fake.registrations).toEqual([{ kind: "session.hook", disposed: true }])
    expect((await fake.context({ agent: "corvus-review-auto" })).options).toEqual({})
  })
})
