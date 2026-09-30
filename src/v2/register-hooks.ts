import { loadAgents } from "../load-agents"
import { isCodexEndpoint, resolveOutputBudget } from "../output-budget"
import { agentDir } from "../paths"
import type { Registrar } from "./types"

/**
 * Default output generation only for packaged Corvus agent IDs, snapshotted via
 * loadAgents before registration. Resolve Model.Ref against the live model
 * registry so endpoint changes and variant overrides are observed per request.
 *
 * Invariant: read options.maxTokens before mutation; a defined value or an
 * agent outside the snapshot bypasses the default. Codex endpoints and unavailable
 * model metadata leave host defaults unchanged. Other routes retain the 32,000
 * fallback; hidden route/model generation defaults are still not preserved. Corpus-read or
 * hook-registration failure aborts setup; disposal removes the hook. Repeated
 * invocation preserves the first assigned value; there is no runtime toggle.
 */
export const registerHooks: Registrar = async (ctx) => {
  const corvusAgents = new Set(Object.keys(loadAgents(agentDir)))
  const registration = await ctx.session.hook("context", async (context) => {
    if (!corvusAgents.has(context.agent) || context.options.maxTokens !== undefined) return
    try {
      const { data: models } = await ctx.model.list()
      const model = models.find(({ id, providerID }) => id === context.model.id && providerID === context.model.providerID)
      if (!model) {
        console.warn("corvus: output-budget model unavailable; leaving host defaults unchanged")
        return
      }
      const variant = model.variants.find(({ id }) => id === context.model.variant)
      if (isCodexEndpoint(variant?.settings?.baseURL ?? model.settings?.baseURL)) return
    } catch {
      console.warn("corvus: output-budget model lookup failed; leaving host defaults unchanged")
      return
    }
    const budget = resolveOutputBudget({ current: context.options.maxTokens })
    if (budget !== undefined) context.options.maxTokens = budget
  })
  return async () => {
    try {
      await registration.dispose()
    } catch (error) {
      console.error(`corvus: failed to remove the output-budget hook — ${(error as Error).message}`)
    }
  }
}
