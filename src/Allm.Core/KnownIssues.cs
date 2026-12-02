namespace Allm;

/// <summary>One entry of the known-issue catalogue (<c>known-issues/catalogue.json</c>, explained in <c>docs/known-issues.md</c>).</summary>
public sealed record KnownIssue(string Id, string Title, string Rule);

/// <summary>
/// The known-issue catalogue: every LLM bug our projects hit, as a rule. Allm fixes each one in
/// code; the ids appear in the CHANGELOG ("fixes LLM-007") and in the names of the conformance
/// quirks in Allm.Testing. A test keeps this list and the JSON catalogue in step.
/// </summary>
public static class KnownIssues
{
    public static readonly IReadOnlyList<KnownIssue> All =
    [
        new("LLM-001", "Timeouts", "Set provider timeouts from config; the OpenAI SDK defaults to 100 s. Long streams need an idle timer, not a total timeout."),
        new("LLM-002", "Thinking eats the output cap", "On Gemini maxOutputTokens must include the thinking budget; on local reasoning models a tight max_tokens gives empty content. Set reasoning explicitly."),
        new("LLM-003", "Gemma on Google", "No thinkingConfig and no reasoning_effort for Gemma on Google; strip a leading <thought> block."),
        new("LLM-004", "Unsupported parameters", "On a 400/422 naming a parameter, resend once without it and remember that per endpoint and model."),
        new("LLM-005", "Per-day quota is not busy", "Never retry a per-day 429; block further calls. Retry 503/504/busy 429 with backoff and Retry-After, on separate budgets."),
        new("LLM-006", "Truncation is silent", "Check finish_reason == length (Gemini MAX_TOKENS) before parsing; salvage or fail clearly."),
        new("LLM-007", "200 with an error body", "Guard every choices[0] / data[0] read: a 200 can carry {\"error\":...} or choices: []."),
        new("LLM-008", "tool_calls: [] beside content", "Read content whether or not tool_calls is present."),
        new("LLM-009", "Tool calls written as text", "Salvage <|tool_call|>call:name({...}) and similar markers from content and strip them."),
        new("LLM-010", "Malformed tool arguments", "Parse each call separately; a bad one becomes a refused call, not a failed request."),
        new("LLM-011", "Offer tools only when needed", "A full tool list on a question that needs none gave empty answers on Gemma."),
        new("LLM-012", "Flat schemas for local runtimes", "Nested tool or JSON schemas crashed LM Studio grammar compilation; keep them flat."),
        new("LLM-013", "Model output is untrusted JSON", "Fences, prose, 1.0 for ints, numbers as strings, trailing commas: extract with a balanced scan, parse leniently, validate."),
        new("LLM-014", "Silent parse failure is a failure", "Count and record a parse failure; never return \"no answers\"."),
        new("LLM-015", "Reasoning arrives in many places", "Strip inline <think> blocks (and a lone </think>); read reasoning_content, reasoning, message.thinking and Gemini thought parts."),
        new("LLM-016", "Embedding hygiene", "Fail on a blank model; sort by index; check the count; never compare across models; nomic/e5 need task prefixes."),
        new("LLM-017", "Sockets", "One pooled handler with a connection lifetime; no SDK-owned HttpClient per call; no new HttpClient per attempt."),
        new("LLM-018", "Cancel is not timeout", "A user cancel is not retried and not an error; a provider timeout is a failure with its own message."),
        new("LLM-019", "Provider 401 is not a session 401", "Map provider auth failures to a 502 with a reason before they reach the browser."),
        new("LLM-020", "Sampling parameters are actually sent", "Every provider path sends the temperature, top_p, max tokens and penalties the config claims."),
        new("LLM-021", "Language costs tokens", "Non-English text needs higher caps; keep machine ids out of language directives."),
        new("LLM-022", "Health checks spend nothing", "Use /models, never a completion, to check a paid endpoint."),
        new("LLM-023", "Answer caches key on model and prompt version", "A cache key without the model and prompt version serves stale answers after a change."),
        new("LLM-024", "Privacy", "No prompts, images or keys in logs by default; cap provider text shown to users."),
        new("LLM-025", "Errors are never swallowed", "Every fallback path logs or records why."),
    ];

    public static KnownIssue Get(string id) => All.First(i => i.Id == id);
}
