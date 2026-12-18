namespace Allm;

/// <summary>What went wrong, in terms a caller can act on.</summary>
public enum LlmErrorKind
{
    /// <summary>Anything not covered below.</summary>
    Unknown,
    /// <summary>Provider overloaded: 503, Anthropic 529, "high demand". Transient.</summary>
    Busy,
    /// <summary>Per-minute rate limit (429 that is not a spent quota). Transient; honour <see cref="LlmException.RetryAfter"/>.</summary>
    RateLimited,
    /// <summary>Per-day quota or credits spent (Gemini PerDay, OpenAI insufficient_quota, OpenRouter 402). Never retried (LLM-005).</summary>
    QuotaExhausted,
    /// <summary>The prompt does not fit the model's context window.</summary>
    ContextTooLong,
    /// <summary>The server refused a parameter (see <see cref="LlmException.RejectedParam"/>). Allm resends without it once (LLM-004).</summary>
    ParamRejected,
    /// <summary>Other 400/422.</summary>
    BadRequest,
    /// <summary>401/403 from the provider. Not the app user's session (LLM-019).</summary>
    Auth,
    /// <summary>404: usually an unknown model name.</summary>
    NotFound,
    /// <summary>A 200 that carries an error body, no choices, or JSON that cannot be read (LLM-007).</summary>
    BadResponse,
    /// <summary>The provider did not answer in time. Not a user cancel (LLM-018).</summary>
    Timeout,
    /// <summary>Connection refused, DNS failure, connection reset.</summary>
    Unreachable,
    /// <summary>The answer or the prompt was blocked by the provider's filter.</summary>
    Filtered,
    /// <summary>500/502/504 and other 5xx. Transient.</summary>
    ServerError,
    /// <summary>The provider or Allm does not offer this operation (for example embeddings on Anthropic).</summary>
    NotSupported,
    /// <summary>The budget hook refused the call.</summary>
    BudgetExceeded,
    /// <summary>A bad endpoint or request: blank model, malformed URL.</summary>
    Configuration,
}

/// <summary>A parameter a server can refuse, named the same way for every provider.</summary>
public enum LlmParam
{
    ReasoningEffort,
    JsonSchema,
    JsonMode,
    Temperature,
    TopP,
    FrequencyPenalty,
    PresencePenalty,
    Stop,
    Seed,
    MaxTokens,
    ToolChoice,
    Tools,
    /// <summary>Asking for the reasoning text when no effort is set (<see cref="LlmRequest.IncludeReasoning"/>).</summary>
    IncludeReasoning,
}

/// <summary>
/// The one exception type Allm throws for provider failures. <see cref="Exception.Message"/> is
/// safe to log: it carries the status and a capped provider message, never request content or keys.
/// </summary>
public sealed class LlmException : Exception
{
    public const int MaxProviderMessageLength = 500;

    public LlmException(LlmErrorKind kind, string message, Exception? inner = null) : base(message, inner)
    {
        Kind = kind;
    }

    public LlmErrorKind Kind { get; }
    public int? HttpStatus { get; init; }

    /// <summary>The provider's own error text, capped at <see cref="MaxProviderMessageLength"/> characters.</summary>
    public string? ProviderMessage { get; init; }

    /// <summary>The provider's error code or type (for example <c>context_length_exceeded</c>).</summary>
    public string? ProviderCode { get; init; }

    public TimeSpan? RetryAfter { get; init; }
    public LlmParam? RejectedParam { get; init; }
    public string? RequestId { get; init; }

    /// <summary>
    /// The raw error body, capped at 2000 characters. It may echo prompt text, so it reaches the
    /// recorder only when bodies are recorded (D9). Never put it in front of an end user.
    /// </summary>
    public string? ErrorBody { get; init; }

    /// <summary>Calls made, including retries, before this error.</summary>
    public int Attempts { get; set; } = 1;

    public bool IsTransient => Kind is LlmErrorKind.Busy or LlmErrorKind.RateLimited or LlmErrorKind.ServerError
        or LlmErrorKind.Timeout or LlmErrorKind.Unreachable;

    /// <summary>Cuts <paramref name="s"/> to <paramref name="max"/> characters, adding an ellipsis.</summary>
    public static string Cap(string? s, int max) =>
        s is null ? "" : s.Length <= max ? s : string.Concat(s.AsSpan(0, max), "…");
}
