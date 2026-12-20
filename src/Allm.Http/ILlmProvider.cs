namespace Allm.Http;

/// <summary>
/// One provider's wire protocol, with nothing around it: no retries, no timeouts, no recording.
/// <see cref="LlmClient"/> adds those. Implement this to add a provider. Throw
/// <see cref="LlmException"/> for every failure (HTTP errors arrive already classified through
/// <see cref="ErrorCaptureHandler"/>); honour the cancellation token.
/// </summary>
public interface ILlmProvider
{
    LlmEndpoint Endpoint { get; }

    /// <summary>Short name for messages and records, for example "openai-compatible".</summary>
    string Name { get; }

    /// <summary>Parameters this provider can send. Others are dropped with a Note (LLM-020).</summary>
    IReadOnlySet<LlmParam> SupportedParams { get; }

    bool SupportsEmbeddings { get; }
    bool SupportsTranscription { get; }

    Task<LlmResponse> CompleteAsync(LlmRequest request, string model, CancellationToken cancellationToken);

    /// <summary>Streams; the last chunk must carry <see cref="LlmStreamChunk.Completed"/>. Yield <see cref="ResponseBuilder.FinishKnown"/> when the finish reason arrives and <see cref="ResponseBuilder.FlushTail"/> before the last chunk.</summary>
    IAsyncEnumerable<LlmStreamChunk> StreamAsync(LlmRequest request, string model, CancellationToken cancellationToken);

    /// <summary>One batch, already prefixed. Must return one vector per input, in input order.</summary>
    Task<EmbeddingResponse> EmbedAsync(IReadOnlyList<string> inputs, string model, int? dimensions, CancellationToken cancellationToken);

    Task<IReadOnlyList<LlmModelInfo>> ListModelsAsync(CancellationToken cancellationToken);

    Task<TranscriptionResponse> TranscribeAsync(TranscriptionRequest request, string model, CancellationToken cancellationToken);
}

/// <summary>A provider that can free a loaded model's memory on request (Ollama).</summary>
public interface IModelUnloadingProvider
{
    Task UnloadAsync(string model, CancellationToken cancellationToken);
}

/// <summary>A provider that can download a model to its server (Ollama).</summary>
public interface IModelPullingProvider
{
    /// <summary>Yields progress as it comes; the last item must have the status <see cref="LlmPullProgress.Success"/>. Throw when the download fails.</summary>
    IAsyncEnumerable<LlmPullProgress> PullAsync(string model, CancellationToken cancellationToken);
}

/// <summary>Helpers for providers.</summary>
public static class ProviderSupport
{
    public static readonly IReadOnlySet<LlmParam> AllParams = Enum.GetValues<LlmParam>().ToHashSet();

    public static LlmException NotSupported(string provider, string what) =>
        new(LlmErrorKind.NotSupported, $"{provider} does not offer {what}.");

    /// <summary>Notes for request parameters the provider cannot send (LLM-020: say so, never drop silently).</summary>
    public static List<string> UnsupportedNotes(LlmRequest r, IReadOnlySet<LlmParam> supported, string provider)
    {
        var notes = new List<string>();
        void Check(bool present, LlmParam p)
        {
            if (present && !supported.Contains(p)) notes.Add($"{p} not sent: {provider} has no such parameter");
        }
        Check(r.Temperature is not null, LlmParam.Temperature);
        Check(r.TopP is not null, LlmParam.TopP);
        Check(r.FrequencyPenalty is not null, LlmParam.FrequencyPenalty);
        Check(r.PresencePenalty is not null, LlmParam.PresencePenalty);
        Check(r.Stop is { Count: > 0 }, LlmParam.Stop);
        Check(r.Seed is not null, LlmParam.Seed);
        Check(r.ReasoningEffort is not null, LlmParam.ReasoningEffort);
        Check(r.ToolChoice is not null, LlmParam.ToolChoice);
        return notes;
    }

    public static bool IsGemma(string? model) => model?.Contains("gemma", StringComparison.OrdinalIgnoreCase) == true;

    public static string EffortWord(ReasoningEffort e) => e switch
    {
        ReasoningEffort.None => "none",
        ReasoningEffort.Low => "low",
        ReasoningEffort.Medium => "medium",
        _ => "high",
    };

    public static LlmFinishReason MapOpenAiFinish(string? f) => f switch
    {
        "stop" or "end_turn" or "stop_sequence" or "eos" => LlmFinishReason.Stop,
        "length" or "max_tokens" or "model_context_window_exceeded" => LlmFinishReason.Length,
        "tool_calls" or "function_call" or "tool_use" => LlmFinishReason.ToolCalls,
        "content_filter" => LlmFinishReason.ContentFilter,
        "refusal" => LlmFinishReason.Refusal,
        _ => LlmFinishReason.Unknown,
    };
}
