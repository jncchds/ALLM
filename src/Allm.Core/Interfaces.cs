namespace Allm;

/// <summary>Chat completions, one-shot or streamed.</summary>
public interface ILlmChatClient
{
    LlmEndpoint Endpoint { get; }

    /// <summary>One complete answer. Throws <see cref="LlmException"/> on failure; user cancellation throws <see cref="OperationCanceledException"/>.</summary>
    Task<LlmResponse> CompleteAsync(LlmRequest request, CancellationToken cancellationToken = default);

    /// <summary>The answer as it is written. The last chunk carries the aggregated <see cref="LlmStreamChunk.Completed"/>.</summary>
    IAsyncEnumerable<LlmStreamChunk> StreamAsync(LlmRequest request, CancellationToken cancellationToken = default);
}

/// <summary>Embeddings. Vectors come back in input order, one per input (LLM-016).</summary>
public interface ILlmEmbeddingClient
{
    LlmEndpoint Endpoint { get; }
    Task<EmbeddingResponse> EmbedAsync(EmbeddingRequest request, CancellationToken cancellationToken = default);
}

/// <summary>Model listing. Also the cheap health check: it spends no completion (LLM-022).</summary>
public interface ILlmModelLister
{
    LlmEndpoint Endpoint { get; }
    Task<IReadOnlyList<LlmModelInfo>> ListModelsAsync(CancellationToken cancellationToken = default);
}

/// <summary>Speech to text.</summary>
public interface ILlmTranscriptionClient
{
    LlmEndpoint Endpoint { get; }
    Task<TranscriptionResponse> TranscribeAsync(TranscriptionRequest request, CancellationToken cancellationToken = default);
}

public static class LlmChatClientExtensions
{
    /// <summary>Streams and returns the aggregated answer, calling <paramref name="onText"/> for each text delta.</summary>
    public static async Task<LlmResponse> StreamToEndAsync(this ILlmChatClient client, LlmRequest request,
        Action<string>? onText = null, Action<string>? onReasoning = null, CancellationToken cancellationToken = default)
    {
        LlmResponse? done = null;
        await foreach (var chunk in client.StreamAsync(request, cancellationToken).ConfigureAwait(false))
        {
            if (chunk.TextDelta is { Length: > 0 } t) onText?.Invoke(t);
            if (chunk.ReasoningDelta is { Length: > 0 } r) onReasoning?.Invoke(r);
            if (chunk.Completed is not null) done = chunk.Completed;
        }
        return done ?? throw new LlmException(LlmErrorKind.BadResponse, "The stream ended without a final chunk.");
    }

    /// <summary>A one-shot call with a system and a user message.</summary>
    public static Task<LlmResponse> CompleteAsync(this ILlmChatClient client, string? system, string user,
        CancellationToken cancellationToken = default) =>
        client.CompleteAsync(LlmRequest.From(system, user), cancellationToken);
}
