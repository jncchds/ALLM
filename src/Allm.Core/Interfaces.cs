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

/// <summary>
/// Downloads a model to the server (abook). Only Ollama can; other providers throw
/// <see cref="LlmException"/> with <see cref="LlmErrorKind.NotSupported"/>.
/// </summary>
public interface ILlmModelPuller
{
    LlmEndpoint Endpoint { get; }

    /// <summary>
    /// Downloads <paramref name="model"/> (the endpoint's model when null), yielding progress as the server
    /// reports it. Ends normally only after the server reported <see cref="LlmPullProgress.Success"/>, which is
    /// the last item; any other end throws <see cref="LlmException"/>. Cancelling, or leaving the loop, closes
    /// the connection and Ollama stops the download; a later pull of the same model resumes it.
    /// </summary>
    IAsyncEnumerable<LlmPullProgress> PullAsync(string? model = null, CancellationToken cancellationToken = default);
}

/// <summary>
/// One step of a model download. A model comes in several layers, one after another, so
/// <see cref="Total"/> and <see cref="Completed"/> count the current layer, not the whole model.
/// </summary>
/// <param name="Status">The server's own text, for example "pulling manifest" or "verifying sha256 digest".</param>
/// <param name="Total">The layer's size in bytes; null when the server sent none.</param>
/// <param name="Completed">Bytes of the layer downloaded; null when the server sent none, which Ollama also does at 0.</param>
/// <param name="Digest">Which layer this is; null for steps that aren't about a layer.</param>
public sealed record LlmPullProgress(string Status, long? Total = null, long? Completed = null, string? Digest = null)
{
    /// <summary>The status of the last step of a finished download.</summary>
    public const string Success = "success";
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
