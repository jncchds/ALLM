namespace Allm;

public enum LlmOperation { Chat, Stream, Embed, Transcribe, ListModels, GenerateImage, Unload, Pull }

public enum LlmCallStatus { Ok, Failed, Cancelled }

/// <summary>
/// One provider call, as handed to <see cref="ILlmCallRecorder"/>. Projects write it to their own
/// table (D8). Bodies are present only when the endpoint or request opts in (D9); images and
/// keys are never in them.
/// </summary>
public sealed record LlmCallRecord
{
    public required LlmOperation Operation { get; init; }
    /// <summary>The LLM provider; null for image generation calls.</summary>
    public LlmProviderKind? Provider { get; init; }

    /// <summary>The image server, for <see cref="LlmOperation.GenerateImage"/> calls.</summary>
    public ImageProviderKind? ImageProvider { get; init; }

    /// <summary>Host and path of the endpoint, no query string and no key.</summary>
    public required string Endpoint { get; init; }

    public string? Purpose { get; init; }
    public string? RequestedModel { get; init; }

    /// <summary>The model the provider says answered.</summary>
    public string? Model { get; init; }

    /// <summary><see cref="LlmResponse.SystemFingerprint"/> of the answer. Null when the provider sent none or the call failed.</summary>
    public string? SystemFingerprint { get; init; }

    public required DateTimeOffset StartedAt { get; init; }
    public required TimeSpan Duration { get; init; }
    public required LlmCallStatus Status { get; init; }

    /// <summary>Calls made including retries and parameter fallbacks.</summary>
    public int Attempts { get; init; } = 1;

    public LlmUsage? Usage { get; init; }
    public LlmFinishReason? FinishReason { get; init; }
    public int ToolCallCount { get; init; }

    /// <summary>For embeddings: how many inputs.</summary>
    public int? InputCount { get; init; }

    public LlmErrorKind? ErrorKind { get; init; }
    public int? HttpStatus { get; init; }

    /// <summary>The provider's error text, capped. Present whether or not bodies are recorded.</summary>
    public string? ErrorMessage { get; init; }

    public IReadOnlyList<string> Notes { get; init; } = [];

    /// <summary>The request as JSON (Allm's neutral form, images replaced by a marker). Only when bodies are recorded.</summary>
    public string? RequestBody { get; init; }

    /// <summary>The answer text and reasoning, or the raw error body. Only when bodies are recorded.</summary>
    public string? ResponseBody { get; init; }

    /// <summary>
    /// Chat: the JSON sent to the provider, tool schemas included, in the last attempt made. Images and audio are
    /// replaced by a marker; the rest is character for character what was sent. Headers and keys are not in it.
    /// Only when bodies are recorded; null when no request was made.
    /// </summary>
    public string? WireRequest { get; init; }

    /// <summary>
    /// Chat: what the provider answered to <see cref="WireRequest"/>, error bodies included; for a stream, the
    /// raw stream text. A call that stopped early has what was received until then, null when that was nothing.
    /// Images and audio are replaced by a marker. Only when bodies are recorded.
    /// </summary>
    public string? WireResponse { get; init; }

    /// <summary>The exception, for failed calls. Its message carries no request content.</summary>
    public Exception? Exception { get; init; }
}

/// <summary>
/// Receives a record of every call, success or failure. Implement it to write your own table.
/// Exceptions thrown here are caught and never fail the call.
/// </summary>
public interface ILlmCallRecorder
{
    ValueTask RecordAsync(LlmCallRecord record, CancellationToken cancellationToken = default);
}

/// <summary>Context for <see cref="ILlmBudget"/>.</summary>
public sealed record LlmBudgetContext(LlmOperation Operation, LlmEndpoint Endpoint, string? Model, string? Purpose, int EstimatedInputTokens);

/// <summary>
/// A spending gate. <see cref="CheckAsync"/> runs before each call: throw an <see cref="LlmException"/>
/// with <see cref="LlmErrorKind.BudgetExceeded"/> to refuse it. <see cref="ChargeAsync"/> runs after
/// each successful call with the usage (estimated when the provider sent none).
/// </summary>
public interface ILlmBudget
{
    ValueTask CheckAsync(LlmBudgetContext context, CancellationToken cancellationToken = default);
    ValueTask ChargeAsync(LlmBudgetContext context, LlmUsage usage, CancellationToken cancellationToken = default);
}

/// <summary>Calls and tokens per purpose, in memory (adate LlmUsage). Thread-safe.</summary>
public sealed class LlmUsageCounter : ILlmCallRecorder
{
    private readonly Lock _gate = new();
    private readonly Dictionary<string, Totals> _byPurpose = new(StringComparer.Ordinal);

    public sealed record Totals(int Calls, int Failures, long InputTokens, long OutputTokens);

    public ValueTask RecordAsync(LlmCallRecord record, CancellationToken cancellationToken = default)
    {
        var key = record.Purpose ?? record.Operation.ToString().ToLowerInvariant();
        lock (_gate)
        {
            _byPurpose.TryGetValue(key, out var t);
            t ??= new Totals(0, 0, 0, 0);
            _byPurpose[key] = new Totals(
                t.Calls + 1,
                t.Failures + (record.Status == LlmCallStatus.Failed ? 1 : 0),
                t.InputTokens + (record.Usage?.InputTokens ?? 0),
                t.OutputTokens + (record.Usage?.OutputTokens ?? 0));
        }
        return ValueTask.CompletedTask;
    }

    public IReadOnlyDictionary<string, Totals> Snapshot()
    {
        lock (_gate) return new Dictionary<string, Totals>(_byPurpose, StringComparer.Ordinal);
    }

    /// <summary>Calls since <paramref name="before"/>, as "scene 1, judge 1".</summary>
    public string Since(IReadOnlyDictionary<string, Totals> before)
    {
        var now = Snapshot();
        var parts = now
            .Select(kv => (kv.Key, Calls: kv.Value.Calls - (before.TryGetValue(kv.Key, out var b) ? b.Calls : 0)))
            .Where(x => x.Calls > 0)
            .OrderBy(x => x.Key, StringComparer.Ordinal)
            .Select(x => $"{x.Key} {x.Calls}");
        return string.Join(", ", parts);
    }
}
