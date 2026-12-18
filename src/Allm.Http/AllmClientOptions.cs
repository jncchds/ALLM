using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;

namespace Allm.Http;

/// <summary>What surrounds every call. One instance can be shared by many clients.</summary>
public sealed class AllmClientOptions
{
    /// <summary>The handler under every client. Null means <see cref="AllmHttp.SharedHandler"/>. Tests pass a FakeLlmServer.</summary>
    public HttpMessageHandler? Handler { get; init; }

    public ILlmCallRecorder? Recorder { get; init; }

    public ILlmBudget? Budget { get; init; }

    /// <summary>Remembers refused parameters per endpoint and model (LLM-004). Shared by default.</summary>
    public ParamMemory ParamMemory { get; init; } = ParamMemory.Shared;

    /// <summary>Blocks calls after a spent quota (LLM-005). Shared by default.</summary>
    public QuotaGate QuotaGate { get; init; } = QuotaGate.Shared;

    /// <summary>When the provider sends no usage, estimate it (chars / 4, marked Estimated). On by default.</summary>
    public bool EstimateMissingUsage { get; init; } = true;

    /// <summary>Called when the recorder throws. The call itself never fails because of the recorder.</summary>
    public Action<Exception>? OnRecorderError { get; init; }

    /// <summary>Waits between retries. Replace in tests to run without delays.</summary>
    public Func<TimeSpan, CancellationToken, Task> Delay { get; init; } = Task.Delay;

    /// <summary>Most parameter fallbacks in one call.</summary>
    public int MaxParamFallbacks { get; init; } = 3;

    public static readonly AllmClientOptions Default = new();
}

/// <summary>
/// Parameters a server refused, per base URL and model (LLM-004). Once refused, a parameter is
/// not sent again to that endpoint and model for the life of the process.
/// </summary>
public sealed class ParamMemory
{
    private readonly ConcurrentDictionary<string, ConcurrentDictionary<LlmParam, bool>> _refused = new(StringComparer.Ordinal);

    public static readonly ParamMemory Shared = new();

    private static string Key(LlmEndpoint e, string model) => $"{e.Kind}|{e.BaseUrl}|{model}";

    public void Remember(LlmEndpoint e, string model, LlmParam p) =>
        _refused.GetOrAdd(Key(e, model), _ => new()).TryAdd(p, true);

    public IReadOnlyCollection<LlmParam> Refused(LlmEndpoint e, string model) =>
        _refused.TryGetValue(Key(e, model), out var set) ? set.Keys.ToList() : [];

    public void Clear() => _refused.Clear();
}

public enum QuotaScope
{
    /// <summary>A spent quota blocks calls to the same endpoint and model with the same API key.</summary>
    Model,
    /// <summary>A spent quota blocks every call to the same endpoint with the same API key, chat and embeddings (adate).</summary>
    Endpoint,
}

/// <summary>
/// After a per-day quota error, calls fail at once without reaching the provider until the
/// quota resets (adate CountingLlmClient). Also used when a rate limit asks for a wait longer
/// than <see cref="LlmEndpoint.MaxRetryAfter"/>. A quota belongs to an API key: calls with another
/// key are not blocked.
/// </summary>
public sealed class QuotaGate
{
    private readonly ConcurrentDictionary<string, (DateTimeOffset Until, LlmException Cause)> _blocked = new(StringComparer.Ordinal);

    public static readonly QuotaGate Shared = new();

    /// <summary>How long a spent quota without a Retry-After blocks. adate used 10 minutes.</summary>
    public TimeSpan DefaultBlock { get; init; } = TimeSpan.FromMinutes(10);

    public QuotaScope Scope { get; init; } = QuotaScope.Model;

    public TimeProvider Time { get; init; } = TimeProvider.System;

    private string Key(LlmEndpoint e, string? model)
    {
        var account = $"{e.Kind}|{e.BaseUrl}|{KeyHash(e.ApiKey)}";
        return Scope == QuotaScope.Endpoint ? account : $"{account}|{model}";
    }

    /// <summary>Tells keys apart without keeping them: the gate outlives the clients that hold them.</summary>
    private static string KeyHash(string? apiKey) =>
        string.IsNullOrEmpty(apiKey) ? "" : Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(apiKey)));

    public void Block(LlmEndpoint e, string? model, LlmException cause)
    {
        var wait = cause.RetryAfter is { } ra && ra > TimeSpan.Zero ? ra : DefaultBlock;
        _blocked[Key(e, model)] = (Time.GetUtcNow() + wait, cause);
    }

    /// <summary>Throws when the endpoint is blocked.</summary>
    public void ThrowIfBlocked(LlmEndpoint e, string? model)
    {
        if (!_blocked.TryGetValue(Key(e, model), out var b)) return;
        var left = b.Until - Time.GetUtcNow();
        if (left <= TimeSpan.Zero)
        {
            _blocked.TryRemove(Key(e, model), out _);
            return;
        }
        throw new LlmException(b.Cause.Kind, $"{e}: quota spent, calls blocked for {left.TotalMinutes:0.#} more minutes ({b.Cause.ProviderMessage})")
        {
            HttpStatus = b.Cause.HttpStatus,
            ProviderMessage = b.Cause.ProviderMessage,
            RetryAfter = left,
            Attempts = 0,
        };
    }

    public void Clear() => _blocked.Clear();
}
