using Allm.Http;
using Allm.Testing;

namespace Allm.Providers.Tests;

/// <summary>Builds clients over a FakeLlmServer with their own (unshared) memory and gate.</summary>
internal static class TestClients
{
    /// <summary>Kinds served by each provider class. Extended as providers are added.</summary>
    public static readonly LlmProviderKind[] RawKinds = [LlmProviderKind.OpenAiCompatible, LlmProviderKind.OpenRouter, LlmProviderKind.GeminiOpenAi];

    public static AllmClientOptions Options(FakeLlmServer server, ILlmCallRecorder? recorder = null, ILlmBudget? budget = null) => new()
    {
        Handler = server,
        Recorder = recorder,
        Budget = budget,
        ParamMemory = new ParamMemory(),
        QuotaGate = new QuotaGate(),
    };

    public static ILlmProvider Provider(LlmEndpoint e, HttpMessageHandler handler) => e.Kind switch
    {
        LlmProviderKind.OpenAiCompatible or LlmProviderKind.OpenRouter or LlmProviderKind.GeminiOpenAi => new OpenAiCompatibleProvider(e, handler),
        LlmProviderKind.OpenAi => new Allm.OpenAI.OpenAiProvider(e, handler),
        LlmProviderKind.Ollama => new Allm.Ollama.OllamaProvider(e, handler),
        _ => throw new NotSupportedException(e.Kind.ToString()),
    };

    public static LlmClient Create(FakeLlmServer server, LlmProviderKind kind, Func<LlmEndpoint, LlmEndpoint>? configure = null, AllmClientOptions? options = null)
    {
        var e = server.Endpoint(kind, configure: e0 =>
        {
            var e1 = e0 with { Timeout = TimeSpan.FromSeconds(10), IdleTimeout = TimeSpan.FromMilliseconds(400) };
            return configure is null ? e1 : configure(e1);
        });
        options ??= Options(server);
        return new LlmClient(Provider(e, options.Handler!), options);
    }

    public static IEnumerable<object[]> Matrix(IEnumerable<LlmProviderKind> kinds) =>
        from k in kinds
        from q in Quirks.All
        where q.AppliesTo(FakeLlmServer.DialectFor(k))
        select new object[] { k, q.Name };
}

/// <summary>Collects records in memory.</summary>
internal sealed class ListRecorder : ILlmCallRecorder
{
    public List<LlmCallRecord> Records { get; } = [];

    public ValueTask RecordAsync(LlmCallRecord record, CancellationToken cancellationToken = default)
    {
        lock (Records) Records.Add(record);
        return ValueTask.CompletedTask;
    }
}
