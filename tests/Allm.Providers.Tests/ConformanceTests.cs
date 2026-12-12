using Allm.Testing;
using Xunit;

namespace Allm.Providers.Tests;

/// <summary>Every catalogued quirk against every provider that speaks its dialect.</summary>
public class ConformanceTests
{
    public static IEnumerable<object[]> Raw => TestClients.Matrix(TestClients.RawKinds);

    [Theory]
    [MemberData(nameof(Raw))]
    public async Task Raw_providers_handle(LlmProviderKind kind, string quirk)
    {
        var server = new FakeLlmServer();
        var client = TestClients.Create(server, kind);
        if (await Conformance.CheckAsync(Quirks.Get(quirk), server, client, client, TestContext.Current.CancellationToken) is { } failure) Assert.Fail(failure);
    }

    /// <summary>Embedding cases are left out for Anthropic, which has no embeddings.</summary>
    public static IEnumerable<object[]> Sdk => TestClients.Matrix([LlmProviderKind.OpenAi, LlmProviderKind.Ollama, LlmProviderKind.Gemini, LlmProviderKind.Anthropic])
        .Where(c => (LlmProviderKind)c[0] != LlmProviderKind.Anthropic || Quirks.Get((string)c[1]).Operation != QuirkOperation.Embed);

    [Theory]
    [MemberData(nameof(Sdk))]
    public async Task Sdk_providers_handle(LlmProviderKind kind, string quirk)
    {
        var server = new FakeLlmServer();
        var client = TestClients.Create(server, kind);
        if (await Conformance.CheckAsync(Quirks.Get(quirk), server, client, client, TestContext.Current.CancellationToken) is { } failure) Assert.Fail(failure);
    }
}
