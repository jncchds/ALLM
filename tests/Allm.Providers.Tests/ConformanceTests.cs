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

    public static IEnumerable<object[]> Sdk => TestClients.Matrix([LlmProviderKind.OpenAi, LlmProviderKind.Ollama]);

    [Theory]
    [MemberData(nameof(Sdk))]
    public async Task Sdk_providers_handle(LlmProviderKind kind, string quirk)
    {
        var server = new FakeLlmServer();
        var client = TestClients.Create(server, kind);
        if (await Conformance.CheckAsync(Quirks.Get(quirk), server, client, client, TestContext.Current.CancellationToken) is { } failure) Assert.Fail(failure);
    }
}
