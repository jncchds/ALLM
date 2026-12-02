using System.ClientModel;
using System.ClientModel.Primitives;
using System.Diagnostics;
using Allm.Testing;
using OpenAI;
using Xunit;

namespace Allm.Providers.Tests;

/// <summary>
/// Plan §5 questions answered by measurement, so the answers in docs/verification.md stay true
/// when .NET or the SDK is upgraded. These run over a real 127.0.0.1 socket.
/// </summary>
public class VerificationTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    /// <summary>
    /// §5.1: does <c>HttpClient.Timeout</c> bound reading a body requested with
    /// <c>ResponseHeadersRead</c>? Measured answer: no. Headers arrive at once, then a body that
    /// takes ~3 s is read to the end under a 1 s Timeout. So a total timeout set on HttpClient
    /// neither cuts long streams (good) nor catches a stalled one (bad): Allm uses its own idle timer.
    /// </summary>
    [Fact]
    public async Task HttpClient_timeout_does_not_bound_streamed_body_reads()
    {
        using var server = new FakeLlmServer();
        server.StartListener();
        // ~3 s of body under a 1 s Timeout. The margin leaves the header phase (which Timeout does
        // bound) room under a loaded parallel test run.
        server.Enqueue(new FakeReply { Text = new string('a', 120), ChunkSize = 4, ChunkDelay = TimeSpan.FromMilliseconds(100) });
        var e = server.Endpoint(LlmProviderKind.OpenAiCompatible);
        using var http = new HttpClient(new SocketsHttpHandler()) { Timeout = TimeSpan.FromSeconds(1) };
        using var req = new HttpRequestMessage(HttpMethod.Post, new Uri(e.BaseUrl!, "chat/completions"))
        {
            Content = new StringContent("{\"model\":\"m\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"q\"}]}", System.Text.Encoding.UTF8, "application/json"),
        };
        var sw = Stopwatch.StartNew();
        using var resp = await http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, Ct);
        await using var body = await resp.Content.ReadAsStreamAsync(Ct);
        using var reader = new StreamReader(body);
        var all = await reader.ReadToEndAsync(Ct);
        Assert.True(sw.Elapsed > TimeSpan.FromSeconds(2), $"body took {sw.Elapsed.TotalMilliseconds} ms");
        Assert.Contains("[DONE]", all, StringComparison.Ordinal);
    }

    /// <summary>The same stream through LlmClient over a real socket: a stall is caught by the idle timer.</summary>
    [Fact]
    public async Task Allm_idle_timer_catches_a_stall_on_a_real_socket()
    {
        using var server = new FakeLlmServer();
        server.StartListener();
        server.Enqueue(new FakeReply { Text = new string('a', 40), ChunkSize = 4, StallAfterChunks = 2 });
        var client = new Allm.Http.LlmClient(
            new Allm.Http.OpenAiCompatibleProvider(server.Endpoint(LlmProviderKind.OpenAiCompatible, configure: x => x with { IdleTimeout = TimeSpan.FromMilliseconds(300) })),
            new Allm.Http.AllmClientOptions { ParamMemory = new(), QuotaGate = new() });
        var sw = Stopwatch.StartNew();
        var ex = await Assert.ThrowsAsync<LlmException>(() => client.StreamToEndAsync(LlmRequest.From(null, "q"), cancellationToken: Ct));
        Assert.Equal(LlmErrorKind.Timeout, ex.Kind);
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(5));
    }

    /// <summary>
    /// §5.2: does the OpenAI SDK's default pipeline retry a 429 by itself? Measured answer: yes,
    /// 3 retries (4 requests) for a per-minute 429 and for a per-day quota 429 alike, so a spent
    /// quota costs four calls. Allm turns the SDK's retries off and applies its own policy.
    /// </summary>
    [Fact]
    public async Task OpenAI_sdk_default_policy_retries_429()
    {
        var server = new FakeLlmServer();
        for (var i = 0; i < 6; i++) server.Enqueue(FakeReply.Fail(FakeErrorKind.QuotaPerDay, TimeSpan.FromMilliseconds(1)));
        var options = new OpenAIClientOptions
        {
            Endpoint = FakeLlmServer.BaseUrlFor(LlmProviderKind.OpenAi),
            Transport = new HttpClientPipelineTransport(server.CreateHttpClient()),
        };
        var chat = new OpenAIClient(new ApiKeyCredential("k"), options).GetChatClient("m");
        await Assert.ThrowsAsync<ClientResultException>(() => chat.CompleteChatAsync([new global::OpenAI.Chat.UserChatMessage("q")], cancellationToken: Ct));
        Assert.Equal(4, server.CallCount);
    }

    /// <summary>And through Allm: one call, QuotaExhausted.</summary>
    [Fact]
    public async Task Allm_openai_provider_sends_one_request_on_a_spent_quota()
    {
        var server = new FakeLlmServer();
        for (var i = 0; i < 6; i++) server.Enqueue(FakeReply.Fail(FakeErrorKind.QuotaPerDay));
        var ex = await Assert.ThrowsAsync<LlmException>(() => TestClients.Create(server, LlmProviderKind.OpenAi).CompleteAsync(null, "q", Ct));
        Assert.Equal(LlmErrorKind.QuotaExhausted, ex.Kind);
        Assert.Equal(1, server.CallCount);
    }
}
