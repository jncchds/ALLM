using System.Net;
using System.Net.Sockets;
using System.Text;
using Allm.Http;
using Allm.Testing;
using Xunit;

namespace Allm.Providers.Tests;

/// <summary>Downloading a model on Ollama: progress, failures inside the 200 stream, timeouts, cancellation.</summary>
public class PullTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private static readonly LlmPullProgress Manifest = new("pulling manifest");

    private static async Task<(List<LlmPullProgress> Steps, Exception? Error)> Run(ILlmModelPuller client, string? model = "qwen3:8b", CancellationToken? ct = null)
    {
        var steps = new List<LlmPullProgress>();
        try
        {
            await foreach (var p in client.PullAsync(model, ct ?? Ct)) steps.Add(p);
            return (steps, null);
        }
        catch (Exception e)
        {
            return (steps, e);
        }
    }

    [Fact]
    public async Task Layers_pass_through_and_the_download_ends_with_success()
    {
        LlmPullProgress[] sent = [Manifest, new("pulling aaa", 5_000_000_000, null, "sha256:aaa"), new("pulling aaa", 5_000_000_000, 4_999_999_999, "sha256:aaa"), new("pulling bbb", 10, 10, "sha256:bbb"), new("verifying sha256 digest")];
        var server = new FakeLlmServer().Enqueue(FakeReply.Pull(sent));
        var recorder = new ListRecorder();
        var (steps, error) = await Run(TestClients.Create(server, LlmProviderKind.Ollama, options: TestClients.Options(server, recorder)));
        Assert.Null(error);
        Assert.Equal([.. sent, new LlmPullProgress(LlmPullProgress.Success)], steps);
        Assert.Equal("/api/pull", server.LastRequest.Path);
        Assert.Equal("qwen3:8b", server.LastRequest.Model);
        Assert.True(server.LastRequest.Stream);
        var record = Assert.Single(recorder.Records);
        Assert.Equal(LlmOperation.Pull, record.Operation);
        Assert.Equal(LlmCallStatus.Ok, record.Status);
        Assert.Equal("qwen3:8b", record.Model);
    }

    [Fact]
    public async Task Default_reply_is_an_ordinary_download_of_the_endpoints_model()
    {
        var server = new FakeLlmServer();
        var (steps, error) = await Run(TestClients.Create(server, LlmProviderKind.Ollama), model: null);
        Assert.Null(error);
        Assert.Contains(steps, p => p is { Total: 1000, Completed: 400 });
        Assert.Equal("fake-model", server.LastRequest.Model);
    }

    [Theory]
    [InlineData("pull model manifest: file does not exist", LlmErrorKind.NotFound)]
    [InlineData("pull model manifest: 404: {\"error\":\"Repository not found\"}", LlmErrorKind.NotFound)]
    [InlineData("pull model manifest: Get \"https://registry.ollama.ai/v2/\": dial tcp: lookup registry.ollama.ai: no such host", LlmErrorKind.BadResponse)]
    [InlineData("write /models/blobs/x: no space left on device", LlmErrorKind.BadResponse)]
    public async Task Error_line_in_a_200_stream_throws_with_ollamas_words(string words, LlmErrorKind kind)
    {
        var server = new FakeLlmServer().Enqueue(FakeReply.PullFails(words, Manifest));
        var recorder = new ListRecorder();
        var (steps, error) = await Run(TestClients.Create(server, LlmProviderKind.Ollama, options: TestClients.Options(server, recorder)));
        Assert.Equal([Manifest], steps);
        var e = Assert.IsType<LlmException>(error);
        Assert.Equal(kind, e.Kind);
        Assert.Equal(words, e.ProviderMessage);
        Assert.Equal(1, server.CallCount);
        Assert.Equal(kind, Assert.Single(recorder.Records).ErrorKind);
    }

    [Fact]
    public async Task Stream_that_ends_without_success_is_an_error()
    {
        var server = new FakeLlmServer().Enqueue(FakeReply.PullEndsEarly(Manifest, new("pulling aaa", 10, 5)));
        var (steps, error) = await Run(TestClients.Create(server, LlmProviderKind.Ollama));
        Assert.Equal(2, steps.Count);
        Assert.Equal(LlmErrorKind.BadResponse, Assert.IsType<LlmException>(error).Kind);
    }

    [Fact]
    public async Task Dropped_connection_is_unreachable_and_not_retried_once_started()
    {
        var server = new FakeLlmServer().Enqueue(FakeReply.Pull() with { DropAfterChunks = 2 });
        var (steps, error) = await Run(TestClients.Create(server, LlmProviderKind.Ollama));
        Assert.Equal(2, steps.Count);
        Assert.Equal(LlmErrorKind.Unreachable, Assert.IsType<LlmException>(error).Kind);
        Assert.Equal(1, server.CallCount);
    }

    [Fact]
    public async Task Http_errors_give_the_usual_kinds_and_busy_is_retried()
    {
        var server = new FakeLlmServer().Enqueue(FakeReply.Fail(FakeErrorKind.Unauthorized), FakeReply.Raw(400, "{\"error\":\"invalid model name\"}"), FakeReply.Fail(FakeErrorKind.Busy));
        var client = TestClients.Create(server, LlmProviderKind.Ollama);
        Assert.Equal(LlmErrorKind.Auth, Assert.IsType<LlmException>((await Run(client)).Error).Kind);
        var bad = Assert.IsType<LlmException>((await Run(client)).Error);
        Assert.Equal((LlmErrorKind.BadRequest, "invalid model name"), (bad.Kind, bad.ProviderMessage));
        Assert.Null((await Run(client)).Error);
        Assert.Equal(4, server.CallCount);
    }

    [Fact]
    public async Task Server_that_is_not_there_is_unreachable()
    {
        var probe = new TcpListener(IPAddress.Loopback, 0);
        probe.Start();
        var port = ((IPEndPoint)probe.LocalEndpoint).Port;
        probe.Stop();
        var (_, error) = await Run(AllmFactory.Create(new LlmEndpoint { Kind = LlmProviderKind.Ollama, BaseUrl = new Uri($"http://127.0.0.1:{port}"), MaxRetries = 0 }));
        Assert.Equal(LlmErrorKind.Unreachable, Assert.IsType<LlmException>(error).Kind);
    }

    [Fact]
    public async Task Idle_timeout_is_the_gap_between_lines_not_the_whole_download()
    {
        var layers = Enumerable.Range(1, 12).Select(i => new LlmPullProgress("pulling aaa", 12, i)).ToArray();
        var server = new FakeLlmServer().Enqueue(FakeReply.Pull(layers) with { ChunkDelay = TimeSpan.FromMilliseconds(100) });
        var client = TestClients.Create(server, LlmProviderKind.Ollama, e => e with { Timeout = TimeSpan.FromMilliseconds(800), IdleTimeout = TimeSpan.FromMilliseconds(800) });
        var (steps, error) = await Run(client);
        Assert.Null(error);
        Assert.Equal(13, steps.Count);
    }

    [Fact]
    public async Task Stalled_layer_times_out()
    {
        var server = new FakeLlmServer().Enqueue(FakeReply.Pull(new("pulling aaa", 10, 1), new("pulling aaa", 10, 2)) with { StallAfterChunks = 1 });
        var (steps, error) = await Run(TestClients.Create(server, LlmProviderKind.Ollama));
        Assert.Single(steps);
        Assert.Equal(LlmErrorKind.Timeout, Assert.IsType<LlmException>(error).Kind);
        Assert.Equal(1, server.CallCount);
    }

    [Fact]
    public async Task Verifying_may_be_quiet_for_longer_than_the_idle_timeout()
    {
        var server = new FakeLlmServer().Enqueue(FakeReply.Pull(new LlmPullProgress("verifying sha256 digest")) with { ChunkDelay = TimeSpan.FromMilliseconds(500) });
        var client = TestClients.Create(server, LlmProviderKind.Ollama, e => e with { IdleTimeout = TimeSpan.FromMilliseconds(100) });
        Assert.Null((await Run(client)).Error);
    }

    [Fact]
    public async Task Callers_slow_work_between_lines_is_not_a_timeout()
    {
        var server = new FakeLlmServer().Enqueue(FakeReply.Pull(new("pulling aaa", 10, 1), new("pulling aaa", 10, 10)));
        var client = TestClients.Create(server, LlmProviderKind.Ollama, e => e with { IdleTimeout = TimeSpan.FromMilliseconds(200) });
        var n = 0;
        await foreach (var _ in client.PullAsync("m", Ct))
            if (n++ == 0) await Task.Delay(500, Ct);
        Assert.Equal(3, n);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Cancelling_or_leaving_the_loop_closes_the_connection(bool cancel)
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        var closed = Task.Run(async () =>
        {
            using var socket = await listener.AcceptTcpClientAsync(Ct);
            var net = socket.GetStream();
            var buffer = new byte[4096];
            var got = "";
            while (!got.Contains("\"stream\":true}", StringComparison.Ordinal)) got += Encoding.UTF8.GetString(buffer, 0, await net.ReadAsync(buffer, Ct));
            const string line = "{\"status\":\"pulling manifest\"}\n";
            await net.WriteAsync(Encoding.ASCII.GetBytes($"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\n\r\n{line.Length:x}\r\n{line}\r\n"), Ct);
            try { return await net.ReadAsync(buffer, Ct); } // 0 or a reset: the client closed it
            catch (IOException) { return 0; }
        }, Ct);

        var recorder = new ListRecorder();
        var client = AllmFactory.Create(
            new LlmEndpoint { Kind = LlmProviderKind.Ollama, BaseUrl = new Uri($"http://127.0.0.1:{((IPEndPoint)listener.LocalEndpoint).Port}") },
            new AllmClientOptions { Recorder = recorder });
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(Ct);
        if (cancel)
            await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
            {
                await foreach (var _ in client.PullAsync("m", cts.Token)) cts.CancelAfter(50);
            });
        else
            await foreach (var _ in client.PullAsync("m", cts.Token)) break;
        Assert.Equal(0, await closed.WaitAsync(TimeSpan.FromSeconds(10), Ct));
        Assert.Equal(LlmCallStatus.Cancelled, Assert.Single(recorder.Records).Status);
    }

    [Fact]
    public async Task Other_providers_say_not_supported()
    {
        foreach (var kind in Enum.GetValues<LlmProviderKind>().Where(k => k != LlmProviderKind.Ollama))
        {
            var server = new FakeLlmServer();
            var (_, error) = await Run(TestClients.Create(server, kind));
            Assert.Equal(LlmErrorKind.NotSupported, Assert.IsType<LlmException>(error).Kind);
            Assert.Equal(0, server.CallCount);
        }
    }
}
