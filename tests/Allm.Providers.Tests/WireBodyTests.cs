using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using Allm.Http;
using Allm.Testing;
using Xunit;

namespace Allm.Providers.Tests;

/// <summary>LlmCallRecord.WireRequest and WireResponse, and the system fingerprint.</summary>
public class WireBodyTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    public static TheoryData<LlmProviderKind> AllKinds => new(Enum.GetValues<LlmProviderKind>());

    public static TheoryData<LlmProviderKind, bool> AllKindsBothWays
    {
        get
        {
            var d = new TheoryData<LlmProviderKind, bool>();
            foreach (var k in Enum.GetValues<LlmProviderKind>())
            {
                d.Add(k, false);
                d.Add(k, true);
            }
            return d;
        }
    }

    public static TheoryData<LlmProviderKind, bool> OpenAiShaped
    {
        get
        {
            var d = new TheoryData<LlmProviderKind, bool>();
            foreach (var k in new[] { LlmProviderKind.OpenAiCompatible, LlmProviderKind.OpenRouter, LlmProviderKind.GeminiOpenAi, LlmProviderKind.OpenAi })
            {
                d.Add(k, false);
                d.Add(k, true);
            }
            return d;
        }
    }

    private static readonly byte[] Jpeg = [0xFF, 0xD8, 0xFF, .. Enumerable.Range(0, 600).Select(i => (byte)(i * 7))];

    private static LlmToolDefinition Tool => LlmToolDefinition.Create("find_page", "Finds a page",
        """{"type":"object","properties":{"needle":{"type":"string","description":"what to look for"}},"required":["needle"]}""");

    private static (LlmClient Client, ListRecorder Recorder) Recording(FakeLlmServer server, LlmProviderKind kind, Func<LlmEndpoint, LlmEndpoint>? configure = null)
    {
        var recorder = new ListRecorder();
        var client = TestClients.Create(server, kind, e =>
        {
            e = e with { RecordBodies = true, MaxRetries = 0 };
            return configure is null ? e : configure(e);
        }, TestClients.Options(server, recorder));
        return (client, recorder);
    }

    private static async Task Run(LlmClient client, LlmRequest request, bool stream)
    {
        if (!stream) await client.CompleteAsync(request, Ct);
        else
            await foreach (var _ in client.StreamAsync(request, Ct)) { }
    }

    private static LlmRequest Ask(string text, params LlmImage[] images) => new() { Messages = [LlmMessage.User(text, images)] };

    // ------------------------------------------------------------------ success

    [Theory]
    [MemberData(nameof(AllKindsBothWays))]
    public async Task The_wire_bodies_are_what_was_sent_and_received(LlmProviderKind kind, bool stream)
    {
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Ok("Blue, é and 青."));
        var (client, recorder) = Recording(server, kind);
        await Run(client, Ask("which colour? <é>") with { Tools = [Tool] }, stream);

        var rec = Assert.Single(recorder.Records);
        Assert.Equal(server.LastRequest.Body, rec.WireRequest);
        Assert.Contains("what to look for", rec.WireRequest, StringComparison.Ordinal);
        Assert.DoesNotContain("test-key", rec.WireRequest + rec.WireResponse, StringComparison.Ordinal);

        Assert.NotNull(rec.WireResponse);
        if (!stream) Assert.Contains("Blue", JsonNode.Parse(rec.WireResponse)!.ToJsonString(), StringComparison.Ordinal);
        else if (kind == LlmProviderKind.Ollama) Assert.All(rec.WireResponse.Split('\n', StringSplitOptions.RemoveEmptyEntries), l => Assert.NotNull(JsonNode.Parse(l)));
        else Assert.Contains("data: {", rec.WireResponse, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(LlmProviderKind.OpenAiCompatible)]
    [InlineData(LlmProviderKind.OpenAi)]
    public async Task A_stream_is_kept_to_the_last_byte(LlmProviderKind kind)
    {
        const string sse = ": ping\n\ndata: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\\u00e9 hi\"},\"finish_reason\":\"stop\"}]}\r\n\r\ndata: [DONE]\n\n";
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Raw(200, sse));
        var (client, recorder) = Recording(server, kind);
        await Run(client, Ask("q"), stream: true);
        Assert.Equal(sse, Assert.Single(recorder.Records).WireResponse);
    }

    [Theory]
    [MemberData(nameof(AllKinds))]
    public async Task Works_over_a_real_connection(LlmProviderKind kind)
    {
        using var server = new FakeLlmServer();
        server.StartListener();
        var recorder = new ListRecorder();
        var client = AllmFactory.Create(server.Endpoint(kind, configure: e => e with { RecordBodies = true }),
            new AllmClientOptions { Recorder = recorder, ParamMemory = new(), QuotaGate = new() });
        foreach (var stream in new[] { false, true })
        {
            await Run(client, Ask("over the network"), stream);
            Assert.Equal(server.LastRequest.Body, recorder.Records[^1].WireRequest);
            Assert.NotNull(recorder.Records[^1].WireResponse);
        }
    }

    [Theory]
    [MemberData(nameof(AllKinds))]
    public async Task Recording_a_stream_does_not_hold_back_its_chunks(LlmProviderKind kind)
    {
        var server = new FakeLlmServer();
        // The fake stops sending after six chunks and never ends: anything that waits for the end times out.
        server.Enqueue(new FakeReply { Text = "one two three four five six seven eight nine ten", StallAfterChunks = 6 });
        var (client, recorder) = Recording(server, kind, e => e with { IdleTimeout = TimeSpan.FromSeconds(10) });
        await foreach (var chunk in client.StreamAsync(Ask("q"), Ct))
            if (chunk.TextDelta is not null) break;

        var rec = Assert.Single(recorder.Records);
        Assert.Equal(LlmCallStatus.Cancelled, rec.Status);
        Assert.NotNull(rec.WireResponse); // what had come until then
        Assert.DoesNotContain("seven", rec.WireResponse, StringComparison.Ordinal);
    }

    // ------------------------------------------------------------------ parallel calls, retries

    [Theory]
    [MemberData(nameof(AllKindsBothWays))]
    public async Task Parallel_calls_do_not_mix(LlmProviderKind kind, bool stream)
    {
        var server = new FakeLlmServer
        {
            Responder = r => new FakeReply
            {
                Text = "answer-" + System.Text.RegularExpressions.Regex.Match(r.Body, @"question-(\d+)-").Groups[1].Value + "-",
                ChunkSize = 100,
                ChunkDelay = TimeSpan.FromMilliseconds(2),
                HeaderDelay = TimeSpan.FromMilliseconds(Random.Shared.Next(0, 20)),
            },
        };
        var (client, recorder) = Recording(server, kind);
        await Task.WhenAll(Enumerable.Range(0, 40).Select(i => Run(client, Ask($"question-{i}-") with { Purpose = $"{i}" }, stream)));

        Assert.Equal(40, recorder.Records.Count);
        foreach (var rec in recorder.Records)
        {
            Assert.Contains($"question-{rec.Purpose}-", rec.WireRequest, StringComparison.Ordinal);
            Assert.Contains($"answer-{rec.Purpose}-", rec.WireResponse, StringComparison.Ordinal);
            Assert.Equal(1, System.Text.RegularExpressions.Regex.Count(rec.WireResponse!, "answer-"));
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task The_last_attempt_is_kept(bool stream)
    {
        var server = new FakeLlmServer();
        server.RejectParam(LlmParam.Temperature);
        server.Enqueue(FakeReply.Fail(FakeErrorKind.Busy), FakeReply.Ok("fine"));
        var (client, recorder) = Recording(server, LlmProviderKind.OpenAiCompatible, e => e with { MaxRetries = 2 });
        await Run(client, Ask("q") with { Temperature = 0.5f }, stream);

        var rec = Assert.Single(recorder.Records);
        Assert.Equal(3, rec.Attempts);
        Assert.Equal(server.LastRequest.Body, rec.WireRequest);
        Assert.DoesNotContain("temperature", rec.WireRequest, StringComparison.Ordinal);
        Assert.DoesNotContain("error", rec.WireResponse, StringComparison.Ordinal);
    }

    // ------------------------------------------------------------------ failures

    [Theory]
    [MemberData(nameof(AllKindsBothWays))]
    public async Task A_refused_call_has_its_request_and_the_error_body(LlmProviderKind kind, bool stream)
    {
        const string body = """{"error":{"message":"no such thing","code":400}}""";
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Raw(400, body));
        var (client, recorder) = Recording(server, kind);
        await Assert.ThrowsAsync<LlmException>(() => Run(client, Ask("bad question"), stream));

        var rec = Assert.Single(recorder.Records);
        Assert.Equal(LlmCallStatus.Failed, rec.Status);
        Assert.Equal(server.LastRequest.Body, rec.WireRequest);
        Assert.Equal(body, rec.WireResponse);
    }

    [Theory]
    [MemberData(nameof(AllKindsBothWays))]
    public async Task A_timeout_has_the_request_alone(LlmProviderKind kind, bool stream)
    {
        var server = new FakeLlmServer();
        server.Enqueue(new FakeReply { Text = "late", HeaderDelay = TimeSpan.FromSeconds(30) });
        var (client, recorder) = Recording(server, kind, e => e with { Timeout = TimeSpan.FromMilliseconds(300) });
        var e = await Assert.ThrowsAsync<LlmException>(() => Run(client, Ask("slow question"), stream));

        Assert.Equal(LlmErrorKind.Timeout, e.Kind);
        var rec = Assert.Single(recorder.Records);
        Assert.Contains("slow question", rec.WireRequest, StringComparison.Ordinal);
        Assert.Null(rec.WireResponse);
    }

    [Fact]
    public async Task A_stalled_stream_has_what_came_before()
    {
        var server = new FakeLlmServer();
        server.Enqueue(new FakeReply { Text = "one two three four", StallAfterChunks = 3 });
        var (client, recorder) = Recording(server, LlmProviderKind.OpenAiCompatible);
        await Assert.ThrowsAsync<LlmException>(() => Run(client, Ask("q"), stream: true));
        Assert.Contains("one ", Assert.Single(recorder.Records).WireResponse, StringComparison.Ordinal);
    }

    // ------------------------------------------------------------------ what is left out

    [Theory]
    [MemberData(nameof(AllKindsBothWays))]
    public async Task Images_are_left_out(LlmProviderKind kind, bool stream)
    {
        var server = new FakeLlmServer();
        var (client, recorder) = Recording(server, kind);
        await Run(client, Ask("look at this", LlmImage.FromBytes(Jpeg), LlmImage.FromBytes(Jpeg)) with { Tools = [Tool] }, stream);

        var sent = server.LastRequest.Body;
        Assert.Equal(2, server.LastRequest.ImageCount); // the provider got them
        var rec = Assert.Single(recorder.Records);
        Assert.Equal(2, System.Text.RegularExpressions.Regex.Count(rec.WireRequest!, System.Text.RegularExpressions.Regex.Escape(BodyRecorder.ImageMarker)));
        Assert.Contains("look at this", rec.WireRequest, StringComparison.Ordinal);
        Assert.Contains("what to look for", rec.WireRequest, StringComparison.Ordinal);
        Assert.True(JsonNode.Parse(rec.WireRequest!) is JsonObject);
        // No piece of the image is left, and nothing but the images is gone.
        Assert.DoesNotContain("/9j", rec.WireRequest, StringComparison.Ordinal);
        Assert.InRange(rec.WireRequest!.Length, sent.Length - 2 * (4 * ((Jpeg.Length + 2) / 3) * 6 + 40), sent.Length - 2 * (Jpeg.Length - 30));
    }

    private static string Redact(string body, string? key = null) => WireRedactor.Redact(Encoding.UTF8.GetBytes(body), key);

    [Theory]
    // Changed.
    [InlineData("""{"a": "see data:image/png;base64,iVBO\/Rw0+= here", "b":1}""", """{"a": "see (image not recorded) here", "b":1}""")]
    [InlineData("""{"arguments":"{\"url\":\"data:audio/wav;base64,UklG\"}"}""", """{"arguments":"{\"url\":\"(image not recorded)\"}"}""")]
    [InlineData("""{"input_audio":{"data":"UklG","format":"wav"}}""", """{"input_audio":{"data":"(image not recorded)","format":"wav"}}""")]
    [InlineData("""{"message":{"audio":{"id":"x","data":"UklG"}}}""", """{"message":{"audio":{"id":"x","data":"(image not recorded)"}}}""")]
    [InlineData("""{"parts":[{"inlineData":{"mimeType":"image/png","data":"iVBO"}}]}""", """{"parts":[{"inlineData":{"mimeType":"image/png","data":"(image not recorded)"}}]}""")]
    [InlineData("""{"source":{"data":"iVBO","type":"base64"}}""", """{"source":{"data":"(image not recorded)","type":"base64"}}""")]
    [InlineData("""{"messages":[{"images":["iVBO","/9j/"]}]}""", """{"messages":[{"images":["(image not recorded)","(image not recorded)"]}]}""")]
    [InlineData("data: {\"inlineData\":{\"data\":\"iVBO\"}}\r\n\r\ndata: [DONE]\n\n", "data: {\"inlineData\":{\"data\":\"(image not recorded)\"}}\r\n\r\ndata: [DONE]\n\n")]
    [InlineData("{\"message\":{\"images\":[\"iVBO\"]}}\n{\"done\":true}\n", "{\"message\":{\"images\":[\"(image not recorded)\"]}}\n{\"done\":true}\n")]
    // Left alone: text, tool arguments, signatures, odd spacing and escapes.
    [InlineData("""{"source":{"type":"text","data":"plain words"}}""", null)]
    [InlineData("""{"messages":[{"tool_calls":[{"function":{"arguments":{"images":["cat.png"]}}}]}]}""", null)]
    [InlineData("""{"type":"redacted_thinking","data":"EmwKAhgB"}""", null)]
    [InlineData("""{ "text" : "the data: 5 \u00e9 \/ \ud83d\ude00" , "n":1.0e0 }""", null)]
    [InlineData("<html>502 Bad Gateway</html>", null)]
    public void Only_media_is_replaced(string body, string? expected) => Assert.Equal(expected ?? body, Redact(body));

    [Fact]
    public void A_cut_body_keeps_no_part_of_an_image()
    {
        var image = Convert.ToBase64String(Jpeg);
        var cut = Redact("{\"parts\":[{\"text\":\"hi\"},{\"inlineData\":{\"data\":\"" + image);
        Assert.Contains("hi", cut, StringComparison.Ordinal);
        Assert.DoesNotContain(image[..12], cut, StringComparison.Ordinal);
        Assert.DoesNotContain("/9j", Redact("data: {\"url\":\"data:image/jpeg;base64,/9j/4AAQ"), StringComparison.Ordinal);
    }

    [Fact]
    public async Task A_key_quoted_in_an_error_is_left_out()
    {
        const string key = "sk-0123456789abcdefghij";
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Raw(401, "{\"error\":{\"message\":\"Incorrect API key: " + key + "\"}}"));
        var (client, recorder) = Recording(server, LlmProviderKind.OpenAiCompatible, e => e with { ApiKey = key });
        await Assert.ThrowsAsync<LlmException>(() => Run(client, Ask("q"), false));
        var rec = Assert.Single(recorder.Records);
        Assert.Contains("Incorrect API key", rec.WireResponse, StringComparison.Ordinal);
        Assert.DoesNotContain(key, rec.WireRequest + rec.WireResponse, StringComparison.Ordinal);
    }

    // ------------------------------------------------------------------ off

    [Theory]
    [MemberData(nameof(AllKindsBothWays))]
    public async Task Nothing_is_recorded_when_bodies_are_off(LlmProviderKind kind, bool stream)
    {
        var server = new FakeLlmServer();
        var recorder = new ListRecorder();
        var client = TestClients.Create(server, kind, options: TestClients.Options(server, recorder));
        await Run(client, Ask("q"), stream);
        var rec = Assert.Single(recorder.Records);
        Assert.Null(rec.WireRequest);
        Assert.Null(rec.WireResponse);
    }

    [Theory]
    [InlineData(false, true, false)]
    [InlineData(true, false, false)] // nobody to give them to
    [InlineData(true, true, true)]
    public async Task Bodies_are_captured_only_when_somebody_gets_them(bool bodies, bool withRecorder, bool captured)
    {
        var probe = new ProbeProvider(bodies);
        var client = new LlmClient(probe, new AllmClientOptions { Recorder = withRecorder ? new ListRecorder() : null, ParamMemory = new(), QuotaGate = new() });
        await client.CompleteAsync(Ask("q"), Ct);
        Assert.Equal(captured, probe.ResponseWrapped);
        Assert.Equal(captured, probe.RequestBuffered);
    }

    /// <summary>A provider whose HTTP layer shows whether Allm touched the bodies.</summary>
    private sealed class ProbeProvider : ILlmProvider
    {
        private readonly HttpClient _http;
        private readonly Inner _inner = new();

        public ProbeProvider(bool bodies)
        {
            Endpoint = new LlmEndpoint { Kind = LlmProviderKind.OpenAiCompatible, Model = "m", RecordBodies = bodies };
            _http = AllmHttp.CreateClient(_inner, Name);
        }

        public bool ResponseWrapped { get; private set; }
        public bool RequestBuffered => _inner.RequestBuffered;

        public async Task<LlmResponse> CompleteAsync(LlmRequest request, string model, CancellationToken cancellationToken)
        {
            using var msg = new HttpRequestMessage(HttpMethod.Post, "http://probe/") { Content = new OnceContent() };
            using var resp = await _http.SendAsync(msg, HttpCompletionOption.ResponseHeadersRead, cancellationToken);
            ResponseWrapped = resp.Content is not StringContent;
            return new LlmResponse { Text = "ok" };
        }

        private sealed class Inner : HttpMessageHandler
        {
            public bool RequestBuffered { get; private set; }

            protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
            {
                RequestBuffered = ((OnceContent)request.Content!).Written;
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent("{}") });
            }
        }

        /// <summary>Tells whether it was written out before it was sent.</summary>
        private sealed class OnceContent : HttpContent
        {
            public bool Written { get; private set; }

            protected override Task SerializeToStreamAsync(Stream stream, TransportContext? context)
            {
                Written = true;
                return stream.WriteAsync("{}"u8.ToArray()).AsTask();
            }

            protected override bool TryComputeLength(out long length)
            {
                length = 2;
                return true;
            }
        }

        public LlmEndpoint Endpoint { get; }
        public string Name => "probe";
        public IReadOnlySet<LlmParam> SupportedParams => ProviderSupport.AllParams;
        public bool SupportsEmbeddings => false;
        public bool SupportsTranscription => false;
        public IAsyncEnumerable<LlmStreamChunk> StreamAsync(LlmRequest request, string model, CancellationToken cancellationToken) => throw new NotSupportedException();
        public Task<EmbeddingResponse> EmbedAsync(IReadOnlyList<string> inputs, string model, int? dimensions, CancellationToken cancellationToken) => throw new NotSupportedException();
        public Task<IReadOnlyList<LlmModelInfo>> ListModelsAsync(CancellationToken cancellationToken) => throw new NotSupportedException();
        public Task<TranscriptionResponse> TranscribeAsync(TranscriptionRequest request, string model, CancellationToken cancellationToken) => throw new NotSupportedException();
    }

    // ------------------------------------------------------------------ system fingerprint

    private static async Task<LlmResponse> Answer(LlmClient client, bool stream)
    {
        if (!stream) return await client.CompleteAsync(Ask("q"), Ct);
        LlmResponse? done = null;
        await foreach (var c in client.StreamAsync(Ask("q"), Ct)) done = c.Completed ?? done;
        return done!;
    }

    [Theory]
    [MemberData(nameof(OpenAiShaped))]
    public async Task The_system_fingerprint_is_passed_on(LlmProviderKind kind, bool stream)
    {
        var server = new FakeLlmServer();
        server.Enqueue(new FakeReply { Text = "hi", SystemFingerprint = "fp_44709d6fcb" }, FakeReply.Ok("hi"));
        var recorder = new ListRecorder();
        var client = TestClients.Create(server, kind, options: TestClients.Options(server, recorder));

        Assert.Equal("fp_44709d6fcb", (await Answer(client, stream)).SystemFingerprint);
        Assert.Null((await Answer(client, stream)).SystemFingerprint);
        Assert.Equal(["fp_44709d6fcb", null], recorder.Records.Select(r => r.SystemFingerprint));
    }

    [Theory]
    [InlineData(LlmProviderKind.OpenAiCompatible, 0)]
    [InlineData(LlmProviderKind.OpenAiCompatible, 1)]
    [InlineData(LlmProviderKind.OpenAiCompatible, 2)]
    [InlineData(LlmProviderKind.OpenAi, 0)]
    [InlineData(LlmProviderKind.OpenAi, 1)]
    [InlineData(LlmProviderKind.OpenAi, 2)]
    public async Task Any_chunk_may_carry_the_system_fingerprint(LlmProviderKind kind, int carrier)
    {
        string[] choices =
        [
            """[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]""",
            """[{"index":0,"delta":{},"finish_reason":"stop"}]""",
            "[]", // the usage chunk
        ];
        var sse = string.Concat(choices.Select((c, i) =>
            "data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"system_fingerprint\":"
            + (i == carrier ? "\"fp_x\"" : i == 1 ? "\"\"" : "null") + ",\"choices\":" + c + "}\n\n")) + "data: [DONE]\n\n";
        using var server = new FakeLlmServer();
        server.StartListener(); // the OpenAI SDK streams only from a body it can't seek in, as real ones are
        server.Enqueue(FakeReply.Raw(200, sse));
        var client = AllmFactory.Create(server.Endpoint(kind), new AllmClientOptions { ParamMemory = new(), QuotaGate = new() });
        Assert.Equal("fp_x", (await Answer(client, stream: true)).SystemFingerprint);
    }

    // ------------------------------------------------------------------ rate limits

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task A_repeated_429_with_retry_after_ends(bool stream) // LLM-005
    {
        var server = new FakeLlmServer { Default = FakeReply.Fail(FakeErrorKind.RateLimited, TimeSpan.FromSeconds(1)) };
        var waits = new List<TimeSpan>();
        var options = new AllmClientOptions
        {
            Handler = server, ParamMemory = new(), QuotaGate = new(),
            Delay = (d, _) =>
            {
                waits.Add(d);
                return waits.Count > 10 ? throw new InvalidOperationException("it would go on forever") : Task.CompletedTask;
            },
        };
        var client = TestClients.Create(server, LlmProviderKind.OpenAiCompatible, e => e with { MaxRateLimitRetries = 2 }, options);
        var e = await Assert.ThrowsAsync<LlmException>(() => Run(client, Ask("q"), stream));
        Assert.Equal(LlmErrorKind.RateLimited, e.Kind);
        Assert.Equal(3, server.CallCount);
        Assert.All(waits, w => Assert.Equal(TimeSpan.FromSeconds(1), w));
    }
}
