using System.Text.Json.Nodes;
using Allm.Http;
using Allm.Testing;
using Xunit;

namespace Allm.Providers.Tests;

public class OpenAiCompatibleWireTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private static LlmRequest Full() => new()
    {
        Messages = [LlmMessage.System("sys"), LlmMessage.User("hi")],
        Temperature = 0.3f,
        TopP = 0.9f,
        FrequencyPenalty = 0.4f,
        PresencePenalty = 0.2f,
        MaxTokens = 1234,
        Stop = ["END"],
        Seed = 7,
        ReasoningEffort = ReasoningEffort.Medium,
    };

    [Theory]
    [InlineData(LlmProviderKind.OpenAiCompatible)]
    [InlineData(LlmProviderKind.OpenRouter)]
    [InlineData(LlmProviderKind.GeminiOpenAi)]
    [InlineData(LlmProviderKind.OpenAi)]
    public async Task Every_sampling_parameter_is_sent(LlmProviderKind kind) // LLM-020
    {
        var server = new FakeLlmServer();
        var r = await TestClients.Create(server, kind).CompleteAsync(Full(), Ct);
        var q = server.LastRequest;
        Assert.Equal(0.3, q.Number(LlmParam.Temperature)!.Value, 3);
        Assert.Equal(0.9, q.Number(LlmParam.TopP)!.Value, 3);
        Assert.Equal(0.4, q.Number(LlmParam.FrequencyPenalty)!.Value, 3);
        Assert.Equal(0.2, q.Number(LlmParam.PresencePenalty)!.Value, 3);
        Assert.Equal(1234, q.Number(LlmParam.MaxTokens));
        Assert.Equal(7, q.Number(LlmParam.Seed));
        Assert.True(q.Has(LlmParam.Stop));
        Assert.True(q.Has(LlmParam.ReasoningEffort));
        Assert.Equal("Bearer test-key", q.Header("Authorization"));
        Assert.Empty(r.Notes);
    }

    [Fact]
    public async Task OpenRouter_reasoning_object_fallback_models_and_app_headers()
    {
        var server = new FakeLlmServer();
        var client = TestClients.Create(server, LlmProviderKind.OpenRouter, e => e with { FallbackModels = ["b/model"], AppTitle = "adnd", AppUrl = "https://example.test" });
        await client.CompleteAsync(Full() with { ReasoningEffort = ReasoningEffort.None }, Ct);
        var json = server.LastRequest.Json!;
        Assert.False(json["reasoning"]!["enabled"]!.GetValue<bool>());
        Assert.Null(json["reasoning_effort"]);
        Assert.Equal(["fake-model", "b/model"], json["models"]!.AsArray().Select(m => m!.GetValue<string>()));
        Assert.Equal("adnd", server.LastRequest.Header("X-Title"));
        Assert.Equal("https://example.test", server.LastRequest.Header("HTTP-Referer"));

        await client.CompleteAsync(Full() with { ReasoningEffort = ReasoningEffort.High }, Ct);
        Assert.Equal("high", server.LastRequest.Json!["reasoning"]!["effort"]!.GetValue<string>());
    }

    [Fact]
    public async Task Gemma_on_google_gets_no_reasoning_effort() // LLM-003
    {
        var server = new FakeLlmServer();
        await TestClients.Create(server, LlmProviderKind.GeminiOpenAi, e => e with { Model = "gemma-3-27b-it" }).CompleteAsync(Full(), Ct);
        Assert.False(server.LastRequest.Has(LlmParam.ReasoningEffort));
        await TestClients.Create(server, LlmProviderKind.GeminiOpenAi, e => e with { Model = "gemini-2.5-flash" }).CompleteAsync(Full(), Ct);
        Assert.Equal("medium", server.LastRequest.Json!["reasoning_effort"]!.GetValue<string>());
    }

    [Fact]
    public async Task Images_go_as_data_url_parts() // abook, DebtBot
    {
        var server = new FakeLlmServer();
        var png = new byte[] { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3 };
        await TestClients.Create(server, LlmProviderKind.OpenAiCompatible).CompleteAsync(new LlmRequest
        {
            Messages = [LlmMessage.User("What is on the page?", LlmImage.FromBytes(png), LlmImage.FromUrl(new Uri("https://example.test/a.jpg")))],
            Output = LlmOutputFormat.JsonSchema("page", Conformance.Schema),
        }, Ct);
        Assert.Equal(2, server.LastRequest.ImageCount);
        var parts = server.LastRequest.Json!["messages"]![0]!["content"]!.AsArray();
        Assert.Equal("text", parts[0]!["type"]!.GetValue<string>());
        Assert.StartsWith("data:image/png;base64,", parts[1]!["image_url"]!["url"]!.GetValue<string>(), StringComparison.Ordinal);
        Assert.Equal("json_schema", server.LastRequest.Json!["response_format"]!["type"]!.GetValue<string>());
    }

    [Fact]
    public async Task Tool_round_trip_echoes_calls_and_results()
    {
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Calls(new FakeToolCall(Quirks.ToolName, Quirks.ToolArgs)), FakeReply.Ok("sunny"));
        var client = TestClients.Create(server, LlmProviderKind.OpenAiCompatible);
        var req = new LlmRequest { Messages = [LlmMessage.User("weather?")], Tools = [Conformance.Tool], ToolChoice = LlmToolChoice.Named(Quirks.ToolName) };
        var first = await client.CompleteAsync(req, Ct);
        var call = Assert.Single(first.ToolCalls);
        Assert.Equal("weather", call.Arguments!.Value.GetProperty("query").GetString());
        Assert.Equal(LlmFinishReason.ToolCalls, first.FinishReason);
        Assert.Equal(Quirks.ToolName, server.LastRequest.Json!["tool_choice"]!["function"]!["name"]!.GetValue<string>());

        var second = await client.CompleteAsync(req with
        {
            ToolChoice = null,
            Messages = [.. req.Messages, first.ToAssistantMessage(), LlmMessage.ToolResult(call.Id, call.Name, "sunny")],
        }, Ct);
        Assert.Equal("sunny", second.Text);
        var msgs = server.LastRequest.Json!["messages"]!.AsArray();
        Assert.Equal(call.Id, msgs[1]!["tool_calls"]![0]!["id"]!.GetValue<string>());
        Assert.Equal(call.Id, msgs[2]!["tool_call_id"]!.GetValue<string>());
    }

    [Fact]
    public async Task Streamed_tool_call_arguments_are_joined()
    {
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Calls(new FakeToolCall(Quirks.ToolName, Quirks.ToolArgs)) with { ChunkSize = 3 });
        var r = await TestClients.Create(server, LlmProviderKind.OpenAiCompatible)
            .StreamToEndAsync(new LlmRequest { Messages = [LlmMessage.User("q")], Tools = [Conformance.Tool] }, cancellationToken: Ct);
        Assert.Equal("weather", Assert.Single(r.ToolCalls).Arguments!.Value.GetProperty("query").GetString());
    }

    [Theory]
    [InlineData(LlmProviderKind.OpenAiCompatible, "/v1/chat/completions", "/v1/")]
    [InlineData(LlmProviderKind.OpenAiCompatible, "/proxy/v1/Chat/Completions/", "/proxy/v1/")]
    [InlineData(LlmProviderKind.OpenRouter, "/api/v1/chat/completions", "/api/v1/")]
    [InlineData(LlmProviderKind.OpenAiCompatible, "/v1", "/v1/")]
    public async Task A_pasted_chat_completions_address_is_trimmed(LlmProviderKind kind, string pasted, string root)
    {
        var server = new FakeLlmServer();
        var client = TestClients.Create(server, kind, e => e with { BaseUrl = new Uri(FakeLlmServer.BaseHost + pasted) });
        await client.CompleteAsync(null, "q", Ct);
        Assert.Equal(root + "chat/completions", server.LastRequest.Path);
        await client.ListModelsAsync(Ct);
        Assert.Equal(root + "models", server.LastRequest.Path);
    }

    [Fact]
    public async Task Extra_body_is_merged()
    {
        var server = new FakeLlmServer();
        await TestClients.Create(server, LlmProviderKind.OpenAiCompatible).CompleteAsync(new LlmRequest
        {
            Messages = [LlmMessage.User("q")],
            ExtraBody = new JsonObject { ["top_k"] = 40, ["min_p"] = 0.05 },
        }, Ct);
        Assert.Equal(40, server.LastRequest.Json!["top_k"]!.GetValue<int>());
    }

    [Fact]
    public async Task Embeddings_batch_in_order_with_prefixes()
    {
        var server = new FakeLlmServer();
        var client = TestClients.Create(server, LlmProviderKind.OpenAiCompatible);
        var inputs = Enumerable.Range(1, 7).Select(i => new string('x', i)).ToList();
        var r = await client.EmbedAsync(new EmbeddingRequest { Inputs = inputs, Model = "nomic-embed-text", Role = EmbeddingRole.Query, BatchSize = 3 }, Ct);
        Assert.Equal(3, server.CallCount);
        Assert.Equal(7, r.Vectors.Count);
        for (var i = 0; i < 7; i++) Assert.Equal(FakeVectors.For("search_query: " + inputs[i])[0], r.Vectors[i][0]);
        Assert.NotNull(r.Usage);
    }

    [Fact]
    public async Task Blank_embedding_model_is_a_configuration_error()
    {
        var server = new FakeLlmServer();
        var e = await Assert.ThrowsAsync<LlmException>(() => TestClients.Create(server, LlmProviderKind.OpenAiCompatible, e => e with { Model = " " })
            .EmbedAsync(new EmbeddingRequest { Inputs = ["a"] }, Ct));
        Assert.Equal(LlmErrorKind.Configuration, e.Kind);
        Assert.Equal(0, server.CallCount);
    }

    [Fact]
    public async Task Models_and_transcription()
    {
        var server = new FakeLlmServer();
        server.Enqueue(new FakeReply { Models = ["a", "b"] }, new FakeReply { Transcript = "hello there" });
        var client = TestClients.Create(server, LlmProviderKind.OpenAiCompatible);
        Assert.Equal(["a", "b"], (await client.ListModelsAsync(Ct)).Select(m => m.Id));
        var t = await client.TranscribeAsync(new TranscriptionRequest { Audio = new byte[] { 1, 2, 3 }, FileName = "a.ogg", Model = "whisper-1", Language = "en" }, Ct);
        Assert.Equal("hello there", t.Text);
        Assert.Equal("whisper-1", server.LastRequest.Form["model"]);
        Assert.Equal("en", server.LastRequest.Form["language"]);
    }
}

public class PipelineTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    [Fact]
    public async Task Refused_parameter_is_remembered_per_endpoint_and_model() // LLM-004
    {
        var server = new FakeLlmServer().RejectParam(LlmParam.Temperature);
        var client = TestClients.Create(server, LlmProviderKind.OpenAiCompatible);
        var req = new LlmRequest { Messages = [LlmMessage.User("q")], Temperature = 0.2f };
        var first = await client.CompleteAsync(req, Ct);
        Assert.Equal(2, server.CallCount);
        Assert.Contains(first.Notes, n => n.Contains("Temperature", StringComparison.Ordinal));
        var second = await client.CompleteAsync(req, Ct);
        Assert.Equal(3, server.CallCount);
        Assert.False(server.LastRequest.Has(LlmParam.Temperature));
        Assert.Contains(second.Notes, n => n.Contains("refused earlier", StringComparison.Ordinal));
    }

    [Fact]
    public async Task Json_schema_degrades_to_json_mode_then_text()
    {
        var server = new FakeLlmServer().RejectParam(LlmParam.JsonSchema).RejectParam(LlmParam.JsonMode);
        var r = await TestClients.Create(server, LlmProviderKind.OpenAiCompatible).CompleteAsync(new LlmRequest
        {
            Messages = [LlmMessage.User("q")],
            Output = LlmOutputFormat.JsonSchema("p", Conformance.Schema),
        }, Ct);
        Assert.Equal(3, server.CallCount);
        Assert.Null(server.LastRequest.Json!["response_format"]);
        Assert.Equal(2, r.Notes.Count(n => n.Contains("dropped", StringComparison.Ordinal)));
    }

    [Fact]
    public async Task Spent_quota_closes_the_gate_without_more_calls() // LLM-005
    {
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Fail(FakeErrorKind.QuotaPerDay));
        var client = TestClients.Create(server, LlmProviderKind.GeminiOpenAi);
        var e1 = await Assert.ThrowsAsync<LlmException>(() => client.CompleteAsync(null, "q", Ct));
        Assert.Equal(LlmErrorKind.QuotaExhausted, e1.Kind);
        var e2 = await Assert.ThrowsAsync<LlmException>(() => client.CompleteAsync(null, "q", Ct));
        Assert.Equal(LlmErrorKind.QuotaExhausted, e2.Kind);
        Assert.Equal(1, server.CallCount);
    }

    [Theory]
    [InlineData(QuotaScope.Model)]
    [InlineData(QuotaScope.Endpoint)]
    public async Task Spent_quota_blocks_only_the_key_that_spent_it(QuotaScope scope) // LLM-005, many users in one app
    {
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Fail(FakeErrorKind.QuotaPerDay), FakeReply.Ok("for bob"));
        var options = new AllmClientOptions { Handler = server, ParamMemory = new(), QuotaGate = new() { Scope = scope } };
        LlmClient As(string key) => TestClients.Create(server, LlmProviderKind.Gemini, e => e with { ApiKey = key }, options);
        await Assert.ThrowsAsync<LlmException>(() => As("alice-secret").CompleteAsync(null, "q", Ct));
        Assert.Equal("for bob", (await As("bob-secret").CompleteAsync(null, "q", Ct)).Text);
        // A new client with the same key is still blocked, and the key is not in what it says.
        var e = await Assert.ThrowsAsync<LlmException>(() => As("alice-secret").CompleteAsync(null, "q", Ct));
        Assert.Equal(LlmErrorKind.QuotaExhausted, e.Kind);
        Assert.DoesNotContain("alice-secret", e.ToString(), StringComparison.Ordinal);
        Assert.Equal(2, server.CallCount);
    }

    public static TheoryData<LlmProviderKind, string> StreamTails()
    {
        var data = new TheoryData<LlmProviderKind, string>();
        foreach (var kind in Enum.GetValues<LlmProviderKind>())
            foreach (var text in new[] { "It is 1 <", "It ends in <th", "Cut at </thin", "<think>a plan cut at </th" })
                data.Add(kind, text);
        return data;
    }

    [Theory]
    [MemberData(nameof(StreamTails))]
    public async Task Stream_deltas_carry_the_whole_text_when_it_ends_like_a_tag(LlmProviderKind kind, string text) // LLM-015
    {
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Ok(text));
        string shown = "", thought = "";
        var done = await TestClients.Create(server, kind).StreamToEndAsync(LlmRequest.From(null, "q"), t => shown += t, r => thought += r, Ct);
        Assert.Equal(done.Text, shown);
        Assert.Equal(done.Reasoning ?? "", thought);
        Assert.Equal(text.Replace("<think>", "", StringComparison.Ordinal), shown + thought);
    }

    [Fact]
    public async Task Rate_limit_and_busy_budgets_are_separate()
    {
        var server = new FakeLlmServer();
        server.Enqueue(
            FakeReply.Fail(FakeErrorKind.RateLimited, TimeSpan.FromMilliseconds(1)),
            FakeReply.Fail(FakeErrorKind.Busy),
            FakeReply.Fail(FakeErrorKind.RateLimited, TimeSpan.FromMilliseconds(1)),
            FakeReply.Fail(FakeErrorKind.Busy),
            FakeReply.Ok("ok"));
        var r = await TestClients.Create(server, LlmProviderKind.OpenAiCompatible).CompleteAsync(null, "q", Ct);
        Assert.Equal("ok", r.Text);
        Assert.Equal(5, server.CallCount);
    }

    [Fact]
    public async Task Retry_after_beyond_the_cap_fails_at_once()
    {
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Fail(FakeErrorKind.RateLimited, TimeSpan.FromMinutes(5)));
        var e = await Assert.ThrowsAsync<LlmException>(() => TestClients.Create(server, LlmProviderKind.OpenAiCompatible).CompleteAsync(null, "q", Ct));
        Assert.Equal(LlmErrorKind.RateLimited, e.Kind);
        Assert.Equal(1, server.CallCount);
    }

    [Fact]
    public async Task Slow_answer_is_a_timeout_and_is_retried()
    {
        var server = new FakeLlmServer();
        server.Enqueue(new FakeReply { Text = "late", HeaderDelay = TimeSpan.FromSeconds(30) }, FakeReply.Ok("ok"));
        var client = TestClients.Create(server, LlmProviderKind.OpenAiCompatible, e => e with { Timeout = TimeSpan.FromMilliseconds(200) });
        var r = await client.CompleteAsync(null, "q", Ct);
        Assert.Equal("ok", r.Text);
        Assert.Equal(2, server.CallCount);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task RetryTimeouts_false_fails_on_the_first_timeout(bool retry, bool stream)
    {
        var server = new FakeLlmServer { Default = new FakeReply { Text = "late", HeaderDelay = TimeSpan.FromSeconds(30) } };
        var client = TestClients.Create(server, LlmProviderKind.OpenAiCompatible, e => e with { Timeout = TimeSpan.FromMilliseconds(150), RetryTimeouts = retry });
        var req = LlmRequest.From(null, "q");
        var e = await Assert.ThrowsAsync<LlmException>(() => stream ? client.StreamToEndAsync(req, cancellationToken: Ct) : client.CompleteAsync(req, Ct));
        Assert.Equal(LlmErrorKind.Timeout, e.Kind);
        Assert.Equal(retry ? 3 : 1, server.CallCount);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task RetryTimeouts_false_still_retries_the_rest(bool stream)
    {
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Fail(FakeErrorKind.Busy), FakeReply.Fail(FakeErrorKind.ServerError), FakeReply.Ok("ok"));
        var client = TestClients.Create(server, LlmProviderKind.OpenAiCompatible, e => e with { RetryTimeouts = false });
        var req = LlmRequest.From(null, "q");
        Assert.Equal("ok", (stream ? await client.StreamToEndAsync(req, cancellationToken: Ct) : await client.CompleteAsync(req, Ct)).Text);
        Assert.Equal(3, server.CallCount);
    }

    [Fact]
    public async Task User_cancel_is_not_retried_and_is_recorded_as_cancelled() // LLM-018
    {
        var server = new FakeLlmServer();
        server.Enqueue(new FakeReply { Text = "late", HeaderDelay = TimeSpan.FromSeconds(30) });
        var recorder = new ListRecorder();
        var client = TestClients.Create(server, LlmProviderKind.OpenAiCompatible, options: TestClients.Options(server, recorder));
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(Ct);
        cts.CancelAfter(100);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => client.CompleteAsync(null, "q", cts.Token));
        Assert.Equal(1, server.CallCount);
        Assert.Equal(LlmCallStatus.Cancelled, Assert.Single(recorder.Records).Status);
    }

    [Fact]
    public async Task Long_stream_with_steady_chunks_outlives_the_idle_timeout() // LLM-001
    {
        var server = new FakeLlmServer();
        server.Enqueue(new FakeReply { Text = new string('a', 60), ChunkSize = 2, ChunkDelay = TimeSpan.FromMilliseconds(30) });
        // 30 chunks x 30 ms = ~900 ms total, longer than the 400 ms idle timeout but never idle that long.
        var r = await TestClients.Create(server, LlmProviderKind.OpenAiCompatible).StreamToEndAsync(LlmRequest.From(null, "q"), cancellationToken: Ct);
        Assert.Equal(60, r.Text.Length);
    }

    [Fact]
    public async Task Recorder_gets_every_call_without_bodies_by_default() // LLM-024, LLM-025
    {
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Ok("fine"), FakeReply.Fail(FakeErrorKind.Unauthorized));
        var recorder = new ListRecorder();
        var client = TestClients.Create(server, LlmProviderKind.OpenAiCompatible, options: TestClients.Options(server, recorder));
        await client.CompleteAsync(new LlmRequest { Messages = [LlmMessage.User("secret prompt")], Purpose = "scene" }, Ct);
        await Assert.ThrowsAsync<LlmException>(() => client.CompleteAsync(null, "q", Ct));
        Assert.Equal(2, recorder.Records.Count);
        var ok = recorder.Records[0];
        Assert.Equal(LlmCallStatus.Ok, ok.Status);
        Assert.Equal("scene", ok.Purpose);
        Assert.Null(ok.RequestBody);
        Assert.NotNull(ok.Usage);
        var failed = recorder.Records[1];
        Assert.Equal(LlmCallStatus.Failed, failed.Status);
        Assert.Equal(LlmErrorKind.Auth, failed.ErrorKind);
        Assert.Equal(401, failed.HttpStatus);
    }

    [Fact]
    public async Task Bodies_are_recorded_when_opted_in_with_images_left_out() // D9
    {
        var server = new FakeLlmServer();
        var recorder = new ListRecorder();
        var client = TestClients.Create(server, LlmProviderKind.OpenAiCompatible, e => e with { RecordBodies = true }, TestClients.Options(server, recorder));
        await client.CompleteAsync(new LlmRequest { Messages = [LlmMessage.User("look", LlmImage.FromBytes(new byte[] { 0xFF, 0xD8, 0xFF, 1 }))] }, Ct);
        var rec = Assert.Single(recorder.Records);
        Assert.Contains("look", rec.RequestBody, StringComparison.Ordinal);
        Assert.Contains(BodyRecorder.ImageMarker, rec.RequestBody, StringComparison.Ordinal);
        Assert.DoesNotContain("/9j", rec.RequestBody, StringComparison.Ordinal);
        Assert.DoesNotContain("test-key", rec.RequestBody, StringComparison.Ordinal);
        Assert.NotNull(rec.ResponseBody);
    }

    [Fact]
    public async Task Recorder_failure_never_fails_the_call()
    {
        var server = new FakeLlmServer();
        Exception? seen = null;
        var options = new AllmClientOptions { Handler = server, Recorder = new ThrowingRecorder(), OnRecorderError = e => seen = e, ParamMemory = new(), QuotaGate = new() };
        var r = await TestClients.Create(server, LlmProviderKind.OpenAiCompatible, options: options).CompleteAsync(null, "q", Ct);
        Assert.NotNull(r);
        Assert.NotNull(seen);
    }

    [Fact]
    public async Task Budget_can_refuse_before_the_call_and_is_charged_after()
    {
        var server = new FakeLlmServer();
        var budget = new TestBudget { Limit = 1 };
        var client = TestClients.Create(server, LlmProviderKind.OpenAiCompatible, options: TestClients.Options(server, budget: budget));
        await client.CompleteAsync(null, "q", Ct);
        Assert.True(budget.Charged > 0);
        var e = await Assert.ThrowsAsync<LlmException>(() => client.CompleteAsync(null, "q", Ct));
        Assert.Equal(LlmErrorKind.BudgetExceeded, e.Kind);
        Assert.Equal(1, server.CallCount);
    }

    [Fact]
    public async Task Missing_usage_is_estimated_and_marked()
    {
        var server = new FakeLlmServer();
        server.Enqueue(new FakeReply { Text = "an answer", Quirks = FakeQuirk.NoUsage });
        var r = await TestClients.Create(server, LlmProviderKind.OpenAiCompatible).CompleteAsync(null, "question", Ct);
        Assert.True(r.Usage!.Estimated);
        Assert.True(r.Usage.OutputTokens > 0);
    }

    private sealed class ThrowingRecorder : ILlmCallRecorder
    {
        public ValueTask RecordAsync(LlmCallRecord record, CancellationToken cancellationToken = default) => throw new InvalidOperationException("db down");
    }

    private sealed class TestBudget : ILlmBudget
    {
        public int Limit { get; init; }
        public int Calls { get; private set; }
        public int Charged { get; private set; }

        public ValueTask CheckAsync(LlmBudgetContext context, CancellationToken cancellationToken = default) =>
            Calls >= Limit ? throw new LlmException(LlmErrorKind.BudgetExceeded, "budget spent") : ValueTask.CompletedTask;

        public ValueTask ChargeAsync(LlmBudgetContext context, LlmUsage usage, CancellationToken cancellationToken = default)
        {
            Calls++;
            Charged += (usage.InputTokens ?? 0) + (usage.OutputTokens ?? 0);
            return ValueTask.CompletedTask;
        }
    }
}
