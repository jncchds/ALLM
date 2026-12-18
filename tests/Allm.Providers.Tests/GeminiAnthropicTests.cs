using System.Text.Json;
using System.Text.Json.Nodes;
using Allm.Anthropic;
using Allm.Gemini;
using Allm.Testing;
using Xunit;

namespace Allm.Providers.Tests;

/// <summary>Wire checks for the Gemini and Anthropic providers.</summary>
public class GeminiAnthropicTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;
    private static readonly byte[] Png = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3];

    // ---------------- Gemini

    [Fact]
    public async Task Gemini_sends_every_parameter_and_adds_the_thinking_budget_to_the_cap()
    {
        var server = new FakeLlmServer();
        var r = await TestClients.Create(server, LlmProviderKind.Gemini, e => e with { Model = "gemini-2.5-flash" }).CompleteAsync(SdkProviderTests.Full(), Ct);
        var q = server.LastRequest;
        Assert.Equal("/v1beta/models/gemini-2.5-flash:generateContent", q.Path);
        Assert.Equal("test-key", q.Header("x-goog-api-key"));
        Assert.Equal(0.3, q.Number(LlmParam.Temperature)!.Value, 3);
        Assert.Equal(0.9, q.Number(LlmParam.TopP)!.Value, 3);
        Assert.Equal(0.4, q.Number(LlmParam.FrequencyPenalty)!.Value, 3);
        Assert.Equal(0.2, q.Number(LlmParam.PresencePenalty)!.Value, 3);
        Assert.Equal(7, q.Number(LlmParam.Seed));
        Assert.True(q.Has(LlmParam.Stop));
        Assert.Equal(8192, q.Param(LlmParam.ReasoningEffort)!["thinkingBudget"]!.GetValue<int>());
        Assert.Equal(1234 + 8192, q.Number(LlmParam.MaxTokens));
        Assert.Equal("sys", q.Json!["systemInstruction"]!["parts"]![0]!["text"]!.GetValue<string>());
        Assert.Empty(r.Notes);
    }

    [Fact]
    public async Task Gemma_on_Google_gets_no_thinking_config()
    {
        var server = new FakeLlmServer();
        var r = await TestClients.Create(server, LlmProviderKind.Gemini, e => e with { Model = "gemma-4-31b-it" }).CompleteAsync(SdkProviderTests.Full(), Ct);
        Assert.False(server.LastRequest.Has(LlmParam.ReasoningEffort));
        Assert.Contains(r.Notes, n => n.Contains("ReasoningEffort", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("gemini-2.5-flash", true)]
    [InlineData("gemini-3-pro-preview", true)]
    [InlineData("gemini-flash-latest", true)]
    [InlineData("gemini-2.0-flash", false)]
    [InlineData("gemini-1.5-pro", false)]
    [InlineData("gemma-4-31b-it", false)]
    public async Task Gemini_without_an_effort_asks_for_thoughts_and_leaves_the_budget_alone(string model, bool asks)
    {
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.WithReasoning("hi", "a thought"));
        var r = await TestClients.Create(server, LlmProviderKind.Gemini, e => e with { Model = model })
            .CompleteAsync(LlmRequest.From(null, "q") with { MaxTokens = 500 }, Ct);
        var thinking = server.LastRequest.Param(LlmParam.ReasoningEffort);
        if (asks) Assert.Equal("{\"includeThoughts\":true}", thinking!.ToJsonString());
        else Assert.Null(thinking);
        Assert.Equal(500, server.LastRequest.Number(LlmParam.MaxTokens));
        Assert.Empty(r.Notes);
    }

    [Theory]
    [InlineData(false, "Invalid JSON payload received. Unknown name \"thinkingConfig\": Cannot find field.")]
    [InlineData(true, "Invalid JSON payload received. Unknown name \"thinkingConfig\": Cannot find field.")]
    [InlineData(false, "Thinking_config.include_thoughts is only enabled when thinking is enabled.")]
    [InlineData(true, "Thinking_config.include_thoughts is only enabled when thinking is enabled.")]
    public async Task Gemini_refusing_thoughts_still_answers_and_is_remembered(bool stream, string message)
    {
        var server = new FakeLlmServer().When(q => q.Json?["generationConfig"]?["thinkingConfig"] is { } t && t["thinkingBudget"] is null
            ? new FakeReply { Error = FakeErrorKind.BadRequest, ErrorMessage = message } : null);
        var client = TestClients.Create(server, LlmProviderKind.Gemini, e => e with { Model = "gemini-2.5-flash-lite" });
        var req = LlmRequest.From("sys", "q");
        Task<LlmResponse> Ask(LlmRequest x) => stream ? client.StreamToEndAsync(x, cancellationToken: Ct) : client.CompleteAsync(x, Ct);

        var first = await Ask(req);
        Assert.Equal("Hello from the fake.", first.Text);
        Assert.Contains(first.Notes, n => n.Contains("dropped", StringComparison.Ordinal));
        Assert.Equal(2, server.CallCount);
        await Ask(req);
        Assert.Equal(3, server.CallCount);
        // Only the unasked-for thoughts were refused: an effort the caller sets is still sent.
        await Ask(req with { ReasoningEffort = ReasoningEffort.Low });
        Assert.Equal(4, server.CallCount);
        Assert.Equal(1024, server.LastRequest.Param(LlmParam.ReasoningEffort)!["thinkingBudget"]!.GetValue<int>());
    }

    [Fact]
    public async Task Gemini_refusing_an_effort_is_resent_once_without_any_thinking_config()
    {
        var server = new FakeLlmServer().RejectParam(LlmParam.ReasoningEffort);
        await TestClients.Create(server, LlmProviderKind.Gemini, e => e with { Model = "gemini-2.5-flash" }).CompleteAsync(SdkProviderTests.Full(), Ct);
        Assert.Equal(2, server.CallCount);
        Assert.False(server.LastRequest.Has(LlmParam.ReasoningEffort));
    }

    [Fact]
    public async Task Gemini_IncludeReasoning_false_asks_for_no_thoughts()
    {
        var server = new FakeLlmServer();
        var client = TestClients.Create(server, LlmProviderKind.Gemini, e => e with { Model = "gemini-2.5-flash" });
        var req = LlmRequest.From(null, "q") with { IncludeReasoning = false };
        await client.CompleteAsync(req, Ct);
        Assert.Null(server.LastRequest.Param(LlmParam.ReasoningEffort));
        await client.CompleteAsync(req with { ReasoningEffort = ReasoningEffort.Low }, Ct);
        Assert.False(server.LastRequest.Param(LlmParam.ReasoningEffort)!["includeThoughts"]!.GetValue<bool>());
    }

    [Fact]
    public async Task Gemini_other_400_is_not_taken_for_refused_thoughts()
    {
        var server = new FakeLlmServer { Default = new FakeReply { Error = FakeErrorKind.BadRequest, ErrorMessage = "Function call is missing a thought_signature in functionCall parts." } };
        var e = await Assert.ThrowsAsync<LlmException>(() => TestClients.Create(server, LlmProviderKind.Gemini, e => e with { Model = "gemini-3-pro" }).CompleteAsync(null, "q", Ct));
        Assert.Equal(LlmErrorKind.BadRequest, e.Kind);
        Assert.Equal(1, server.CallCount);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Gemini_system_only_request_goes_as_the_user_turn(bool stream)
    {
        var server = new FakeLlmServer();
        var client = TestClients.Create(server, LlmProviderKind.Gemini);
        var req = new LlmRequest { Messages = [LlmMessage.System("one"), LlmMessage.System("two")] };
        var r = stream ? await client.StreamToEndAsync(req, cancellationToken: Ct) : await client.CompleteAsync(req, Ct);
        var turn = Assert.Single(server.LastRequest.Messages!)!;
        Assert.Equal("user", turn["role"]!.GetValue<string>());
        Assert.Equal("one\n\ntwo", turn["parts"]![0]!["text"]!.GetValue<string>());
        Assert.Null(server.LastRequest.Json!["systemInstruction"]);
        Assert.Contains(r.Notes, n => n.Contains("user turn", StringComparison.Ordinal));
    }

    [Fact]
    public async Task Gemini_images_schema_and_named_nested_tool()
    {
        var server = new FakeLlmServer();
        var nested = LlmToolDefinition.Create("assert", "x", "{\"type\":\"object\",\"properties\":{\"subject\":{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"string\"}}}}}");
        await TestClients.Create(server, LlmProviderKind.Gemini).CompleteAsync(new LlmRequest
        {
            Messages = [LlmMessage.User("read", LlmImage.FromBytes(Png))],
            Output = LlmOutputFormat.JsonSchema("p", Conformance.Schema),
            Tools = [nested],
            ToolChoice = LlmToolChoice.Named("assert"),
        }, Ct);
        var j = server.LastRequest.Json!;
        Assert.Equal(1, server.LastRequest.ImageCount);
        Assert.Equal(Convert.ToBase64String(Png), j["contents"]![0]!["parts"]![0]!["inlineData"]!["data"]!.GetValue<string>());
        Assert.Equal("object", j["generationConfig"]!["responseJsonSchema"]!["type"]!.GetValue<string>());
        Assert.Equal("object", j["tools"]![0]!["functionDeclarations"]![0]!["parametersJsonSchema"]!["properties"]!["subject"]!["type"]!.GetValue<string>());
        Assert.Equal("ANY", j["toolConfig"]!["functionCallingConfig"]!["mode"]!.GetValue<string>());
        Assert.Equal("assert", j["toolConfig"]!["functionCallingConfig"]!["allowedFunctionNames"]![0]!.GetValue<string>());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Gemini_tool_round_trip_returns_the_thought_signature(bool stream)
    {
        var sig = Convert.ToBase64String([1, 2, 3, 250]);
        var body = """{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"lookup","args":{"query":"weather"}},"thoughtSignature":"SIG"},{"functionCall":{"name":"lookup","args":{"query":"news"}}}]},"finishReason":"STOP"}]}""".Replace("SIG", sig, StringComparison.Ordinal);
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Raw(200, stream ? $"data: {body}\n\n" : body), FakeReply.Ok("sunny"));
        var client = TestClients.Create(server, LlmProviderKind.Gemini);
        var req = new LlmRequest { Messages = [LlmMessage.User("weather?")], Tools = [Conformance.Tool] };
        var first = stream ? await client.StreamToEndAsync(req, cancellationToken: Ct) : await client.CompleteAsync(req, Ct);
        Assert.Equal(LlmFinishReason.ToolCalls, first.FinishReason);
        Assert.Equal(2, first.ToolCalls.Count);
        var second = await client.CompleteAsync(req with
        {
            Messages = [.. req.Messages, first.ToAssistantMessage(), .. first.ToolCalls.Select(c => LlmMessage.ToolResult(c.Id, c.Name, "ok"))],
        }, Ct);
        Assert.Equal("sunny", second.Text);
        var contents = server.LastRequest.Json!["contents"]!.AsArray();
        Assert.Equal(3, contents.Count);
        Assert.Equal(sig, contents[1]!["parts"]![0]!["thoughtSignature"]!.GetValue<string>());
        Assert.Null(contents[1]!["parts"]![1]!["thoughtSignature"]);
        Assert.Equal(2, contents[2]!["parts"]!.AsArray().Count);
        Assert.Equal("ok", contents[2]!["parts"]![0]!["functionResponse"]!["response"]!["result"]!.GetValue<string>());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Gemini_blocked_prompt_is_Filtered(bool stream)
    {
        var server = new FakeLlmServer();
        server.Enqueue(new FakeReply { Blocked = true });
        var client = TestClients.Create(server, LlmProviderKind.Gemini);
        var req = LlmRequest.From(null, "x");
        var e = await Assert.ThrowsAsync<LlmException>(() => stream ? client.StreamToEndAsync(req, cancellationToken: Ct) : client.CompleteAsync(req, Ct));
        Assert.Equal(LlmErrorKind.Filtered, e.Kind);
    }

    [Fact]
    public async Task Gemini_embeddings_and_models()
    {
        var server = new FakeLlmServer();
        var client = TestClients.Create(server, LlmProviderKind.Gemini, e => e with { Model = "gemini-embedding-001" });
        var r = await client.EmbedAsync(new EmbeddingRequest { Inputs = ["a", "bb"], Dimensions = 768 }, Ct);
        Assert.Equal(2, r.Vectors.Count);
        Assert.Equal(FakeVectors.For("bb"), r.Vectors[1]);
        server.Enqueue(new FakeReply { Models = ["gemini-x", "gemma-y"] });
        var models = await client.ListModelsAsync(Ct);
        Assert.Equal(["gemini-x", "gemma-y"], models.Select(m => m.Id));
        Assert.Equal(1048576, models[0].ContextLength);
    }

    [Theory]
    [InlineData("https://generativelanguage.googleapis.com/v1beta/openai/", "https://generativelanguage.googleapis.com", "v1beta")]
    [InlineData("https://generativelanguage.googleapis.com", "https://generativelanguage.googleapis.com", "v1beta")]
    [InlineData("http://proxy/google/v1", "http://proxy/google", "v1")]
    public void Gemini_address_forms(string url, string root, string version) =>
        Assert.Equal((root, version), GeminiProvider.SplitUrl(new Uri(url)));

    // ---------------- Anthropic

    [Fact]
    public async Task Anthropic_sends_what_the_API_has_and_notes_the_rest()
    {
        var server = new FakeLlmServer();
        var r = await TestClients.Create(server, LlmProviderKind.Anthropic, e => e with { Model = "claude-opus-5-5" }).CompleteAsync(SdkProviderTests.Full(), Ct);
        var q = server.LastRequest;
        Assert.Equal("/v1/messages", q.Path);
        Assert.Equal("Bearer test-key", q.Header("authorization"));
        Assert.Equal("2026-10-21", q.Header("anthropic-version"));
        Assert.Equal(1234, q.Number(LlmParam.MaxTokens));
        Assert.True(q.Has(LlmParam.Stop));
        Assert.Equal("adaptive", q.Json!["thinking"]!["type"]!.GetValue<string>());
        Assert.Equal("medium", q.Json!["output_config"]!["effort"]!.GetValue<string>());
        Assert.Equal("sys", q.Json!["system"]!.GetValue<string>());
        Assert.Single(q.Messages!);
        foreach (var p in new[] { LlmParam.Temperature, LlmParam.TopP })
        {
            Assert.False(q.Has(p));
            Assert.Contains(r.Notes, n => n.StartsWith(p + " not sent", StringComparison.Ordinal));
        }
    }

    [Theory]
    [InlineData("claude-haiku-4-5", true)]
    [InlineData("claude-haiku-4-5-20251001", true)]
    [InlineData("claude-opus-4-1", true)]
    [InlineData("claude-sonnet-4-20250514", true)]
    [InlineData("claude-3-5-haiku-latest", true)]
    [InlineData("claude-opus-4-6", false)]
    [InlineData("claude-opus-4-8", false)]
    [InlineData("claude-haiku-5-5", false)]
    [InlineData("claude-opus-5-5", false)]
    [InlineData("claude-fable-5-2", false)]
    public async Task Anthropic_thinking_form_follows_the_model(string model, bool budget)
    {
        Assert.Equal(budget, AnthropicProvider.UsesThinkingBudget(model));
        var server = new FakeLlmServer();
        await TestClients.Create(server, LlmProviderKind.Anthropic, e => e with { Model = model }).CompleteAsync(SdkProviderTests.Full(), Ct);
        var j = server.LastRequest.Json!;
        Assert.Equal(budget ? "enabled" : "adaptive", j["thinking"]!["type"]!.GetValue<string>());
        Assert.Equal(budget, j["output_config"]?["effort"] is null);
        Assert.Equal(budget ? 1234 + 8192 : 1234, j["max_tokens"]!.GetValue<int>());
    }

    [Fact]
    public async Task Anthropic_images_schema_tools_and_extra_fields()
    {
        var server = new FakeLlmServer();
        var client = TestClients.Create(server, LlmProviderKind.Anthropic, e => e with { BaseUrl = new Uri(FakeLlmServer.BaseHost + "/v1/") });
        await client.CompleteAsync(new LlmRequest
        {
            Messages = [LlmMessage.User("read", LlmImage.FromBytes(Png))],
            Output = LlmOutputFormat.JsonSchema("p", Conformance.Schema),
            Tools = [Conformance.Tool],
            ToolChoice = LlmToolChoice.Required,
            ReasoningEffort = ReasoningEffort.High,
            ExtraBody = new JsonObject { ["cache_control"] = new JsonObject { ["type"] = "ephemeral" } },
        }, Ct);
        var j = server.LastRequest.Json!;
        Assert.Equal("/v1/messages", server.LastRequest.Path);
        Assert.Equal(1, server.LastRequest.ImageCount);
        Assert.Equal("image/png", j["messages"]![0]!["content"]![0]!["source"]!["media_type"]!.GetValue<string>());
        Assert.False(j["output_config"]!["format"]!["schema"]!["additionalProperties"]!.GetValue<bool>());
        Assert.Equal("any", j["tool_choice"]!["type"]!.GetValue<string>());
        Assert.Null(j["thinking"]);
        Assert.Equal("string", j["tools"]![0]!["input_schema"]!["properties"]!["query"]!["type"]!.GetValue<string>());
        Assert.Equal(16000, j["max_tokens"]!.GetValue<int>());
        Assert.Equal("ephemeral", j["cache_control"]!["type"]!.GetValue<string>());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Anthropic_tool_round_trip_returns_the_signed_thinking(bool stream)
    {
        var server = new FakeLlmServer();
        server.Enqueue(new FakeReply { Reasoning = Quirks.Thought, ToolCalls = [new(Quirks.ToolName, Quirks.ToolArgs), new(Quirks.ToolName, "{}")] }, FakeReply.Ok("sunny"));
        var client = TestClients.Create(server, LlmProviderKind.Anthropic);
        var req = new LlmRequest { Messages = [LlmMessage.User("weather?")], Tools = [Conformance.Tool] };
        var first = stream ? await client.StreamToEndAsync(req, cancellationToken: Ct) : await client.CompleteAsync(req, Ct);
        Assert.Equal(2, first.ToolCalls.Count);
        Assert.Equal("weather", first.ToolCalls[0].Arguments!.Value.GetProperty("query").GetString());
        var calls = first.ToolCalls;
        var second = await client.CompleteAsync(req with
        {
            Messages = [.. req.Messages, first.ToAssistantMessage(), LlmMessage.ToolResult(calls[0].Id, calls[0].Name, "ok"), LlmMessage.ToolResult(calls[1].Id, calls[1].Name, "bad", isError: true)],
        }, Ct);
        Assert.Equal("sunny", second.Text);
        var m = server.LastRequest.Messages!;
        Assert.Equal(3, m.Count);
        Assert.Equal("thinking", m[1]!["content"]![0]!["type"]!.GetValue<string>());
        Assert.Equal(Quirks.Thought, m[1]!["content"]![0]!["thinking"]!.GetValue<string>());
        Assert.Equal("fake-signature", m[1]!["content"]![0]!["signature"]!.GetValue<string>());
        Assert.Equal("weather", m[1]!["content"]![1]!["input"]!["query"]!.GetValue<string>());
        Assert.Equal(2, m[2]!["content"]!.AsArray().Count);
        Assert.True(m[2]!["content"]![1]!["is_error"]!.GetValue<bool>());
    }

    [Fact]
    public async Task Anthropic_stream_usage_models_and_no_embeddings()
    {
        var server = new FakeLlmServer();
        var client = TestClients.Create(server, LlmProviderKind.Anthropic);
        var r = await client.StreamToEndAsync(LlmRequest.From(null, "x"), cancellationToken: Ct);
        Assert.Equal((11, 7), (r.Usage!.InputTokens, r.Usage.OutputTokens));
        server.Enqueue(new FakeReply { Models = ["claude-a"] });
        Assert.Equal("claude-a", Assert.Single(await client.ListModelsAsync(Ct)).Id);
        var e = await Assert.ThrowsAsync<LlmException>(() => client.EmbedAsync(new EmbeddingRequest { Inputs = ["a"] }, Ct));
        Assert.Equal(LlmErrorKind.NotSupported, e.Kind);
    }

    [Fact]
    public async Task Anthropic_error_event_mid_stream_is_an_LlmException()
    {
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Raw(200, "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n"));
        var client = TestClients.Create(server, LlmProviderKind.Anthropic, e => e with { MaxRetries = 0 });
        var ex = await Assert.ThrowsAsync<LlmException>(() => client.StreamToEndAsync(LlmRequest.From(null, "x"), cancellationToken: Ct));
        Assert.Equal(LlmErrorKind.Busy, ex.Kind);
    }
}
