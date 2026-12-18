using Allm.Testing;
using Xunit;

namespace Allm.Providers.Tests;

/// <summary>Wire checks for the SDK-based providers: every parameter reaches the provider (LLM-020), images, tools.</summary>
public class SdkProviderTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private static readonly byte[] Png = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3];

    internal static LlmRequest Full() => new()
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

    [Fact]
    public async Task Ollama_sends_every_parameter_in_options_and_think()
    {
        var server = new FakeLlmServer();
        var r = await TestClients.Create(server, LlmProviderKind.Ollama).CompleteAsync(Full(), Ct);
        var q = server.LastRequest;
        Assert.Equal("/api/chat", q.Path);
        Assert.Equal(0.3, q.Number(LlmParam.Temperature)!.Value, 3);
        Assert.Equal(0.9, q.Number(LlmParam.TopP)!.Value, 3);
        Assert.Equal(0.4, q.Number(LlmParam.FrequencyPenalty)!.Value, 3);
        Assert.Equal(0.2, q.Number(LlmParam.PresencePenalty)!.Value, 3);
        Assert.Equal(1234, q.Number(LlmParam.MaxTokens));
        Assert.Equal(7, q.Number(LlmParam.Seed));
        Assert.True(q.Has(LlmParam.Stop));
        Assert.True(q.Json!["think"]!.GetValue<bool>());
        Assert.False(q.Json!["stream"]!.GetValue<bool>());
        Assert.Empty(r.Notes);
    }

    [Fact]
    public async Task Ollama_gpt_oss_gets_a_think_level()
    {
        var server = new FakeLlmServer();
        await TestClients.Create(server, LlmProviderKind.Ollama, e => e with { Model = "gpt-oss:20b" }).CompleteAsync(Full() with { ReasoningEffort = ReasoningEffort.High }, Ct);
        Assert.Equal("high", server.LastRequest.Json!["think"]!.GetValue<string>());
    }

    [Fact]
    public async Task Ollama_images_schema_nested_tools_and_options_passthrough()
    {
        var server = new FakeLlmServer();
        var nested = LlmToolDefinition.Create("assert", "x", "{\"type\":\"object\",\"properties\":{\"subject\":{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"string\"}}}}}");
        await TestClients.Create(server, LlmProviderKind.Ollama).CompleteAsync(new LlmRequest
        {
            Messages = [LlmMessage.User("read", LlmImage.FromBytes(Png))],
            Output = LlmOutputFormat.JsonSchema("p", Conformance.Schema),
            Tools = [nested],
            ExtraBody = new() { ["options"] = new System.Text.Json.Nodes.JsonObject { ["num_ctx"] = 8192 }, ["keep_alive"] = "10m" },
        }, Ct);
        var j = server.LastRequest.Json!;
        Assert.Equal(1, server.LastRequest.ImageCount);
        Assert.Equal("object", j["format"]!["type"]!.GetValue<string>());
        Assert.Equal("object", j["tools"]![0]!["function"]!["parameters"]!["properties"]!["subject"]!["type"]!.GetValue<string>());
        Assert.Equal(8192, j["options"]!["num_ctx"]!.GetValue<int>());
        Assert.Equal("10m", j["keep_alive"]!.GetValue<string>());
    }

    [Fact]
    public async Task Ollama_embeddings_and_models()
    {
        var server = new FakeLlmServer();
        var client = TestClients.Create(server, LlmProviderKind.Ollama);
        var r = await client.EmbedAsync(new EmbeddingRequest { Inputs = ["a", "bb"], Model = "nomic-embed-text" }, Ct);
        Assert.Equal("/api/embed", server.LastRequest.Path);
        Assert.Equal(2, r.Vectors.Count);
        Assert.Equal(FakeVectors.For("search_document: bb")[0], r.Vectors[1][0]);
        server.Enqueue(new FakeReply { Models = ["llama3", "qwen3"] });
        Assert.Equal(["llama3", "qwen3"], (await client.ListModelsAsync(Ct)).Select(m => m.Id));
    }

    [Fact]
    public async Task Ollama_models_carry_their_size()
    {
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Raw(200, """{"models":[{"name":"qwen3:8b","model":"qwen3:8b","size":5225388164},{"name":"no-size"}]}"""));
        var models = await TestClients.Create(server, LlmProviderKind.Ollama).ListModelsAsync(Ct);
        Assert.Equal([5225388164, null], models.Select(m => m.SizeBytes));
        Assert.Null((await TestClients.Create(server, LlmProviderKind.OpenAiCompatible).ListModelsAsync(Ct))[0].SizeBytes);
    }

    [Fact]
    public async Task OpenAI_images_tools_and_schema()
    {
        var server = new FakeLlmServer();
        await TestClients.Create(server, LlmProviderKind.OpenAi).CompleteAsync(new LlmRequest
        {
            Messages = [LlmMessage.User("read", LlmImage.FromBytes(Png))],
            Output = LlmOutputFormat.JsonSchema("p", Conformance.Schema),
            Tools = [Conformance.Tool],
            ToolChoice = LlmToolChoice.Required,
        }, Ct);
        var j = server.LastRequest.Json!;
        Assert.Equal(1, server.LastRequest.ImageCount);
        Assert.Equal("json_schema", j["response_format"]!["type"]!.GetValue<string>());
        Assert.Equal("required", j["tool_choice"]!.GetValue<string>());
        Assert.Equal("medium", (await Effort(LlmProviderKind.OpenAi)));
    }

    private static async Task<string?> Effort(LlmProviderKind kind)
    {
        var server = new FakeLlmServer();
        await TestClients.Create(server, kind).CompleteAsync(Full(), Ct);
        return server.LastRequest.Json!["reasoning_effort"]?.GetValue<string>();
    }

    [Fact]
    public async Task OpenAI_tool_round_trip()
    {
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Calls(new FakeToolCall(Quirks.ToolName, Quirks.ToolArgs)), FakeReply.Ok("sunny"));
        var client = TestClients.Create(server, LlmProviderKind.OpenAi);
        var req = new LlmRequest { Messages = [LlmMessage.User("weather?")], Tools = [Conformance.Tool] };
        var first = await client.CompleteAsync(req, Ct);
        var call = Assert.Single(first.ToolCalls);
        var second = await client.CompleteAsync(req with { Messages = [.. req.Messages, first.ToAssistantMessage(), LlmMessage.ToolResult(call.Id, call.Name, "sunny")] }, Ct);
        Assert.Equal("sunny", second.Text);
        Assert.Equal(call.Id, server.LastRequest.Json!["messages"]![2]!["tool_call_id"]!.GetValue<string>());
    }

    [Fact]
    public async Task Ollama_tool_round_trip()
    {
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.Calls(new FakeToolCall(Quirks.ToolName, Quirks.ToolArgs)), FakeReply.Ok("sunny"));
        var client = TestClients.Create(server, LlmProviderKind.Ollama);
        var req = new LlmRequest { Messages = [LlmMessage.User("weather?")], Tools = [Conformance.Tool] };
        var first = await client.CompleteAsync(req, Ct);
        var call = Assert.Single(first.ToolCalls);
        Assert.Equal("weather", call.Arguments!.Value.GetProperty("query").GetString());
        var second = await client.CompleteAsync(req with { Messages = [.. req.Messages, first.ToAssistantMessage(), LlmMessage.ToolResult(call.Id, call.Name, "sunny")] }, Ct);
        Assert.Equal("sunny", second.Text);
        Assert.Equal("weather", server.LastRequest.Json!["messages"]![1]!["tool_calls"]![0]!["function"]!["arguments"]!["query"]!.GetValue<string>());
    }
}
