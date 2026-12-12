using System.ComponentModel;
using Allm.Extensions.AI;
using Allm.Testing;
using Microsoft.Extensions.AI;
using Xunit;

namespace Allm.Providers.Tests;

public class ExtensionsAiTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    [Fact]
    public async Task Options_schema_and_image_reach_the_wire()
    {
        var server = new FakeLlmServer();
        server.Enqueue(FakeReply.WithReasoning("hi", "hmm"));
        var chat = TestClients.Create(server, LlmProviderKind.OpenAiCompatible).AsChatClient();
        var r = await chat.GetResponseAsync([new ChatMessage(ChatRole.User, [new TextContent("see"), new DataContent(new byte[] { 1, 2 }, "image/png")])], new ChatOptions
        {
            Instructions = "sys",
            Temperature = 0.5f,
            MaxOutputTokens = 99,
            Reasoning = new ReasoningOptions { Effort = Microsoft.Extensions.AI.ReasoningEffort.Low },
            ResponseFormat = ChatResponseFormat.ForJsonSchema(Conformance.Schema, "person"),
        }, Ct);
        Assert.Equal("hi", r.Text);
        Assert.Equal(ChatFinishReason.Stop, r.FinishReason);
        Assert.Equal(7, r.Usage!.OutputTokenCount);
        Assert.Contains(r.Messages[0].Contents, c => c is TextReasoningContent { Text: "hmm" });
        var q = server.LastRequest;
        Assert.Equal(0.5, q.Number(LlmParam.Temperature));
        Assert.Equal(99, q.Number(LlmParam.MaxTokens));
        Assert.Equal("low", q.Param(LlmParam.ReasoningEffort)!.GetValue<string>());
        Assert.True(q.Has(LlmParam.JsonSchema));
        Assert.Equal(1, q.ImageCount);
        Assert.Equal("system", q.Messages![0]!["role"]!.GetValue<string>());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Tool_round_trip_keeps_signed_thinking(bool stream)
    {
        var server = new FakeLlmServer();
        server.Enqueue(new FakeReply { Reasoning = Quirks.Thought, ToolCalls = [new("lookup", Quirks.ToolArgs)] }, FakeReply.Ok("sunny"));
        var chat = TestClients.Create(server, LlmProviderKind.Anthropic).AsChatClient();
        var options = new ChatOptions { Tools = [AIFunctionFactory.Create(([Description("what")] string query) => "ok " + query, "lookup", "Looks up.")] };
        var history = new List<ChatMessage> { new(ChatRole.User, "weather?") };
        var first = stream ? await chat.GetStreamingResponseAsync(history, options, Ct).ToChatResponseAsync(Ct) : await chat.GetResponseAsync(history, options, Ct);
        var call = Assert.Single(first.Messages.SelectMany(m => m.Contents).OfType<FunctionCallContent>());
        Assert.Equal("weather", call.Arguments!["query"]!.ToString());
        history.AddRange(first.Messages);
        history.Add(new ChatMessage(ChatRole.Tool, [new FunctionResultContent(call.CallId, "ok")]));
        Assert.Equal("sunny", (await chat.GetResponseAsync(history, options, Ct)).Text);
        var content = server.LastRequest.Messages![1]!["content"]!.AsArray();
        Assert.Equal(["thinking", "tool_use"], content.Select(c => c!["type"]!.GetValue<string>()));
        Assert.Equal(Quirks.Thought, content[0]!["thinking"]!.GetValue<string>());
        Assert.Equal("fake-signature", content[0]!["signature"]!.GetValue<string>());
        Assert.Equal("tool_result", server.LastRequest.Messages![2]!["content"]![0]!["type"]!.GetValue<string>());
    }

    [Fact]
    public async Task Streamed_text_is_not_repeated_and_embeddings_work()
    {
        var server = new FakeLlmServer();
        var client = TestClients.Create(server, LlmProviderKind.OpenAiCompatible);
        server.Enqueue(FakeReply.Ok("one two three"));
        Assert.Equal("one two three", (await client.AsChatClient().GetStreamingResponseAsync("x", cancellationToken: Ct).ToChatResponseAsync(Ct)).Text);
        var vectors = await client.AsEmbeddingGenerator().GenerateAsync(["a", "bb"], cancellationToken: Ct);
        Assert.Equal(FakeVectors.For("bb"), vectors[1].Vector.ToArray());
    }
}
