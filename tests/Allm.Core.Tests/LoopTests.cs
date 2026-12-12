using System.Runtime.CompilerServices;
using System.Text.Json;
using Allm.Loops;
using Xunit;

namespace Allm.Core.Tests;

/// <summary>A scripted chat client for loop tests.</summary>
internal sealed class ScriptedClient(params Func<LlmRequest, LlmResponse>[] steps) : ILlmChatClient
{
    private int _i;
    public List<LlmRequest> Requests { get; } = [];
    public LlmEndpoint Endpoint { get; } = new() { Kind = LlmProviderKind.OpenAiCompatible, Model = "m" };

    public Task<LlmResponse> CompleteAsync(LlmRequest request, CancellationToken cancellationToken = default)
    {
        Requests.Add(request);
        return Task.FromResult(steps[Math.Min(_i++, steps.Length - 1)](request));
    }

    public async IAsyncEnumerable<LlmStreamChunk> StreamAsync(LlmRequest request, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var r = await CompleteAsync(request, cancellationToken);
        yield return new LlmStreamChunk { TextDelta = r.Text, Completed = r };
    }
}

public class ToolLoopTests
{
    private static readonly LlmToolDefinition Lookup = LlmToolDefinition.Create("lookup", "Look up", "{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}}}");

    private static LlmResponse Calls(params (string Name, string Args)[] calls) => new()
    {
        Text = "Let me check.",
        ToolCalls = calls.Select((c, i) => new LlmToolCall { Id = $"c{i}", Name = c.Name, ArgumentsJson = c.Args }).ToList(),
        FinishReason = LlmFinishReason.ToolCalls,
    };

    [Fact]
    public async Task Runs_tools_echoes_and_stops_on_text()
    {
        var client = new ScriptedClient(_ => Calls(("lookup", "{\"q\":\"a\"}")), _ => new LlmResponse { Text = "Done: A" });
        var seen = new List<string>();
        var loop = new ToolLoop(client, (call, args, _) =>
        {
            seen.Add(args.GetProperty("q").GetString()!);
            return ValueTask.FromResult(ToolResult.Ok("A"));
        });
        var result = await loop.RunAsync(new LlmRequest { Messages = [LlmMessage.User("q")], Tools = [Lookup] }, TestContext.Current.CancellationToken);
        Assert.Equal("Done: A", result.Last.Text);
        Assert.Equal(["a"], seen);
        var second = client.Requests[1].Messages;
        Assert.Equal(LlmRole.Assistant, second[1].Role);
        Assert.Equal("Let me check.", second[1].Text); // text beside tool calls is kept (LLM-008)
        Assert.Equal("c0", second[2].ToolCallId);
        Assert.Equal(LlmRole.Tool, second[2].Role);
    }

    [Fact]
    public async Task Malformed_arguments_become_refusals_and_correction_rounds_are_bounded()
    {
        var client = new ScriptedClient(_ => Calls(("lookup", "{not json")));
        var loop = new ToolLoop(client, (_, _, _) => ValueTask.FromResult(ToolResult.Ok("x")), new ToolLoopOptions { CorrectionRounds = 2 });
        var result = await loop.RunAsync(new LlmRequest { Messages = [LlmMessage.User("q")], Tools = [Lookup] }, TestContext.Current.CancellationToken);
        Assert.Equal(3, client.Requests.Count);
        Assert.Equal(3, result.Refused);
        Assert.True(client.Requests[1].Messages[^1].IsError);
    }

    [Fact]
    public async Task Finish_ends_the_loop()
    {
        var client = new ScriptedClient(_ => Calls(("lookup", "{}")));
        var loop = new ToolLoop(client, (_, _, _) => ValueTask.FromResult(ToolResult.Done()));
        var result = await loop.RunAsync(new LlmRequest { Messages = [LlmMessage.User("q")], Tools = [Lookup] }, TestContext.Current.CancellationToken);
        Assert.True(result.Finished);
        Assert.Single(client.Requests);
    }

    [Fact]
    public async Task Prompt_json_fallback_parses_text_and_calls()
    {
        var client = new ScriptedClient(_ => new LlmResponse
        {
            Text = "```json\n{\"text\":\"Checking\",\"tool_calls\":[{\"name\":\"lookup\",\"arguments\":{\"q\":\"z\"}},{\"name\":\"nope\",\"arguments\":{}}]}\n```",
        }, _ => new LlmResponse { Text = "{\"text\":\"Final\",\"tool_calls\":[]}" });
        var loop = new ToolLoop(client, (_, _, _) => ValueTask.FromResult(ToolResult.Ok("Z")), new ToolLoopOptions { PromptJsonFallback = true });
        var result = await loop.RunAsync(new LlmRequest { Messages = [LlmMessage.System("sys"), LlmMessage.User("q")], Tools = [Lookup] }, TestContext.Current.CancellationToken);
        Assert.Equal("Final", result.Last.Text);
        var first = client.Requests[0];
        Assert.Null(first.Tools);
        Assert.Equal(LlmOutputKind.JsonObject, first.Output.Kind);
        Assert.Contains("lookup", first.Messages[0].Text, StringComparison.Ordinal);
        var second = client.Requests[1].Messages;
        Assert.Contains(second, m => m.Role == LlmRole.User && m.Text!.Contains("Result of tool lookup", StringComparison.Ordinal));
        Assert.DoesNotContain(second, m => m.Role == LlmRole.Tool);
    }

    [Fact]
    public async Task Switches_to_prompt_json_when_tools_are_not_supported()
    {
        var calls = 0;
        var client = new ScriptedClient(r =>
        {
            calls++;
            if (r.Tools is not null) throw new LlmException(LlmErrorKind.NotSupported, "no tools");
            return new LlmResponse { Text = "{\"text\":\"plain\",\"tool_calls\":[]}" };
        });
        var loop = new ToolLoop(client, (_, _, _) => ValueTask.FromResult(ToolResult.Ok("x")));
        var result = await loop.RunAsync(new LlmRequest { Messages = [LlmMessage.User("q")], Tools = [Lookup] }, TestContext.Current.CancellationToken);
        Assert.Equal("plain", result.Last.Text);
        Assert.Equal(2, calls);
    }
}

public class ValidateAndRetryTests
{
    [Fact]
    public async Task Feeds_rejections_back_and_retries()
    {
        var client = new ScriptedClient(_ => new LlmResponse { Text = "{\"n\":-1}" }, _ => new LlmResponse { Text = "{\"n\":5}" });
        var result = await ValidateAndRetry.RunAsync(client, LlmRequest.From("s", "u"), r =>
        {
            var n = JsonDocument.Parse(r.Text).RootElement.GetProperty("n").GetInt32();
            return n > 0 ? Validation<int>.Accept(n) : Validation<int>.Reject("n must be positive");
        }, cancellationToken: TestContext.Current.CancellationToken);
        Assert.True(result.Ok);
        Assert.Equal(5, result.Value);
        Assert.Equal(2, result.Attempts);
        Assert.Contains("n must be positive", client.Requests[1].Messages[^1].Text, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Truncation_is_a_rejection()
    {
        var client = new ScriptedClient(_ => new LlmResponse { Text = "{\"n\":", FinishReason = LlmFinishReason.Length });
        var result = await ValidateAndRetry.RunAsync(client, LlmRequest.From(null, "u"), _ => Validation<int>.Accept(1), maxRetries: 1, cancellationToken: TestContext.Current.CancellationToken);
        Assert.False(result.Ok);
        Assert.Equal(2, client.Requests.Count);
        Assert.Contains(result.Rejections, r => r.Contains("cut off", StringComparison.Ordinal));
    }
}
