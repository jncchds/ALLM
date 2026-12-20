using System.Runtime.CompilerServices;
using Allm.Http;
using Allm.Testing;
using Xunit;

namespace Allm.Providers.Tests;

/// <summary>The finish reason on its own chunk, before usage, and cancelling while a stream is open (LLM-018).</summary>
public class StreamFinishTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    public static TheoryData<LlmProviderKind> Kinds => [.. Enum.GetValues<LlmProviderKind>()];

    private static async Task<List<LlmStreamChunk>> Collect(LlmClient client, LlmRequest? request = null)
    {
        var chunks = new List<LlmStreamChunk>();
        await foreach (var c in client.StreamAsync(request ?? LlmRequest.From(null, "q"), Ct)) chunks.Add(c);
        return chunks;
    }

    /// <summary>One finish chunk, without deltas, right before the final chunk and agreeing with it.</summary>
    private static LlmStreamChunk AssertFinish(List<LlmStreamChunk> chunks, LlmFinishReason expected)
    {
        var finish = Assert.Single(chunks, c => c.FinishReason is not null);
        var done = chunks[^1].Completed!;
        Assert.Same(finish, chunks[^2]);
        Assert.Equal(expected, finish.FinishReason);
        Assert.Equal((done.FinishReason, done.RawFinishReason), (finish.FinishReason!.Value, finish.RawFinishReason));
        Assert.NotNull(finish.RawFinishReason);
        Assert.Null(finish.TextDelta);
        Assert.Null(finish.ReasoningDelta);
        Assert.Null(finish.Completed);
        return finish;
    }

    [Theory]
    [MemberData(nameof(Kinds))]
    public async Task Finish_reason_comes_after_the_whole_text_and_before_the_final_chunk(LlmProviderKind kind)
    {
        // The last '<' is held back as a possible tag; it must be out before the finish chunk.
        var server = new FakeLlmServer().Enqueue(FakeReply.Ok("It is 1 <"), FakeReply.Truncated("cut he"));
        var client = TestClients.Create(server, kind);
        var chunks = await Collect(client);
        AssertFinish(chunks, LlmFinishReason.Stop);
        Assert.Equal("It is 1 <", string.Concat(chunks.TakeWhile(c => c.FinishReason is null).Select(c => c.TextDelta)));
        AssertFinish(await Collect(client), LlmFinishReason.Length);
    }

    [Theory]
    [MemberData(nameof(Kinds))]
    public async Task Finish_reason_is_tool_calls_when_there_are_calls(LlmProviderKind kind)
    {
        var call = new FakeToolCall(Conformance.Tool.Name, "{\"city\":\"Oslo\"}");
        var server = new FakeLlmServer().Enqueue(FakeReply.Calls(call), FakeReply.Calls(call) with { Quirks = FakeQuirk.ToolCallAsText });
        var client = TestClients.Create(server, kind);
        var request = new LlmRequest { Messages = [LlmMessage.User("q")], Tools = [Conformance.Tool] };
        AssertFinish(await Collect(client, request), LlmFinishReason.ToolCalls);
        var salvaged = await Collect(client, request);
        AssertFinish(salvaged, LlmFinishReason.ToolCalls);
        Assert.Single(salvaged[^1].Completed!.Notes, n => n.Contains("recovered from text", StringComparison.Ordinal));
    }

    // "Hello" in one piece. OpenAI: role, text, finish | usage, [DONE]. Anthropic: message_start, block start, text, block stop, message_delta | message_stop.
    [Theory]
    [InlineData(LlmProviderKind.OpenAiCompatible, 3)]
    [InlineData(LlmProviderKind.OpenRouter, 3)]
    [InlineData(LlmProviderKind.GeminiOpenAi, 3)]
    [InlineData(LlmProviderKind.OpenAi, 3)]
    [InlineData(LlmProviderKind.Anthropic, 5)]
    public async Task Finish_reason_is_visible_while_the_rest_is_still_awaited(LlmProviderKind kind, int sent)
    {
        var server = new FakeLlmServer().Enqueue(new FakeReply { Text = "Hello", ChunkSize = 100, StallAfterChunks = sent });
        var recorder = new ListRecorder();
        var client = TestClients.Create(server, kind, e => e with { IdleTimeout = TimeSpan.FromSeconds(10) }, TestClients.Options(server, recorder));
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(Ct);
        var text = "";
        LlmFinishReason? finish = null;
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
        {
            await foreach (var c in client.StreamAsync(LlmRequest.From(null, "q"), cts.Token))
            {
                text += c.TextDelta;
                finish ??= c.FinishReason;
                if (finish is not null) cts.Cancel(); // the user stops between the finish reason and the usage
            }
        });
        Assert.Equal(("Hello", LlmFinishReason.Stop), (text, finish));
        Assert.Equal(LlmCallStatus.Cancelled, Assert.Single(recorder.Records).Status);
    }

    private static string Sse(params string[] choices) =>
        string.Concat(choices.Select(c => $"data: {{\"choices\":[{c}]}}\n\n")) + "data: [DONE]\n\n";

    [Fact]
    public async Task Repeated_missing_and_empty_finish_reasons_are_handled()
    {
        var server = new FakeLlmServer().Enqueue(
            // Empty until the end, no delta beside the reason, and the reason again with the usage (OpenRouter).
            FakeReply.Raw(200, Sse("{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"\"}", "{\"finish_reason\":\"length\"}", "{\"delta\":{\"content\":\"\"},\"finish_reason\":\"length\"}", "{\"delta\":null,\"finish_reason\":\"\"}")),
            // A server that says "stop" on every chunk: each claim is withdrawn by the next delta.
            FakeReply.Raw(200, Sse("{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}", "{\"delta\":{\"content\":\"b\"},\"finish_reason\":\"stop\"}")));
        var client = TestClients.Create(server, LlmProviderKind.OpenAiCompatible);
        AssertFinish(await Collect(client), LlmFinishReason.Length);
        var every = await Collect(client);
        Assert.Equal(["a", "Stop", "b", "Stop", "ab"], every.Select(c => c.TextDelta ?? c.FinishReason?.ToString() ?? c.Completed!.Text));
    }

    /// <summary>A provider whose connection fails with an IOException, as a closed socket can, when the token is cancelled.</summary>
    private sealed class ClosingProvider(int chunks) : ILlmProvider
    {
        public int Calls;
        public LlmEndpoint Endpoint { get; } = new() { Kind = LlmProviderKind.OpenAiCompatible, Model = "m", RetryBaseDelay = TimeSpan.FromMilliseconds(1) };
        public string Name => "closing";
        public IReadOnlySet<LlmParam> SupportedParams => ProviderSupport.AllParams;
        public bool SupportsEmbeddings => false;
        public bool SupportsTranscription => false;

        public async IAsyncEnumerable<LlmStreamChunk> StreamAsync(LlmRequest request, string model, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            Calls++;
            for (var i = 0; i < chunks; i++) yield return new LlmStreamChunk { TextDelta = "x" };
            try { await Task.Delay(Timeout.Infinite, cancellationToken); }
            catch (OperationCanceledException) { throw new IOException("The connection was closed."); }
        }

        public Task<LlmResponse> CompleteAsync(LlmRequest request, string model, CancellationToken cancellationToken) => throw new NotSupportedException();
        public Task<EmbeddingResponse> EmbedAsync(IReadOnlyList<string> inputs, string model, int? dimensions, CancellationToken cancellationToken) => throw new NotSupportedException();
        public Task<IReadOnlyList<LlmModelInfo>> ListModelsAsync(CancellationToken cancellationToken) => throw new NotSupportedException();
        public Task<TranscriptionResponse> TranscribeAsync(TranscriptionRequest request, string model, CancellationToken cancellationToken) => throw new NotSupportedException();
    }

    [Theory]
    [InlineData(0)] // before the first chunk, where a failure would be retried
    [InlineData(2)]
    public async Task User_cancel_that_surfaces_as_an_IOException_is_still_a_cancel(int chunks)
    {
        var provider = new ClosingProvider(chunks);
        var recorder = new ListRecorder();
        var client = new LlmClient(provider, new AllmClientOptions { Recorder = recorder });
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(Ct);
        cts.CancelAfter(50);
        var e = await Assert.ThrowsAnyAsync<OperationCanceledException>(() => client.StreamToEndAsync(LlmRequest.From(null, "q"), cancellationToken: cts.Token));
        Assert.Equal(cts.Token, e.CancellationToken);
        Assert.Equal(1, provider.Calls);
        var record = Assert.Single(recorder.Records);
        Assert.Equal((LlmCallStatus.Cancelled, (LlmErrorKind?)null), (record.Status, record.ErrorKind));
    }
}
