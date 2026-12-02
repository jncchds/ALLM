using System.Text.Json;

namespace Allm.Loops;

/// <summary>The outcome of running one tool call.</summary>
public sealed record ToolResult(string Content, bool IsError = false, bool Finish = false)
{
    public static ToolResult Ok(string content) => new(content);
    public static ToolResult Refused(string reason) => new(reason, IsError: true);
    public static ToolResult Done(string content = "done") => new(content, Finish: true);
}

/// <summary>Runs tool calls for <see cref="ToolLoop"/>.</summary>
public delegate ValueTask<ToolResult> ToolHandler(LlmToolCall call, JsonElement arguments, CancellationToken cancellationToken);

public sealed record ToolLoopOptions
{
    /// <summary>Most model calls in one run.</summary>
    public int MaxRounds { get; init; } = 8;

    /// <summary>
    /// When a round has refused calls, ask the model to correct them at most this many times
    /// (ahistory CorrectionRounds).
    /// </summary>
    public int CorrectionRounds { get; init; } = 2;

    /// <summary>
    /// Use the prompt-JSON fallback (<see cref="PromptJsonTools"/>) instead of native tools. Set it for
    /// a provider without native tools; <see cref="ToolLoop"/> also switches to it by itself when the
    /// provider answers NotSupported.
    /// </summary>
    public bool PromptJsonFallback { get; init; }

    /// <summary>Called with each assistant turn (text beside tool calls is kept, LLM-008).</summary>
    public Action<LlmResponse>? OnAssistant { get; init; }
}

public sealed record ToolLoopResult(LlmResponse Last, IReadOnlyList<LlmMessage> Conversation, int Rounds, int ToolCalls, int Refused, bool Finished);

/// <summary>
/// The multi-turn tool loop (ahistory ToolConversation, adnd agent step): send, run each tool call,
/// echo the assistant turn and one tool message per call, repeat until the model stops calling
/// tools, a handler says finish, or the round limit. A call with malformed arguments is answered as
/// refused, not thrown (LLM-010).
/// </summary>
public sealed class ToolLoop(ILlmChatClient client, ToolHandler handler, ToolLoopOptions? options = null)
{
    private readonly ToolLoopOptions _options = options ?? new ToolLoopOptions();

    public async Task<ToolLoopResult> RunAsync(LlmRequest request, CancellationToken cancellationToken = default)
    {
        if (request.Tools is not { Count: > 0 }) throw new ArgumentException("A tool loop needs tools.", nameof(request));
        var conversation = request.Messages.ToList();
        var usePromptJson = _options.PromptJsonFallback;
        var corrections = 0;
        var totalCalls = 0;
        var refusedTotal = 0;
        LlmResponse? last = null;

        for (var round = 1; round <= _options.MaxRounds; round++)
        {
            var req = request with { Messages = conversation };
            LlmResponse response;
            try
            {
                response = usePromptJson
                    ? await PromptJsonTools.CompleteAsync(client, req, cancellationToken).ConfigureAwait(false)
                    : await client.CompleteAsync(req, cancellationToken).ConfigureAwait(false);
            }
            catch (LlmException e) when (!usePromptJson && (e.Kind is LlmErrorKind.NotSupported
                                         || (e.Kind == LlmErrorKind.ParamRejected && e.RejectedParam == LlmParam.Tools)))
            {
                usePromptJson = true;
                response = await PromptJsonTools.CompleteAsync(client, req, cancellationToken).ConfigureAwait(false);
            }
            last = response;
            _options.OnAssistant?.Invoke(response);

            if (response.ToolCalls.Count == 0)
                return new ToolLoopResult(response, conversation.Append(response.ToAssistantMessage()).ToList(), round, totalCalls, refusedTotal, Finished: false);

            conversation.Add(response.ToAssistantMessage());
            var refused = 0;
            var finish = false;
            foreach (var call in response.ToolCalls)
            {
                totalCalls++;
                ToolResult result;
                if (call.Arguments is not { } args)
                    result = ToolResult.Refused($"The arguments of {call.Name} are not valid JSON. Call it again with a JSON object.");
                else if (!request.Tools.Any(t => t.Name == call.Name))
                    result = ToolResult.Refused($"There is no tool named {call.Name}.");
                else
                {
                    try
                    {
                        result = await handler(call, args, cancellationToken).ConfigureAwait(false);
                    }
                    catch (Exception e) when (e is not OperationCanceledException)
                    {
                        result = ToolResult.Refused($"{call.Name} failed: {e.Message}");
                    }
                }
                if (result.IsError) refused++;
                finish |= result.Finish;
                conversation.Add(LlmMessage.ToolResult(call.Id, call.Name, result.Content, result.IsError));
            }
            refusedTotal += refused;
            if (finish) return new ToolLoopResult(response, conversation, round, totalCalls, refusedTotal, Finished: true);
            if (refused > 0)
            {
                if (corrections >= _options.CorrectionRounds)
                    return new ToolLoopResult(response, conversation, round, totalCalls, refusedTotal, Finished: false);
                corrections++;
            }
        }
        return new ToolLoopResult(last!, conversation, _options.MaxRounds, totalCalls, refusedTotal, Finished: false);
    }
}
