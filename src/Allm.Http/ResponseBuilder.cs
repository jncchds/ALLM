using System.Text;
using Allm.Output;

namespace Allm.Http;

/// <summary>
/// Collects an answer from any provider, whole or in pieces, and finishes it the same way for
/// all: inline think blocks moved to <see cref="LlmResponse.Reasoning"/> (LLM-015), tool calls
/// written as text salvaged when tools were offered (LLM-009), finish reason normalised.
/// </summary>
public sealed class ResponseBuilder(LlmRequest request)
{
    private readonly StringBuilder _text = new();
    private readonly StringBuilder _reasoning = new();
    private readonly SortedDictionary<int, ToolCallParts> _calls = [];
    private readonly ThinkSplitter _splitter = new();
    private readonly List<LlmReasoningBlock> _blocks = [];

    public List<string> Notes { get; } = [];
    public string? RawFinish { get; set; }
    public LlmFinishReason? Finish { get; set; }
    public LlmUsage? Usage { get; set; }
    public string? Model { get; set; }
    public int? HttpStatus { get; set; } = 200;

    private sealed class ToolCallParts
    {
        public string? Id;
        public string? Name;
        public string? Signature;
        public readonly StringBuilder Args = new();
    }

    /// <summary>Adds visible text. Returns the part safe to show now (think tags removed).</summary>
    public string AddText(string? delta)
    {
        if (string.IsNullOrEmpty(delta)) return "";
        _text.Append(delta);
        return _splitter.Push(delta).Text;
    }

    /// <summary>Adds text and returns the (text, reasoning) deltas for a stream chunk.</summary>
    public (string Text, string Reasoning) AddTextSplit(string? delta)
    {
        if (string.IsNullOrEmpty(delta)) return ("", "");
        _text.Append(delta);
        return _splitter.Push(delta);
    }

    public void AddReasoning(string? delta)
    {
        if (!string.IsNullOrEmpty(delta)) _reasoning.Append(delta);
    }

    public void AddReasoningBlock(LlmReasoningBlock block) => _blocks.Add(block);

    /// <summary>Adds (part of) a tool call. Parts with the same index are joined (streamed arguments).</summary>
    public void AddToolCall(int index, string? id, string? name, string? argumentsDelta, string? signature = null)
    {
        if (!_calls.TryGetValue(index, out var c)) _calls[index] = c = new ToolCallParts();
        if (!string.IsNullOrEmpty(id)) c.Id = id;
        if (!string.IsNullOrEmpty(name)) c.Name = name;
        if (!string.IsNullOrEmpty(signature)) c.Signature = signature;
        if (argumentsDelta is not null) c.Args.Append(argumentsDelta);
    }

    public int NextToolIndex => _calls.Count == 0 ? 0 : _calls.Keys.Max() + 1;

    public bool HasContent => _text.Length > 0 || _reasoning.Length > 0 || _calls.Count > 0;

    public LlmResponse Build()
    {
        var (text, inlineReasoning) = ThinkStripper.Split(_text.ToString());
        var reasoning = _reasoning.ToString().Trim();
        if (inlineReasoning is { Length: > 0 }) reasoning = reasoning.Length == 0 ? inlineReasoning : reasoning + "\n" + inlineReasoning;

        var calls = new List<LlmToolCall>();
        var i = 0;
        foreach (var (_, c) in _calls)
        {
            i++;
            if (string.IsNullOrEmpty(c.Name))
            {
                Notes.Add("a tool call without a name was dropped");
                continue;
            }
            calls.Add(new LlmToolCall { Id = c.Id ?? $"call_{i}", Name = c.Name, ArgumentsJson = c.Args.Length == 0 ? "{}" : c.Args.ToString(), Signature = c.Signature });
        }

        if (request.Tools is { Count: > 0 } tools)
        {
            var (cleaned, salvaged) = ToolTextSalvage.Extract(text, tools.Select(t => t.Name));
            if (salvaged.Count > 0 && calls.Count == 0)
            {
                calls.AddRange(salvaged);
                Notes.Add($"{salvaged.Count} tool call(s) recovered from text");
            }
            text = cleaned;
        }

        var finish = Finish ?? ProviderSupport.MapOpenAiFinish(RawFinish);
        if (calls.Count > 0 && finish is LlmFinishReason.Stop or LlmFinishReason.Unknown) finish = LlmFinishReason.ToolCalls;

        return new LlmResponse
        {
            Text = text,
            Reasoning = reasoning.Length == 0 ? null : reasoning,
            ToolCalls = calls,
            FinishReason = finish,
            RawFinishReason = RawFinish,
            Usage = Usage,
            Model = Model,
            HttpStatus = HttpStatus,
            Notes = Notes.ToList(),
            ReasoningBlocks = _blocks.Count > 0 ? _blocks.ToList() : null,
        };
    }
}
