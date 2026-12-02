using System.Text;
using System.Text.RegularExpressions;

namespace Allm.Output;

/// <summary>Recognises "prompt too long" errors from any provider (taken from achat TokenLimits).</summary>
public static partial class ContextLength
{
    public static bool IsContextLengthError(string? payload) => payload is not null && Pattern().IsMatch(payload);

    public static bool IsContextLengthError(LlmException e) =>
        e.Kind == LlmErrorKind.ContextTooLong || IsContextLengthError(e.ProviderMessage) || IsContextLengthError(e.ProviderCode);

    [GeneratedRegex(@"context[_ ]length[_ ]exceeded|context length|context window|maximum context|n_ctx|exceeds? (the )?(available )?context|prompt is too long|too many tokens|input is too long|request too large|reduce the length|maximum number of tokens|token limit|longer than the model", RegexOptions.IgnoreCase)]
    private static partial Regex Pattern();
}

/// <summary>Rough token count for budgeting only (chars / 4). Results are marked estimated.</summary>
public static class TokenEstimate
{
    public static int Count(string? text) => string.IsNullOrEmpty(text) ? 0 : (text.Length + 3) / 4;

    public static int Count(IEnumerable<LlmMessage> messages) =>
        messages.Sum(m => Count(m.Text) + 4 + (m.Images?.Count ?? 0) * 765 + (m.ToolCalls?.Sum(c => Count(c.Name) + Count(c.ArgumentsJson)) ?? 0));

    public static LlmUsage Estimate(IEnumerable<LlmMessage> input, string? output) =>
        new(Count(input), Count(output), null, null, Estimated: true);

    /// <summary>Cuts <paramref name="text"/> to about <paramref name="maxTokens"/> tokens, marking the cut.</summary>
    public static string Truncate(string text, int maxTokens, string marker = "…[cut]")
    {
        var maxChars = Math.Max(0, maxTokens * 4);
        return text.Length <= maxChars ? text : string.Concat(text.AsSpan(0, maxChars), marker);
    }
}

/// <summary>Task prefixes some embedding families need (LLM-016). Taken from ahistory SessionText.</summary>
public static class EmbeddingPrefixes
{
    /// <summary>The prefix for <paramref name="model"/> and <paramref name="role"/>, or "" when the family needs none.</summary>
    public static string For(string? model, EmbeddingRole role)
    {
        var m = (model ?? "").ToLowerInvariant();
        if (m.Contains("nomic")) return role == EmbeddingRole.Query ? "search_query: " : "search_document: ";
        if (Regex.IsMatch(m, @"(^|[^a-z0-9])e5([^a-z0-9]|$)")) return role == EmbeddingRole.Query ? "query: " : "passage: ";
        if (m.Contains("mxbai-embed")) return role == EmbeddingRole.Query ? "Represent this sentence for searching relevant passages: " : "";
        return "";
    }

    public static IReadOnlyList<string> Apply(IReadOnlyList<string> inputs, string? model, EmbeddingRole role)
    {
        var p = For(model, role);
        return p.Length == 0 ? inputs : inputs.Select(i => i.StartsWith(p, StringComparison.Ordinal) ? i : p + i).ToList();
    }
}

/// <summary>
/// Relays one string field of a JSON object while the object is still streaming (achat ReplyStreamer).
/// Push raw deltas; get back the decoded characters of the field's value as they arrive.
/// </summary>
public sealed class StreamingJsonField
{
    private readonly string _key;
    private readonly StringBuilder _buffer = new();
    private int _scan;
    private int _state; // 0 looking for key, 1 in value, 2 done
    private bool _escape;
    private string? _unicode;

    public StreamingJsonField(string fieldName) => _key = "\"" + fieldName + "\"";

    public bool Done => _state == 2;

    public string Push(string delta)
    {
        _buffer.Append(delta);
        var output = new StringBuilder();
        while (_scan < _buffer.Length && _state != 2)
        {
            if (_state == 0)
            {
                var s = _buffer.ToString();
                var k = s.IndexOf(_key, StringComparison.Ordinal);
                if (k < 0) return output.ToString();
                var i = k + _key.Length;
                while (i < s.Length && (char.IsWhiteSpace(s[i]) || s[i] == ':')) i++;
                if (i >= s.Length) return output.ToString();
                if (s[i] != '"') { _state = 2; return output.ToString(); }
                _scan = i + 1;
                _state = 1;
                continue;
            }
            var c = _buffer[_scan++];
            if (_unicode is not null)
            {
                _unicode += c;
                if (_unicode.Length == 4)
                {
                    output.Append((char)Convert.ToInt32(_unicode, 16));
                    _unicode = null;
                }
                continue;
            }
            if (_escape)
            {
                _escape = false;
                switch (c)
                {
                    case 'n': output.Append('\n'); break;
                    case 't': output.Append('\t'); break;
                    case 'r': output.Append('\r'); break;
                    case 'b': output.Append('\b'); break;
                    case 'f': output.Append('\f'); break;
                    case 'u': _unicode = ""; break;
                    default: output.Append(c); break;
                }
                continue;
            }
            if (c == '\\') { _escape = true; continue; }
            if (c == '"') { _state = 2; break; }
            output.Append(c);
        }
        return output.ToString();
    }
}
