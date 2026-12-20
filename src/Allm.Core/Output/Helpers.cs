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
/// Relays one top-level string field of a JSON object while the object is still streaming (achat ReplyStreamer).
/// Push raw deltas; get back the decoded characters of the field's value as they arrive. Text before the
/// object, such as prose or a code fence, is skipped; see <see cref="PassPlainText"/> for answers without one.
/// Broken JSON never throws.
/// </summary>
public sealed class StreamingJsonField(string fieldName)
{
    private enum State { Start, Plain, Outside, Key, Value, Done }

    private readonly StringBuilder _value = new();
    private readonly StringBuilder _held = new(); // the start of the answer, until it is known to be JSON or plain text
    private readonly StringBuilder _key = new();
    private State _state = State.Start;
    private int _ticks;        // length of the fence at the start of the answer
    private bool _fenceLine;   // in the rest of the fence's line
    private int _nested;       // open brackets inside a top-level value
    private bool _inString;
    private bool _escape;
    private int _hexLeft;
    private int _hex;

    /// <summary>
    /// Pass an answer through unchanged when it isn't JSON: its first non-blank character, after an optional
    /// ``` fence line, is not <c>{</c>. Off by default: such text is skipped until an object starts. An answer
    /// that ends before this is decided (only blanks, or only a fence line) gives nothing.
    /// </summary>
    public bool PassPlainText { get; init; }

    /// <summary>The field's value was read to its end, or it is not a string. Never true for plain text.</summary>
    public bool Done => _state == State.Done;

    /// <summary>The start of a JSON object was found. It says nothing about the rest being valid.</summary>
    public bool IsJson { get; private set; }

    /// <summary>Everything <see cref="Push"/> has returned so far: the value, or its beginning when the answer was cut or broken.</summary>
    public string Value => _value.ToString();

    public string Push(string delta)
    {
        var before = _value.Length;
        foreach (var c in delta)
        {
            if (_state == State.Done) break;
            Step(c);
        }
        return _value.ToString(before, _value.Length - before);
    }

    private bool IsField => _key.Equals(fieldName);

    private void Step(char c)
    {
        if (_inString) InString(c);
        else if (_state == State.Plain) _value.Append(c);
        else if (_state == State.Start && PassPlainText) Start(c);
        else if (_state is State.Start or State.Outside) { if (c == '{') Open(); }
        else if (_nested > 0) Nested(c);
        else if (_state == State.Key) KeyPosition(c);
        else ValuePosition(c);
    }

    private void Open()
    {
        IsJson = true;
        _held.Clear();
        _state = State.Key;
        _key.Clear();
    }

    private void Start(char c)
    {
        if (c == '{' && _ticks is 0 or >= 3) { Open(); return; }
        _held.Append(c);
        if (_fenceLine)
        {
            if (c == '\n') _fenceLine = false;
            if (c != '`') return; // a backtick after the language: inline code, not a fence
        }
        else if (c == '`' && (_ticks == 0 || _held[^2] == '`'))
        {
            _ticks++;
            return;
        }
        else if (_ticks >= 3 && _held[^2] == '`')
        {
            _fenceLine = c != '\n';
            return;
        }
        else if (_ticks is 0 or >= 3 && char.IsWhiteSpace(c)) return;
        _state = State.Plain;
        _value.Append(_held);
        _held.Clear();
    }

    private void KeyPosition(char c)
    {
        switch (c)
        {
            case '"': _key.Clear(); _inString = true; break;
            case ':': _state = State.Value; break;
            case '}': _state = State.Outside; break;
            case '{': _key.Clear(); break; // never valid here: "{{" or a brace in prose, so the object starts now
        }
    }

    private void ValuePosition(char c)
    {
        if (char.IsWhiteSpace(c) || c == ':') return;
        if (c == '"') _inString = true;
        else if (IsField) _state = State.Done;
        else if (c is '{' or '[') _nested = 1;
        else if (c == ',') _state = State.Key;
        else if (c == '}') _state = State.Outside;
    }

    private void Nested(char c)
    {
        if (c == '"') _inString = true;
        else if (c is '{' or '[') _nested++;
        else if (c is '}' or ']' && --_nested == 0) _state = State.Key;
    }

    private void InString(char c)
    {
        if (_hexLeft > 0)
        {
            if (char.IsAsciiHexDigit(c))
            {
                _hex = _hex * 16 + Convert.ToInt32(c.ToString(), 16);
                if (--_hexLeft == 0) Char((char)_hex);
                return;
            }
            _hexLeft = 0;
            Char('\uFFFD'); // a broken \u escape; c itself is read as usual, it may end the string
        }
        if (_escape)
        {
            _escape = false;
            switch (c)
            {
                case 'n': Char('\n'); break;
                case 't': Char('\t'); break;
                case 'r': Char('\r'); break;
                case 'b': Char('\b'); break;
                case 'f': Char('\f'); break;
                case 'u': _hexLeft = 4; _hex = 0; break;
                default: Char(c); break;
            }
        }
        else if (c == '\\') _escape = true;
        else if (c != '"') Char(c);
        else
        {
            _inString = false;
            // After a top-level value comes a key, also when the model forgot the comma.
            if (_state == State.Value && _nested == 0) _state = IsField ? State.Done : State.Key;
        }
    }

    private void Char(char c)
    {
        if (_state == State.Key) _key.Append(c);
        else if (_nested == 0 && IsField) _value.Append(c);
    }
}
