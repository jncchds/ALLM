using System.Text;

namespace Allm.Output;

/// <summary>
/// Separates inline reasoning (<c>&lt;think&gt;</c>, <c>&lt;thinking&gt;</c>, <c>&lt;thought&gt;</c>, <c>&lt;reasoning&gt;</c>)
/// from the visible answer (LLM-015). Handles a lone closing tag, which chat templates
/// produce when they open the think block inside the prompt.
/// </summary>
public static class ThinkStripper
{
    internal static readonly string[] TagNames = ["think", "thinking", "thought", "reasoning"];

    /// <summary>Splits a complete text into (visible answer, reasoning or null).</summary>
    public static (string Text, string? Reasoning) Split(string? text)
    {
        if (string.IsNullOrEmpty(text)) return ("", null);
        var splitter = new ThinkSplitter();
        var (t, r) = splitter.Push(text);
        var (t2, r2) = splitter.Flush();
        var visible = (t + t2).Trim();
        var reasoning = (r + r2).Trim();
        return (visible, reasoning.Length == 0 ? null : reasoning);
    }

    /// <summary>The visible answer only.</summary>
    public static string Strip(string? text) => Split(text).Text;
}

/// <summary>
/// Streaming-safe think splitter: feed deltas in, get (text, reasoning) deltas out.
/// A tag split across two deltas is held back until it can be decided.
/// </summary>
public sealed class ThinkSplitter
{
    private readonly StringBuilder _pending = new();
    private bool _inThink;
    private string? _openTag;

    public (string Text, string Reasoning) Push(string delta)
    {
        _pending.Append(delta);
        var text = new StringBuilder();
        var reasoning = new StringBuilder();
        Drain(text, reasoning, final: false);
        return (text.ToString(), reasoning.ToString());
    }

    public (string Text, string Reasoning) Flush()
    {
        var text = new StringBuilder();
        var reasoning = new StringBuilder();
        Drain(text, reasoning, final: true);
        if (_pending.Length > 0)
        {
            (_inThink ? reasoning : text).Append(_pending);
            _pending.Clear();
        }
        return (text.ToString(), reasoning.ToString());
    }

    private void Drain(StringBuilder text, StringBuilder reasoning, bool final)
    {
        while (_pending.Length > 0)
        {
            var s = _pending.ToString();
            var lt = s.IndexOf('<');
            if (lt < 0)
            {
                Emit(s, text, reasoning);
                _pending.Clear();
                return;
            }
            if (lt > 0)
            {
                Emit(s[..lt], text, reasoning);
                _pending.Remove(0, lt);
                continue;
            }
            // s starts with '<'
            var gt = s.IndexOf('>');
            if (gt < 0)
            {
                if (!final && s.Length < 16 && CouldBeTag(s)) return; // wait for more
                Emit("<", text, reasoning);
                _pending.Remove(0, 1);
                continue;
            }
            var tag = s[1..gt].Trim().ToLowerInvariant();
            var closing = tag.StartsWith('/');
            var name = closing ? tag[1..].Trim() : tag;
            if (Array.IndexOf(ThinkStripper.TagNames, name) < 0)
            {
                Emit(s[..(gt + 1)], text, reasoning);
                _pending.Remove(0, gt + 1);
                continue;
            }
            _pending.Remove(0, gt + 1);
            if (!closing)
            {
                _inThink = true;
                _openTag = name;
            }
            else if (_inThink)
            {
                _inThink = false;
                _openTag = null;
            }
            else
            {
                // Lone closing tag: the text before it was reasoning. Text already returned by an
                // earlier Push cannot be taken back; the aggregated answer (ThinkStripper.Split on
                // the whole text) is always right.
                reasoning.Append(text);
                text.Clear();
            }
        }
    }

    private void Emit(string s, StringBuilder text, StringBuilder reasoning)
    {
        if (_inThink) reasoning.Append(s);
        else
        {
            text.Append(s);
        }
    }

    private static bool CouldBeTag(string s)
    {
        var body = s[1..].TrimStart('/').ToLowerInvariant();
        foreach (var n in ThinkStripper.TagNames)
            if (n.StartsWith(body, StringComparison.Ordinal) || body.StartsWith(n, StringComparison.Ordinal)) return true;
        return body.Length == 0;
    }

    /// <summary>True while inside an open think block.</summary>
    public bool InThink => _inThink;

    internal string? OpenTag => _openTag;
}
