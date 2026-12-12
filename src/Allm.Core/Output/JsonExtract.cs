using System.Diagnostics.CodeAnalysis;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Allm.Output;

/// <summary>
/// Finds the JSON in a model answer (LLM-013): the whole text, then a fenced block, then the first
/// balanced object or array found by a bracket scan that respects strings. Never "first <c>{</c>
/// to last <c>}</c>", which breaks on prose with braces or on two objects.
/// </summary>
public static partial class JsonExtract
{
    /// <summary>The JSON text, or null. Think blocks are stripped first.</summary>
    public static string? Find(string? text)
    {
        if (string.IsNullOrWhiteSpace(text)) return null;
        text = ThinkStripper.Strip(text).Trim();
        if (text.Length == 0) return null;
        if (IsValid(text)) return text;

        foreach (Match m in Fence().Matches(text))
        {
            var inner = m.Groups["body"].Value.Trim();
            if (IsValid(inner)) return inner;
            if (FindBalanced(inner, validate: true) is { } inFence) return inFence;
        }
        return FindBalanced(text, validate: true);
    }

    /// <summary>Parses the JSON in <paramref name="text"/> leniently (trailing commas, comments).</summary>
    public static bool TryParse(string? text, [NotNullWhen(true)] out JsonDocument? document)
    {
        document = null;
        var json = Find(text);
        if (json is null) return false;
        try
        {
            document = JsonDocument.Parse(json, LenientJson.DocumentOptions);
            return true;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    /// <summary>Deserializes the JSON in <paramref name="text"/> with lenient number handling. Throws <see cref="LlmException"/> (BadResponse) when there is none: a silent null is a hidden failure (LLM-014).</summary>
    public static T Deserialize<T>(string? text, JsonSerializerOptions? options = null)
    {
        var json = Find(text) ?? throw new LlmException(LlmErrorKind.BadResponse, "The answer has no JSON.");
        try
        {
            return JsonSerializer.Deserialize<T>(json, options ?? LenientJson.SerializerOptions)
                ?? throw new LlmException(LlmErrorKind.BadResponse, "The answer's JSON is null.");
        }
        catch (JsonException e)
        {
            throw new LlmException(LlmErrorKind.BadResponse, $"The answer's JSON does not match {typeof(T).Name}: {e.Message}", e);
        }
    }

    public static bool TryDeserialize<T>(string? text, [NotNullWhen(true)] out T? value, out string? error, JsonSerializerOptions? options = null)
    {
        try
        {
            value = Deserialize<T>(text, options)!;
            error = null;
            return true;
        }
        catch (LlmException e)
        {
            value = default;
            error = e.Message;
            return false;
        }
    }

    /// <summary>The first balanced <c>{...}</c> or <c>[...]</c>, scanning string literals correctly.</summary>
    public static string? FindBalanced(string text, bool validate)
    {
        for (var start = 0; start < text.Length; start++)
        {
            var c = text[start];
            if (c != '{' && c != '[') continue;
            var end = MatchEnd(text, start);
            if (end < 0) continue;
            var candidate = text[start..(end + 1)];
            if (!validate || IsValid(candidate)) return candidate;
        }
        return null;
    }

    /// <summary>Index of the bracket closing the one at <paramref name="start"/>, or -1.</summary>
    internal static int MatchEnd(string text, int start)
    {
        var stack = new Stack<char>();
        var inString = false;
        var escape = false;
        for (var i = start; i < text.Length; i++)
        {
            var c = text[i];
            if (inString)
            {
                if (escape) escape = false;
                else if (c == '\\') escape = true;
                else if (c == '"') inString = false;
                continue;
            }
            switch (c)
            {
                case '"': inString = true; break;
                case '{': stack.Push('}'); break;
                case '[': stack.Push(']'); break;
                case '}' or ']':
                    if (stack.Count == 0 || stack.Pop() != c) return -1;
                    if (stack.Count == 0) return i;
                    break;
            }
        }
        return -1;
    }

    private static bool IsValid(string s)
    {
        if (s.Length == 0 || (s[0] != '{' && s[0] != '[')) return false;
        try
        {
            using var _ = JsonDocument.Parse(s, LenientJson.DocumentOptions);
            return true;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    [GeneratedRegex(@"```[a-zA-Z0-9_-]*[ \t]*\r?\n?(?<body>.*?)```", RegexOptions.Singleline)]
    private static partial Regex Fence();
}
