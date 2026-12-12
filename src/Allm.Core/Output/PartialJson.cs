using System.Text.Json;

namespace Allm.Output;

/// <summary>
/// Recovers what is usable from JSON cut off by the token cap or a dropped stream (LLM-006).
/// </summary>
public static class PartialJson
{
    /// <summary>
    /// The complete top-level elements of a (possibly truncated) JSON array. If the array is a
    /// property of an object (<c>{"items":[...</c>), pass <paramref name="property"/> to look inside it.
    /// Returns the elements and whether the array was complete.
    /// </summary>
    public static (IReadOnlyList<JsonElement> Items, bool Complete) SalvageArray(string? text, string? property = null)
    {
        var items = new List<JsonElement>();
        if (string.IsNullOrWhiteSpace(text)) return (items, false);
        text = ThinkStripper.Strip(text);

        var start = FindArrayStart(text, property);
        if (start < 0) return (items, false);

        var i = start + 1;
        while (i < text.Length)
        {
            i = SkipWhitespaceAndCommas(text, i);
            if (i >= text.Length) return (items, false);
            var c = text[i];
            if (c == ']') return (items, true);

            int end;
            if (c is '{' or '[') end = JsonExtract.MatchEnd(text, i);
            else if (c == '"') end = StringEnd(text, i);
            else end = ScalarEnd(text, i);
            if (end < 0) return (items, false);

            var slice = text[i..(end + 1)];
            try
            {
                using var doc = JsonDocument.Parse(slice, LenientJson.DocumentOptions);
                items.Add(doc.RootElement.Clone());
            }
            catch (JsonException)
            {
                return (items, false);
            }
            i = end + 1;
        }
        return (items, false);
    }

    /// <summary>Deserializes each salvaged element; elements that do not fit <typeparamref name="T"/> are skipped.</summary>
    public static (IReadOnlyList<T> Items, bool Complete) SalvageArray<T>(string? text, string? property = null, JsonSerializerOptions? options = null)
    {
        var (elements, complete) = SalvageArray(text, property);
        var list = new List<T>();
        foreach (var e in elements)
        {
            try
            {
                if (e.Deserialize<T>(options ?? LenientJson.SerializerOptions) is { } v) list.Add(v);
            }
            catch (JsonException)
            {
                complete = false;
            }
        }
        return (list, complete);
    }

    private static int FindArrayStart(string text, string? property)
    {
        if (property is null)
        {
            for (var i = 0; i < text.Length; i++)
            {
                if (text[i] == '[') return i;
                if (text[i] == '{')
                {
                    // An object first: take its first array-valued property.
                    var colon = text.IndexOf(':', i);
                    while (colon >= 0)
                    {
                        var j = colon + 1;
                        while (j < text.Length && char.IsWhiteSpace(text[j])) j++;
                        if (j < text.Length && text[j] == '[') return j;
                        colon = text.IndexOf(':', colon + 1);
                    }
                    return -1;
                }
            }
            return -1;
        }
        var key = "\"" + property + "\"";
        var k = text.IndexOf(key, StringComparison.Ordinal);
        if (k < 0) return -1;
        var after = text.IndexOf('[', k + key.Length);
        return after;
    }

    private static int SkipWhitespaceAndCommas(string text, int i)
    {
        while (i < text.Length && (char.IsWhiteSpace(text[i]) || text[i] == ',')) i++;
        return i;
    }

    private static int StringEnd(string text, int start)
    {
        var escape = false;
        for (var i = start + 1; i < text.Length; i++)
        {
            if (escape) { escape = false; continue; }
            if (text[i] == '\\') escape = true;
            else if (text[i] == '"') return i;
        }
        return -1;
    }

    private static int ScalarEnd(string text, int start)
    {
        var i = start;
        while (i < text.Length && text[i] != ',' && text[i] != ']' && !char.IsWhiteSpace(text[i])) i++;
        return i >= text.Length ? -1 : i - 1;
    }
}
