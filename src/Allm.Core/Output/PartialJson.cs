using System.Text.Json;

namespace Allm.Output;

/// <summary>
/// Recovers what is usable from JSON cut off by the token cap or a dropped stream (LLM-006).
/// </summary>
public static class PartialJson
{
    /// <summary>Most '[' looked at before giving up, so a degenerate answer costs little.</summary>
    private const int MaxProbes = 64;

    /// <summary>
    /// The complete top-level elements of a (possibly truncated) JSON array. If the array is a
    /// property of an object (<c>{"items":[...</c>), pass <paramref name="property"/> to look inside it.
    /// Without one, the first array of objects is taken, so brackets in prose ("the [requested] list")
    /// don't hide it; other arrays are returned only when there is none.
    /// Returns the elements and whether the array was complete.
    /// </summary>
    public static (IReadOnlyList<JsonElement> Items, bool Complete) SalvageArray(string? text, string? property = null)
    {
        if (string.IsNullOrWhiteSpace(text)) return ([], false);
        text = ThinkStripper.Strip(text);
        var first = Read(text, FindArrayStart(text, property));
        if (property is not null) return (first.Items, first.Complete);

        var (objects, empty) = Probe(text, insideArrays: false);
        var best = objects ?? (first.Items.Count > 0 ? first : empty ?? first);
        return (best.Items, best.Complete);
    }

    /// <summary>
    /// The salvaged array as JSON text that any parser takes, closed after its last complete element;
    /// "" when there is none. Without <paramref name="property"/> only an array of objects counts, or an
    /// empty array when there is nothing else: an array of strings or numbers in an answer is as likely prose.
    /// </summary>
    public static (string Json, bool Complete) SalvageArrayJson(string? text, string? property = null)
    {
        if (string.IsNullOrWhiteSpace(text)) return ("", false);
        text = ThinkStripper.Strip(text);
        Found? found;
        if (property is not null)
        {
            found = Read(text, FindArrayStart(text, property));
        }
        else
        {
            var (objects, empty) = Probe(text, insideArrays: true);
            found = objects ?? empty;
        }
        return found is not { } f || (f.Items.Count == 0 && !f.Complete) ? ("", false) : (Json(text, f), f.Complete);
    }

    /// <summary>The array's own text when it is strict JSON, otherwise (trailing commas, comments) its elements written anew.</summary>
    private static string Json(string text, Found f)
    {
        var own = f.Complete ? text[f.Start..(f.Stop + 1)] : text[f.Start..f.LastEnd] + "]";
        try
        {
            using var _ = JsonDocument.Parse(own);
            return own;
        }
        catch (JsonException)
        {
            return JsonSerializer.Serialize(f.Items, Readable);
        }
    }

    private static readonly JsonSerializerOptions Readable = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    /// <summary>One array read from <c>text[Start]</c>: LastEnd is just after its last complete element, Stop where reading ended.</summary>
    private readonly record struct Found(IReadOnlyList<JsonElement> Items, bool Complete, int Start, int LastEnd, int Stop);

    /// <summary>
    /// The first array of objects, and the first empty array. An array cut inside its first object ends
    /// the search with nothing: a list within that object is not the answer. With
    /// <paramref name="insideArrays"/> false, an array that has elements is not searched for another.
    /// </summary>
    private static (Found? Objects, Found? Empty) Probe(string text, bool insideArrays)
    {
        Found? empty = null;
        var from = 0;
        for (var i = 0; i < MaxProbes && from < text.Length; i++)
        {
            var start = text.IndexOf('[', from);
            if (start < 0) break;
            var f = Read(text, start);
            if (f.Items.Count > 0 && f.Items.All(e => e.ValueKind == JsonValueKind.Object)) return (f, null);
            if (f.Items.Count == 0 && f.Complete) empty ??= f;

            from = start + 1;
            if (f.Items.Count == 0 && !f.Complete && StartsObject(text, f.Stop))
            {
                var end = JsonExtract.MatchEnd(text, f.Stop);
                if (end < 0) return (null, null);
                from = end + 1;
            }
            else if (f.Items.Count > 0 && !insideArrays)
            {
                from = Math.Max(from, f.Stop);
            }
        }
        return (null, empty);
    }

    /// <summary>A <c>{"</c>: the start of a JSON object, not a brace in prose.</summary>
    private static bool StartsObject(string text, int i)
    {
        if (i >= text.Length || text[i] != '{') return false;
        do i++; while (i < text.Length && char.IsWhiteSpace(text[i]));
        return i < text.Length && text[i] == '"';
    }

    private static Found Read(string text, int start)
    {
        var items = new List<JsonElement>();
        if (start < 0) return new(items, false, 0, 0, 0);

        var i = start + 1;
        var lastEnd = i;
        while (true)
        {
            i = SkipWhitespaceAndCommas(text, i);
            if (i >= text.Length) break;
            var c = text[i];
            if (c == ']') return new(items, true, start, lastEnd, i);

            int end;
            if (c is '{' or '[') end = JsonExtract.MatchEnd(text, i);
            else if (c == '"') end = StringEnd(text, i);
            else end = ScalarEnd(text, i);
            if (end < 0) break;

            try
            {
                using var doc = JsonDocument.Parse(text[i..(end + 1)], LenientJson.DocumentOptions);
                items.Add(doc.RootElement.Clone());
            }
            catch (JsonException)
            {
                break;
            }
            lastEnd = i = end + 1;
        }
        return new(items, false, start, lastEnd, i);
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
