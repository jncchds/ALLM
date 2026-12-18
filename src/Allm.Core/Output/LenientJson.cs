using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace Allm.Output;

/// <summary>
/// Readers for model-written JSON (LLM-013): numbers written as strings, <c>1.0</c> where an int is
/// expected, trailing commas and comments.
/// </summary>
public static partial class LenientJson
{
    public static readonly JsonDocumentOptions DocumentOptions = new()
    {
        AllowTrailingCommas = true,
        CommentHandling = JsonCommentHandling.Skip,
    };

    /// <summary>Serializer options: case-insensitive names, numbers from strings, ints from <c>1.0</c>, trailing commas.</summary>
    public static readonly JsonSerializerOptions SerializerOptions = Create();

    private static JsonSerializerOptions Create()
    {
        var o = new JsonSerializerOptions
        {
            PropertyNameCaseInsensitive = true,
            AllowTrailingCommas = true,
            ReadCommentHandling = JsonCommentHandling.Skip,
            NumberHandling = JsonNumberHandling.AllowReadingFromString,
        };
        o.Converters.Add(new LenientIntConverter());
        o.Converters.Add(new LenientLongConverter());
        o.Converters.Add(new JsonStringEnumConverter());
        o.MakeReadOnly(populateMissingResolver: true);
        return o;
    }

    /// <summary>An int from a number (<c>1</c>, <c>1.0</c>) or a string (<c>"1"</c>, <c>"1.0"</c>). Null when it is neither.</summary>
    public static int? GetInt(JsonElement e)
    {
        var d = GetDouble(e);
        return d is { } v && Math.Abs(v - Math.Round(v)) < 1e-9 && v is >= int.MinValue and <= int.MaxValue ? (int)Math.Round(v) : null;
    }

    public static double? GetDouble(JsonElement e) => e.ValueKind switch
    {
        JsonValueKind.Number => e.GetDouble(),
        JsonValueKind.String when double.TryParse(e.GetString()?.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var d) => d,
        _ => null,
    };

    public static bool? GetBool(JsonElement e) => e.ValueKind switch
    {
        JsonValueKind.True => true,
        JsonValueKind.False => false,
        JsonValueKind.String => e.GetString()?.Trim().ToLowerInvariant() switch
        {
            "true" or "yes" or "1" => true,
            "false" or "no" or "0" => false,
            _ => null,
        },
        JsonValueKind.Number => e.GetDouble() != 0,
        _ => null,
    };

    /// <summary>A string from a string, a number or a bool; null otherwise.</summary>
    public static string? GetString(JsonElement e) => e.ValueKind switch
    {
        JsonValueKind.String => e.GetString(),
        JsonValueKind.Number or JsonValueKind.True or JsonValueKind.False => e.GetRawText(),
        _ => null,
    };

    /// <summary>
    /// Any value as text, for fields that are shown or stored as prose: an array becomes its items joined
    /// with ", " (empty ones left out), null becomes "", an object its JSON. <see cref="GetString"/> is the strict one.
    /// </summary>
    public static string Text(JsonElement e) => e.ValueKind switch
    {
        JsonValueKind.String => e.GetString() ?? "",
        JsonValueKind.Null or JsonValueKind.Undefined => "",
        JsonValueKind.Array => string.Join(", ", e.EnumerateArray().Select(Text).Where(s => s.Length > 0)),
        _ => e.GetRawText(),
    };

    /// <summary>The property <paramref name="name"/> as text (see <see cref="Text(JsonElement)"/>); "" when it is missing.</summary>
    public static string Text(JsonElement obj, string name) => TryGet(obj, name, out var v) ? Text(v) : "";

    /// <summary>
    /// The number a value holds, however it is written: <c>2.6</c> is rounded, <c>"Chapter 3"</c> is 3.
    /// Null when there is none. <see cref="GetInt"/> is the strict one.
    /// </summary>
    public static int? Int(JsonElement e)
    {
        if (GetDouble(e) is { } d) return Round(d);
        if (e.ValueKind != JsonValueKind.String) return null;
        var m = FirstNumber().Match(e.GetString()!);
        return m.Success ? Round(double.Parse(m.Value, CultureInfo.InvariantCulture)) : null;

        static int? Round(double d) => Math.Round(d) is >= int.MinValue and <= int.MaxValue and var r ? (int)r : null;
    }

    /// <summary>The property <paramref name="name"/> as a number (see <see cref="Int(JsonElement)"/>); null when it is missing.</summary>
    public static int? Int(JsonElement obj, string name) => TryGet(obj, name, out var v) ? Int(v) : null;

    /// <summary>A minus counts only where it isn't a hyphen ("Chapter-3").</summary>
    [GeneratedRegex(@"(?:(?<!\w)-)?[0-9]+(?:\.[0-9]+)?")]
    private static partial Regex FirstNumber();

    /// <summary>A property, matched case-insensitively.</summary>
    public static bool TryGet(JsonElement obj, string name, out JsonElement value)
    {
        value = default;
        if (obj.ValueKind != JsonValueKind.Object) return false;
        if (obj.TryGetProperty(name, out value)) return true;
        foreach (var p in obj.EnumerateObject())
            if (string.Equals(p.Name, name, StringComparison.OrdinalIgnoreCase)) { value = p.Value; return true; }
        return false;
    }

    private sealed class LenientIntConverter : JsonConverter<int>
    {
        public override int Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
        {
            var d = ReadDouble(ref reader);
            return checked((int)Math.Round(d));
        }

        public override void Write(Utf8JsonWriter writer, int value, JsonSerializerOptions options) => writer.WriteNumberValue(value);
    }

    private sealed class LenientLongConverter : JsonConverter<long>
    {
        public override long Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
        {
            if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt64(out var l)) return l;
            return checked((long)Math.Round(ReadDouble(ref reader)));
        }

        public override void Write(Utf8JsonWriter writer, long value, JsonSerializerOptions options) => writer.WriteNumberValue(value);
    }

    private static double ReadDouble(ref Utf8JsonReader reader) => reader.TokenType switch
    {
        JsonTokenType.Number => reader.GetDouble(),
        JsonTokenType.String when double.TryParse(reader.GetString()?.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var d) => d,
        _ => throw new JsonException($"Expected a number, got {reader.TokenType}."),
    };
}
