using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Allm.Output;

/// <summary>
/// Readers for model-written JSON (LLM-013): numbers written as strings, <c>1.0</c> where an int is
/// expected, trailing commas and comments.
/// </summary>
public static class LenientJson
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
