using System.Text.Json;

namespace Allm.Output;

/// <summary>
/// Finds nesting in a tool or JSON schema (LLM-012). LM Studio and llama.cpp compile the schema
/// into a decoding grammar, and nested objects or arrays of objects have crashed that step.
/// </summary>
public static class SchemaCheck
{
    /// <summary>Paths of properties that hold an object or an array of objects, for example <c>subject</c> or <c>asserts[]</c>.</summary>
    public static IReadOnlyList<string> FindNesting(JsonElement schema)
    {
        var found = new List<string>();
        if (schema.ValueKind == JsonValueKind.Object && schema.TryGetProperty("properties", out var props) && props.ValueKind == JsonValueKind.Object)
            foreach (var p in props.EnumerateObject())
            {
                if (HasType(p.Value, "object") || p.Value.TryGetProperty("properties", out _)) found.Add(p.Name);
                else if (HasType(p.Value, "array") && p.Value.TryGetProperty("items", out var items)
                         && (HasType(items, "object") || items.TryGetProperty("properties", out _))) found.Add(p.Name + "[]");
            }
        return found;
    }

    /// <summary>True when every tool schema is flat.</summary>
    public static bool IsFlat(IEnumerable<LlmToolDefinition> tools) => tools.All(t => FindNesting(t.Parameters).Count == 0);

    private static bool HasType(JsonElement e, string type)
    {
        if (e.ValueKind != JsonValueKind.Object || !e.TryGetProperty("type", out var t)) return false;
        return t.ValueKind switch
        {
            JsonValueKind.String => t.GetString() == type,
            JsonValueKind.Array => t.EnumerateArray().Any(x => x.GetString() == type),
            _ => false,
        };
    }
}
