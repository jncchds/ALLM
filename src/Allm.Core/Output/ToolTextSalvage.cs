using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Allm.Output;

/// <summary>
/// Recovers tool calls a local model wrote into its text instead of the tool-call field (LLM-009),
/// and removes the markers so they never reach a user. Recognised forms:
/// <list type="bullet">
/// <item><c>&lt;|tool_call|&gt;call:name({...})&lt;|tool_call|&gt;</c> (LM Studio + Gemma), with bare keys repaired</item>
/// <item><c>&lt;tool_call&gt;{"name":..,"arguments":{..}}&lt;/tool_call&gt;</c> (Hermes, Qwen)</item>
/// <item><c>[TOOL_CALLS][{"name":..,"arguments":{..}}]</c> (Mistral)</item>
/// </list>
/// Only names of offered tools are accepted.
/// </summary>
public static partial class ToolTextSalvage
{
    public static (string Text, IReadOnlyList<LlmToolCall> Calls) Extract(string? text, IEnumerable<string> toolNames)
    {
        if (string.IsNullOrEmpty(text)) return (text ?? "", []);
        var names = new HashSet<string>(toolNames, StringComparer.Ordinal);
        if (names.Count == 0) return (text, []);
        var calls = new List<LlmToolCall>();
        var n = 0;

        string NextId() => $"salvaged_{++n}";

        text = GemmaCall().Replace(text, m =>
        {
            var name = m.Groups["name"].Value;
            if (!names.Contains(name)) return m.Value;
            var args = RepairBareKeys(m.Groups["args"].Value.Trim());
            calls.Add(new LlmToolCall { Id = NextId(), Name = name, ArgumentsJson = args, Salvaged = true });
            return "";
        });

        text = TaggedCall().Replace(text, m =>
        {
            var found = ReadNameArgs(m.Groups["json"].Value, names).ToList();
            if (found.Count == 0) return m.Value;
            calls.AddRange(found.Select(f => new LlmToolCall { Id = NextId(), Name = f.Name, ArgumentsJson = f.Args, Salvaged = true }));
            return "";
        });

        var mistral = text.IndexOf("[TOOL_CALLS]", StringComparison.Ordinal);
        if (mistral >= 0)
        {
            var arrStart = text.IndexOf('[', mistral + "[TOOL_CALLS]".Length);
            var end = arrStart < 0 ? -1 : JsonExtract.MatchEnd(text, arrStart);
            if (end > 0)
            {
                var found = ReadNameArgs(text[arrStart..(end + 1)], names).ToList();
                if (found.Count > 0)
                {
                    calls.AddRange(found.Select(f => new LlmToolCall { Id = NextId(), Name = f.Name, ArgumentsJson = f.Args, Salvaged = true }));
                    text = text.Remove(mistral, end + 1 - mistral);
                }
            }
        }

        // Stray markers left behind are never shown.
        text = StrayMarker().Replace(text, "");
        return (text.Trim(), calls);
    }

    private static IEnumerable<(string Name, string Args)> ReadNameArgs(string json, HashSet<string> names)
    {
        JsonNode? node;
        try { node = JsonNode.Parse(json, documentOptions: LenientJson.DocumentOptions); }
        catch (JsonException) { yield break; }
        var list = node is JsonArray a ? a.ToList() : [node];
        foreach (var item in list)
        {
            if (item is not JsonObject o) continue;
            var name = (o["name"] ?? o["function"]?["name"])?.GetValue<string>();
            if (name is null || !names.Contains(name)) continue;
            var args = o["arguments"] ?? o["parameters"] ?? o["function"]?["arguments"];
            var argsJson = args switch
            {
                null => "{}",
                JsonValue v when v.TryGetValue<string>(out var s) => s,
                _ => args.ToJsonString(),
            };
            yield return (name, argsJson);
        }
    }

    /// <summary>Quotes bare object keys: <c>{name: "x"}</c> becomes <c>{"name": "x"}</c>. Leaves valid JSON unchanged.</summary>
    public static string RepairBareKeys(string json)
    {
        if (json.Length == 0) return "{}";
        try
        {
            using var _ = JsonDocument.Parse(json, LenientJson.DocumentOptions);
            return json;
        }
        catch (JsonException)
        {
            var repaired = BareKey().Replace(json, "$1\"$2\"$3");
            repaired = repaired.Replace("<|\"|>", "\"", StringComparison.Ordinal);
            return repaired;
        }
    }

    [GeneratedRegex(@"<\|tool_call\|>\s*call:(?<name>[A-Za-z0-9_\-\.]+)\s*\((?<args>.*?)\)\s*(<\|tool_call\|>|<\|/tool_call\|>|$)", RegexOptions.Singleline)]
    private static partial Regex GemmaCall();

    [GeneratedRegex(@"<tool_call>\s*(?<json>.*?)\s*</tool_call>", RegexOptions.Singleline)]
    private static partial Regex TaggedCall();

    [GeneratedRegex(@"<\|/?tool_call\|>|</?tool_call>")]
    private static partial Regex StrayMarker();

    [GeneratedRegex(@"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)")]
    private static partial Regex BareKey();
}
