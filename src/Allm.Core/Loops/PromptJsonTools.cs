using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Allm.Output;

namespace Allm.Loops;

/// <summary>
/// Tool calling for a model or server without native tools (adnd BaseLLMProvider fallback): the
/// tools go into the system prompt, the model answers with JSON
/// <c>{"text": "...", "tool_calls": [{"name": "...", "arguments": {...}}]}</c> in JSON mode, and
/// the answer is turned back into <see cref="LlmToolCall"/>s. Unlike adnd's version, text beside
/// tool calls is kept, and an unreadable answer is returned as text rather than dropped.
/// Tool messages in the conversation are rewritten as user messages, since the server has no
/// tool role for them.
/// </summary>
public static class PromptJsonTools
{
    public static async Task<LlmResponse> CompleteAsync(ILlmChatClient client, LlmRequest request, CancellationToken cancellationToken = default)
    {
        var tools = request.Tools ?? [];
        var rewritten = Rewrite(request.Messages, tools);
        var req = request with
        {
            Messages = rewritten,
            Tools = null,
            ToolChoice = null,
            Output = LlmOutputFormat.JsonObject,
        };
        var response = await client.CompleteAsync(req, cancellationToken).ConfigureAwait(false);
        var (text, calls) = Parse(response.Text, tools.Select(t => t.Name).ToHashSet(StringComparer.Ordinal));
        var notes = response.Notes.Append("tools sent in the prompt (no native tool support)").ToList();
        return response with
        {
            Text = text,
            ToolCalls = calls,
            FinishReason = calls.Count > 0 ? LlmFinishReason.ToolCalls : response.FinishReason,
            Notes = notes,
        };
    }

    public static string Instructions(IReadOnlyList<LlmToolDefinition> tools)
    {
        var sb = new StringBuilder();
        sb.AppendLine("You can call tools. Answer with one JSON object and nothing else:");
        sb.AppendLine("{\"text\": \"what you say to the user, may be empty\", \"tool_calls\": [{\"name\": \"tool name\", \"arguments\": {}}]}");
        sb.AppendLine("Use an empty tool_calls list when no tool is needed. Tools:");
        foreach (var t in tools)
            sb.AppendLine($"- {t.Name}: {t.Description} Arguments schema: {t.Parameters.GetRawText()}");
        return sb.ToString();
    }

    internal static List<LlmMessage> Rewrite(IReadOnlyList<LlmMessage> messages, IReadOnlyList<LlmToolDefinition> tools)
    {
        var list = new List<LlmMessage>();
        var instructions = Instructions(tools);
        var systemDone = false;
        foreach (var m in messages)
        {
            switch (m.Role)
            {
                case LlmRole.System when !systemDone:
                    list.Add(m with { Text = (m.Text ?? "") + "\n\n" + instructions });
                    systemDone = true;
                    break;
                case LlmRole.Assistant when m.ToolCalls is { Count: > 0 }:
                    var obj = new JsonObject
                    {
                        ["text"] = m.Text ?? "",
                        ["tool_calls"] = new JsonArray(m.ToolCalls.Select(c => (JsonNode)new JsonObject
                        {
                            ["id"] = c.Id,
                            ["name"] = c.Name,
                            ["arguments"] = JsonNode.Parse(c.Arguments?.GetRawText() ?? "{}"),
                        }).ToArray()),
                    };
                    list.Add(new LlmMessage { Role = LlmRole.Assistant, Text = obj.ToJsonString() });
                    break;
                case LlmRole.Tool:
                    list.Add(LlmMessage.User($"Result of tool {m.ToolName} (call {m.ToolCallId}){(m.IsError ? " [error]" : "")}:\n{m.Text}"));
                    break;
                default:
                    list.Add(m);
                    break;
            }
        }
        if (!systemDone) list.Insert(0, LlmMessage.System(instructions));
        return list;
    }

    internal static (string Text, IReadOnlyList<LlmToolCall> Calls) Parse(string answer, HashSet<string> names)
    {
        var calls = new List<LlmToolCall>();
        if (!JsonExtract.TryParse(answer, out var doc)) return (answer, calls);
        using (doc)
        {
            var root = doc.RootElement;
            JsonElement callsElement = default;
            var text = "";
            if (root.ValueKind == JsonValueKind.Array) callsElement = root; // bare [{"name","arguments"}]
            else if (root.ValueKind == JsonValueKind.Object)
            {
                if (LenientJson.TryGet(root, "text", out var t)) text = LenientJson.GetString(t) ?? "";
                if (!LenientJson.TryGet(root, "tool_calls", out callsElement)) LenientJson.TryGet(root, "toolCalls", out callsElement);
            }
            if (callsElement.ValueKind == JsonValueKind.Array)
            {
                var i = 0;
                foreach (var c in callsElement.EnumerateArray())
                {
                    if (!LenientJson.TryGet(c, "name", out var n) || n.GetString() is not { } name || !names.Contains(name)) continue;
                    var args = LenientJson.TryGet(c, "arguments", out var a) ? a.ValueKind == JsonValueKind.String ? a.GetString() ?? "{}" : a.GetRawText() : "{}";
                    var id = LenientJson.TryGet(c, "id", out var idEl) && idEl.GetString() is { Length: > 0 } s ? s : $"call_{++i}";
                    calls.Add(new LlmToolCall { Id = id, Name = name, ArgumentsJson = args });
                }
            }
            return (text, calls);
        }
    }
}
