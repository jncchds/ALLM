using System.Runtime.CompilerServices;
using System.Text.Json;
using Microsoft.Extensions.AI;

namespace Allm.Extensions.AI;

public static class AllmExtensionsAI
{
    /// <summary>This client as a Microsoft.Extensions.AI <see cref="IChatClient"/>. Errors stay <see cref="LlmException"/>s.</summary>
    public static IChatClient AsChatClient(this ILlmChatClient client) => new ChatClientAdapter(client);

    /// <summary>This client as a Microsoft.Extensions.AI embedding generator. Texts are embedded in <paramref name="role"/>.</summary>
    public static IEmbeddingGenerator<string, Embedding<float>> AsEmbeddingGenerator(this ILlmEmbeddingClient client, EmbeddingRole role = EmbeddingRole.Document) =>
        new EmbeddingGeneratorAdapter(client, role);
}

internal sealed class ChatClientAdapter(ILlmChatClient client) : IChatClient
{
    private const string SignatureKey = "allm.signature";

    public async Task<ChatResponse> GetResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, CancellationToken cancellationToken = default)
    {
        var r = await client.CompleteAsync(Request(messages, options), cancellationToken).ConfigureAwait(false);
        return new ChatResponse(new ChatMessage(ChatRole.Assistant, Contents(r, includeText: true)))
        {
            ModelId = r.Model,
            FinishReason = Finish(r.FinishReason),
            Usage = Usage(r.Usage),
            RawRepresentation = r,
        };
    }

    public async IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await foreach (var c in client.StreamAsync(Request(messages, options), cancellationToken).ConfigureAwait(false))
        {
            if (c.ReasoningDelta is { } reasoning) yield return new ChatResponseUpdate(ChatRole.Assistant, [new TextReasoningContent(reasoning)]);
            if (c.TextDelta is { } text) yield return new ChatResponseUpdate(ChatRole.Assistant, text);
            if (c.Completed is { } done)
            {
                // Text and reasoning were already streamed; the last update carries calls, signatures and usage.
                var contents = Contents(done, includeText: false);
                if (Usage(done.Usage) is { } usage) contents.Add(new UsageContent(usage));
                yield return new ChatResponseUpdate(ChatRole.Assistant, contents) { ModelId = done.Model, FinishReason = Finish(done.FinishReason), RawRepresentation = done };
            }
        }
    }

    public object? GetService(Type serviceType, object? serviceKey = null) =>
        serviceKey is not null ? null
        : serviceType == typeof(ChatClientMetadata) ? new ChatClientMetadata("allm." + client.Endpoint.Kind.ToString().ToLowerInvariant(), client.Endpoint.BaseUrl, client.Endpoint.Model)
        : serviceType.IsInstanceOfType(this) ? this
        : serviceType.IsInstanceOfType(client) ? client : null;

    /// <summary>Nothing to free: connections live in Allm's shared pool.</summary>
    public void Dispose() { }

    private static LlmRequest Request(IEnumerable<ChatMessage> messages, ChatOptions? o)
    {
        var list = new List<LlmMessage>();
        if (!string.IsNullOrEmpty(o?.Instructions)) list.Add(LlmMessage.System(o.Instructions));
        var toolNames = new Dictionary<string, string>();
        foreach (var m in messages) list.AddRange(Messages(m, toolNames));

        var tools = new List<LlmToolDefinition>();
        foreach (var t in o?.Tools ?? [])
            tools.Add(t is AIFunctionDeclaration f
                ? new LlmToolDefinition(f.Name, f.Description, f.JsonSchema)
                : throw new LlmException(LlmErrorKind.NotSupported, $"Allm offers function tools only, not {t.GetType().Name}."));

        return new LlmRequest
        {
            Messages = list,
            Model = o?.ModelId,
            Temperature = o?.Temperature,
            TopP = o?.TopP,
            FrequencyPenalty = o?.FrequencyPenalty,
            PresencePenalty = o?.PresencePenalty,
            MaxTokens = o?.MaxOutputTokens,
            Stop = o?.StopSequences is { Count: > 0 } stop ? stop.ToList() : null,
            Seed = o?.Seed is { } seed ? checked((int)seed) : null,
            ReasoningEffort = o?.Reasoning?.Effort switch
            {
                null => null,
                Microsoft.Extensions.AI.ReasoningEffort.None => Allm.ReasoningEffort.None,
                Microsoft.Extensions.AI.ReasoningEffort.Low => Allm.ReasoningEffort.Low,
                Microsoft.Extensions.AI.ReasoningEffort.Medium => Allm.ReasoningEffort.Medium,
                _ => Allm.ReasoningEffort.High,
            },
            Output = o?.ResponseFormat switch
            {
                ChatResponseFormatJson { Schema: { } schema } j => LlmOutputFormat.JsonSchema(j.SchemaName ?? "answer", schema),
                ChatResponseFormatJson => LlmOutputFormat.JsonObject,
                _ => LlmOutputFormat.Text,
            },
            Tools = tools.Count > 0 ? tools : null,
            ToolChoice = tools.Count == 0 ? null : o?.ToolMode switch
            {
                NoneChatToolMode => LlmToolChoice.None,
                RequiredChatToolMode { RequiredFunctionName: { } name } => LlmToolChoice.Named(name),
                RequiredChatToolMode => LlmToolChoice.Required,
                AutoChatToolMode => LlmToolChoice.Auto,
                _ => null,
            },
        };
    }

    private static IEnumerable<LlmMessage> Messages(ChatMessage m, Dictionary<string, string> toolNames)
    {
        var images = new List<LlmImage>();
        var calls = new List<LlmToolCall>();
        var blocks = new List<LlmReasoningBlock>();
        var results = new List<LlmMessage>();
        foreach (var c in m.Contents)
            switch (c)
            {
                case DataContent d when d.HasTopLevelMediaType("image"):
                    images.Add(LlmImage.FromBytes(d.Data, d.MediaType));
                    break;
                case UriContent u when u.HasTopLevelMediaType("image"):
                    images.Add(new LlmImage { Url = u.Uri, MediaType = u.MediaType });
                    break;
                case DataContent or UriContent:
                    throw new LlmException(LlmErrorKind.NotSupported, "Allm sends images only, not other attachments.");
                case FunctionCallContent f:
                    toolNames[f.CallId] = f.Name;
                    calls.Add(new LlmToolCall
                    {
                        Id = f.CallId,
                        Name = f.Name,
                        ArgumentsJson = f.Arguments is { } args ? JsonSerializer.Serialize(args, AIJsonUtilities.DefaultOptions) : "{}",
                        Signature = f.AdditionalProperties?.TryGetValue(SignatureKey, out string? sig) == true ? sig : null,
                    });
                    break;
                case FunctionResultContent r:
                    results.Add(LlmMessage.ToolResult(r.CallId, toolNames.GetValueOrDefault(r.CallId, ""),
                        r.Exception is { } e ? e.Message : r.Result as string ?? JsonSerializer.Serialize(r.Result, AIJsonUtilities.DefaultOptions), r.Exception is not null));
                    break;
                // Only Allm's own signed blocks go back; plain reasoning text is never sent to a provider.
                case TextReasoningContent t when Unpack(t.ProtectedData) is { } block:
                    blocks.Add(block);
                    break;
            }
        var text = string.Concat(m.Contents.OfType<TextContent>().Select(t => t.Text));
        if (results.Count == 0 || text.Length > 0 || images.Count > 0)
            yield return new LlmMessage
            {
                Role = m.Role == ChatRole.System ? LlmRole.System : m.Role == ChatRole.Assistant ? LlmRole.Assistant : LlmRole.User,
                Text = text,
                Images = images.Count > 0 ? images : null,
                ToolCalls = calls.Count > 0 ? calls : null,
                ReasoningBlocks = blocks.Count > 0 ? blocks : null,
            };
        foreach (var r in results) yield return r;
    }

    private static List<AIContent> Contents(LlmResponse r, bool includeText)
    {
        var list = new List<AIContent>();
        if (r.ReasoningBlocks is { Count: > 0 } blocks)
            foreach (var b in blocks)
                list.Add(new TextReasoningContent(includeText ? b.Text : "") { ProtectedData = JsonSerializer.Serialize(b) });
        else if (includeText && r.Reasoning is { } reasoning) list.Add(new TextReasoningContent(reasoning));
        if (includeText && r.Text.Length > 0) list.Add(new TextContent(r.Text));
        foreach (var c in r.ToolCalls)
        {
            var args = c.Arguments is { ValueKind: JsonValueKind.Object } a ? a.EnumerateObject().ToDictionary(p => p.Name, p => (object?)p.Value.Clone()) : null;
            list.Add(new FunctionCallContent(c.Id, c.Name, args)
            {
                Exception = args is null ? new JsonException($"The arguments of {c.Name} are not a JSON object.") : null,
                AdditionalProperties = c.Signature is { } sig ? new() { [SignatureKey] = sig } : null,
            });
        }
        return list;
    }

    /// <summary>
    /// The whole block travels in ProtectedData, text included: a signature is only valid with the exact
    /// text, and the visible text is split and joined on the way through a stream.
    /// </summary>
    private static LlmReasoningBlock? Unpack(string? data)
    {
        if (string.IsNullOrEmpty(data) || data[0] != '{') return null;
        try { return JsonSerializer.Deserialize<LlmReasoningBlock>(data); }
        catch (JsonException) { return null; }
    }

    private static ChatFinishReason? Finish(LlmFinishReason f) => f switch
    {
        LlmFinishReason.Stop => ChatFinishReason.Stop,
        LlmFinishReason.Length => ChatFinishReason.Length,
        LlmFinishReason.ToolCalls => ChatFinishReason.ToolCalls,
        LlmFinishReason.ContentFilter or LlmFinishReason.Refusal => ChatFinishReason.ContentFilter,
        _ => null,
    };

    private static UsageDetails? Usage(LlmUsage? u) => u is null ? null : new UsageDetails
    {
        InputTokenCount = u.InputTokens,
        OutputTokenCount = u.OutputTokens,
        TotalTokenCount = u.Total,
        ReasoningTokenCount = u.ReasoningTokens,
    };
}

internal sealed class EmbeddingGeneratorAdapter(ILlmEmbeddingClient client, EmbeddingRole role) : IEmbeddingGenerator<string, Embedding<float>>
{
    public async Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(IEnumerable<string> values, EmbeddingGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        var r = await client.EmbedAsync(new EmbeddingRequest { Inputs = values.ToList(), Model = options?.ModelId, Dimensions = options?.Dimensions, Role = role }, cancellationToken).ConfigureAwait(false);
        return new GeneratedEmbeddings<Embedding<float>>(r.Vectors.Select(v => new Embedding<float>(v) { ModelId = r.Model }))
        {
            Usage = r.Usage is { } u ? new UsageDetails { InputTokenCount = u.InputTokens, TotalTokenCount = u.Total } : null,
        };
    }

    public object? GetService(Type serviceType, object? serviceKey = null) =>
        serviceKey is not null ? null : serviceType.IsInstanceOfType(this) ? this : serviceType.IsInstanceOfType(client) ? client : null;

    public void Dispose() { }
}
