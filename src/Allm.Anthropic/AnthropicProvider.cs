using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Allm.Http;
using Anthropic;
using Anthropic.Models.Messages;
using Anthropic.Models.Models;

namespace Allm.Anthropic;

/// <summary>
/// Anthropic's Messages API through the official Anthropic SDK (D3, D7). The SDK owns the
/// transport, auth, API version and event parsing; its retries are off and its timeout is infinite
/// because the Allm pipeline owns both. The request body is built as JSON and handed to the SDK, so
/// tool and answer schemas go through unchanged and <see cref="LlmRequest.ExtraBody"/> can add any
/// field (for example <c>cache_control</c>).
/// <para>
/// The SDK speaks API version 2026-10-21, which removed <c>temperature</c> and <c>top_p</c>; the API
/// has no penalties or seed either. Those are left out with a note in <see cref="LlmResponse.Notes"/>.
/// </para>
/// </summary>
public sealed partial class AnthropicProvider : ILlmProvider
{
    public static readonly Uri DefaultUrl = new("https://api.anthropic.com/");

    private readonly AnthropicClient _client;

    public AnthropicProvider(LlmEndpoint endpoint, HttpMessageHandler? handler = null)
    {
        Endpoint = endpoint;
        var http = AllmHttp.CreateClient(handler, Name);
        if (endpoint.Headers is { } h)
            foreach (var (k, v) in h)
                http.DefaultRequestHeaders.TryAddWithoutValidation(k, v);
        _client = new AnthropicClient
        {
            HttpClient = http,
            // Set explicitly (sent as Authorization: Bearer): the SDK would otherwise pick up ANTHROPIC_* variables and stored logins (D10).
            ApiKey = string.IsNullOrEmpty(endpoint.ApiKey) ? "none" : endpoint.ApiKey,
            BaseUrl = Root(endpoint.BaseUrl ?? DefaultUrl),
            MaxRetries = 0,
            Timeout = Timeout.InfiniteTimeSpan,
        };
    }

    /// <summary>The API root: an address that ends in <c>/v1</c> is accepted and trimmed.</summary>
    internal static string Root(Uri u)
    {
        var s = AllmHttp.WithSlash(u).ToString();
        if (s.EndsWith("/v1/", StringComparison.OrdinalIgnoreCase)) s = s[..^3];
        return s.TrimEnd('/');
    }

    public LlmEndpoint Endpoint { get; }
    public string Name => "anthropic";

    public IReadOnlySet<LlmParam> SupportedParams { get; } = ProviderSupport.AllParams.Except(
        [LlmParam.Temperature, LlmParam.TopP, LlmParam.FrequencyPenalty, LlmParam.PresencePenalty, LlmParam.Seed, LlmParam.JsonMode]).ToHashSet();

    public bool SupportsEmbeddings => false;
    public bool SupportsTranscription => false;

    // ------------------------------------------------------------------ request mapping

    /// <summary>Claude 4.5 and earlier (bar Opus 4.5's effort) take a thinking budget; later models take adaptive thinking and an effort level.</summary>
    internal static bool UsesThinkingBudget(string model) => BudgetModels().IsMatch(model);

    [GeneratedRegex(@"claude-(2|3|instant)|claude-(opus|sonnet|haiku)-4(-[015])?(-2\d{7}|@|$)", RegexOptions.IgnoreCase)]
    private static partial Regex BudgetModels();

    internal JsonObject BuildBody(LlmRequest r, string model, List<string> notes)
    {
        var maxTokens = r.MaxTokens ?? Endpoint.DefaultMaxTokens;
        var body = new JsonObject { ["model"] = model, ["messages"] = Messages(r.Messages) };

        var system = r.Messages.Where(m => m.Role == LlmRole.System && !string.IsNullOrEmpty(m.Text)).Select(m => m.Text!).ToList();
        var outputConfig = new JsonObject();
        switch (r.Output.Kind)
        {
            case LlmOutputKind.JsonSchema:
                outputConfig["format"] = new JsonObject { ["type"] = "json_schema", ["schema"] = CloseObjects(JsonNode.Parse(r.Output.Schema!.Value.GetRawText())) };
                break;
            case LlmOutputKind.JsonObject:
                system.Add("Answer with one JSON object and nothing else: no code fence, no text around it.");
                notes.Add("JsonMode asked for in the system prompt: the Anthropic API has no JSON mode without a schema");
                break;
        }
        if (system.Count > 0) body["system"] = string.Join("\n\n", system);
        if (r.Stop is { Count: > 0 } stop) body["stop_sequences"] = new JsonArray(stop.Select(s => (JsonNode)s).ToArray());

        var forced = false;
        if (r.Tools is { Count: > 0 } tools)
        {
            body["tools"] = new JsonArray(tools.Select(t => (JsonNode)new JsonObject
            {
                ["name"] = t.Name,
                ["description"] = t.Description,
                ["input_schema"] = JsonNode.Parse(t.Parameters.GetRawText()),
            }).ToArray());
            if (r.ToolChoice is { } tc)
            {
                forced = tc.Kind is LlmToolChoiceKind.Required or LlmToolChoiceKind.Named;
                body["tool_choice"] = tc.Kind switch
                {
                    LlmToolChoiceKind.None => new JsonObject { ["type"] = "none" },
                    LlmToolChoiceKind.Required => new JsonObject { ["type"] = "any" },
                    LlmToolChoiceKind.Named => new JsonObject { ["type"] = "tool", ["name"] = tc.Name },
                    _ => new JsonObject { ["type"] = "auto" },
                };
            }
        }

        if (r.ReasoningEffort is { } effort)
        {
            var think = effort != ReasoningEffort.None;
            if (think && forced)
            {
                think = false;
                notes.Add("thinking not sent: the Anthropic API refuses it with a forced tool choice");
            }
            if (UsesThinkingBudget(model))
            {
                if (think)
                {
                    var budget = effort switch { ReasoningEffort.Low => 1024, ReasoningEffort.Medium => 8192, _ => 24576 };
                    body["thinking"] = new JsonObject { ["type"] = "enabled", ["budget_tokens"] = budget };
                    maxTokens += budget; // LLM-002: the cap counts thinking
                }
            }
            else
            {
                // Newer models cannot all switch thinking off; "none" is the lowest effort.
                if (think) body["thinking"] = new JsonObject { ["type"] = "adaptive", ["display"] = "summarized" };
                outputConfig["effort"] = ProviderSupport.EffortWord(effort == ReasoningEffort.None ? ReasoningEffort.Low : effort);
            }
        }

        body["max_tokens"] = maxTokens;
        if (outputConfig.Count > 0) body["output_config"] = outputConfig;
        if (r.ExtraBody is { } extra)
            foreach (var (k, v) in extra)
                body[k] = v?.DeepClone();
        return body;
    }

    /// <summary>Structured output needs <c>additionalProperties: false</c> on every object; adds it where the schema says nothing.</summary>
    internal static JsonNode? CloseObjects(JsonNode? node)
    {
        switch (node)
        {
            case JsonObject o:
                foreach (var (_, v) in o) CloseObjects(v);
                if (o["properties"] is JsonObject && o["type"] is JsonValue or JsonArray && !o.ContainsKey("additionalProperties")) o["additionalProperties"] = false;
                break;
            case JsonArray a:
                foreach (var v in a) CloseObjects(v);
                break;
        }
        return node;
    }

    internal static JsonArray Messages(IReadOnlyList<LlmMessage> messages)
    {
        var list = new JsonArray();
        JsonArray? results = null; // all results of one round go back in one user message
        foreach (var m in messages)
        {
            if (m.Role == LlmRole.System) continue;
            if (m.Role == LlmRole.Tool)
            {
                if (results is null) list.Add(new JsonObject { ["role"] = "user", ["content"] = results = [] });
                var result = new JsonObject { ["type"] = "tool_result", ["tool_use_id"] = m.ToolCallId, ["content"] = m.Text ?? "" };
                if (m.IsError) result["is_error"] = true;
                results.Add(result);
                continue;
            }
            results = null;

            var content = new JsonArray();
            if (m.Role == LlmRole.Assistant)
                foreach (var b in m.ReasoningBlocks ?? [])
                    content.Add(b.RedactedData is { } data
                        ? new JsonObject { ["type"] = "redacted_thinking", ["data"] = data }
                        : new JsonObject { ["type"] = "thinking", ["thinking"] = b.Text ?? "", ["signature"] = b.Signature ?? "" });
            foreach (var img in m.Images ?? [])
                content.Add(new JsonObject
                {
                    ["type"] = "image",
                    ["source"] = img.Url is { } url
                        ? new JsonObject { ["type"] = "url", ["url"] = url.ToString() }
                        : new JsonObject { ["type"] = "base64", ["media_type"] = img.ResolvedMediaType, ["data"] = Convert.ToBase64String(img.Data.Span) },
                });
            if (!string.IsNullOrEmpty(m.Text)) content.Add(new JsonObject { ["type"] = "text", ["text"] = m.Text }); // empty text blocks are refused
            foreach (var c in m.ToolCalls ?? [])
                content.Add(new JsonObject
                {
                    ["type"] = "tool_use",
                    ["id"] = c.Id,
                    ["name"] = c.Name,
                    ["input"] = c.Arguments is { ValueKind: JsonValueKind.Object } a ? JsonNode.Parse(a.GetRawText()) : new JsonObject(),
                });
            if (content.Count == 0) continue;
            list.Add(new JsonObject { ["role"] = m.Role == LlmRole.Assistant ? "assistant" : "user", ["content"] = content });
        }
        return list;
    }

    private MessageCreateParams Params(LlmRequest r, string model, List<string> notes)
    {
        var empty = new Dictionary<string, JsonElement>();
        var body = BuildBody(r, model, notes).ToDictionary(kv => kv.Key, kv => JsonSerializer.SerializeToElement(kv.Value));
        return MessageCreateParams.FromRawUnchecked(empty, empty, body);
    }

    // ------------------------------------------------------------------ chat

    public async Task<LlmResponse> CompleteAsync(LlmRequest request, string model, CancellationToken cancellationToken)
    {
        var b = new ResponseBuilder(request) { Model = model };
        var p = Params(request, model, b.Notes);
        using var scope = CallToken.Use(cancellationToken);
        try
        {
            var m = await _client.Messages.Create(p, cancellationToken).ConfigureAwait(false);
            var i = 0;
            foreach (var block in m.Content)
            {
                if (block.TryPickText(out var text)) b.AddText(text.Text);
                else if (block.TryPickThinking(out var thinking))
                {
                    b.AddReasoning(thinking.Thinking);
                    b.AddReasoningBlock(new LlmReasoningBlock(thinking.Thinking, thinking.Signature, null));
                }
                else if (block.TryPickRedactedThinking(out var redacted)) b.AddReasoningBlock(new LlmReasoningBlock(null, null, redacted.Data));
                else if (block.TryPickToolUse(out var use)) b.AddToolCall(i++, use.ID, use.Name, JsonSerializer.Serialize(use.Input));
            }
            b.RawFinish = m.StopReason?.Raw();
            b.Model = m.Model.Raw();
            b.Usage = Usage(m.Usage.InputTokens, m.Usage.CacheCreationInputTokens, m.Usage.CacheReadInputTokens, m.Usage.OutputTokens);
            return b.Build();
        }
        catch (Exception e) when (Map(e) is { } le)
        {
            throw le;
        }
    }

    public async IAsyncEnumerable<LlmStreamChunk> StreamAsync(LlmRequest request, string model, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var b = new ResponseBuilder(request) { Model = model };
        var p = Params(request, model, b.Notes);
        var thinking = new Dictionary<long, (System.Text.StringBuilder Text, System.Text.StringBuilder Signature)>();
        long? input = null, cacheWrite = null, cacheRead = null;
        var stopped = false;

        await using var e = _client.Messages.CreateStreaming(p, cancellationToken).GetAsyncEnumerator(cancellationToken);
        while (true)
        {
            string text = "", reasoning = "";
            var finished = false;
            try
            {
                bool has;
                using (CallToken.Use(cancellationToken)) has = await e.MoveNextAsync().ConfigureAwait(false);
                if (!has) break;
                var ev = e.Current;
                if (ev.TryPickStart(out var start))
                {
                    b.Model = start.Message.Model.Raw();
                    (input, cacheWrite, cacheRead) = (start.Message.Usage.InputTokens, start.Message.Usage.CacheCreationInputTokens, start.Message.Usage.CacheReadInputTokens);
                }
                else if (ev.TryPickContentBlockStart(out var bs))
                {
                    if (bs.ContentBlock.TryPickToolUse(out var use)) b.AddToolCall((int)bs.Index, use.ID, use.Name, null);
                    else if (bs.ContentBlock.TryPickThinking(out _)) thinking[bs.Index] = (new(), new());
                    else if (bs.ContentBlock.TryPickRedactedThinking(out var redacted)) b.AddReasoningBlock(new LlmReasoningBlock(null, null, redacted.Data));
                }
                else if (ev.TryPickContentBlockDelta(out var bd))
                {
                    if (bd.Delta.TryPickText(out var td)) (text, reasoning) = b.AddTextSplit(td.Text);
                    else if (bd.Delta.TryPickThinking(out var th))
                    {
                        reasoning = th.Thinking;
                        b.AddReasoning(reasoning);
                        if (thinking.TryGetValue(bd.Index, out var t)) t.Text.Append(reasoning);
                    }
                    else if (bd.Delta.TryPickSignature(out var sig))
                    {
                        if (thinking.TryGetValue(bd.Index, out var t)) t.Signature.Append(sig.Signature);
                    }
                    else if (bd.Delta.TryPickInputJson(out var ij)) b.AddToolCall((int)bd.Index, null, null, ij.PartialJson);
                }
                else if (ev.TryPickContentBlockStop(out var stop))
                {
                    if (thinking.Remove(stop.Index, out var t)) b.AddReasoningBlock(new LlmReasoningBlock(t.Text.ToString(), t.Signature.ToString(), null));
                }
                else if (ev.TryPickDelta(out var md))
                {
                    b.RawFinish = md.Delta.StopReason?.Raw();
                    finished = b.RawFinish is not null;
                    b.Usage = Usage(md.Usage.InputTokens ?? input, md.Usage.CacheCreationInputTokens ?? cacheWrite, md.Usage.CacheReadInputTokens ?? cacheRead, md.Usage.OutputTokens);
                }
                else if (ev.TryPickStop(out _)) stopped = true;
            }
            catch (Exception ex) when (Map(ex) is { } le)
            {
                throw le;
            }
            if (text.Length > 0 || reasoning.Length > 0)
                yield return new LlmStreamChunk { TextDelta = text.Length > 0 ? text : null, ReasoningDelta = reasoning.Length > 0 ? reasoning : null };
            if (finished)
                foreach (var last in b.FinishKnown()) yield return last;
        }
        if (!stopped) throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the stream ended before message_stop.");
        if (b.FlushTail() is { } tail) yield return tail;
        yield return new LlmStreamChunk { Completed = b.Build() };
    }

    /// <summary>Input tokens include cached ones, as on the other providers.</summary>
    private static LlmUsage Usage(long? input, long? cacheWrite, long? cacheRead, long output)
    {
        int? total = input is null ? null : (int)(input.Value + (cacheWrite ?? 0) + (cacheRead ?? 0));
        return new LlmUsage(total, (int)output, total is null ? null : total + (int)output);
    }

    // ------------------------------------------------------------------ models, unsupported operations

    public async Task<IReadOnlyList<LlmModelInfo>> ListModelsAsync(CancellationToken cancellationToken)
    {
        using var scope = CallToken.Use(cancellationToken);
        try
        {
            var page = await _client.Models.List(new ModelListParams { Limit = 1000 }, cancellationToken).ConfigureAwait(false);
            return page.Items.Select(m => new LlmModelInfo(m.ID, m.DisplayName, "anthropic")).ToList();
        }
        catch (Exception e) when (Map(e) is { } le)
        {
            throw le;
        }
    }

    public Task<EmbeddingResponse> EmbedAsync(IReadOnlyList<string> inputs, string model, int? dimensions, CancellationToken cancellationToken) =>
        throw ProviderSupport.NotSupported(Name, "embeddings");

    public Task<TranscriptionResponse> TranscribeAsync(TranscriptionRequest request, string model, CancellationToken cancellationToken) =>
        throw ProviderSupport.NotSupported(Name, "transcription");

    /// <summary>The LlmException for an SDK exception; null for cancellation.</summary>
    private LlmException? Map(Exception e)
    {
        for (var x = e; x is not null; x = x.InnerException)
        {
            if (x is LlmException le) return le;
            if (x is OperationCanceledException) return null;
        }
        for (var x = e; x is not null; x = x.InnerException)
            if (x is HttpRequestException or IOException) return ErrorClassifier.FromTransport(x, Name);
        // An error event inside a 200 stream, or a body the SDK cannot read.
        var kind = e.Message.Contains("overloaded", StringComparison.OrdinalIgnoreCase) ? LlmErrorKind.Busy : LlmErrorKind.BadResponse;
        return new LlmException(kind, $"{Endpoint}: {LlmException.Cap(e.Message, 300)}", e) { HttpStatus = 200, ProviderMessage = LlmException.Cap(e.Message, LlmException.MaxProviderMessageLength) };
    }
}
