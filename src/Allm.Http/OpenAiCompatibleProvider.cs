using System.Net.Http.Headers;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Allm.Http;

/// <summary>
/// The OpenAI chat-completions wire format over raw HTTP, for LM Studio, llama.cpp, vLLM, Ollama
/// <c>/v1</c>, OpenRouter and Gemini's OpenAI layer. Raw HTTP rather than the OpenAI SDK because
/// these servers send what the SDK drops or rejects: <c>reasoning_content</c> and
/// <c>reasoning</c>, an error object inside a 200 (LLM-007), <c>tool_calls: []</c> beside text
/// (LLM-008), calls written as text (LLM-009), and they need body fields the SDK has no place
/// for (OpenRouter <c>models</c> and <c>reasoning</c>). See docs/sdk-choices.md.
/// </summary>
public sealed class OpenAiCompatibleProvider : ILlmProvider
{
    public static readonly Uri OpenRouterUrl = new("https://openrouter.ai/api/v1/");
    public static readonly Uri GeminiOpenAiUrl = new("https://generativelanguage.googleapis.com/v1beta/openai/");
    public static readonly Uri OpenAiUrl = new("https://api.openai.com/v1/");

    private static readonly JsonSerializerOptions Compact = new() { DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull };

    private readonly HttpClient _http;
    private readonly Uri _base;

    public OpenAiCompatibleProvider(LlmEndpoint endpoint, HttpMessageHandler? handler = null)
    {
        Endpoint = endpoint;
        _base = Root(endpoint.BaseUrl ?? endpoint.Kind switch
        {
            LlmProviderKind.OpenRouter => OpenRouterUrl,
            LlmProviderKind.GeminiOpenAi => GeminiOpenAiUrl,
            LlmProviderKind.OpenAi => OpenAiUrl,
            _ => throw new LlmException(LlmErrorKind.Configuration, $"{endpoint}: an OpenAI-compatible endpoint needs a BaseUrl (for example http://localhost:1234/v1)."),
        });
        Name = endpoint.Kind switch
        {
            LlmProviderKind.OpenRouter => "openrouter",
            LlmProviderKind.GeminiOpenAi => "gemini-openai",
            LlmProviderKind.OpenAi => "openai-raw",
            _ => "openai-compatible",
        };
        _http = AllmHttp.CreateClient(handler, Name);
    }

    /// <summary>The API root: a pasted address of the chat call itself (…/v1/chat/completions) is accepted and trimmed.</summary>
    private static Uri Root(Uri u)
    {
        const string call = "/chat/completions/";
        var b = new UriBuilder(AllmHttp.WithSlash(u));
        if (b.Path.EndsWith(call, StringComparison.OrdinalIgnoreCase)) b.Path = b.Path[..^(call.Length - 1)];
        return b.Uri;
    }

    public LlmEndpoint Endpoint { get; }
    public string Name { get; }
    public IReadOnlySet<LlmParam> SupportedParams => ProviderSupport.AllParams;
    public bool SupportsEmbeddings => true;
    public bool SupportsTranscription => Endpoint.Kind is not (LlmProviderKind.OpenRouter or LlmProviderKind.GeminiOpenAi);

    private bool IsGoogleGemma(string model) => Endpoint.Kind == LlmProviderKind.GeminiOpenAi && ProviderSupport.IsGemma(model);

    // ------------------------------------------------------------------ request

    internal JsonObject BuildBody(LlmRequest r, string model, bool stream)
    {
        var body = new JsonObject { ["model"] = model, ["messages"] = Messages(r.Messages) };
        if (r.Temperature is { } t) body["temperature"] = t;
        if (r.TopP is { } p) body["top_p"] = p;
        if (r.FrequencyPenalty is { } fp) body["frequency_penalty"] = fp;
        if (r.PresencePenalty is { } pp) body["presence_penalty"] = pp;
        if (r.MaxTokens is { } mt) body[Endpoint.Kind == LlmProviderKind.OpenAi ? "max_completion_tokens" : "max_tokens"] = mt;
        if (r.Stop is { Count: > 0 } stop) body["stop"] = new JsonArray(stop.Select(s => (JsonNode)s).ToArray());
        if (r.Seed is { } seed) body["seed"] = seed;

        switch (r.Output.Kind)
        {
            case LlmOutputKind.JsonObject:
                body["response_format"] = new JsonObject { ["type"] = "json_object" };
                break;
            case LlmOutputKind.JsonSchema:
                body["response_format"] = new JsonObject
                {
                    ["type"] = "json_schema",
                    ["json_schema"] = new JsonObject
                    {
                        ["name"] = r.Output.SchemaName ?? "answer",
                        ["strict"] = r.Output.Strict,
                        ["schema"] = JsonNode.Parse(r.Output.Schema!.Value.GetRawText()),
                    },
                };
                break;
        }

        if (r.Tools is { Count: > 0 } tools)
        {
            body["tools"] = new JsonArray(tools.Select(tool => (JsonNode)new JsonObject
            {
                ["type"] = "function",
                ["function"] = new JsonObject
                {
                    ["name"] = tool.Name,
                    ["description"] = tool.Description,
                    ["parameters"] = JsonNode.Parse(tool.Parameters.GetRawText()),
                },
            }).ToArray());
            if (r.ToolChoice is { } tc)
                body["tool_choice"] = tc.Kind switch
                {
                    LlmToolChoiceKind.None => "none",
                    LlmToolChoiceKind.Required => "required",
                    LlmToolChoiceKind.Named => new JsonObject { ["type"] = "function", ["function"] = new JsonObject { ["name"] = tc.Name } },
                    _ => "auto",
                };
        }

        if (r.ReasoningEffort is { } effort)
        {
            if (Endpoint.Kind == LlmProviderKind.OpenRouter)
                body["reasoning"] = effort == ReasoningEffort.None
                    ? new JsonObject { ["enabled"] = false }
                    : new JsonObject { ["effort"] = ProviderSupport.EffortWord(effort) };
            else if (!IsGoogleGemma(model)) // LLM-003: Gemma on Google refuses reasoning_effort
                body["reasoning_effort"] = ProviderSupport.EffortWord(effort);
        }

        if (Endpoint.Kind == LlmProviderKind.OpenRouter && Endpoint.FallbackModels is { Count: > 0 } fallbacks)
            body["models"] = new JsonArray(new[] { model }.Concat(fallbacks).Distinct().Select(m => (JsonNode)m).ToArray());

        if (stream)
        {
            body["stream"] = true;
            body["stream_options"] = new JsonObject { ["include_usage"] = true };
        }

        if (r.ExtraBody is { } extra)
            foreach (var (k, v) in extra)
                body[k] = v?.DeepClone();
        return body;
    }

    private static JsonArray Messages(IReadOnlyList<LlmMessage> messages)
    {
        var a = new JsonArray();
        foreach (var m in messages)
        {
            var o = new JsonObject { ["role"] = m.Role switch { LlmRole.System => "system", LlmRole.User => "user", LlmRole.Assistant => "assistant", _ => "tool" } };
            if (m.Images is { Count: > 0 } images)
            {
                var parts = new JsonArray();
                if (!string.IsNullOrEmpty(m.Text)) parts.Add(new JsonObject { ["type"] = "text", ["text"] = m.Text });
                foreach (var img in images)
                {
                    var url = new JsonObject { ["url"] = img.Url?.ToString() ?? img.ToDataUrl() };
                    if (img.Detail is { } d) url["detail"] = d;
                    parts.Add(new JsonObject { ["type"] = "image_url", ["image_url"] = url });
                }
                o["content"] = parts;
            }
            else if (m.Role == LlmRole.Assistant && m.ToolCalls is { Count: > 0 } && string.IsNullOrEmpty(m.Text))
            {
                o["content"] = null;
            }
            else
            {
                o["content"] = m.Role == LlmRole.Tool && m.IsError ? "Error: " + m.Text : m.Text ?? "";
            }

            if (m.ToolCalls is { Count: > 0 } calls)
                o["tool_calls"] = new JsonArray(calls.Select(c =>
                {
                    var call = new JsonObject
                    {
                        ["id"] = c.Id,
                        ["type"] = "function",
                        ["function"] = new JsonObject { ["name"] = c.Name, ["arguments"] = c.ArgumentsJson },
                    };
                    if (c.Signature is { } sig) call["extra_content"] = new JsonObject { ["google"] = new JsonObject { ["thought_signature"] = sig } };
                    return (JsonNode)call;
                }).ToArray());
            if (m.Role == LlmRole.Tool)
            {
                o["tool_call_id"] = m.ToolCallId;
                if (m.ToolName is not null) o["name"] = m.ToolName;
            }
            a.Add(o);
        }
        return a;
    }

    private HttpRequestMessage Post(string path, JsonObject body)
    {
        var msg = new HttpRequestMessage(HttpMethod.Post, new Uri(_base, path))
        {
            Content = new StringContent(body.ToJsonString(Compact), Encoding.UTF8, "application/json"),
        };
        AddHeaders(msg);
        return msg;
    }

    private void AddHeaders(HttpRequestMessage msg)
    {
        if (!string.IsNullOrEmpty(Endpoint.ApiKey)) msg.Headers.Authorization = new AuthenticationHeaderValue("Bearer", Endpoint.ApiKey);
        if (Endpoint.Kind == LlmProviderKind.OpenRouter)
        {
            if (Endpoint.AppUrl is { } url) msg.Headers.TryAddWithoutValidation("HTTP-Referer", url);
            if (Endpoint.AppTitle is { } title) msg.Headers.TryAddWithoutValidation("X-Title", title);
        }
        if (Endpoint.Headers is { } h)
            foreach (var (k, v) in h)
                msg.Headers.TryAddWithoutValidation(k, v);
    }

    // ------------------------------------------------------------------ chat

    public async Task<LlmResponse> CompleteAsync(LlmRequest request, string model, CancellationToken cancellationToken)
    {
        using var msg = Post("chat/completions", BuildBody(request, model, stream: false));
        using var resp = await _http.SendAsync(msg, HttpCompletionOption.ResponseContentRead, cancellationToken).ConfigureAwait(false);
        var text = await resp.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        using var doc = Parse(text);
        var root = doc.RootElement;

        var b = new ResponseBuilder(request) { HttpStatus = (int)resp.StatusCode };
        if (!root.TryGetProperty("choices", out var choices) || choices.ValueKind != JsonValueKind.Array || choices.GetArrayLength() == 0)
            throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the answer has no choices.") { HttpStatus = (int)resp.StatusCode, ErrorBody = LlmException.Cap(text, ErrorClassifier.MaxErrorBody) };
        var choice = choices[0];
        if (choice.TryGetProperty("message", out var message))
        {
            b.AddText(ContentText(message));
            ReadReasoning(message, b);
            if (message.TryGetProperty("tool_calls", out var calls) && calls.ValueKind == JsonValueKind.Array)
            {
                var i = 0;
                foreach (var c in calls.EnumerateArray())
                {
                    c.TryGetProperty("function", out var f);
                    b.AddToolCall(i++, Str(c, "id"), Str(f, "name"), ArgumentsOf(f), SignatureOf(c));
                }
            }
        }
        b.RawFinish = Str(choice, "finish_reason");
        b.Usage = ReadUsage(root);
        b.Model = Str(root, "model") ?? model;
        b.SystemFingerprint = Str(root, "system_fingerprint");
        return b.Build();
    }

    public async IAsyncEnumerable<LlmStreamChunk> StreamAsync(LlmRequest request, string model, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        using var msg = Post("chat/completions", BuildBody(request, model, stream: true));
        using var resp = await _http.SendAsync(msg, HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);
        await using var stream = await resp.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);

        var b = new ResponseBuilder(request) { HttpStatus = (int)resp.StatusCode, Model = model };
        var sawChoice = false;
        await foreach (var payload in StreamReaders.ReadSse(stream, cancellationToken).ConfigureAwait(false))
        {
            using var doc = Parse(payload);
            var root = doc.RootElement;
            if (ReadUsage(root) is { } usage) b.Usage = usage;
            if (Str(root, "model") is { } m) b.Model = m;
            b.SystemFingerprint = Str(root, "system_fingerprint");
            if (!root.TryGetProperty("choices", out var choices) || choices.ValueKind != JsonValueKind.Array) continue;
            foreach (var choice in choices.EnumerateArray())
            {
                sawChoice = true;
                var finish = Str(choice, "finish_reason");
                if (!string.IsNullOrEmpty(finish)) b.RawFinish = finish;
                choice.TryGetProperty("delta", out var delta); // may be missing or null beside a finish reason

                var (text, inlineReasoning) = b.AddTextSplit(ContentText(delta));
                var reasoning = ReasoningOf(delta);
                b.AddReasoning(reasoning);
                if (delta.ValueKind == JsonValueKind.Object && delta.TryGetProperty("tool_calls", out var calls) && calls.ValueKind == JsonValueKind.Array)
                    foreach (var c in calls.EnumerateArray())
                    {
                        c.TryGetProperty("function", out var fn);
                        var index = c.TryGetProperty("index", out var idx) && idx.ValueKind == JsonValueKind.Number ? idx.GetInt32() : b.NextToolIndex;
                        b.AddToolCall(index, Str(c, "id"), Str(fn, "name"), ArgumentsOf(fn), SignatureOf(c));
                    }
                var r = (reasoning ?? "") + inlineReasoning;
                if (text.Length > 0 || r.Length > 0)
                    yield return new LlmStreamChunk { TextDelta = text.Length > 0 ? text : null, ReasoningDelta = r.Length > 0 ? r : null };
                if (!string.IsNullOrEmpty(finish))
                    foreach (var last in b.FinishKnown()) yield return last;
            }
        }
        if (!sawChoice)
            throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the stream carried no choices.") { HttpStatus = (int)resp.StatusCode };
        if (b.FlushTail() is { } tail) yield return tail;
        yield return new LlmStreamChunk { Completed = b.Build() };
    }

    // ------------------------------------------------------------------ embeddings, models, audio

    public async Task<EmbeddingResponse> EmbedAsync(IReadOnlyList<string> inputs, string model, int? dimensions, CancellationToken cancellationToken)
    {
        var body = new JsonObject { ["model"] = model, ["input"] = new JsonArray(inputs.Select(s => (JsonNode)s).ToArray()) };
        if (dimensions is { } d) body["dimensions"] = d;
        using var msg = Post("embeddings", body);
        using var resp = await _http.SendAsync(msg, cancellationToken).ConfigureAwait(false);
        var text = await resp.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        using var doc = Parse(text);
        var root = doc.RootElement;
        if (!root.TryGetProperty("data", out var data) || data.ValueKind != JsonValueKind.Array)
            throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the embedding answer has no data.");

        var byIndex = new SortedDictionary<int, float[]>();
        var position = 0;
        foreach (var item in data.EnumerateArray())
        {
            var index = item.TryGetProperty("index", out var ix) && ix.ValueKind == JsonValueKind.Number ? ix.GetInt32() : position;
            position++;
            if (!item.TryGetProperty("embedding", out var e) || e.ValueKind != JsonValueKind.Array) continue;
            byIndex[index] = e.EnumerateArray().Select(x => x.GetSingle()).ToArray();
        }
        for (var i = 0; i < inputs.Count; i++)
            if (!byIndex.ContainsKey(i))
                throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: no vector for input {i} of {inputs.Count}.");
        var usage = root.TryGetProperty("usage", out var u) && u.ValueKind == JsonValueKind.Object ? new LlmUsage(Int(u, "prompt_tokens"), 0, Int(u, "total_tokens")) : null;
        return new EmbeddingResponse(byIndex.Values.Take(inputs.Count).ToList(), Str(root, "model") ?? model, usage);
    }

    public async Task<IReadOnlyList<LlmModelInfo>> ListModelsAsync(CancellationToken cancellationToken)
    {
        using var msg = new HttpRequestMessage(HttpMethod.Get, new Uri(_base, "models"));
        AddHeaders(msg);
        using var resp = await _http.SendAsync(msg, cancellationToken).ConfigureAwait(false);
        using var doc = Parse(await resp.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false));
        var root = doc.RootElement;
        var list = root.ValueKind == JsonValueKind.Array ? root : root.TryGetProperty("data", out var d) ? d : default;
        if (list.ValueKind != JsonValueKind.Array) return [];
        return list.EnumerateArray()
            .Select(m => new LlmModelInfo(
                Strip(Str(m, "id") ?? ""),
                Str(m, "name") ?? Str(m, "display_name"),
                Str(m, "owned_by"),
                Int(m, "context_length") ?? Int(m, "max_context_length")))
            .Where(m => m.Id.Length > 0)
            .ToList();

        // Gemini's OpenAI layer lists "models/gemini-2.5-flash"; requests take the bare name.
        static string Strip(string id) => id.StartsWith("models/", StringComparison.Ordinal) ? id[7..] : id;
    }

    public async Task<TranscriptionResponse> TranscribeAsync(TranscriptionRequest request, string model, CancellationToken cancellationToken)
    {
        using var form = new MultipartFormDataContent();
        var file = new ByteArrayContent(request.Audio.ToArray());
        file.Headers.ContentType = new MediaTypeHeaderValue("application/octet-stream");
        form.Add(file, "file", request.FileName);
        form.Add(new StringContent(model), "model");
        form.Add(new StringContent("json"), "response_format");
        if (request.Language is { } lang) form.Add(new StringContent(lang), "language");
        if (request.Prompt is { } prompt) form.Add(new StringContent(prompt), "prompt");
        if (request.Temperature is { } t) form.Add(new StringContent(t.ToString(System.Globalization.CultureInfo.InvariantCulture)), "temperature");
        using var msg = new HttpRequestMessage(HttpMethod.Post, new Uri(_base, "audio/transcriptions")) { Content = form };
        AddHeaders(msg);
        using var resp = await _http.SendAsync(msg, cancellationToken).ConfigureAwait(false);
        using var doc = Parse(await resp.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false));
        var root = doc.RootElement;
        var text = Str(root, "text") ?? throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the transcription has no text.");
        TimeSpan? duration = root.TryGetProperty("duration", out var du) && du.ValueKind == JsonValueKind.Number ? TimeSpan.FromSeconds(du.GetDouble()) : null;
        return new TranscriptionResponse(text, Str(root, "language"), duration);
    }

    // ------------------------------------------------------------------ parsing helpers

    /// <summary>Parses a body and throws the provider's error when it carries one (LLM-007).</summary>
    private JsonDocument Parse(string text)
    {
        JsonDocument doc;
        try
        {
            doc = JsonDocument.Parse(text);
        }
        catch (JsonException e)
        {
            throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the answer is not JSON.", e) { ErrorBody = LlmException.Cap(text, ErrorClassifier.MaxErrorBody) };
        }
        if (ErrorClassifier.FromErrorIn200(text, Name) is { } error)
        {
            doc.Dispose();
            throw error;
        }
        return doc;
    }

    private static string? ContentText(JsonElement message)
    {
        if (message.ValueKind != JsonValueKind.Object || !message.TryGetProperty("content", out var c)) return null;
        return c.ValueKind switch
        {
            JsonValueKind.String => c.GetString(),
            JsonValueKind.Array => string.Concat(c.EnumerateArray().Select(p => p.ValueKind == JsonValueKind.String ? p.GetString() : Str(p, "text"))),
            _ => null,
        };
    }

    /// <summary>Gemini's OpenAI layer puts the thought signature of a call in <c>extra_content.google</c>.</summary>
    private static string? SignatureOf(JsonElement call) =>
        call.ValueKind == JsonValueKind.Object && call.TryGetProperty("extra_content", out var x) && x.ValueKind == JsonValueKind.Object
        && x.TryGetProperty("google", out var g) ? Str(g, "thought_signature") : null;

    private static string? ReasoningOf(JsonElement e) => Str(e, "reasoning_content") ?? Str(e, "reasoning");

    private static void ReadReasoning(JsonElement message, ResponseBuilder b) => b.AddReasoning(ReasoningOf(message));

    private static string? ArgumentsOf(JsonElement fn)
    {
        if (fn.ValueKind != JsonValueKind.Object || !fn.TryGetProperty("arguments", out var a)) return null;
        // Some servers send arguments as an object rather than a JSON string.
        return a.ValueKind == JsonValueKind.String ? a.GetString() : a.ValueKind is JsonValueKind.Null ? null : a.GetRawText();
    }

    private static LlmUsage? ReadUsage(JsonElement root)
    {
        if (!root.TryGetProperty("usage", out var u) || u.ValueKind != JsonValueKind.Object) return null;
        int? reasoning = u.TryGetProperty("completion_tokens_details", out var d) && d.ValueKind == JsonValueKind.Object ? Int(d, "reasoning_tokens") : null;
        return new LlmUsage(Int(u, "prompt_tokens"), Int(u, "completion_tokens"), Int(u, "total_tokens"), reasoning);
    }

    private static string? Str(JsonElement e, string name) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static int? Int(JsonElement e, string name) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out var i) ? i : null;
}
