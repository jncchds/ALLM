using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using Allm.Http;
using Allm.Output;
using OllamaSharp;
using OllamaSharp.Models;
using OllamaSharp.Models.Chat;

namespace Allm.Ollama;

/// <summary>
/// Ollama's native API (<c>/api/chat</c>, <c>/api/embed</c>, <c>/api/tags</c>) through OllamaSharp
/// (D3). OllamaSharp gets Allm's HttpClient, so it shares the socket pool (LLM-017) and errors
/// are classified before it sees them. Thinking goes in <c>think</c>: a level for gpt-oss, a
/// switch for other models. For Ollama's OpenAI layer (<c>/v1</c>) use the OpenAiCompatible kind.
/// </summary>
public sealed class OllamaProvider : ILlmProvider, IModelUnloadingProvider, IModelPullingProvider
{
    public static readonly Uri DefaultUrl = new("http://localhost:11434/");

    private readonly OllamaApiClient _client;
    private readonly HttpClient _http;

    public OllamaProvider(LlmEndpoint endpoint, HttpMessageHandler? handler = null)
    {
        Endpoint = endpoint;
        var http = _http = AllmHttp.CreateClient(handler, Name);
        http.BaseAddress = NativeRoot(endpoint.BaseUrl ?? DefaultUrl);
        if (!string.IsNullOrEmpty(endpoint.ApiKey)) http.DefaultRequestHeaders.Authorization = new("Bearer", endpoint.ApiKey);
        if (endpoint.Headers is { } h)
            foreach (var (k, v) in h)
                http.DefaultRequestHeaders.TryAddWithoutValidation(k, v);
        _client = new OllamaApiClient(http, endpoint.Model ?? "");
    }

    /// <summary>The server root: a pasted OpenAI-layer address (…/v1) is accepted and trimmed.</summary>
    internal static Uri NativeRoot(Uri u)
    {
        var s = AllmHttp.WithSlash(u).ToString();
        foreach (var suffix in new[] { "/v1/", "/api/" })
            if (s.EndsWith(suffix, StringComparison.OrdinalIgnoreCase)) s = s[..^(suffix.Length - 1)];
        return new Uri(s);
    }

    /// <summary>Ollama unloads a model when asked to generate with keep_alive 0 (abook does this before image renders).</summary>
    public async Task UnloadAsync(string model, CancellationToken cancellationToken)
    {
        using var content = new StringContent(JsonSerializer.Serialize(new { model, keep_alive = 0 }), System.Text.Encoding.UTF8, "application/json");
        using var resp = await _http.PostAsync("api/generate", content, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Downloads a model through <c>/api/pull</c>. Read here rather than by OllamaSharp, because Ollama reports a
    /// failure as an <c>{"error":...}</c> line inside a 200 stream and its words must reach the caller (LLM-007).
    /// </summary>
    public async IAsyncEnumerable<LlmPullProgress> PullAsync(string model, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        using var req = new HttpRequestMessage(HttpMethod.Post, "api/pull")
        {
            Content = new StringContent(JsonSerializer.Serialize(new { model, stream = true }), System.Text.Encoding.UTF8, "application/json"),
        };
        using var resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);
        await using var body = await resp.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        await foreach (var line in StreamReaders.ReadLines(body, cancellationToken).ConfigureAwait(false))
        {
            if (ErrorClassifier.FromErrorIn200(line, Name) is { } error) throw PullError(error);
            if (ReadProgress(line) is not { } progress) continue;
            yield return progress;
            if (progress.Status == LlmPullProgress.Success) yield break;
        }
        throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the download ended before Ollama reported success.") { HttpStatus = 200 };
    }

    private static LlmPullProgress? ReadProgress(string line)
    {
        using var doc = JsonDocument.Parse(line);
        var o = doc.RootElement;
        if (o.ValueKind != JsonValueKind.Object) return null;
        string? Text(string name) => o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
        long? Bytes(string name) => o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt64(out var n) ? n : null;
        return new LlmPullProgress(Text("status") ?? "", Bytes("total"), Bytes("completed"), Text("digest"));
    }

    /// <summary>An unknown model is only told apart by Ollama's words: "pull model manifest: file does not exist".</summary>
    private static LlmException PullError(LlmException e)
    {
        var words = e.ProviderMessage ?? "";
        var unknown = words.StartsWith("pull model manifest", StringComparison.OrdinalIgnoreCase)
            && (words.Contains("file does not exist", StringComparison.OrdinalIgnoreCase)
                || words.Contains("not found", StringComparison.OrdinalIgnoreCase)
                || words.Contains("manifest: 404", StringComparison.OrdinalIgnoreCase));
        return !unknown ? e : new LlmException(LlmErrorKind.NotFound, e.Message, e)
        {
            HttpStatus = e.HttpStatus, ProviderMessage = e.ProviderMessage, ProviderCode = e.ProviderCode, ErrorBody = e.ErrorBody,
        };
    }

    public LlmEndpoint Endpoint { get; }
    public string Name => "ollama";

    /// <summary>Ollama has no tool_choice.</summary>
    public IReadOnlySet<LlmParam> SupportedParams { get; } = ProviderSupport.AllParams.Where(p => p != LlmParam.ToolChoice).ToHashSet();

    public bool SupportsEmbeddings => true;
    public bool SupportsTranscription => false;

    // ------------------------------------------------------------------ request mapping

    internal static ChatRequest Build(LlmRequest r, string model, bool stream, List<string> notes)
    {
        var options = new RequestOptions
        {
            Temperature = r.Temperature,
            TopP = r.TopP,
            FrequencyPenalty = r.FrequencyPenalty,
            PresencePenalty = r.PresencePenalty,
            NumPredict = r.MaxTokens,
            Stop = r.Stop is { Count: > 0 } s ? s.ToArray() : null,
            Seed = r.Seed,
        };
        string? keepAlive = null;
        if (r.ExtraBody is { } extra)
        {
            foreach (var (k, v) in extra)
            {
                if (k == "options" && v is JsonObject o) options = MergeOptions(options, o);
                else if (k == "keep_alive") keepAlive = v?.ToString();
                else notes.Add($"extra body field '{k}' not sent: OllamaSharp has no place for it (put model options under 'options')");
            }
        }

        var req = new ChatRequest
        {
            Model = model,
            Messages = Messages(r.Messages),
            Stream = stream,
            Options = options,
            KeepAlive = keepAlive,
        };

        req.Format = r.Output.Kind switch
        {
            LlmOutputKind.JsonObject => "json",
            LlmOutputKind.JsonSchema => r.Output.Schema!.Value,
            _ => null,
        };

        if (r.Tools is { Count: > 0 } tools)
            // Passed as JSON so nested parameter schemas survive (OllamaSharp's Property type is flat).
            req.Tools = tools.Select(t => (object)JsonNode.Parse(JsonSerializer.Serialize(new
            {
                type = "function",
                function = new { name = t.Name, description = t.Description, parameters = t.Parameters },
            }))!).ToList();

        if (r.ReasoningEffort is { } effort)
            req.Think = model.Contains("gpt-oss", StringComparison.OrdinalIgnoreCase)
                ? (ThinkValue)ProviderSupport.EffortWord(effort == ReasoningEffort.None ? ReasoningEffort.Low : effort)
                : (ThinkValue)(effort != ReasoningEffort.None);
        return req;
    }

    private static RequestOptions MergeOptions(RequestOptions mine, JsonObject extra)
    {
        var node = JsonSerializer.SerializeToNode(mine) as JsonObject ?? [];
        foreach (var (k, v) in extra) node[k] = v?.DeepClone();
        return node.Deserialize<RequestOptions>() ?? mine;
    }

    internal static List<Message> Messages(IReadOnlyList<LlmMessage> messages) => messages.Select(m =>
    {
        var msg = new Message
        {
            Role = m.Role switch { LlmRole.System => ChatRole.System, LlmRole.User => ChatRole.User, LlmRole.Assistant => ChatRole.Assistant, _ => ChatRole.Tool },
            Content = m.Role == LlmRole.Tool && m.IsError ? "Error: " + m.Text : m.Text ?? "",
        };
        if (m.Images is { Count: > 0 } images)
        {
            if (images.Any(i => i.Url is not null && i.Data.IsEmpty))
                throw new LlmException(LlmErrorKind.NotSupported, "Ollama takes image bytes, not URLs. Load the image and pass LlmImage.FromBytes.");
            msg.Images = images.Select(i => Convert.ToBase64String(i.Data.Span)).ToArray();
        }
        if (m.ToolCalls is { Count: > 0 } calls)
            msg.ToolCalls = calls.Select(c => new Message.ToolCall
            {
                Id = c.Id,
                Function = new Message.Function { Name = c.Name, Arguments = ToDictionary(c.Arguments) },
            }).ToList();
        if (m.Role == LlmRole.Tool) msg.ToolName = m.ToolName;
        return msg;
    }).ToList();

    private static Dictionary<string, object?> ToDictionary(JsonElement? args)
    {
        var d = new Dictionary<string, object?>();
        if (args is { ValueKind: JsonValueKind.Object } a)
            foreach (var p in a.EnumerateObject()) d[p.Name] = p.Value.Clone();
        return d;
    }

    // ------------------------------------------------------------------ chat

    public async Task<LlmResponse> CompleteAsync(LlmRequest request, string model, CancellationToken cancellationToken)
    {
        LlmResponse? done = null;
        await foreach (var chunk in Run(request, model, stream: false, cancellationToken).ConfigureAwait(false))
            if (chunk.Completed is { } c) done = c;
        return done ?? throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: no answer.");
    }

    public IAsyncEnumerable<LlmStreamChunk> StreamAsync(LlmRequest request, string model, CancellationToken cancellationToken) =>
        Run(request, model, stream: true, cancellationToken);

    private async IAsyncEnumerable<LlmStreamChunk> Run(LlmRequest request, string model, bool stream, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var b = new ResponseBuilder(request) { Model = model };
        var req = Build(request, model, stream, b.Notes);
        var any = false;
        var finished = false;
        await using var e = _client.ChatAsync(req, cancellationToken).GetAsyncEnumerator(cancellationToken);
        while (true)
        {
            bool has;
            try
            {
                using (CallToken.Use(cancellationToken)) // OllamaSharp's stream path drops the token
                    has = await e.MoveNextAsync().ConfigureAwait(false);
            }
            catch (Exception ex) when (Map(ex) is { } le)
            {
                throw le;
            }
            if (!has) break;
            var r = e.Current;
            if (r is null) continue;
            any = true;
            if (!string.IsNullOrEmpty(r.Model)) b.Model = r.Model;
            string text = "", inline = "";
            if (r.Message is { } m)
            {
                (text, inline) = b.AddTextSplit(m.Content);
                b.AddReasoning(m.Thinking);
                inline = (m.Thinking ?? "") + inline;
                if (m.ToolCalls is { } calls)
                    foreach (var c in calls)
                        b.AddToolCall(b.NextToolIndex, c.Id, c.Function?.Name, c.Function?.Arguments is { } args ? JsonSerializer.Serialize(args) : null);
            }
            if (r is ChatDoneResponseStream d)
            {
                finished = true;
                b.RawFinish = d.DoneReason;
                b.Usage = new LlmUsage(d.PromptEvalCount, d.EvalCount, d.PromptEvalCount + d.EvalCount);
            }
            if (stream && (text.Length > 0 || inline.Length > 0))
                yield return new LlmStreamChunk { TextDelta = text.Length > 0 ? text : null, ReasoningDelta = inline.Length > 0 ? inline : null };
            if (stream && finished)
                foreach (var last in b.FinishKnown()) yield return last;
        }
        if (!any) throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the answer was empty.");
        if (!finished) throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the stream ended before done.");
        if (stream && b.FlushTail() is { } tail) yield return tail;
        yield return new LlmStreamChunk { Completed = b.Build() };
    }

    // ------------------------------------------------------------------ embeddings, models

    public async Task<EmbeddingResponse> EmbedAsync(IReadOnlyList<string> inputs, string model, int? dimensions, CancellationToken cancellationToken)
    {
        EmbedResponse r;
        using var scope = CallToken.Use(cancellationToken);
        try
        {
            r = await _client.EmbedAsync(new EmbedRequest { Model = model, Input = inputs.ToList(), Dimensions = dimensions }, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (Map(ex) is { } le)
        {
            throw le;
        }
        var vectors = r.Embeddings ?? [];
        if (vectors.Count != inputs.Count)
            throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: {vectors.Count} vectors for {inputs.Count} inputs.");
        return new EmbeddingResponse(vectors.ToList(), model, new LlmUsage(r.PromptEvalCount, 0));
    }

    public async Task<IReadOnlyList<LlmModelInfo>> ListModelsAsync(CancellationToken cancellationToken)
    {
        using var scope = CallToken.Use(cancellationToken);
        try
        {
            var models = await _client.ListLocalModelsAsync(cancellationToken).ConfigureAwait(false);
            return models.Select(m => new LlmModelInfo(m.Name) { SizeBytes = m.Size > 0 ? m.Size : null }).ToList();
        }
        catch (Exception ex) when (Map(ex) is { } le)
        {
            throw le;
        }
    }

    public Task<TranscriptionResponse> TranscribeAsync(TranscriptionRequest request, string model, CancellationToken cancellationToken) =>
        throw ProviderSupport.NotSupported(Name, "transcription");

    /// <summary>The LlmException for an OllamaSharp exception; null for cancellation.</summary>
    private LlmException? Map(Exception e)
    {
        for (var x = e; x is not null; x = x.InnerException)
            if (x is LlmException le) return le;
        if (e is OperationCanceledException) return null;
        if (e is HttpRequestException or IOException) return ErrorClassifier.FromTransport(e, Name);
        // OllamaSharp throws its own exception for an {"error":...} line inside a 200 stream.
        var message = e.Message;
        if (message.TrimStart().StartsWith('{') && ErrorClassifier.FromErrorIn200(message, Name) is { } inner) return inner;
        var kind = ContextLength.IsContextLengthError(message) ? LlmErrorKind.ContextTooLong : LlmErrorKind.BadResponse;
        return new LlmException(kind, $"{Endpoint}: {LlmException.Cap(message, 300)}", e) { ProviderMessage = LlmException.Cap(message, LlmException.MaxProviderMessageLength), HttpStatus = 200 };
    }
}
