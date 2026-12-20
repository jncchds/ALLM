using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.RegularExpressions;
using Allm.Http;
using Google.GenAI;
using Google.GenAI.Types;

namespace Allm.Gemini;

/// <summary>
/// Gemini's native <c>generateContent</c> API through Google.GenAI (D3). The SDK gets Allm's
/// HttpClient and makes one attempt per call; the Allm pipeline owns retries and timeouts.
/// Reasoning effort becomes a thinking budget, which is added to <c>maxOutputTokens</c> because
/// Gemini counts thinking against the cap (LLM-002). Gemma gets no thinking config (LLM-003).
/// </summary>
public sealed partial class GeminiProvider : ILlmProvider
{
    public static readonly Uri DefaultUrl = new("https://generativelanguage.googleapis.com/v1beta/");

    private readonly Client _client;

    public GeminiProvider(LlmEndpoint endpoint, HttpMessageHandler? handler = null)
    {
        Endpoint = endpoint;
        var http = AllmHttp.CreateClient(handler, Name);
        if (endpoint.Headers is { } h)
            foreach (var (k, v) in h)
                http.DefaultRequestHeaders.TryAddWithoutValidation(k, v);
        var (root, version) = SplitUrl(endpoint.BaseUrl ?? DefaultUrl);
        _client = new Client(
            // Both set explicitly: the SDK would otherwise read GOOGLE_* variables (D10).
            vertexAI: false,
            apiKey: string.IsNullOrEmpty(endpoint.ApiKey) ? "none" : endpoint.ApiKey,
            httpOptions: new HttpOptions { BaseUrl = root, ApiVersion = version, RetryOptions = new HttpRetryOptions { Attempts = 1 } },
            clientOptions: new ClientOptions { HttpClientFactory = () => http });
    }

    /// <summary>
    /// The address without its version segment, and the version. An address saved for the OpenAI layer
    /// (<c>…/v1beta/openai</c>) is accepted (abook).
    /// </summary>
    internal static (string Root, string Version) SplitUrl(Uri u)
    {
        var s = AllmHttp.WithSlash(u).ToString().TrimEnd('/');
        if (s.EndsWith("/openai", StringComparison.OrdinalIgnoreCase)) s = s[..^"/openai".Length];
        var m = VersionSegment().Match(s);
        return m.Success ? (s[..m.Index], m.Groups[1].Value) : (s, "v1beta");
    }

    [GeneratedRegex(@"/(v\d+[a-z0-9]*)$", RegexOptions.IgnoreCase)]
    private static partial Regex VersionSegment();

    public LlmEndpoint Endpoint { get; }
    public string Name => "gemini";
    public IReadOnlySet<LlmParam> SupportedParams => ProviderSupport.AllParams;
    public bool SupportsEmbeddings => true;
    public bool SupportsTranscription => false;

    // ------------------------------------------------------------------ request mapping

    [GeneratedRegex(@"gemini-(1|2\.0)|gemma", RegexOptions.IgnoreCase)]
    private static partial Regex NoThinking();

    /// <summary>Gemini 2.5 and later think by default, on a budget of their own.</summary>
    private static bool Thinks(string model) => model.Contains("gemini-", StringComparison.OrdinalIgnoreCase) && !NoThinking().IsMatch(model);

    /// <summary>The turns and the settings of a request, with a note for each thing changed or left out.</summary>
    private static (List<Content> Contents, GenerateContentConfig Config) Build(LlmRequest r, string model, List<string> notes)
    {
        var config = Config(r, model, notes);
        var contents = Contents(r.Messages);
        if (contents.Count == 0 && config.SystemInstruction is { } system)
        {
            // Gemini refuses a request without a turn.
            contents.Add(new Content { Role = "user", Parts = system.Parts });
            config.SystemInstruction = null;
            notes.Add("the system text was sent as the user turn: Gemini needs at least one");
        }
        return (contents, config);
    }

    internal static GenerateContentConfig Config(LlmRequest r, string model, List<string> notes)
    {
        var c = new GenerateContentConfig
        {
            Temperature = r.Temperature,
            TopP = r.TopP,
            FrequencyPenalty = r.FrequencyPenalty,
            PresencePenalty = r.PresencePenalty,
            MaxOutputTokens = r.MaxTokens,
            Seed = r.Seed,
            StopSequences = r.Stop is { Count: > 0 } s ? s.ToList() : null,
        };
        var system = string.Join("\n\n", r.Messages.Where(m => m.Role == LlmRole.System && !string.IsNullOrEmpty(m.Text)).Select(m => m.Text));
        if (system.Length > 0) c.SystemInstruction = new Content { Parts = [new Part { Text = system }] };

        if (r.Output.Kind != LlmOutputKind.Text) c.ResponseMimeType = "application/json";
        if (r.Output.Kind == LlmOutputKind.JsonSchema) c.ResponseJsonSchema = r.Output.Schema!.Value;

        if (r.Tools is { Count: > 0 } tools)
        {
            c.Tools = [new Tool { FunctionDeclarations = tools.Select(t => new FunctionDeclaration { Name = t.Name, Description = t.Description, ParametersJsonSchema = t.Parameters }).ToList() }];
            if (r.ToolChoice is { } tc)
                c.ToolConfig = new ToolConfig
                {
                    FunctionCallingConfig = new FunctionCallingConfig
                    {
                        Mode = tc.Kind switch
                        {
                            LlmToolChoiceKind.None => FunctionCallingConfigMode.None,
                            LlmToolChoiceKind.Required or LlmToolChoiceKind.Named => FunctionCallingConfigMode.Any,
                            _ => FunctionCallingConfigMode.Auto,
                        },
                        AllowedFunctionNames = tc.Kind == LlmToolChoiceKind.Named ? [tc.Name!] : null,
                    },
                };
        }

        if (r.ReasoningEffort is { } effort)
        {
            if (NoThinking().IsMatch(model))
            {
                notes.Add($"ReasoningEffort not sent: {model} refuses a thinking config");
            }
            else
            {
                var budget = effort switch
                {
                    ReasoningEffort.None => model.Contains("pro", StringComparison.OrdinalIgnoreCase) ? 128 : 0, // Pro cannot switch thinking off
                    ReasoningEffort.Low => 1024,
                    ReasoningEffort.Medium => 8192,
                    _ => 24576,
                };
                c.ThinkingConfig = new ThinkingConfig { ThinkingBudget = budget, IncludeThoughts = budget > 0 && r.IncludeReasoning };
                if (c.MaxOutputTokens is { } max) c.MaxOutputTokens = max + budget;
            }
        }
        else if (r.IncludeReasoning && Thinks(model))
        {
            // The model thinks anyway: ask to see it, and leave its budget and the cap alone.
            c.ThinkingConfig = new ThinkingConfig { IncludeThoughts = true };
        }
        if (r.ExtraBody is { Count: > 0 }) notes.Add("extra body fields not sent: Google.GenAI has no place for them");
        return c;
    }

    internal static List<Content> Contents(IReadOnlyList<LlmMessage> messages)
    {
        var list = new List<Content>();
        Content? results = null; // all results of one round go back in one user turn
        foreach (var m in messages)
        {
            if (m.Role == LlmRole.System) continue;
            if (m.Role == LlmRole.Tool)
            {
                if (results is null) list.Add(results = new Content { Role = "user", Parts = [] });
                results.Parts!.Add(new Part
                {
                    FunctionResponse = new FunctionResponse
                    {
                        Id = IsGeneratedId(m.ToolCallId) ? null : m.ToolCallId,
                        Name = m.ToolName,
                        Response = new Dictionary<string, object> { [m.IsError ? "error" : "result"] = m.Text ?? "" },
                    },
                });
                continue;
            }
            results = null;
            var parts = new List<Part>();
            foreach (var img in m.Images ?? [])
                parts.Add(img.Url is { } url
                    ? new Part { FileData = new FileData { FileUri = url.ToString(), MimeType = img.MediaType } }
                    : new Part { InlineData = new Blob { Data = img.Data.ToArray(), MimeType = img.ResolvedMediaType } });
            if (!string.IsNullOrEmpty(m.Text)) parts.Add(new Part { Text = m.Text });
            foreach (var call in m.ToolCalls ?? [])
                parts.Add(new Part
                {
                    FunctionCall = new FunctionCall { Id = IsGeneratedId(call.Id) ? null : call.Id, Name = call.Name, Args = ToDictionary(call.Arguments) },
                    ThoughtSignature = call.Signature is { } sig ? Convert.FromBase64String(sig) : null,
                });
            if (parts.Count > 0) list.Add(new Content { Role = m.Role == LlmRole.Assistant ? "model" : "user", Parts = parts });
        }
        return list;
    }

    /// <summary>Ids <see cref="ResponseBuilder"/> made up because the model sent none; Gemini does not know them.</summary>
    private static bool IsGeneratedId(string? id) => id is null || id.StartsWith("call_", StringComparison.Ordinal);

    private static Dictionary<string, object> ToDictionary(JsonElement? args)
    {
        var d = new Dictionary<string, object>();
        if (args is { ValueKind: JsonValueKind.Object } a)
            foreach (var p in a.EnumerateObject()) d[p.Name] = p.Value.Clone();
        return d;
    }

    // ------------------------------------------------------------------ chat

    public async Task<LlmResponse> CompleteAsync(LlmRequest request, string model, CancellationToken cancellationToken)
    {
        var b = new ResponseBuilder(request) { Model = model };
        var (contents, config) = Build(request, model, b.Notes);
        using var scope = CallToken.Use(cancellationToken);
        try
        {
            var r = await _client.Models.GenerateContentAsync(model, contents, config, cancellationToken).ConfigureAwait(false);
            if (!Read(r, b, out _, out _)) throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the answer has no candidates.") { HttpStatus = 200 };
            return b.Build();
        }
        catch (Exception e) when (Map(e) is { } le)
        {
            throw ThoughtsRefused(le, request, config) ?? le;
        }
    }

    public async IAsyncEnumerable<LlmStreamChunk> StreamAsync(LlmRequest request, string model, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var b = new ResponseBuilder(request) { Model = model };
        var (contents, config) = Build(request, model, b.Notes);
        await using var e = _client.Models.GenerateContentStreamAsync(model, contents, config, cancellationToken).GetAsyncEnumerator(cancellationToken);
        while (true)
        {
            string text, reasoning;
            bool finished;
            try
            {
                bool has;
                using (CallToken.Use(cancellationToken)) has = await e.MoveNextAsync().ConfigureAwait(false);
                if (!has) break;
                Read(e.Current, b, out text, out reasoning);
                finished = e.Current.Candidates is [{ FinishReason: not null }, ..];
            }
            catch (Exception ex) when (Map(ex) is { } le)
            {
                throw ThoughtsRefused(le, request, config) ?? le;
            }
            if (text.Length > 0 || reasoning.Length > 0)
                yield return new LlmStreamChunk { TextDelta = text.Length > 0 ? text : null, ReasoningDelta = reasoning.Length > 0 ? reasoning : null };
            if (finished)
                foreach (var last in b.FinishKnown()) yield return last;
        }
        if (b.RawFinish is null) throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the stream ended before a finish reason.");
        if (b.FlushTail() is { } tail) yield return tail;
        yield return new LlmStreamChunk { Completed = b.Build() };
    }

    [GeneratedRegex("think|include_?thoughts", RegexOptions.IgnoreCase)]
    private static partial Regex AboutThinking();

    /// <summary>
    /// A 400 about the thoughts Allm asked for by itself (no effort was set), as a refused
    /// <see cref="LlmParam.IncludeReasoning"/>, so the call is resent without them. It is kept apart from
    /// <see cref="LlmParam.ReasoningEffort"/>: the model may still take an effort the caller sets.
    /// </summary>
    private static LlmException? ThoughtsRefused(LlmException e, LlmRequest r, GenerateContentConfig config)
    {
        if (r.ReasoningEffort is not null || config.ThinkingConfig is null || e.HttpStatus != 400) return null;
        var refused = e.Kind == LlmErrorKind.ParamRejected ? e.RejectedParam == LlmParam.ReasoningEffort
            : e.Kind == LlmErrorKind.BadRequest && AboutThinking().IsMatch(e.ProviderMessage ?? "");
        return !refused ? null : new LlmException(LlmErrorKind.ParamRejected, e.Message, e)
        {
            HttpStatus = e.HttpStatus, ProviderMessage = e.ProviderMessage, ProviderCode = e.ProviderCode, RetryAfter = e.RetryAfter,
            RequestId = e.RequestId, ErrorBody = e.ErrorBody, RejectedParam = LlmParam.IncludeReasoning,
        };
    }

    /// <summary>Adds one response (or stream event) to the builder. False when it has no candidate.</summary>
    private bool Read(GenerateContentResponse r, ResponseBuilder b, out string text, out string reasoning)
    {
        text = reasoning = "";
        if (r.ModelVersion is { Length: > 0 } version) b.Model = version;
        if (r.UsageMetadata is { } u)
        {
            // Thinking is billed as output but counted apart.
            int? output = u.CandidatesTokenCount is null && u.ThoughtsTokenCount is null ? null : (u.CandidatesTokenCount ?? 0) + (u.ThoughtsTokenCount ?? 0);
            b.Usage = new LlmUsage(u.PromptTokenCount, output, u.TotalTokenCount, u.ThoughtsTokenCount);
        }
        if (r.PromptFeedback?.BlockReason is { } blocked)
            throw new LlmException(LlmErrorKind.Filtered, $"{Endpoint}: the prompt was blocked ({blocked}).") { HttpStatus = 200, ProviderCode = blocked.ToString(), ProviderMessage = r.PromptFeedback.BlockReasonMessage };
        if (r.Candidates is not { Count: > 0 } candidates) return false;

        var c = candidates[0];
        foreach (var part in c.Content?.Parts ?? [])
        {
            if (part.FunctionCall is { } call)
            {
                b.AddToolCall(b.NextToolIndex, call.Id, call.Name, call.Args is { } args ? JsonSerializer.Serialize(args) : null,
                    part.ThoughtSignature is { Length: > 0 } sig ? Convert.ToBase64String(sig) : null);
            }
            else if (part.Thought == true)
            {
                b.AddReasoning(part.Text);
                reasoning += part.Text;
            }
            else if (part.Text is { Length: > 0 } t)
            {
                var (visible, inline) = b.AddTextSplit(t);
                text += visible;
                reasoning += inline;
            }
        }
        if (c.FinishReason is { } finish)
        {
            b.RawFinish = finish.ToString();
            b.Finish = MapFinish(finish);
        }
        return true;
    }

    private static LlmFinishReason MapFinish(FinishReason f) => f.ToString() switch
    {
        "STOP" => LlmFinishReason.Stop,
        "MAX_TOKENS" => LlmFinishReason.Length,
        "SAFETY" or "RECITATION" or "BLOCKLIST" or "PROHIBITED_CONTENT" or "SPII" or "MODEL_ARMOR" => LlmFinishReason.ContentFilter,
        _ => LlmFinishReason.Unknown,
    };

    // ------------------------------------------------------------------ embeddings, models

    public async Task<EmbeddingResponse> EmbedAsync(IReadOnlyList<string> inputs, string model, int? dimensions, CancellationToken cancellationToken)
    {
        using var scope = CallToken.Use(cancellationToken);
        try
        {
            var r = await _client.Models.EmbedContentAsync(model, inputs.Select(i => new Content { Parts = [new Part { Text = i }] }).ToList(),
                new EmbedContentConfig { OutputDimensionality = dimensions }, cancellationToken).ConfigureAwait(false);
            var vectors = (r.Embeddings ?? []).Select(e => (e.Values ?? []).Select(v => (float)v).ToArray()).ToList();
            if (vectors.Count != inputs.Count)
                throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: {vectors.Count} vectors for {inputs.Count} inputs.");
            return new EmbeddingResponse(vectors, model, null);
        }
        catch (Exception e) when (Map(e) is { } le)
        {
            throw le;
        }
    }

    public async Task<IReadOnlyList<LlmModelInfo>> ListModelsAsync(CancellationToken cancellationToken)
    {
        using var scope = CallToken.Use(cancellationToken);
        try
        {
            var list = new List<LlmModelInfo>();
            var pager = await _client.Models.ListAsync(new ListModelsConfig { PageSize = 1000 }, cancellationToken).ConfigureAwait(false);
            await foreach (var m in pager.WithCancellation(cancellationToken).ConfigureAwait(false))
            {
                var id = m.Name ?? "";
                if (id.StartsWith("models/", StringComparison.Ordinal)) id = id[7..];
                if (id.Length > 0) list.Add(new LlmModelInfo(id, m.DisplayName, "google", m.InputTokenLimit));
            }
            return list;
        }
        catch (Exception e) when (Map(e) is { } le)
        {
            throw le;
        }
    }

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
        if (ErrorClassifier.FromErrorIn200(e.Message, Name) is { } inner) return inner;
        return new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: {LlmException.Cap(e.Message, 300)}", e) { HttpStatus = 200, ProviderMessage = LlmException.Cap(e.Message, LlmException.MaxProviderMessageLength) };
    }
}
