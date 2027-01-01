using System.ClientModel;
using System.ClientModel.Primitives;
using System.Runtime.CompilerServices;
using System.Text.Json;
using Allm.Http;
using OpenAI;
using OpenAI.Audio;
using OpenAI.Chat;
using OpenAI.Embeddings;
using OpenAI.Models;

namespace Allm.OpenAI;

/// <summary>
/// The OpenAI API through the official OpenAI .NET SDK (D3). The SDK's own retries are off and
/// its network timeout is infinite: the Allm pipeline owns both (LLM-001, LLM-005). Its
/// HttpClient runs over the shared socket pool with Allm's error capture, so errors are
/// classified like every other provider's.
/// </summary>
public sealed class OpenAiProvider : ILlmProvider
{
    private readonly OpenAIClient _client;

    public OpenAiProvider(LlmEndpoint endpoint, HttpMessageHandler? handler = null)
    {
        Endpoint = endpoint;
        var http = AllmHttp.CreateClient(handler, Name);
        var options = new OpenAIClientOptions
        {
            Transport = new HttpClientPipelineTransport(http),
            RetryPolicy = new ClientRetryPolicy(maxRetries: 0),
            NetworkTimeout = Timeout.InfiniteTimeSpan,
        };
        if (endpoint.BaseUrl is { } url) options.Endpoint = url;
        if (endpoint.Headers is { Count: > 0 } headers)
            options.AddPolicy(new HeadersPolicy(headers), PipelinePosition.PerCall);
        _client = new OpenAIClient(new ApiKeyCredential(string.IsNullOrEmpty(endpoint.ApiKey) ? "none" : endpoint.ApiKey), options);
    }

    public LlmEndpoint Endpoint { get; }
    public string Name => "openai";
    public IReadOnlySet<LlmParam> SupportedParams => ProviderSupport.AllParams;
    public bool SupportsEmbeddings => true;
    public bool SupportsTranscription => true;

    // ------------------------------------------------------------------ request mapping

    internal static ChatCompletionOptions Options(LlmRequest r)
    {
        var o = new ChatCompletionOptions
        {
            Temperature = r.Temperature,
            TopP = r.TopP,
            FrequencyPenalty = r.FrequencyPenalty,
            PresencePenalty = r.PresencePenalty,
            MaxOutputTokenCount = r.MaxTokens,
            Seed = r.Seed,
        };
        if (r.Stop is { Count: > 0 } stop) foreach (var s in stop) o.StopSequences.Add(s);
        if (r.ReasoningEffort is { } effort)
            o.ReasoningEffortLevel = effort switch
            {
                ReasoningEffort.None => new ChatReasoningEffortLevel("none"),
                ReasoningEffort.Low => ChatReasoningEffortLevel.Low,
                ReasoningEffort.Medium => ChatReasoningEffortLevel.Medium,
                _ => ChatReasoningEffortLevel.High,
            };
        o.ResponseFormat = r.Output.Kind switch
        {
            LlmOutputKind.JsonObject => ChatResponseFormat.CreateJsonObjectFormat(),
            LlmOutputKind.JsonSchema => ChatResponseFormat.CreateJsonSchemaFormat(r.Output.SchemaName ?? "answer",
                BinaryData.FromString(r.Output.Schema!.Value.GetRawText()), jsonSchemaIsStrict: r.Output.Strict),
            _ => null,
        };
        if (r.Tools is { Count: > 0 } tools)
        {
            foreach (var t in tools)
                o.Tools.Add(ChatTool.CreateFunctionTool(t.Name, t.Description, BinaryData.FromString(t.Parameters.GetRawText())));
            if (r.ToolChoice is { } tc)
                o.ToolChoice = tc.Kind switch
                {
                    LlmToolChoiceKind.None => ChatToolChoice.CreateNoneChoice(),
                    LlmToolChoiceKind.Required => ChatToolChoice.CreateRequiredChoice(),
                    LlmToolChoiceKind.Named => ChatToolChoice.CreateFunctionChoice(tc.Name!),
                    _ => ChatToolChoice.CreateAutoChoice(),
                };
        }
        return o;
    }

    internal static List<ChatMessage> Messages(IReadOnlyList<LlmMessage> messages)
    {
        var list = new List<ChatMessage>(messages.Count);
        foreach (var m in messages)
        {
            switch (m.Role)
            {
                case LlmRole.System:
                    list.Add(new SystemChatMessage(m.Text ?? ""));
                    break;
                case LlmRole.User:
                    var parts = new List<ChatMessageContentPart>();
                    if (!string.IsNullOrEmpty(m.Text) || m.Images is not { Count: > 0 }) parts.Add(ChatMessageContentPart.CreateTextPart(m.Text ?? ""));
                    foreach (var img in m.Images ?? [])
                    {
                        // Not "? new(d) : null": the null would go through the SDK's implicit string conversion and throw.
                        ChatImageDetailLevel? detail = default;
                        if (img.Detail is { } d) detail = new ChatImageDetailLevel(d);
                        parts.Add(img.Url is { } u
                            ? ChatMessageContentPart.CreateImagePart(u, detail)
                            : ChatMessageContentPart.CreateImagePart(BinaryData.FromBytes(img.Data), img.MediaType ?? ImageMediaType.Detect(img.Data.Span), detail));
                    }
                    list.Add(new UserChatMessage(parts));
                    break;
                case LlmRole.Assistant:
                    if (m.ToolCalls is { Count: > 0 } calls)
                    {
                        var a = new AssistantChatMessage(calls.Select(c => ChatToolCall.CreateFunctionToolCall(c.Id, c.Name, BinaryData.FromString(c.ArgumentsJson))));
                        if (!string.IsNullOrEmpty(m.Text)) a.Content.Add(ChatMessageContentPart.CreateTextPart(m.Text));
                        list.Add(a);
                    }
                    else
                    {
                        list.Add(new AssistantChatMessage(m.Text ?? ""));
                    }
                    break;
                default:
                    list.Add(new ToolChatMessage(m.ToolCallId ?? "", m.IsError ? "Error: " + m.Text : m.Text ?? ""));
                    break;
            }
        }
        return list;
    }

    // ------------------------------------------------------------------ chat

    public async Task<LlmResponse> CompleteAsync(LlmRequest request, string model, CancellationToken cancellationToken)
    {
        var chat = _client.GetChatClient(model);
        var result = await Call(() => chat.CompleteChatAsync(Messages(request.Messages), Options(request), cancellationToken)).ConfigureAwait(false);
        var raw = result.GetRawResponse();
        // LLM-007: a gateway in front of an OpenAI base URL may answer 200 with an error object.
        var body = raw.Content.ToString();
        if (ErrorClassifier.FromErrorIn200(body, Name) is { } error) throw error;
        // ChatCompletion reads choices[0] lazily and throws ArgumentOutOfRange on choices: [].
        var c = result.Value;
        if (c is null || !HasChoices(body))
            throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the answer has no choices.") { HttpStatus = raw.Status };

        var b = new ResponseBuilder(request) { HttpStatus = raw.Status, Model = c.Model ?? model, SystemFingerprint = c.SystemFingerprint };
        b.AddText(string.Concat(c.Content.Where(p => p.Kind == ChatMessageContentPartKind.Text).Select(p => p.Text)));
        if (!string.IsNullOrEmpty(c.Refusal)) b.Notes.Add("refusal: " + c.Refusal);
        b.AddReasoning(ReasoningFromBody(body)); // OpenAI sends none; OpenAI-shaped servers behind this kind may.
        var i = 0;
        foreach (var call in c.ToolCalls) b.AddToolCall(i++, call.Id, call.FunctionName, call.FunctionArguments?.ToString());
        b.Finish = Map(c.FinishReason);
        b.RawFinish = c.FinishReason.ToString();
        b.Usage = Usage(c.Usage);
        if (!string.IsNullOrEmpty(c.Refusal) && c.Content.Count == 0) b.Finish = LlmFinishReason.Refusal;
        return b.Build();
    }

    public async IAsyncEnumerable<LlmStreamChunk> StreamAsync(LlmRequest request, string model, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var chat = _client.GetChatClient(model);
        var updates = chat.CompleteChatStreamingAsync(Messages(request.Messages), Options(request), cancellationToken);
        var b = new ResponseBuilder(request) { Model = model };
        var any = false;
        await using var e = updates.GetAsyncEnumerator(cancellationToken);
        while (true)
        {
            bool has;
            try
            {
                has = await e.MoveNextAsync().ConfigureAwait(false);
            }
            catch (Exception ex) when (Unwrap(ex) is { } le)
            {
                throw le;
            }
            if (!has) break;
            var u = e.Current;
            any = true;
            if (ErrorFromPatch(u) is { } streamError) throw streamError; // LLM-007: error event inside the stream
            if (!string.IsNullOrEmpty(u.Model)) b.Model = u.Model;
            b.SystemFingerprint = u.SystemFingerprint;
            if (u.Usage is { } usage) b.Usage = Usage(usage);
            if (u.FinishReason is { } f)
            {
                b.Finish = Map(f);
                b.RawFinish = f.ToString();
            }
            foreach (var t in u.ToolCallUpdates)
                b.AddToolCall(t.Index, t.ToolCallId, t.FunctionName, t.FunctionArgumentsUpdate?.ToString());
            var (text, inline) = b.AddTextSplit(string.Concat(u.ContentUpdate.Where(p => p.Kind == ChatMessageContentPartKind.Text).Select(p => p.Text)));
            var reasoning = ReasoningFromPatch(u);
            b.AddReasoning(reasoning);
            var r = (reasoning ?? "") + inline;
            if (text.Length > 0 || r.Length > 0)
                yield return new LlmStreamChunk { TextDelta = text.Length > 0 ? text : null, ReasoningDelta = r.Length > 0 ? r : null };
            if (u.FinishReason is not null)
                foreach (var last in b.FinishKnown()) yield return last;
        }
        if (!any) throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the stream carried no updates.");
        if (b.FlushTail() is { } tail) yield return tail;
        yield return new LlmStreamChunk { Completed = b.Build() };
    }

    // ------------------------------------------------------------------ embeddings, models, audio

    public async Task<EmbeddingResponse> EmbedAsync(IReadOnlyList<string> inputs, string model, int? dimensions, CancellationToken cancellationToken)
    {
        var client = _client.GetEmbeddingClient(model);
        var options = new EmbeddingGenerationOptions { Dimensions = dimensions };
        var result = await Call(() => client.GenerateEmbeddingsAsync(inputs, options, cancellationToken)).ConfigureAwait(false);
        var body = result.GetRawResponse().Content.ToString();
        if (ErrorClassifier.FromErrorIn200(body, Name) is { } error) throw error;
        var byIndex = result.Value.ToDictionary(v => v.Index, v => v.ToFloats().ToArray());
        for (var i = 0; i < inputs.Count; i++)
            if (!byIndex.ContainsKey(i))
                throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: no vector for input {i} of {inputs.Count}.");
        var vectors = Enumerable.Range(0, inputs.Count).Select(i => byIndex[i]).ToList();
        return new EmbeddingResponse(vectors, result.Value.Model ?? model, new LlmUsage(result.Value.Usage?.InputTokenCount, 0, result.Value.Usage?.TotalTokenCount));
    }

    public async Task<IReadOnlyList<LlmModelInfo>> ListModelsAsync(CancellationToken cancellationToken)
    {
        var result = await Call(() => _client.GetOpenAIModelClient().GetModelsAsync(cancellationToken)).ConfigureAwait(false);
        return result.Value.Select(m => new LlmModelInfo(m.Id, null, m.OwnedBy)).ToList();
    }

    public async Task<TranscriptionResponse> TranscribeAsync(TranscriptionRequest request, string model, CancellationToken cancellationToken)
    {
        var client = _client.GetAudioClient(model);
        var options = new AudioTranscriptionOptions
        {
            Language = request.Language,
            Prompt = request.Prompt,
            Temperature = request.Temperature,
            ResponseFormat = AudioTranscriptionFormat.Simple,
        };
        using var audio = new MemoryStream(request.Audio.ToArray());
        var result = await Call(() => client.TranscribeAudioAsync(audio, request.FileName, options, cancellationToken)).ConfigureAwait(false);
        return new TranscriptionResponse(result.Value.Text, result.Value.Language, result.Value.Duration);
    }

    // ------------------------------------------------------------------ helpers

    private static bool HasChoices(string body)
    {
        try
        {
            using var doc = JsonDocument.Parse(body);
            return doc.RootElement.TryGetProperty("choices", out var c) && c.ValueKind == JsonValueKind.Array && c.GetArrayLength() > 0;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private static string? ReasoningFromBody(string body)
    {
        try
        {
            using var doc = JsonDocument.Parse(body);
            if (!doc.RootElement.TryGetProperty("choices", out var c) || c.ValueKind != JsonValueKind.Array || c.GetArrayLength() == 0) return null;
            if (!c[0].TryGetProperty("message", out var m)) return null;
            foreach (var name in new[] { "reasoning_content", "reasoning" })
                if (m.TryGetProperty(name, out var r) && r.ValueKind == JsonValueKind.String) return r.GetString();
            return null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

#pragma warning disable SCME0001 // JsonPatch is experimental: it is the SDK's way to read fields it does not model.
    private static string? ReasoningFromPatch(StreamingChatCompletionUpdate u)
    {
        foreach (var path in new[] { "$.choices[0].delta.reasoning_content"u8.ToArray(), "$.choices[0].delta.reasoning"u8.ToArray() })
            if (u.Patch.TryGetValue(path, out string? s) && !string.IsNullOrEmpty(s)) return s;
        return null;
    }

    private LlmException? ErrorFromPatch(StreamingChatCompletionUpdate u)
    {
        if (!u.Patch.Contains("$.error"u8)) return null;
        var json = u.Patch.GetJson("$.error"u8);
        return ErrorClassifier.FromErrorIn200("{\"error\":" + json + "}", Name)
            ?? new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the stream carried an error event.");
    }
#pragma warning restore SCME0001

    private static LlmFinishReason Map(ChatFinishReason f) => f switch
    {
        ChatFinishReason.Stop => LlmFinishReason.Stop,
        ChatFinishReason.Length => LlmFinishReason.Length,
        ChatFinishReason.ToolCalls or ChatFinishReason.FunctionCall => LlmFinishReason.ToolCalls,
        ChatFinishReason.ContentFilter => LlmFinishReason.ContentFilter,
        _ => LlmFinishReason.Unknown,
    };

    private static LlmUsage? Usage(ChatTokenUsage? u) =>
        u is null ? null : new LlmUsage(u.InputTokenCount, u.OutputTokenCount, u.TotalTokenCount, u.OutputTokenDetails?.ReasoningTokenCount);

    /// <summary>Runs an SDK call and turns its exceptions into <see cref="LlmException"/>.</summary>
    private async Task<T> Call<T>(Func<Task<T>> call)
    {
        try
        {
            return await call().ConfigureAwait(false);
        }
        catch (Exception e) when (Unwrap(e) is { } le)
        {
            throw le;
        }
    }

    /// <summary>The LlmException behind an SDK exception, or null when it is something else (cancellation).</summary>
    private LlmException? Unwrap(Exception e)
    {
        for (var x = e; x is not null; x = x.InnerException)
            if (x is LlmException le) return le;
        if (e is OperationCanceledException) return null;
        if (e is ClientResultException cre)
        {
            var raw = cre.GetRawResponse();
            if (raw is not null)
                return ErrorClassifier.FromHttp(raw.Status, raw.Content?.ToString(), name => raw.Headers.TryGetValue(name, out var v) ? v : null, Name);
            return new LlmException(cre.Status == 0 ? LlmErrorKind.Unreachable : LlmErrorKind.Unknown, $"{Endpoint}: {cre.Message}", cre) { HttpStatus = cre.Status == 0 ? null : cre.Status };
        }
        if (e is HttpRequestException or IOException or UriFormatException)
            return ErrorClassifier.FromTransport(e, Name);
        // Anything else thrown while the SDK reads a 200 (index out of range on choices: [],
        // a JSON error, a null where it expected an object) means the answer was not what it should be.
        return new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the answer could not be read ({e.GetType().Name}: {e.Message}).", e);
    }

    private sealed class HeadersPolicy(IReadOnlyDictionary<string, string> headers) : PipelinePolicy
    {
        public override void Process(PipelineMessage message, IReadOnlyList<PipelinePolicy> pipeline, int currentIndex)
        {
            Add(message);
            ProcessNext(message, pipeline, currentIndex);
        }

        public override ValueTask ProcessAsync(PipelineMessage message, IReadOnlyList<PipelinePolicy> pipeline, int currentIndex)
        {
            Add(message);
            return ProcessNextAsync(message, pipeline, currentIndex);
        }

        private void Add(PipelineMessage message)
        {
            foreach (var (k, v) in headers) message.Request.Headers.Set(k, v);
        }
    }
}
