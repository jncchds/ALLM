using System.Text.Json;
using System.Text.Json.Nodes;

namespace Allm.Testing;

/// <summary>Which wire format a request used. Chosen from the path.</summary>
public enum FakeDialect { OpenAi, Ollama, Gemini, Anthropic }

public enum FakeOperation { Chat, Embeddings, Models, Transcription, Other, Pull }

/// <summary>Provider behaviours the fake can reproduce. Several can be combined.</summary>
[Flags]
public enum FakeQuirk
{
    None = 0,
    /// <summary>HTTP 200 with <c>{"error":{...}}</c> as the body (LLM-007).</summary>
    ErrorIn200 = 1 << 0,
    /// <summary>HTTP 200 with <c>choices: []</c> / no candidates / empty content (LLM-007).</summary>
    EmptyChoices = 1 << 1,
    /// <summary><c>"tool_calls": []</c> next to the content (LLM-008).</summary>
    EmptyToolCallsBesideContent = 1 << 2,
    /// <summary>Tool calls written into the text as <c>&lt;|tool_call|&gt;call:name({...})&lt;|tool_call|&gt;</c> (LLM-009).</summary>
    ToolCallAsText = 1 << 3,
    /// <summary>Reasoning inline as <c>&lt;think&gt;...&lt;/think&gt;</c> before the text (LLM-015).</summary>
    ThinkInContent = 1 << 4,
    /// <summary>Reasoning then a lone <c>&lt;/think&gt;</c> (template opened the block, LLM-015).</summary>
    LoneCloseThink = 1 << 5,
    /// <summary>OpenAI-shaped: reasoning in <c>reasoning_content</c> (the default for OpenAI-shaped reasoning).</summary>
    ReasoningContentField = 1 << 6,
    /// <summary>OpenAI-shaped: reasoning in <c>reasoning</c> instead (OpenRouter, some vLLM builds).</summary>
    ReasoningField = 1 << 7,
    /// <summary>The text wrapped in a <c>```json</c> fence (LLM-013).</summary>
    FencedJson = 1 << 8,
    /// <summary>Prose before and after the text (LLM-013).</summary>
    ProseAroundJson = 1 << 9,
    /// <summary>Embedding <c>data[]</c> returned in reverse index order (LLM-016).</summary>
    ShuffledEmbeddings = 1 << 10,
    /// <summary>Tool call arguments that are not JSON (LLM-010).</summary>
    MalformedToolArguments = 1 << 11,
    /// <summary>No usage block in the answer.</summary>
    NoUsage = 1 << 12,
    /// <summary>Streams: an <c>{"error":...}</c> event in the middle of the stream.</summary>
    ErrorEventMidStream = 1 << 13,
    /// <summary>Fewer embedding vectors than inputs (LLM-016).</summary>
    MissingEmbedding = 1 << 14,
}

/// <summary>A tool call for the fake to return.</summary>
public sealed record FakeToolCall(string Name, string ArgumentsJson, string? Id = null);

/// <summary>The error a fake reply stands for. Rendered in the request's own dialect.</summary>
public enum FakeErrorKind
{
    /// <summary>429 per-day quota (Gemini QuotaFailure PerDay, OpenAI insufficient_quota, Anthropic credit balance as 400).</summary>
    QuotaPerDay,
    /// <summary>429 per-minute rate limit with Retry-After.</summary>
    RateLimited,
    /// <summary>503 busy / overloaded (529 on Anthropic).</summary>
    Busy,
    /// <summary>500 internal error.</summary>
    ServerError,
    /// <summary>400 context length exceeded.</summary>
    ContextTooLong,
    /// <summary>401 bad key.</summary>
    Unauthorized,
    /// <summary>404 unknown model.</summary>
    ModelNotFound,
    /// <summary>400 naming <see cref="FakeReply.RejectedParam"/>.</summary>
    ParamRejected,
    /// <summary>400 generic.</summary>
    BadRequest,
}

/// <summary>What the fake answers. Build one with the static helpers.</summary>
public sealed record FakeReply
{
    public string? Text { get; init; }
    public string? Reasoning { get; init; }
    public IReadOnlyList<FakeToolCall> ToolCalls { get; init; } = [];

    /// <summary>Finish: <c>stop</c>, <c>length</c>, <c>tool_calls</c> or <c>content_filter</c>. Null means stop, or tool_calls when there are calls.</summary>
    public string? Finish { get; init; }

    public int InputTokens { get; init; } = 11;
    public int OutputTokens { get; init; } = 7;
    public int? ReasoningTokens { get; init; }
    public string? Model { get; init; }

    /// <summary>OpenAI-shaped: <c>system_fingerprint</c>, on the answer or on every chunk of a stream. Null sends none.</summary>
    public string? SystemFingerprint { get; init; }

    public FakeQuirk Quirks { get; init; }

    public FakeErrorKind? Error { get; init; }
    public LlmParam? RejectedParam { get; init; }
    public string? ErrorMessage { get; init; }
    public TimeSpan? RetryAfter { get; init; }

    /// <summary>Overrides everything: this status and body exactly.</summary>
    public int? RawStatus { get; init; }
    public string? RawBody { get; init; }
    public IReadOnlyDictionary<string, string>? Headers { get; init; }

    public IReadOnlyList<float[]>? Embeddings { get; init; }
    public IReadOnlyList<string>? Models { get; init; }
    public string? Transcript { get; init; }

    /// <summary>Model download (Ollama <c>/api/pull</c>): the progress lines. Null means a short, ordinary download.</summary>
    public IReadOnlyList<LlmPullProgress>? PullSteps { get; init; }

    /// <summary>Model download: an <c>{"error":...}</c> line after <see cref="PullSteps"/>, in the 200 stream, instead of "success".</summary>
    public string? PullError { get; init; }

    /// <summary>Model download: the stream ends after <see cref="PullSteps"/> without "success".</summary>
    public bool PullCutOff { get; init; }

    /// <summary>Wait before the response headers (slow server).</summary>
    public TimeSpan HeaderDelay { get; init; }

    /// <summary>Streams: wait between chunks.</summary>
    public TimeSpan ChunkDelay { get; init; }

    /// <summary>Streams: characters per text chunk.</summary>
    public int ChunkSize { get; init; } = 4;

    /// <summary>Streams: after this many chunks, stop sending and never finish.</summary>
    public int? StallAfterChunks { get; init; }

    /// <summary>Streams: after this many chunks, drop the connection.</summary>
    public int? DropAfterChunks { get; init; }

    /// <summary>Gemini: a blocked prompt (<c>promptFeedback.blockReason</c>, no candidates).</summary>
    public bool Blocked { get; init; }

    public static FakeReply Ok(string text) => new() { Text = text };
    public static FakeReply WithReasoning(string text, string reasoning) => new() { Text = text, Reasoning = reasoning };
    public static FakeReply Calls(params FakeToolCall[] calls) => new() { ToolCalls = calls };
    public static FakeReply Truncated(string partialText) => new() { Text = partialText, Finish = "length" };
    public static FakeReply Fail(FakeErrorKind kind, TimeSpan? retryAfter = null) => new() { Error = kind, RetryAfter = retryAfter };
    public static FakeReply Reject(LlmParam param) => new() { Error = FakeErrorKind.ParamRejected, RejectedParam = param };
    public static FakeReply Raw(int status, string body) => new() { RawStatus = status, RawBody = body };

    /// <summary>A model download that reports <paramref name="steps"/> and then "success". Without steps: a short, ordinary download.</summary>
    public static FakeReply Pull(params LlmPullProgress[] steps) => new() { PullSteps = steps.Length > 0 ? steps : null };

    /// <summary>A model download that reports <paramref name="steps"/> and then Ollama's <paramref name="error"/>, with HTTP 200.</summary>
    public static FakeReply PullFails(string error, params LlmPullProgress[] steps) => new() { PullSteps = steps, PullError = error };

    /// <summary>A model download whose stream ends after <paramref name="steps"/> without "success".</summary>
    public static FakeReply PullEndsEarly(params LlmPullProgress[] steps) => new() { PullSteps = steps, PullCutOff = true };

    public static FakeReply Vectors(params float[][] vectors) => new() { Embeddings = vectors };
}

/// <summary>A request the fake received, with helpers to check what was sent.</summary>
public sealed record FakeRequest
{
    public required HttpMethod Method { get; init; }
    public required string Path { get; init; }
    public required string Query { get; init; }
    public required IReadOnlyDictionary<string, string> Headers { get; init; }
    public required string Body { get; init; }
    public JsonNode? Json { get; init; }
    public required FakeDialect Dialect { get; init; }
    public required FakeOperation Operation { get; init; }
    public bool Stream { get; init; }

    /// <summary>Multipart form fields (transcription).</summary>
    public IReadOnlyDictionary<string, string> Form { get; init; } = new Dictionary<string, string>();

    public string? Header(string name) => Headers.TryGetValue(name.ToLowerInvariant(), out var v) ? v : null;

    /// <summary>The model the request named.</summary>
    public string? Model => Dialect == FakeDialect.Gemini
        ? ExtractGeminiModel(Path)
        : Form.TryGetValue("model", out var fm) ? fm : Json?["model"]?.GetValue<string>();

    internal static string? ExtractGeminiModel(string path)
    {
        var i = path.IndexOf("/models/", StringComparison.Ordinal);
        if (i < 0) return null;
        var rest = path[(i + "/models/".Length)..];
        var colon = rest.IndexOf(':');
        return colon < 0 ? rest : rest[..colon];
    }

    /// <summary>The JSON node a canonical parameter is sent as in this dialect, or null when absent.</summary>
    public JsonNode? Param(LlmParam param) => FakeParams.Find(this, param);

    public bool Has(LlmParam param) => Param(param) is not null;

    /// <summary>A number parameter's value.</summary>
    public double? Number(LlmParam param) => Param(param) is JsonValue v && v.TryGetValue<double>(out var d) ? d : null;

    /// <summary>The messages / contents the request carried, as JSON.</summary>
    public JsonArray? Messages => Dialect switch
    {
        FakeDialect.Gemini => Json?["contents"] as JsonArray,
        _ => Json?["messages"] as JsonArray,
    };

    /// <summary>How many images the request carried, in any dialect.</summary>
    public int ImageCount
    {
        get
        {
            var body = Body;
            var n = 0;
            n += Count(body, "\"type\":\"image_url\""); // the part's type, not its "image_url" member too
            n += Count(body, "\"inlineData\"") + Count(body, "\"inline_data\"");
            n += Count(body, "\"type\":\"image\"");
            if (Dialect == FakeDialect.Ollama && Json?["messages"] is JsonArray msgs)
                n += msgs.Sum(m => (m?["images"] as JsonArray)?.Count ?? 0);
            return n;
        }
    }

    /// <summary>Tool names offered, in any dialect.</summary>
    public IReadOnlyList<string> ToolNames
    {
        get
        {
            var names = new List<string>();
            if (Json?["tools"] is not JsonArray tools) return names;
            foreach (var t in tools)
            {
                if (t?["function"]?["name"] is JsonValue fn) names.Add(fn.GetValue<string>());
                else if (t?["name"] is JsonValue n) names.Add(n.GetValue<string>());
                else if (t?["functionDeclarations"] is JsonArray decl)
                    names.AddRange(decl.Select(d => d!["name"]!.GetValue<string>()));
            }
            return names;
        }
    }

    private static int Count(string s, string needle)
    {
        var n = 0;
        var i = 0;
        var compact = s.Replace(" ", "", StringComparison.Ordinal);
        while ((i = compact.IndexOf(needle, i, StringComparison.Ordinal)) >= 0) { n++; i += needle.Length; }
        return n;
    }
}

/// <summary>Where each canonical parameter lives in each dialect.</summary>
internal static class FakeParams
{
    public static JsonNode? Find(FakeRequest r, LlmParam p)
    {
        var j = r.Json;
        if (j is null) return null;
        return r.Dialect switch
        {
            FakeDialect.OpenAi => p switch
            {
                LlmParam.ReasoningEffort => j["reasoning_effort"] ?? j["reasoning"],
                LlmParam.JsonSchema => j["response_format"]?["type"]?.GetValue<string>() == "json_schema" ? j["response_format"] : null,
                LlmParam.JsonMode => j["response_format"]?["type"]?.GetValue<string>() == "json_object" ? j["response_format"] : null,
                LlmParam.Temperature => j["temperature"],
                LlmParam.TopP => j["top_p"],
                LlmParam.FrequencyPenalty => j["frequency_penalty"],
                LlmParam.PresencePenalty => j["presence_penalty"],
                LlmParam.Stop => j["stop"],
                LlmParam.Seed => j["seed"],
                LlmParam.MaxTokens => j["max_completion_tokens"] ?? j["max_tokens"],
                LlmParam.ToolChoice => j["tool_choice"],
                LlmParam.Tools => j["tools"],
                _ => null,
            },
            FakeDialect.Ollama => p switch
            {
                LlmParam.ReasoningEffort => j["think"],
                LlmParam.JsonSchema => j["format"] is JsonObject ? j["format"] : null,
                LlmParam.JsonMode => j["format"] is JsonValue ? j["format"] : null,
                LlmParam.Temperature => j["options"]?["temperature"],
                LlmParam.TopP => j["options"]?["top_p"],
                LlmParam.FrequencyPenalty => j["options"]?["frequency_penalty"],
                LlmParam.PresencePenalty => j["options"]?["presence_penalty"],
                LlmParam.Stop => j["options"]?["stop"],
                LlmParam.Seed => j["options"]?["seed"],
                LlmParam.MaxTokens => j["options"]?["num_predict"],
                LlmParam.Tools => j["tools"],
                _ => null,
            },
            FakeDialect.Gemini => (j["generationConfig"] ?? j["generation_config"]) is not { } g
                ? p switch { LlmParam.Tools => j["tools"], LlmParam.ToolChoice => j["toolConfig"], _ => null }
                : p switch
                {
                    LlmParam.ReasoningEffort => g["thinkingConfig"] ?? g["thinking_config"],
                    LlmParam.JsonSchema => g["responseJsonSchema"] ?? g["responseSchema"] ?? g["response_json_schema"],
                    LlmParam.JsonMode => (g["responseMimeType"] ?? g["response_mime_type"])?.GetValue<string>() == "application/json" && g["responseJsonSchema"] is null && g["responseSchema"] is null ? g["responseMimeType"] ?? g["response_mime_type"] : null,
                    LlmParam.Temperature => g["temperature"],
                    LlmParam.TopP => g["topP"] ?? g["top_p"],
                    LlmParam.FrequencyPenalty => g["frequencyPenalty"] ?? g["frequency_penalty"],
                    LlmParam.PresencePenalty => g["presencePenalty"] ?? g["presence_penalty"],
                    LlmParam.Stop => g["stopSequences"] ?? g["stop_sequences"],
                    LlmParam.Seed => g["seed"],
                    LlmParam.MaxTokens => g["maxOutputTokens"] ?? g["max_output_tokens"],
                    LlmParam.Tools => j["tools"],
                    LlmParam.ToolChoice => j["toolConfig"] ?? j["tool_config"],
                    _ => null,
                },
            FakeDialect.Anthropic => p switch
            {
                LlmParam.ReasoningEffort => j["thinking"] ?? j["output_config"]?["effort"],
                LlmParam.JsonSchema => j["output_config"]?["format"],
                LlmParam.Temperature => j["temperature"],
                LlmParam.TopP => j["top_p"],
                LlmParam.Stop => j["stop_sequences"],
                LlmParam.MaxTokens => j["max_tokens"],
                LlmParam.ToolChoice => j["tool_choice"],
                LlmParam.Tools => j["tools"],
                _ => null,
            },
            _ => null,
        };
    }

    /// <summary>The name the dialect uses for a parameter, for error messages.</summary>
    public static string WireName(FakeDialect d, LlmParam p) => (d, p) switch
    {
        (FakeDialect.OpenAi, LlmParam.ReasoningEffort) => "reasoning_effort",
        (FakeDialect.OpenAi, LlmParam.JsonSchema) => "response_format.json_schema",
        (FakeDialect.OpenAi, LlmParam.JsonMode) => "response_format",
        (FakeDialect.Ollama, LlmParam.ReasoningEffort) => "think",
        (FakeDialect.Ollama, LlmParam.JsonSchema or LlmParam.JsonMode) => "format",
        (FakeDialect.Gemini, LlmParam.ReasoningEffort) => "thinkingConfig",
        (FakeDialect.Gemini, LlmParam.JsonSchema) => "responseJsonSchema",
        (FakeDialect.Gemini, LlmParam.JsonMode) => "responseMimeType",
        (FakeDialect.Gemini, LlmParam.TopP) => "topP",
        (FakeDialect.Anthropic, LlmParam.ReasoningEffort) => "thinking",
        (FakeDialect.Anthropic, LlmParam.JsonSchema) => "output_config.format",
        (FakeDialect.Anthropic, LlmParam.Stop) => "stop_sequences",
        (_, LlmParam.Temperature) => "temperature",
        (_, LlmParam.TopP) => "top_p",
        (_, LlmParam.FrequencyPenalty) => "frequency_penalty",
        (_, LlmParam.PresencePenalty) => "presence_penalty",
        (_, LlmParam.Stop) => "stop",
        (_, LlmParam.Seed) => "seed",
        (_, LlmParam.ToolChoice) => "tool_choice",
        (_, LlmParam.MaxTokens) => "max_tokens",
        _ => p.ToString(),
    };

    public static JsonElement ToElement(JsonNode node) => JsonDocument.Parse(node.ToJsonString()).RootElement.Clone();
}
