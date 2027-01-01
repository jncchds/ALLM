using System.Text.Json;
using System.Text.Json.Nodes;

namespace Allm;

/// <summary>The wire API an endpoint speaks.</summary>
public enum LlmProviderKind
{
    /// <summary>Any OpenAI-shaped <c>/v1</c> server: LM Studio, llama.cpp, vLLM, LiteLLM, Ollama's <c>/v1</c>.</summary>
    OpenAiCompatible,
    /// <summary>api.openai.com through the official OpenAI SDK.</summary>
    OpenAi,
    /// <summary>OpenRouter: OpenAI-shaped, plus model fallbacks, <c>reasoning{}</c> and attribution headers.</summary>
    OpenRouter,
    /// <summary>Ollama's native <c>/api</c> through OllamaSharp.</summary>
    Ollama,
    /// <summary>Google Gemini's native <c>generateContent</c> API through Google.GenAI.</summary>
    Gemini,
    /// <summary>Google Gemini's OpenAI-compatible layer (<c>/v1beta/openai</c>).</summary>
    GeminiOpenAi,
    /// <summary>Anthropic's Messages API through the official Anthropic SDK.</summary>
    Anthropic,
}

/// <summary>
/// One configured model endpoint. Projects keep one per role (generation, utility, embedding,
/// vision, transcription). The API key is passed in by the project; Allm never stores it.
/// </summary>
public sealed record LlmEndpoint
{
    public required LlmProviderKind Kind { get; init; }

    /// <summary>Base URL. Null means the provider's public default (or localhost for local runtimes).</summary>
    public Uri? BaseUrl { get; init; }

    /// <summary>Key from the project's own settings. Blank means no auth header is sent.</summary>
    public string? ApiKey { get; init; }

    /// <summary>Default model for requests that do not name one.</summary>
    public string? Model { get; init; }

    /// <summary>
    /// Non-streamed calls: the whole call. Streamed calls: the wait for the first chunk.
    /// Null means 5 minutes. <c>HttpClient.Timeout</c> is never used for this (LLM-001).
    /// </summary>
    public TimeSpan? Timeout { get; init; }

    /// <summary>Streams: the longest gap between two chunks. Null means the same as <see cref="Timeout"/>.</summary>
    public TimeSpan? IdleTimeout { get; init; }

    /// <summary>Retries of busy (503, 529, overloaded) and server errors. Rate-limit retries have their own budget.</summary>
    public int MaxRetries { get; init; } = 2;

    /// <summary>Retries of per-minute rate limits (429 that is not a spent quota). Separate from <see cref="MaxRetries"/> (LLM-005).</summary>
    public int MaxRateLimitRetries { get; init; } = 2;

    /// <summary>
    /// Whether a timeout is retried like a busy server. False fails on the first one: on a slow local
    /// model each retry sends the whole prompt again and waits the full <see cref="Timeout"/> again.
    /// Busy, server errors, unreachable and rate limits are retried either way.
    /// </summary>
    public bool RetryTimeouts { get; init; } = true;

    public TimeSpan RetryBaseDelay { get; init; } = TimeSpan.FromSeconds(1);

    /// <summary>A <c>Retry-After</c> longer than this is not waited for: the call fails with the error instead.</summary>
    public TimeSpan MaxRetryAfter { get; init; } = TimeSpan.FromSeconds(60);

    /// <summary>Extra headers on every request (for example OpenRouter's <c>HTTP-Referer</c>).</summary>
    public IReadOnlyDictionary<string, string>? Headers { get; init; }

    /// <summary>
    /// When true the recorder receives request and response bodies, in Allm's form and as sent on
    /// the wire (images replaced by a marker).
    /// Off by default (D9).
    /// </summary>
    public bool RecordBodies { get; init; }

    /// <summary>OpenRouter: models tried in order after <see cref="Model"/> (sent as <c>models[]</c>).</summary>
    public IReadOnlyList<string>? FallbackModels { get; init; }

    /// <summary>OpenRouter: the app name sent as <c>X-Title</c>.</summary>
    public string? AppTitle { get; init; }

    /// <summary>OpenRouter: the site sent as <c>HTTP-Referer</c>.</summary>
    public string? AppUrl { get; init; }

    /// <summary>Anthropic requires <c>max_tokens</c>; this is sent when the request has none.</summary>
    public int DefaultMaxTokens { get; init; } = 16000;

    /// <summary>A short name for logs and records. Defaults to the kind and host.</summary>
    public string? Name { get; init; }

    public TimeSpan EffectiveTimeout => Timeout is { } t && t > TimeSpan.Zero ? t : TimeSpan.FromMinutes(5);

    public TimeSpan EffectiveIdleTimeout => IdleTimeout is { } t && t > TimeSpan.Zero ? t : EffectiveTimeout;

    public override string ToString() => Name ?? $"{Kind}:{BaseUrl?.Host ?? "default"}";
}

public enum LlmRole { System, User, Assistant, Tool }

/// <summary>An image attached to a message.</summary>
public sealed record LlmImage
{
    /// <summary>Raw bytes. Sent as base64 (data URL on OpenAI-shaped APIs).</summary>
    public ReadOnlyMemory<byte> Data { get; init; }

    /// <summary>For example <c>image/jpeg</c>. Detected from the bytes when null.</summary>
    public string? MediaType { get; init; }

    /// <summary>A remote URL instead of bytes, where the provider accepts one.</summary>
    public Uri? Url { get; init; }

    /// <summary>OpenAI detail hint: <c>low</c>, <c>high</c> or <c>auto</c>.</summary>
    public string? Detail { get; init; }

    public static LlmImage FromBytes(ReadOnlyMemory<byte> data, string? mediaType = null) =>
        new() { Data = data, MediaType = mediaType ?? ImageMediaType.Detect(data.Span) };

    public static LlmImage FromUrl(Uri url) => new() { Url = url };

    public string ResolvedMediaType => MediaType ?? ImageMediaType.Detect(Data.Span);

    public string ToDataUrl() => $"data:{ResolvedMediaType};base64,{Convert.ToBase64String(Data.Span)}";
}

/// <summary>Detects an image type from its first bytes.</summary>
public static class ImageMediaType
{
    public static string Detect(ReadOnlySpan<byte> b)
    {
        if (b.Length >= 3 && b[0] == 0xFF && b[1] == 0xD8 && b[2] == 0xFF) return "image/jpeg";
        if (b.Length >= 8 && b[0] == 0x89 && b[1] == 0x50 && b[2] == 0x4E && b[3] == 0x47) return "image/png";
        if (b.Length >= 6 && b[0] == 'G' && b[1] == 'I' && b[2] == 'F') return "image/gif";
        if (b.Length >= 12 && b[0] == 'R' && b[1] == 'I' && b[2] == 'F' && b[3] == 'F' && b[8] == 'W' && b[9] == 'E' && b[10] == 'B' && b[11] == 'P') return "image/webp";
        return "image/jpeg";
    }
}

/// <summary>A tool call the model asked for.</summary>
public sealed record LlmToolCall
{
    public required string Id { get; init; }
    public required string Name { get; init; }

    /// <summary>The arguments exactly as the model wrote them.</summary>
    public required string ArgumentsJson { get; init; }

    /// <summary>Parsed arguments, or null when <see cref="ArgumentsJson"/> is not valid JSON (LLM-010).</summary>
    public JsonElement? Arguments
    {
        get
        {
            if (string.IsNullOrWhiteSpace(ArgumentsJson)) return JsonDocument.Parse("{}").RootElement.Clone();
            try { return JsonDocument.Parse(ArgumentsJson).RootElement.Clone(); }
            catch (JsonException) { return null; }
        }
    }

    /// <summary>True when the call was recovered from text content rather than the provider's tool-call field (LLM-009).</summary>
    public bool Salvaged { get; init; }

    /// <summary>
    /// Gemini's <c>thoughtSignature</c> (base64). Gemini 3 refuses a tool result when the call it
    /// answers comes back without it, so echo the call unchanged.
    /// </summary>
    public string? Signature { get; init; }
}

/// <summary>A reasoning block that must go back to the provider unchanged in a tool loop (Anthropic thinking signatures).</summary>
public sealed record LlmReasoningBlock(string? Text, string? Signature, string? RedactedData);

/// <summary>One message of a conversation.</summary>
public sealed record LlmMessage
{
    public required LlmRole Role { get; init; }
    public string? Text { get; init; }
    public IReadOnlyList<LlmImage>? Images { get; init; }

    /// <summary>Assistant messages: the tool calls it made. Echo them back unchanged.</summary>
    public IReadOnlyList<LlmToolCall>? ToolCalls { get; init; }

    /// <summary>Tool messages: the id of the call this answers.</summary>
    public string? ToolCallId { get; init; }

    /// <summary>Tool messages: the name of the tool (Gemini and Ollama need it).</summary>
    public string? ToolName { get; init; }

    /// <summary>Tool messages: the result is an error (Anthropic <c>is_error</c>).</summary>
    public bool IsError { get; init; }

    /// <summary>Assistant messages: provider reasoning blocks to send back (see <see cref="LlmReasoningBlock"/>).</summary>
    public IReadOnlyList<LlmReasoningBlock>? ReasoningBlocks { get; init; }

    public static LlmMessage System(string text) => new() { Role = LlmRole.System, Text = text };

    public static LlmMessage User(string text, params LlmImage[] images) =>
        new() { Role = LlmRole.User, Text = text, Images = images.Length == 0 ? null : images };

    public static LlmMessage Assistant(string? text, IReadOnlyList<LlmToolCall>? toolCalls = null) =>
        new() { Role = LlmRole.Assistant, Text = text, ToolCalls = toolCalls is { Count: > 0 } ? toolCalls : null };

    public static LlmMessage ToolResult(string toolCallId, string toolName, string content, bool isError = false) =>
        new() { Role = LlmRole.Tool, ToolCallId = toolCallId, ToolName = toolName, Text = content, IsError = isError };
}

/// <summary>A tool the model may call. <see cref="Parameters"/> is a JSON Schema object.</summary>
public sealed record LlmToolDefinition(string Name, string Description, JsonElement Parameters)
{
    public static LlmToolDefinition Create(string name, string description, string parametersSchemaJson) =>
        new(name, description, JsonDocument.Parse(parametersSchemaJson).RootElement.Clone());
}

public enum LlmToolChoiceKind { Auto, None, Required, Named }

public sealed record LlmToolChoice(LlmToolChoiceKind Kind, string? Name = null)
{
    public static readonly LlmToolChoice Auto = new(LlmToolChoiceKind.Auto);
    public static readonly LlmToolChoice None = new(LlmToolChoiceKind.None);
    public static readonly LlmToolChoice Required = new(LlmToolChoiceKind.Required);
    public static LlmToolChoice Named(string name) => new(LlmToolChoiceKind.Named, name);
}

/// <summary>Reasoning (thinking) level. Null on the request means the model's default.</summary>
public enum ReasoningEffort { None, Low, Medium, High }

public enum LlmOutputKind { Text, JsonObject, JsonSchema }

/// <summary>
/// What the answer must look like. <see cref="Text"/> never sends a response format.
/// JSON modes are mapped per provider; the answer should still go through <c>JsonExtract</c>
/// and validation (LLM-013).
/// </summary>
public sealed record LlmOutputFormat
{
    public LlmOutputKind Kind { get; init; }
    public string? SchemaName { get; init; }
    public JsonElement? Schema { get; init; }
    public bool Strict { get; init; } = true;

    public static readonly LlmOutputFormat Text = new() { Kind = LlmOutputKind.Text };
    public static readonly LlmOutputFormat JsonObject = new() { Kind = LlmOutputKind.JsonObject };

    public static LlmOutputFormat JsonSchema(string name, JsonElement schema, bool strict = true) =>
        new() { Kind = LlmOutputKind.JsonSchema, SchemaName = name, Schema = schema, Strict = strict };

    public static LlmOutputFormat JsonSchema(string name, string schemaJson, bool strict = true) =>
        JsonSchema(name, JsonDocument.Parse(schemaJson).RootElement.Clone(), strict);
}

/// <summary>A chat request. Every set parameter is sent by every provider that supports it (LLM-020).</summary>
public sealed record LlmRequest
{
    public required IReadOnlyList<LlmMessage> Messages { get; init; }

    /// <summary>Overrides <see cref="LlmEndpoint.Model"/>.</summary>
    public string? Model { get; init; }

    public float? Temperature { get; init; }
    public float? TopP { get; init; }
    public float? FrequencyPenalty { get; init; }
    public float? PresencePenalty { get; init; }
    public int? MaxTokens { get; init; }
    public IReadOnlyList<string>? Stop { get; init; }
    public int? Seed { get; init; }
    public ReasoningEffort? ReasoningEffort { get; init; }

    /// <summary>
    /// Ask for the model's reasoning text where the provider sends it only on request (Gemini's thought
    /// summaries). On by default; it doesn't change how much the model thinks. Other providers send
    /// what they have either way.
    /// </summary>
    public bool IncludeReasoning { get; init; } = true;
    public LlmOutputFormat Output { get; init; } = LlmOutputFormat.Text;
    public IReadOnlyList<LlmToolDefinition>? Tools { get; init; }
    public LlmToolChoice? ToolChoice { get; init; }

    /// <summary>What the call is for (for counters and records), for example <c>scene</c> or <c>summary</c>.</summary>
    public string? Purpose { get; init; }

    /// <summary>OpenAI-shaped raw providers only: extra top-level body fields, merged last.</summary>
    public JsonObject? ExtraBody { get; init; }

    /// <summary>Overrides <see cref="LlmEndpoint.RecordBodies"/> for this call.</summary>
    public bool? RecordBodies { get; init; }

    public static LlmRequest From(string? system, string user) => new()
    {
        Messages = system is null
            ? [LlmMessage.User(user)]
            : [LlmMessage.System(system), LlmMessage.User(user)],
    };
}

public enum LlmFinishReason { Unknown, Stop, Length, ToolCalls, ContentFilter, Refusal }

/// <summary>Token counts. <see cref="Estimated"/> is true when the provider sent none and Allm estimated them.</summary>
public sealed record LlmUsage(int? InputTokens, int? OutputTokens, int? TotalTokens = null, int? ReasoningTokens = null, bool Estimated = false)
{
    public int? Total => TotalTokens ?? (InputTokens is null && OutputTokens is null ? null : (InputTokens ?? 0) + (OutputTokens ?? 0));
}

/// <summary>A complete answer.</summary>
public sealed record LlmResponse
{
    /// <summary>The visible answer, with inline think blocks removed (LLM-015). Never null; may be empty.</summary>
    public string Text { get; init; } = "";

    /// <summary>Reasoning from any channel (<c>reasoning_content</c>, <c>reasoning</c>, Ollama <c>thinking</c>, Gemini thought parts, Anthropic thinking, inline think tags).</summary>
    public string? Reasoning { get; init; }

    public IReadOnlyList<LlmToolCall> ToolCalls { get; init; } = [];
    public LlmFinishReason FinishReason { get; init; }

    /// <summary>The provider's own finish reason string.</summary>
    public string? RawFinishReason { get; init; }

    public LlmUsage? Usage { get; init; }

    /// <summary>The model that answered (OpenRouter fallbacks may differ from the one asked for).</summary>
    public string? Model { get; init; }

    /// <summary>
    /// OpenAI-shaped APIs: the <c>system_fingerprint</c> the provider sent, which names the backend build that
    /// answered. Null when it sent none, as the other APIs never do.
    /// </summary>
    public string? SystemFingerprint { get; init; }

    public int? HttpStatus { get; init; }

    /// <summary>Things Allm changed or noticed, for example "reasoning_effort dropped: rejected by the server".</summary>
    public IReadOnlyList<string> Notes { get; init; } = [];

    public IReadOnlyList<LlmReasoningBlock>? ReasoningBlocks { get; init; }

    /// <summary>True when the answer was cut by the token cap (LLM-006). Check before parsing.</summary>
    public bool IsTruncated => FinishReason == LlmFinishReason.Length;

    /// <summary>The assistant message to append to the conversation (tool calls and reasoning blocks included).</summary>
    public LlmMessage ToAssistantMessage() => new()
    {
        Role = LlmRole.Assistant,
        Text = Text,
        ToolCalls = ToolCalls.Count > 0 ? ToolCalls : null,
        ReasoningBlocks = ReasoningBlocks,
    };
}

/// <summary>One piece of a streamed answer. The last chunk has <see cref="Completed"/> set.</summary>
public sealed record LlmStreamChunk
{
    public string? TextDelta { get; init; }
    public string? ReasoningDelta { get; init; }

    /// <summary>
    /// Set on a chunk of its own, without deltas, as soon as the provider says the model has finished: after the
    /// last delta and before <see cref="Completed"/>, which may still wait for usage. The same value as
    /// <see cref="LlmResponse.FinishReason"/>; <see cref="LlmFinishReason.Unknown"/> means finished for a reason
    /// Allm doesn't know, null means this chunk says nothing about it. Should a server go on writing after its
    /// finish reason, more deltas follow, and another finish chunk if it names a reason again.
    /// </summary>
    public LlmFinishReason? FinishReason { get; init; }

    /// <summary>The provider's own word for <see cref="FinishReason"/>, on the same chunk. Null when it gave none.</summary>
    public string? RawFinishReason { get; init; }

    /// <summary>The whole answer, aggregated, on the final chunk only.</summary>
    public LlmResponse? Completed { get; init; }
}

/// <summary>Whether texts are search queries or stored documents (selects nomic/e5 prefixes, LLM-016).</summary>
public enum EmbeddingRole { Document, Query }

public sealed record EmbeddingRequest
{
    public required IReadOnlyList<string> Inputs { get; init; }
    public string? Model { get; init; }
    public EmbeddingRole Role { get; init; } = EmbeddingRole.Document;

    /// <summary>Add the model family's task prefix (<c>search_query: </c>, <c>query: </c>...). On by default.</summary>
    public bool ApplyTaskPrefix { get; init; } = true;

    public int? Dimensions { get; init; }

    /// <summary>Inputs per HTTP call. Larger lists are split and the results joined in order.</summary>
    public int BatchSize { get; init; } = 64;

    public string? Purpose { get; init; }
}

public sealed record EmbeddingResponse(IReadOnlyList<float[]> Vectors, string Model, LlmUsage? Usage);

public sealed record LlmModelInfo(string Id, string? DisplayName = null, string? OwnedBy = null, int? ContextLength = null)
{
    /// <summary>The model's size on disk in bytes, where the server says (Ollama).</summary>
    public long? SizeBytes { get; init; }
}

public sealed record TranscriptionRequest
{
    public required ReadOnlyMemory<byte> Audio { get; init; }

    /// <summary>File name with the real extension, so the server can tell the format.</summary>
    public required string FileName { get; init; }

    public string? Model { get; init; }
    public string? Language { get; init; }
    public string? Prompt { get; init; }
    public float? Temperature { get; init; }
    public string? Purpose { get; init; }
}

public sealed record TranscriptionResponse(string Text, string? Language, TimeSpan? Duration);
