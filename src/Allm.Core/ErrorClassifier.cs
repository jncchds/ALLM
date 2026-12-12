using System.Globalization;
using System.Net;
using System.Text.Json;
using System.Text.RegularExpressions;
using Allm.Output;

namespace Allm;

/// <summary>
/// Turns a provider's HTTP status, headers and body into an <see cref="LlmException"/>.
/// One classifier for every provider, so a 429 means the same thing everywhere.
/// It reads the error shapes of OpenAI, OpenRouter, Gemini, Anthropic, Ollama and llama.cpp.
/// </summary>
public static partial class ErrorClassifier
{
    public const int MaxErrorBody = 2000;

    /// <summary>Classify a non-success response (or a 200 whose body is an error).</summary>
    public static LlmException FromHttp(int status, string? body, Func<string, string?>? header = null, string? provider = null)
    {
        var info = ReadErrorBody(body);
        var message = info.Message ?? (string.IsNullOrWhiteSpace(body) ? ReasonPhrase(status) : body);
        var retryAfter = ReadRetryAfter(header) ?? info.RetryDelay;
        var kind = Classify(status, info, message);
        LlmParam? param = kind == LlmErrorKind.ParamRejected ? DetectRejectedParam(info.Param, message) : null;
        if (kind == LlmErrorKind.ParamRejected && param is null) kind = LlmErrorKind.BadRequest;

        var capped = LlmException.Cap(message, LlmException.MaxProviderMessageLength);
        var text = $"{(provider is null ? "" : provider + ": ")}HTTP {status} {kind}: {capped}";
        return new LlmException(kind, text)
        {
            HttpStatus = status,
            ProviderMessage = capped,
            ProviderCode = info.Code,
            RetryAfter = retryAfter,
            RejectedParam = param,
            RequestId = header?.Invoke("x-request-id") ?? header?.Invoke("request-id"),
            ErrorBody = body is null ? null : LlmException.Cap(body, MaxErrorBody),
        };
    }

    /// <summary>
    /// Checks a 200 body for an error object (LLM-007). Returns null when the body is not an error.
    /// The status is taken from <c>error.code</c> when it is numeric (OpenRouter).
    /// </summary>
    public static LlmException? FromErrorIn200(string body, string? provider = null)
    {
        if (string.IsNullOrWhiteSpace(body)) return null;
        try
        {
            using var doc = JsonDocument.Parse(body);
            if (doc.RootElement.ValueKind != JsonValueKind.Object) return null;
            if (!doc.RootElement.TryGetProperty("error", out var err) || err.ValueKind is JsonValueKind.Null) return null;
            var status = 502;
            if (err.ValueKind == JsonValueKind.Object && err.TryGetProperty("code", out var c) && c.ValueKind == JsonValueKind.Number
                && c.TryGetInt32(out var n) && n is >= 400 and < 600) status = n;
            var ex = FromHttp(status, body, null, provider);
            if (status == 502)
            {
                // No usable status: the error is about the answer, not the request.
                return new LlmException(LlmErrorKind.BadResponse, ex.Message.Replace("HTTP 502 ServerError", "HTTP 200 with error body", StringComparison.Ordinal))
                {
                    HttpStatus = 200, ProviderMessage = ex.ProviderMessage, ProviderCode = ex.ProviderCode, ErrorBody = ex.ErrorBody,
                };
            }
            return ex;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    /// <summary>Maps a transport exception (no response) to an <see cref="LlmException"/>.</summary>
    public static LlmException FromTransport(Exception ex, string? provider = null)
    {
        var p = provider is null ? "" : provider + ": ";
        return ex switch
        {
            LlmException l => l,
            HttpRequestException h when h.StatusCode is { } s => FromHttp((int)s, h.Message, null, provider),
            HttpRequestException h => new LlmException(LlmErrorKind.Unreachable, $"{p}cannot reach the server: {h.Message}", h),
            IOException io => new LlmException(LlmErrorKind.Unreachable, $"{p}connection lost: {io.Message}", io),
            JsonException j => new LlmException(LlmErrorKind.BadResponse, $"{p}unreadable response: {j.Message}", j),
            UriFormatException u => new LlmException(LlmErrorKind.Configuration, $"{p}bad endpoint URL: {u.Message}", u),
            _ => new LlmException(LlmErrorKind.Unknown, $"{p}{ex.GetType().Name}: {ex.Message}", ex),
        };
    }

    private static LlmErrorKind Classify(int status, ErrorInfo info, string message)
    {
        var lower = (message + " " + info.Code + " " + info.Type).ToLowerInvariant();
        if (ContextLength.IsContextLengthError(lower)) return LlmErrorKind.ContextTooLong;

        switch (status)
        {
            case 401 or 403: return LlmErrorKind.Auth;
            case 402: return LlmErrorKind.QuotaExhausted;
            case 404: return LlmErrorKind.NotFound;
            case 408: return LlmErrorKind.Timeout;
            case 413: return LlmErrorKind.ContextTooLong;
            case 429:
                return IsPerDayQuota(lower, info) ? LlmErrorKind.QuotaExhausted
                    : lower.Contains("overloaded") || lower.Contains("high demand") ? LlmErrorKind.Busy
                    : LlmErrorKind.RateLimited;
            case 503 or 529: return LlmErrorKind.Busy;
            case 400 or 422:
                if (lower.Contains("credit balance") || lower.Contains("insufficient_quota") || lower.Contains("out of credits")) return LlmErrorKind.QuotaExhausted;
                if (lower.Contains("safety") || lower.Contains("content_filter") || lower.Contains("content policy")) return LlmErrorKind.Filtered;
                return DetectRejectedParam(info.Param, message) is not null ? LlmErrorKind.ParamRejected : LlmErrorKind.BadRequest;
            case >= 500:
                return lower.Contains("overloaded") || lower.Contains("high demand") || lower.Contains("unavailable")
                    ? LlmErrorKind.Busy : LlmErrorKind.ServerError;
            default:
                return status >= 400 ? LlmErrorKind.BadRequest : LlmErrorKind.Unknown;
        }
    }

    private static bool IsPerDayQuota(string lower, ErrorInfo info) =>
        info.PerDay
        || lower.Contains("insufficient_quota")
        || lower.Contains("per day") || lower.Contains("perday") || lower.Contains("per_day")
        || lower.Contains("daily limit") || lower.Contains("daily quota")
        || lower.Contains("billing") || lower.Contains("credit balance") || lower.Contains("out of credits");

    /// <summary>
    /// Which parameter a 400/422 refers to. Names the canonical parameter whatever the provider calls it:
    /// <c>reasoning_effort</c>, <c>reasoning</c>, <c>thinking</c>, <c>thinkingConfig</c> and <c>think</c> are all <see cref="LlmParam.ReasoningEffort"/>.
    /// </summary>
    public static LlmParam? DetectRejectedParam(string? param, string? message)
    {
        var text = ((param ?? "") + " " + (message ?? "")).ToLowerInvariant();
        bool Unsupported() => UnsupportedWords().IsMatch(text);

        if (param is { Length: > 0 } p && MapParamName(p) is { } direct) return direct;
        if (!Unsupported()) return null;
        foreach (var (pattern, value) in ParamPatterns)
            if (pattern.IsMatch(text)) return value;
        return null;
    }

    private static LlmParam? MapParamName(string name)
    {
        var n = name.ToLowerInvariant().Replace("_", "", StringComparison.Ordinal).Replace(".", "", StringComparison.Ordinal);
        if (n.Contains("reasoning") || n.Contains("thinking") || n == "think" || n.Contains("effort")) return LlmParam.ReasoningEffort;
        if (n.Contains("jsonschema") || n.Contains("responseschema")) return LlmParam.JsonSchema;
        if (n.Contains("responseformat") || n.Contains("responsemimetype") || n == "format") return LlmParam.JsonMode;
        if (n == "temperature") return LlmParam.Temperature;
        if (n is "topp") return LlmParam.TopP;
        if (n == "frequencypenalty") return LlmParam.FrequencyPenalty;
        if (n == "presencepenalty") return LlmParam.PresencePenalty;
        if (n is "stop" or "stopsequences") return LlmParam.Stop;
        if (n == "seed") return LlmParam.Seed;
        if (n is "toolchoice") return LlmParam.ToolChoice;
        return null;
    }

    private static readonly (Regex, LlmParam)[] ParamPatterns =
    [
        (new Regex(@"reasoning|thinking|\bthink\b|thinkingconfig|thinking_budget|thinkingbudget|\beffort\b", RegexOptions.Compiled), LlmParam.ReasoningEffort),
        (new Regex(@"json_schema|jsonschema|responsejsonschema|response_schema|responseschema|\bschema\b", RegexOptions.Compiled), LlmParam.JsonSchema),
        (new Regex(@"response_format|json_object|responsemimetype|json mode|\bformat\b", RegexOptions.Compiled), LlmParam.JsonMode),
        (new Regex(@"temperature", RegexOptions.Compiled), LlmParam.Temperature),
        (new Regex(@"top_p|topp|\btop-p\b", RegexOptions.Compiled), LlmParam.TopP),
        (new Regex(@"frequency_penalty|frequencypenalty", RegexOptions.Compiled), LlmParam.FrequencyPenalty),
        (new Regex(@"presence_penalty|presencepenalty", RegexOptions.Compiled), LlmParam.PresencePenalty),
        (new Regex(@"tool_choice|toolchoice", RegexOptions.Compiled), LlmParam.ToolChoice),
        (new Regex(@"\bseed\b", RegexOptions.Compiled), LlmParam.Seed),
        (new Regex(@"\bstop\b|stop_sequences|stopsequences", RegexOptions.Compiled), LlmParam.Stop),
    ];

    [GeneratedRegex(@"unsupported|not supported|does not support|doesn't support|unknown (field|parameter|name)|unrecognized|not allowed|not permitted|invalid (value|parameter|argument)|extra (inputs|fields) are not permitted|is not available|cannot be used|only the default|unexpected (field|keyword|parameter)|not enabled|is deprecated|isn't supported")]
    private static partial Regex UnsupportedWords();

    private sealed record ErrorInfo(string? Message, string? Code, string? Type, string? Param, bool PerDay, TimeSpan? RetryDelay);

    private static ErrorInfo ReadErrorBody(string? body)
    {
        if (string.IsNullOrWhiteSpace(body)) return new(null, null, null, null, false, null);
        try
        {
            using var doc = JsonDocument.Parse(body);
            var root = doc.RootElement;
            if (root.ValueKind == JsonValueKind.Array && root.GetArrayLength() > 0) root = root[0]; // Gemini sometimes wraps in []
            if (root.ValueKind != JsonValueKind.Object) return new(body, null, null, null, false, null);

            if (!root.TryGetProperty("error", out var err))
                return new(Str(root, "message") ?? FastApiDetail(root) ?? body, Str(root, "code"), Str(root, "type"), null, false, null);

            // Ollama and llama.cpp: {"error": "text"}
            if (err.ValueKind == JsonValueKind.String) return new(err.GetString(), null, null, null, false, null);
            if (err.ValueKind != JsonValueKind.Object) return new(body, null, null, null, false, null);

            var message = Str(err, "message");
            var code = Str(err, "code") ?? Str(err, "status");
            var type = Str(err, "type") ?? Str(err, "status");
            var param = Str(err, "param");
            var perDay = false;
            TimeSpan? delay = null;

            // OpenRouter puts the upstream error in metadata.raw
            if (err.TryGetProperty("metadata", out var meta) && meta.ValueKind == JsonValueKind.Object && Str(meta, "raw") is { } raw)
                message = $"{message} ({LlmException.Cap(raw, 300)})";

            // Gemini: details[] with QuotaFailure (quotaId ...PerDay...) and RetryInfo (retryDelay "21s")
            if (err.TryGetProperty("details", out var details) && details.ValueKind == JsonValueKind.Array)
            {
                foreach (var d in details.EnumerateArray())
                {
                    if (d.ValueKind != JsonValueKind.Object) continue;
                    var t = Str(d, "@type") ?? "";
                    if (t.EndsWith("QuotaFailure", StringComparison.Ordinal) && d.TryGetProperty("violations", out var vs) && vs.ValueKind == JsonValueKind.Array)
                        foreach (var v in vs.EnumerateArray())
                            if ((Str(v, "quotaId") ?? "").Contains("PerDay", StringComparison.OrdinalIgnoreCase)) perDay = true;
                    if (t.EndsWith("RetryInfo", StringComparison.Ordinal) && Str(d, "retryDelay") is { } rd) delay = ParseDuration(rd);
                    if (t.EndsWith("BadRequest", StringComparison.Ordinal) && d.TryGetProperty("fieldViolations", out var fv) && fv.ValueKind == JsonValueKind.Array)
                        foreach (var f in fv.EnumerateArray()) param ??= Str(f, "field");
                }
            }
            return new(message, code, type, param, perDay, delay);
        }
        catch (JsonException)
        {
            return new(body, null, null, null, false, null);
        }
    }

    /// <summary>
    /// FastAPI's <c>detail</c> (image servers): a string, a list of validation errors, an object
    /// with <c>message</c>, or an OpenAI <c>{"error":{"message"}}</c> envelope (Unsloth Studio).
    /// </summary>
    private static string? FastApiDetail(JsonElement root)
    {
        if (!root.TryGetProperty("detail", out var d)) return null;
        return d.ValueKind switch
        {
            JsonValueKind.String => d.GetString(),
            JsonValueKind.Object => Str(d, "message")
                ?? (d.TryGetProperty("error", out var e) && e.ValueKind == JsonValueKind.Object ? Str(e, "message") : null)
                ?? d.GetRawText(),
            JsonValueKind.Array => string.Join("; ", d.EnumerateArray().Select(x => Str(x, "msg") ?? x.GetRawText())),
            _ => null,
        };
    }

    private static string? Str(JsonElement e, string name) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v)
            ? v.ValueKind switch
            {
                JsonValueKind.String => v.GetString(),
                JsonValueKind.Number => v.GetRawText(),
                _ => null,
            }
            : null;

    /// <summary>Reads <c>retry-after-ms</c>, then <c>retry-after</c> (seconds or an HTTP date).</summary>
    public static TimeSpan? ReadRetryAfter(Func<string, string?>? header)
    {
        if (header is null) return null;
        if (header("retry-after-ms") is { } ms && double.TryParse(ms, NumberStyles.Float, CultureInfo.InvariantCulture, out var m) && m >= 0)
            return TimeSpan.FromMilliseconds(m);
        if (header("retry-after") is not { } ra) return null;
        if (double.TryParse(ra, NumberStyles.Float, CultureInfo.InvariantCulture, out var s) && s >= 0) return TimeSpan.FromSeconds(s);
        if (DateTimeOffset.TryParse(ra, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var when))
        {
            var d = when - DateTimeOffset.UtcNow;
            return d < TimeSpan.Zero ? TimeSpan.Zero : d;
        }
        return null;
    }

    /// <summary>Parses Google durations such as <c>21s</c> or <c>1.5s</c>.</summary>
    public static TimeSpan? ParseDuration(string s)
    {
        s = s.Trim();
        if (s.EndsWith("ms", StringComparison.Ordinal) && double.TryParse(s[..^2], NumberStyles.Float, CultureInfo.InvariantCulture, out var ms)) return TimeSpan.FromMilliseconds(ms);
        if (s.EndsWith('s') && double.TryParse(s[..^1], NumberStyles.Float, CultureInfo.InvariantCulture, out var sec)) return TimeSpan.FromSeconds(sec);
        return double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out var plain) ? TimeSpan.FromSeconds(plain) : null;
    }

    private static string ReasonPhrase(int status) =>
        Enum.IsDefined(typeof(HttpStatusCode), status) ? ((HttpStatusCode)status).ToString() : "error";
}
