using System.Text.Json;
using Xunit;

namespace Allm.Core.Tests;

public class ErrorClassifierTests
{
    private static Func<string, string?> Headers(params (string, string)[] h) =>
        name => h.FirstOrDefault(x => string.Equals(x.Item1, name, StringComparison.OrdinalIgnoreCase)).Item2;

    [Fact]
    public void Gemini_per_day_quota_is_exhausted_not_rate_limited()
    {
        const string body = """
        {"error":{"code":429,"message":"You exceeded your current quota","status":"RESOURCE_EXHAUSTED","details":[
          {"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
          {"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"21s"}]}}
        """;
        var e = ErrorClassifier.FromHttp(429, body);
        Assert.Equal(LlmErrorKind.QuotaExhausted, e.Kind);
        Assert.Equal(TimeSpan.FromSeconds(21), e.RetryAfter);
        Assert.False(e.IsTransient);
    }

    [Fact]
    public void Gemini_per_minute_is_rate_limited()
    {
        const string body = """
        {"error":{"code":429,"message":"Resource has been exhausted","status":"RESOURCE_EXHAUSTED","details":[
          {"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]}]}}
        """;
        Assert.Equal(LlmErrorKind.RateLimited, ErrorClassifier.FromHttp(429, body).Kind);
    }

    [Theory]
    [InlineData(429, "{\"error\":{\"message\":\"You exceeded your current quota\",\"type\":\"insufficient_quota\",\"code\":\"insufficient_quota\"}}", LlmErrorKind.QuotaExhausted)]
    [InlineData(429, "{\"error\":{\"message\":\"Rate limit reached\",\"type\":\"requests\",\"code\":\"rate_limit_exceeded\"}}", LlmErrorKind.RateLimited)]
    [InlineData(402, "{\"error\":{\"message\":\"Insufficient credits\",\"code\":402}}", LlmErrorKind.QuotaExhausted)]
    [InlineData(529, "{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}", LlmErrorKind.Busy)]
    [InlineData(503, "{\"error\":\"server busy, please try again.\"}", LlmErrorKind.Busy)]
    [InlineData(500, "{\"error\":\"bad allocation\"}", LlmErrorKind.ServerError)]
    [InlineData(401, "{\"error\":{\"message\":\"Incorrect API key provided\"}}", LlmErrorKind.Auth)]
    [InlineData(404, "{\"error\":{\"message\":\"The model `x` does not exist\"}}", LlmErrorKind.NotFound)]
    [InlineData(400, "{\"error\":{\"message\":\"This model's maximum context length is 8192 tokens\",\"code\":\"context_length_exceeded\"}}", LlmErrorKind.ContextTooLong)]
    [InlineData(400, "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Your credit balance is too low to access the Anthropic API.\"}}", LlmErrorKind.QuotaExhausted)]
    [InlineData(400, "{\"error\":{\"message\":\"messages: field required\"}}", LlmErrorKind.BadRequest)]
    [InlineData(408, "", LlmErrorKind.Timeout)]
    public void Kinds(int status, string body, LlmErrorKind kind) => Assert.Equal(kind, ErrorClassifier.FromHttp(status, body).Kind);

    [Theory]
    [InlineData("{\"error\":{\"message\":\"Unsupported parameter: 'reasoning_effort' is not supported with this model.\",\"param\":\"reasoning_effort\"}}", LlmParam.ReasoningEffort)]
    [InlineData("{\"error\":{\"message\":\"Unsupported value: 'temperature' does not support 0.1 with this model. Only the default (1) value is supported.\",\"param\":\"temperature\"}}", LlmParam.Temperature)]
    [InlineData("{\"error\":{\"message\":\"Invalid JSON payload received. Unknown name \\\"thinkingConfig\\\": Cannot find field.\",\"status\":\"INVALID_ARGUMENT\"}}", LlmParam.ReasoningEffort)]
    [InlineData("{\"error\":{\"message\":\"Thinking is not enabled for models/gemma-3-27b-it\"}}", LlmParam.ReasoningEffort)]
    [InlineData("{\"error\":\"\\\"qwen3\\\" does not support thinking\"}", LlmParam.ReasoningEffort)]
    [InlineData("{\"error\":{\"message\":\"response_format json_schema is not supported by this server\"}}", LlmParam.JsonSchema)]
    [InlineData("{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"temperature: this parameter is not supported for this model.\"}}", LlmParam.Temperature)]
    [InlineData("{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"tool_choice: type \\\"any\\\" is not supported for this model.\"}}", LlmParam.ToolChoice)]
    public void Rejected_params(string body, LlmParam param)
    {
        var e = ErrorClassifier.FromHttp(400, body);
        Assert.Equal(LlmErrorKind.ParamRejected, e.Kind);
        Assert.Equal(param, e.RejectedParam);
    }

    [Fact]
    public void Retry_after_header_seconds_and_ms()
    {
        Assert.Equal(TimeSpan.FromSeconds(7), ErrorClassifier.FromHttp(429, "{}", Headers(("retry-after", "7"))).RetryAfter);
        Assert.Equal(TimeSpan.FromMilliseconds(1500), ErrorClassifier.FromHttp(429, "{}", Headers(("retry-after-ms", "1500"), ("retry-after", "7"))).RetryAfter);
    }

    [Fact]
    public void Error_in_200_with_and_without_code()
    {
        var withCode = ErrorClassifier.FromErrorIn200("{\"error\":{\"message\":\"Rate limited upstream\",\"code\":429}}");
        Assert.Equal(LlmErrorKind.RateLimited, withCode!.Kind);
        var noCode = ErrorClassifier.FromErrorIn200("{\"error\":{\"message\":\"Provider returned error\"}}");
        Assert.Equal(LlmErrorKind.BadResponse, noCode!.Kind);
        Assert.Equal(200, noCode.HttpStatus);
        Assert.Null(ErrorClassifier.FromErrorIn200("{\"choices\":[]}"));
        Assert.Null(ErrorClassifier.FromErrorIn200("{\"error\":null,\"choices\":[]}"));
    }

    [Fact]
    public void Message_is_capped_and_body_kept_separately()
    {
        var longText = new string('x', 5000);
        var e = ErrorClassifier.FromHttp(400, JsonSerializer.Serialize(new { error = new { message = longText } }));
        Assert.True(e.ProviderMessage!.Length <= LlmException.MaxProviderMessageLength + 1);
        Assert.True(e.Message.Length < 700);
        Assert.True(e.ErrorBody!.Length <= ErrorClassifier.MaxErrorBody + 1);
    }

    [Fact]
    public void Transport_errors()
    {
        Assert.Equal(LlmErrorKind.Unreachable, ErrorClassifier.FromTransport(new HttpRequestException("Connection refused")).Kind);
        Assert.Equal(LlmErrorKind.Configuration, ErrorClassifier.FromTransport(new UriFormatException("bad")).Kind);
        Assert.Equal(LlmErrorKind.BadResponse, ErrorClassifier.FromTransport(new JsonException("x")).Kind);
    }
}

public class KnownIssueCatalogueTests
{
    [Fact]
    public void Code_list_and_json_catalogue_agree()
    {
        var path = Path.Combine(AppContext.BaseDirectory, "catalogue.json");
        using var doc = JsonDocument.Parse(File.ReadAllText(path));
        var ids = doc.RootElement.GetProperty("issues").EnumerateArray().Select(i => i.GetProperty("id").GetString()).ToList();
        Assert.Equal(KnownIssues.All.Select(i => i.Id), ids);
        foreach (var issue in doc.RootElement.GetProperty("issues").EnumerateArray())
        {
            Assert.True(issue.TryGetProperty("detect", out var detect), issue.GetProperty("id").GetString());
            Assert.True(issue.TryGetProperty("fix", out _));
            Assert.Equal(JsonValueKind.Array, detect.ValueKind);
        }
    }

    [Fact]
    public void Every_quirk_names_a_catalogue_entry()
    {
        var ids = KnownIssues.All.Select(i => i.Id).ToHashSet();
        Assert.All(Allm.Testing.Quirks.All, q => Assert.Contains(q.IssueId, ids));
        Assert.Equal(Allm.Testing.Quirks.All.Count, Allm.Testing.Quirks.All.Select(q => q.Name).Distinct().Count());
    }
}
