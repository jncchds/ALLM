using System.Collections.Concurrent;
using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json.Nodes;
using System.Threading.Channels;

namespace Allm.Testing;

/// <summary>
/// An in-process fake model server. Use it as the <see cref="HttpMessageHandler"/> of the client
/// under test (<see cref="CreateHttpClient"/>), or start a real local listener with
/// <see cref="StartListener"/> for code that builds its own HttpClient.
/// <para>
/// It answers in the dialect of the request path: OpenAI-shaped (<c>/chat/completions</c>,
/// <c>/embeddings</c>, <c>/models</c>, <c>/audio/transcriptions</c>), Ollama (<c>/api/chat</c>,
/// <c>/api/embed</c>, <c>/api/tags</c>, <c>/api/pull</c>), Gemini (<c>models/{m}:generateContent</c> and friends) and
/// Anthropic (<c>/v1/messages</c>, <c>/v1/models</c>). Replies come from <see cref="Enqueue"/>
/// (first in, first out), then <see cref="Responder"/>, then <see cref="Default"/>. Rules added
/// with <see cref="RejectParam"/> or <see cref="When"/> run first and model a server's lasting
/// behaviour (for example "this server refuses reasoning_effort").
/// </para>
/// Every request is kept in <see cref="Requests"/> for assertions.
/// </summary>
public sealed class FakeLlmServer : HttpMessageHandler
{
    private readonly ConcurrentQueue<FakeReply> _queue = new();
    private readonly List<Func<FakeRequest, FakeReply?>> _rules = [];
    private readonly ConcurrentQueue<FakeRequest> _requests = new();
    private FakeHttpListener? _listener;

    public const string BaseHost = "http://fake.llm";

    /// <summary>Answer when the queue is empty and there is no responder.</summary>
    public FakeReply Default { get; set; } = FakeReply.Ok("Hello from the fake.");

    public Func<FakeRequest, FakeReply>? Responder { get; set; }

    public IReadOnlyList<FakeRequest> Requests => _requests.ToArray();

    public FakeRequest LastRequest => _requests.LastOrDefault() ?? throw new InvalidOperationException("No request was made.");

    public int CallCount => _requests.Count;

    public FakeLlmServer Enqueue(params FakeReply[] replies)
    {
        foreach (var r in replies) _queue.Enqueue(r);
        return this;
    }

    /// <summary>A lasting rule: when <paramref name="match"/> returns a reply, it is used.</summary>
    public FakeLlmServer When(Func<FakeRequest, FakeReply?> match)
    {
        lock (_rules) _rules.Add(match);
        return this;
    }

    /// <summary>Every chat request that carries <paramref name="param"/> gets a 400 naming it.</summary>
    public FakeLlmServer RejectParam(LlmParam param) =>
        When(r => r.Operation == FakeOperation.Chat && r.Has(param) ? FakeReply.Reject(param) : null);

    /// <summary>
    /// Reproduces the LM Studio grammar crash (LLM-012): a tool or JSON schema with an object
    /// nested inside another object or an array of objects gets HTTP 500 "bad allocation".
    /// </summary>
    public FakeLlmServer CrashOnNestedSchemas() =>
        When(r => r.Operation == FakeOperation.Chat && HasNestedSchema(r) ? FakeReply.Raw(500, "{\"error\":\"bad allocation\"}") : null);

    public HttpClient CreateHttpClient() => new(this, disposeHandler: false) { Timeout = Timeout.InfiniteTimeSpan };

    /// <summary>The base URL to give a client of <paramref name="kind"/> (in-process).</summary>
    public static Uri BaseUrlFor(LlmProviderKind kind) => new(BaseHost + PathFor(kind));

    /// <summary>An endpoint pointing at this fake.</summary>
    public LlmEndpoint Endpoint(LlmProviderKind kind, string model = "fake-model", Func<LlmEndpoint, LlmEndpoint>? configure = null)
    {
        var baseUrl = _listener is null ? BaseUrlFor(kind) : new Uri(_listener.Url, PathFor(kind).TrimStart('/'));
        var e = new LlmEndpoint
        {
            Kind = kind,
            BaseUrl = baseUrl,
            ApiKey = "test-key",
            Model = model,
            RetryBaseDelay = TimeSpan.FromMilliseconds(5),
        };
        return configure is null ? e : configure(e);
    }

    /// <summary>The wire format a client of <paramref name="kind"/> speaks.</summary>
    public static FakeDialect DialectFor(LlmProviderKind kind) => kind switch
    {
        LlmProviderKind.Ollama => FakeDialect.Ollama,
        LlmProviderKind.Gemini => FakeDialect.Gemini,
        LlmProviderKind.Anthropic => FakeDialect.Anthropic,
        _ => FakeDialect.OpenAi,
    };

    internal static string PathFor(LlmProviderKind kind) => kind switch
    {
        LlmProviderKind.Ollama => "/",
        LlmProviderKind.Gemini => "/v1beta/",
        LlmProviderKind.GeminiOpenAi => "/v1beta/openai/",
        LlmProviderKind.Anthropic => "/",
        LlmProviderKind.OpenRouter => "/api/v1/",
        _ => "/v1/",
    };

    /// <summary>Starts a real HTTP listener on 127.0.0.1 that serves the same replies. Returns its base URL.</summary>
    public Uri StartListener()
    {
        _listener ??= new FakeHttpListener(this);
        return _listener.Url;
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing) _listener?.Dispose();
        base.Dispose(disposing);
    }

    protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        var fake = await ReadRequestAsync(request, cancellationToken).ConfigureAwait(false);
        _requests.Enqueue(fake);
        if (fake.Dialect == FakeDialect.Ollama && fake.Path.EndsWith("/api/generate", StringComparison.Ordinal) && fake.Json?["keep_alive"]?.ToString() == "0")
            // Ollama's unload request: generate with keep_alive 0 and no prompt.
            return new HttpResponseMessage(System.Net.HttpStatusCode.OK)
            {
                Content = new StringContent($"{{\"model\":\"{fake.Json?["model"]}\",\"response\":\"\",\"done\":true,\"done_reason\":\"unload\"}}", System.Text.Encoding.UTF8, "application/json"),
            };
        var reply = Pick(fake);
        if (reply.HeaderDelay > TimeSpan.Zero) await Task.Delay(reply.HeaderDelay, cancellationToken).ConfigureAwait(false);
        return FakeRenderer.Render(fake, reply, cancellationToken);
    }

    private FakeReply Pick(FakeRequest r)
    {
        List<Func<FakeRequest, FakeReply?>> rules;
        lock (_rules) rules = [.. _rules];
        foreach (var rule in rules)
            if (rule(r) is { } hit) return hit;
        if (_queue.TryDequeue(out var queued)) return queued;
        return Responder?.Invoke(r) ?? Default;
    }

    private static async Task<FakeRequest> ReadRequestAsync(HttpRequestMessage request, CancellationToken ct)
    {
        var uri = request.RequestUri!;
        var path = uri.AbsolutePath;
        var headers = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var h in request.Headers) headers[h.Key.ToLowerInvariant()] = string.Join(",", h.Value);
        var body = "";
        var form = new Dictionary<string, string>();
        if (request.Content is not null)
        {
            foreach (var h in request.Content.Headers) headers[h.Key.ToLowerInvariant()] = string.Join(",", h.Value);
            if (request.Content is MultipartFormDataContent multipart)
            {
                foreach (var part in multipart)
                {
                    var name = part.Headers.ContentDisposition?.Name?.Trim('"') ?? "";
                    if (part.Headers.ContentDisposition?.FileName is not null) form[name] = $"(file {part.Headers.ContentDisposition.FileName.Trim('"')}, {(await part.ReadAsByteArrayAsync(ct).ConfigureAwait(false)).Length} bytes)";
                    else form[name] = await part.ReadAsStringAsync(ct).ConfigureAwait(false);
                }
            }
            else if (headers.TryGetValue("content-type", out var ct2) && ct2.StartsWith("multipart/", StringComparison.Ordinal))
            {
                body = await request.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                form = ParseMultipart(body, ct2);
            }
            else body = await request.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
        }
        JsonNode? json = null;
        if (body.Length > 0 && (body[0] == '{' || body[0] == '['))
        {
            try { json = JsonNode.Parse(body); } catch (System.Text.Json.JsonException) { }
        }
        var dialect = DialectOf(path, headers);
        var op = OperationOf(dialect, path);
        var stream = dialect switch
        {
            FakeDialect.Gemini => path.Contains(":streamGenerateContent", StringComparison.Ordinal),
            FakeDialect.Ollama => op is FakeOperation.Chat or FakeOperation.Pull && json?["stream"]?.GetValue<bool>() != false,
            _ => json?["stream"] is JsonValue s && s.TryGetValue<bool>(out var b) && b,
        };
        return new FakeRequest
        {
            Method = request.Method,
            Path = path,
            Query = uri.Query,
            Headers = headers,
            Body = body,
            Json = json,
            Dialect = dialect,
            Operation = op,
            Stream = stream,
            Form = form,
        };
    }

    internal static FakeDialect DialectOf(string path, IReadOnlyDictionary<string, string> headers)
    {
        if (path.Contains("/api/chat", StringComparison.Ordinal) || path.Contains("/api/embed", StringComparison.Ordinal)
            || path.Contains("/api/tags", StringComparison.Ordinal) || path.Contains("/api/generate", StringComparison.Ordinal)
            || path.Contains("/api/show", StringComparison.Ordinal) || path.Contains("/api/pull", StringComparison.Ordinal) || path.Contains("/api/version", StringComparison.Ordinal))
            return FakeDialect.Ollama;
        if (path.Contains("/openai/", StringComparison.Ordinal)) return FakeDialect.OpenAi;
        if (path.Contains(":generateContent", StringComparison.Ordinal) || path.Contains(":streamGenerateContent", StringComparison.Ordinal)
            || path.Contains(":embedContent", StringComparison.Ordinal) || path.Contains(":batchEmbedContents", StringComparison.Ordinal)
            || path.StartsWith("/v1beta/models", StringComparison.Ordinal))
            return FakeDialect.Gemini;
        if (headers.ContainsKey("anthropic-version") || path.EndsWith("/v1/messages", StringComparison.Ordinal))
            return FakeDialect.Anthropic;
        return FakeDialect.OpenAi;
    }

    private static FakeOperation OperationOf(FakeDialect d, string path) => d switch
    {
        FakeDialect.Ollama => path.Contains("/api/chat", StringComparison.Ordinal) ? FakeOperation.Chat
            : path.Contains("/api/embed", StringComparison.Ordinal) ? FakeOperation.Embeddings
            : path.Contains("/api/tags", StringComparison.Ordinal) ? FakeOperation.Models
            : path.Contains("/api/pull", StringComparison.Ordinal) ? FakeOperation.Pull : FakeOperation.Other,
        FakeDialect.Gemini => path.Contains("GenerateContent", StringComparison.OrdinalIgnoreCase) ? FakeOperation.Chat
            : path.Contains("mbedContent", StringComparison.Ordinal) ? FakeOperation.Embeddings
            : FakeOperation.Models,
        _ => path.EndsWith("/chat/completions", StringComparison.Ordinal) || path.EndsWith("/messages", StringComparison.Ordinal) ? FakeOperation.Chat
            : path.EndsWith("/embeddings", StringComparison.Ordinal) ? FakeOperation.Embeddings
            : path.Contains("/audio/transcriptions", StringComparison.Ordinal) ? FakeOperation.Transcription
            : path.Contains("/models", StringComparison.Ordinal) ? FakeOperation.Models : FakeOperation.Other,
    };

    private static Dictionary<string, string> ParseMultipart(string body, string contentType)
    {
        var result = new Dictionary<string, string>();
        var boundary = contentType.Split("boundary=")[^1].Trim('"');
        foreach (var part in body.Split("--" + boundary))
        {
            var idx = part.IndexOf("\r\n\r\n", StringComparison.Ordinal);
            if (idx < 0) continue;
            var head = part[..idx];
            var value = part[(idx + 4)..].TrimEnd('\r', '\n', '-');
            var nameStart = head.IndexOf("name=", StringComparison.Ordinal);
            if (nameStart < 0) continue;
            var name = head[(nameStart + 5)..].Split(';', '\r', '\n')[0].Trim('"');
            result[name] = head.Contains("filename=", StringComparison.Ordinal) ? $"(file, {value.Length} chars)" : value;
        }
        return result;
    }

    private static bool HasNestedSchema(FakeRequest r)
    {
        var schemas = new List<JsonNode?>();
        if (r.Json?["tools"] is JsonArray tools)
            foreach (var t in tools)
            {
                schemas.Add(t?["function"]?["parameters"] ?? t?["input_schema"] ?? t?["parameters"]);
                if (t?["functionDeclarations"] is JsonArray decl) schemas.AddRange(decl.Select(d => d?["parametersJsonSchema"] ?? d?["parameters"]));
            }
        schemas.Add(r.Param(LlmParam.JsonSchema));
        return schemas.Any(s => s is JsonObject o && Nested(o, 0));

        static bool Nested(JsonObject schema, int depth)
        {
            if (schema["properties"] is not JsonObject props) return false;
            foreach (var (_, p) in props)
            {
                var type = p?["type"]?.ToJsonString() ?? "";
                if (type.Contains("object", StringComparison.Ordinal) && depth >= 0) return true;
                if (type.Contains("array", StringComparison.Ordinal) && p?["items"]?["type"]?.ToJsonString().Contains("object", StringComparison.Ordinal) == true) return true;
            }
            return false;
        }
    }
}

/// <summary>A response body written chunk by chunk, with delays, stalls and drops.</summary>
internal sealed class ProducerStream : Stream
{
    private readonly Channel<byte[]> _channel = Channel.CreateUnbounded<byte[]>();
    private byte[]? _current;
    private int _offset;

    public ChannelWriter<byte[]> Writer => _channel.Writer;

    public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
    {
        while (_current is null || _offset >= _current.Length)
        {
            try
            {
                if (!await _channel.Reader.WaitToReadAsync(cancellationToken).ConfigureAwait(false)) return 0;
            }
            catch (ChannelClosedException e)
            {
                throw new IOException("The fake server dropped the connection.", e.InnerException ?? e);
            }
            if (!_channel.Reader.TryRead(out _current)) continue;
            _offset = 0;
        }
        var n = Math.Min(buffer.Length, _current.Length - _offset);
        _current.AsMemory(_offset, n).CopyTo(buffer);
        _offset += n;
        return n;
    }

    public override int Read(byte[] buffer, int offset, int count) => ReadAsync(buffer.AsMemory(offset, count)).AsTask().GetAwaiter().GetResult();
    public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken) => ReadAsync(buffer.AsMemory(offset, count), cancellationToken).AsTask();
    public override bool CanRead => true;
    public override bool CanSeek => false;
    public override bool CanWrite => false;
    public override long Length => throw new NotSupportedException();
    public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
    public override void Flush() { }

    /// <summary>Like a socket: disposing the body ends a pending read (with an IOException).</summary>
    protected override void Dispose(bool disposing)
    {
        if (disposing) _channel.Writer.TryComplete(new ObjectDisposedException(nameof(ProducerStream)));
        base.Dispose(disposing);
    }

    public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
    public override void SetLength(long value) => throw new NotSupportedException();
    public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
}

/// <summary>A real HTTP endpoint on 127.0.0.1 that forwards to the in-process fake.</summary>
internal sealed class FakeHttpListener : IDisposable
{
    private readonly HttpListener _listener = new();
    private readonly HttpMessageInvoker _invoker;
    private readonly CancellationTokenSource _stop = new();

    public FakeHttpListener(FakeLlmServer server)
    {
        _invoker = new HttpMessageInvoker(server, disposeHandler: false);
        for (var attempt = 0; ; attempt++)
        {
            var port = Random.Shared.Next(20000, 60000);
            var prefix = $"http://127.0.0.1:{port}/";
            try
            {
                _listener.Prefixes.Add(prefix);
                _listener.Start();
                Url = new Uri(prefix);
                break;
            }
            catch (HttpListenerException) when (attempt < 20)
            {
                _listener.Prefixes.Clear();
            }
        }
        _ = Task.Run(LoopAsync);
    }

    public Uri Url { get; }

    private async Task LoopAsync()
    {
        while (!_stop.IsCancellationRequested)
        {
            HttpListenerContext ctx;
            try { ctx = await _listener.GetContextAsync().ConfigureAwait(false); }
            catch (Exception) { return; }
            _ = Task.Run(() => HandleAsync(ctx));
        }
    }

    private async Task HandleAsync(HttpListenerContext ctx)
    {
        try
        {
            var req = new HttpRequestMessage(new HttpMethod(ctx.Request.HttpMethod), new Uri(FakeLlmServer.BaseHost + ctx.Request.RawUrl));
            var ms = new MemoryStream();
            await ctx.Request.InputStream.CopyToAsync(ms).ConfigureAwait(false);
            req.Content = new ByteArrayContent(ms.ToArray());
            foreach (var key in ctx.Request.Headers.AllKeys)
            {
                if (key is null) continue;
                var value = ctx.Request.Headers[key];
                if (!req.Headers.TryAddWithoutValidation(key, value)) req.Content.Headers.TryAddWithoutValidation(key, value);
            }
            using var resp = await _invoker.SendAsync(req, _stop.Token).ConfigureAwait(false);
            ctx.Response.StatusCode = (int)resp.StatusCode;
            foreach (var h in resp.Headers) ctx.Response.Headers[h.Key] = string.Join(",", h.Value);
            if (resp.Content.Headers.ContentType is { } ct) ctx.Response.ContentType = ct.ToString();
            ctx.Response.SendChunked = true;
            var body = await resp.Content.ReadAsStreamAsync(_stop.Token).ConfigureAwait(false);
            var buffer = new byte[4096];
            int n;
            while ((n = await body.ReadAsync(buffer, _stop.Token).ConfigureAwait(false)) > 0)
            {
                await ctx.Response.OutputStream.WriteAsync(buffer.AsMemory(0, n), _stop.Token).ConfigureAwait(false);
                await ctx.Response.OutputStream.FlushAsync(_stop.Token).ConfigureAwait(false);
            }
            ctx.Response.Close();
        }
        catch (Exception)
        {
            try { ctx.Response.Abort(); } catch (Exception) { }
        }
    }

    public void Dispose()
    {
        _stop.Cancel();
        try { _listener.Stop(); } catch (ObjectDisposedException) { }
        _listener.Close();
        _invoker.Dispose();
    }
}

public static class FakeVectors
{
    /// <summary>The vector the fake returns for <paramref name="text"/>: [length, first char, checksum % 997, 1].</summary>
    public static float[] For(string text) => FakeRenderer.VectorFor(text);
}

internal static class HttpHelpers
{
    public static HttpResponseMessage Json(int status, string json, IReadOnlyDictionary<string, string>? headers = null)
    {
        var r = new HttpResponseMessage((HttpStatusCode)status)
        {
            Content = new StringContent(json, Encoding.UTF8, "application/json"),
        };
        AddHeaders(r, headers);
        return r;
    }

    public static void AddHeaders(HttpResponseMessage r, IReadOnlyDictionary<string, string>? headers)
    {
        if (headers is null) return;
        foreach (var (k, v) in headers)
            if (!r.Headers.TryAddWithoutValidation(k, v)) r.Content.Headers.TryAddWithoutValidation(k, v);
    }

    public static HttpResponseMessage Streaming(ProducerStream stream, string contentType)
    {
        var content = new StreamContent(stream);
        content.Headers.ContentType = MediaTypeHeaderValue.Parse(contentType);
        return new HttpResponseMessage(HttpStatusCode.OK) { Content = content };
    }
}
