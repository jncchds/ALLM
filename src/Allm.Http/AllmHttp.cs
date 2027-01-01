using System.Net;
using System.Runtime.CompilerServices;
using System.Text;

namespace Allm.Http;

/// <summary>
/// The one socket pool every Allm client and SDK uses (LLM-017): a <see cref="SocketsHttpHandler"/>
/// with a 5-minute connection lifetime, so DNS changes are seen and ports are not exhausted.
/// </summary>
public static class AllmHttp
{
    public static readonly SocketsHttpHandler SharedHandler = new()
    {
        PooledConnectionLifetime = TimeSpan.FromMinutes(5),
        PooledConnectionIdleTimeout = TimeSpan.FromMinutes(2),
        ConnectTimeout = TimeSpan.FromSeconds(30),
        AutomaticDecompression = DecompressionMethods.All,
    };

    /// <summary>
    /// An HttpClient over <paramref name="handler"/> (default: the shared pool) whose non-success
    /// responses become <see cref="LlmException"/>s with the provider's status, headers and body.
    /// <c>HttpClient.Timeout</c> is infinite: Allm's pipeline owns timeouts (LLM-001).
    /// </summary>
    public static HttpClient CreateClient(HttpMessageHandler? handler, string provider) =>
        new(new ErrorCaptureHandler(provider) { InnerHandler = handler ?? SharedHandler }, disposeHandler: false)
        {
            Timeout = Timeout.InfiniteTimeSpan,
        };

    /// <summary>The base URL with a trailing slash, so relative paths append.</summary>
    public static Uri WithSlash(Uri u)
    {
        var b = new UriBuilder(u) { Query = "" };
        if (!b.Path.EndsWith('/')) b.Path += "/";
        return b.Uri;
    }

    /// <summary>Host and path only, for records and logs (no query, no key).</summary>
    public static string Describe(Uri? u) => u is null ? "(default)" : u.Host + (u.IsDefaultPort ? "" : ":" + u.Port) + u.AbsolutePath;
}

/// <summary>
/// Turns every non-success response into an <see cref="LlmException"/> before an SDK sees it, so
/// raw and SDK providers classify errors the same way, and keeps the bodies of calls that record them
/// (<see cref="LlmCallRecord.WireRequest"/>). Never disposes the inner handler.
/// </summary>
public sealed class ErrorCaptureHandler(string provider) : DelegatingHandler
{
    protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        // Some SDKs (OllamaSharp's streaming path) do not hand the caller's token to SendAsync or
        // to body reads. The provider sets CallToken around each SDK call; it is honoured here.
        var ambient = CallToken.Current;
        using var linked = ambient.CanBeCanceled && ambient != cancellationToken
            ? CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, ambient)
            : null;
        var ct = linked?.Token ?? cancellationToken;
        WireCapture.Exchange? exchange = null;
        HttpResponseMessage response;
        try
        {
            if (WireCapture.Current is { } capture) exchange = await capture.BeginAsync(request, ct).ConfigureAwait(false);
            response = await base.SendAsync(request, ct).ConfigureAwait(false);
        }
        catch (Exception e) when (e is HttpRequestException or IOException && !ct.IsCancellationRequested)
        {
            throw ErrorClassifier.FromTransport(e, provider);
        }
        if (exchange is not null) response.Content = new CapturedContent(response.Content, exchange);
        if (response.IsSuccessStatusCode)
        {
            // A cancelled call (user stop or Allm's idle timer) must not wait on a stalled body
            // that the SDK reads without a token: disposing the response ends any pending read.
            // LlmClient disposes its per-attempt token source after each call, which removes these.
            if (cancellationToken.CanBeCanceled)
                cancellationToken.UnsafeRegister(static r => ((HttpResponseMessage)r!).Dispose(), response);
            if (ambient.CanBeCanceled && ambient != cancellationToken)
                ambient.UnsafeRegister(static r => ((HttpResponseMessage)r!).Dispose(), response);
            return response;
        }
        string body;
        try
        {
            body = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (Exception e) when (e is IOException or HttpRequestException)
        {
            body = "";
        }
        var headers = response.Headers;
        var contentHeaders = response.Content.Headers;
        string? Header(string name) =>
            headers.TryGetValues(name, out var v) ? string.Join(",", v)
            : contentHeaders.TryGetValues(name, out var cv) ? string.Join(",", cv) : null;
        var ex = ErrorClassifier.FromHttp((int)response.StatusCode, body, Header, provider);
        response.Dispose();
        throw ex;
    }

    protected override void Dispose(bool disposing)
    {
        // The inner handler is shared; never dispose it. DelegatingHandler.Dispose would, and
        // HttpMessageHandler.Dispose(bool) holds nothing else, so base is deliberately not called.
    }
}

/// <summary>
/// The cancellation token of the provider call in progress, flowing with the async context, for
/// SDKs that drop the token on the way to HttpClient. <see cref="ErrorCaptureHandler"/> honours it.
/// </summary>
public static class CallToken
{
    private static readonly AsyncLocal<CancellationToken> Value = new();

    public static CancellationToken Current => Value.Value;

    /// <summary>Sets the token until the returned scope is disposed.</summary>
    public static Scope Use(CancellationToken token)
    {
        var previous = Value.Value;
        Value.Value = token;
        return new Scope(previous);
    }

    public readonly struct Scope(CancellationToken previous) : IDisposable
    {
        public void Dispose() => Value.Value = previous;
    }
}

/// <summary>Reads server-sent events and newline-delimited JSON.</summary>
public static class StreamReaders
{
    /// <summary>The <c>data:</c> payloads of an SSE stream, one per event. Stops at <c>[DONE]</c>.</summary>
    public static async IAsyncEnumerable<string> ReadSse(Stream stream, [EnumeratorCancellation] CancellationToken ct)
    {
        using var reader = new StreamReader(stream, Encoding.UTF8);
        var data = new StringBuilder();
        while (true)
        {
            var line = await reader.ReadLineAsync(ct).ConfigureAwait(false);
            if (line is null) break;
            if (line.Length == 0)
            {
                if (data.Length > 0)
                {
                    var payload = data.ToString();
                    data.Clear();
                    if (payload == "[DONE]") yield break;
                    yield return payload;
                }
                continue;
            }
            if (line.StartsWith(':')) continue;
            if (line.StartsWith("data:", StringComparison.Ordinal))
            {
                if (data.Length > 0) data.Append('\n');
                data.Append(line.AsSpan(line.Length > 5 && line[5] == ' ' ? 6 : 5));
            }
            else if (line.StartsWith('{'))
            {
                // Some servers send bare JSON lines on an SSE stream.
                yield return line;
            }
        }
        if (data.Length > 0 && data.ToString() != "[DONE]") yield return data.ToString();
    }

    /// <summary>Non-empty lines of an NDJSON stream.</summary>
    public static async IAsyncEnumerable<string> ReadLines(Stream stream, [EnumeratorCancellation] CancellationToken ct)
    {
        using var reader = new StreamReader(stream, Encoding.UTF8);
        while (await reader.ReadLineAsync(ct).ConfigureAwait(false) is { } line)
            if (line.Trim().Length > 0) yield return line;
    }
}
