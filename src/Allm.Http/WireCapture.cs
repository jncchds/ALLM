using System.Net;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Allm.Http;

/// <summary>
/// Keeps the bodies of one call as they cross the wire, for <see cref="LlmCallRecord.WireRequest"/> and
/// <see cref="LlmCallRecord.WireResponse"/>. <see cref="LlmClient"/> makes one per call that records bodies and
/// sets it around each provider call; <see cref="ErrorCaptureHandler"/> fills it. It flows with the async
/// context like <see cref="CallToken"/>, so parallel calls never share one. A new request replaces the last.
/// </summary>
internal sealed class WireCapture
{
    private static readonly AsyncLocal<WireCapture?> Ambient = new();

    private volatile Exchange? _last;

    /// <summary>The capture of the call in progress; null when its bodies are not recorded.</summary>
    public static WireCapture? Current => Ambient.Value;

    /// <summary>Sets the capture (or none) until the returned scope is disposed.</summary>
    public static Scope Use(WireCapture? capture)
    {
        var previous = Ambient.Value;
        Ambient.Value = capture;
        return new Scope(previous);
    }

    public readonly struct Scope(WireCapture? previous) : IDisposable
    {
        public void Dispose() => Ambient.Value = previous;
    }

    /// <summary>Starts the next HTTP exchange of the call, before it is sent.</summary>
    public async Task<Exchange> BeginAsync(HttpRequestMessage request, CancellationToken ct)
    {
        // Reading buffers the content, so an SDK's one-shot body is still sent afterwards.
        var body = request.Content is null ? [] : await request.Content.ReadAsByteArrayAsync(ct).ConfigureAwait(false);
        return _last = new Exchange(body);
    }

    public string? Request(string? apiKey) => _last is { Sent.Length: > 0 } x ? WireRedactor.Redact(x.Sent, apiKey) : null;

    /// <summary>What has been received so far; null when nothing was.</summary>
    public string? Response(string? apiKey) => _last?.Received() is { Length: > 0 } r ? WireRedactor.Redact(r, apiKey) : null;

    /// <summary>One request and what came back. A late read of an abandoned attempt ends up in its own exchange.</summary>
    public sealed class Exchange(byte[] sent)
    {
        private readonly Lock _gate = new();
        private readonly MemoryStream _received = new();

        public byte[] Sent { get; } = sent;

        public void Append(ReadOnlySpan<byte> bytes)
        {
            lock (_gate) _received.Write(bytes);
        }

        public byte[] Received()
        {
            lock (_gate) return _received.ToArray();
        }
    }
}

/// <summary>A response body that copies what its reader reads to a <see cref="WireCapture.Exchange"/>. It never reads ahead or waits.</summary>
internal sealed class CapturedContent : HttpContent
{
    private readonly HttpContent _inner;
    private readonly WireCapture.Exchange _exchange;

    public CapturedContent(HttpContent inner, WireCapture.Exchange exchange)
    {
        _inner = inner;
        _exchange = exchange;
        foreach (var (k, v) in inner.Headers) Headers.TryAddWithoutValidation(k, v);
    }

    protected override async Task<Stream> CreateContentReadStreamAsync() =>
        new CopyingStream(await _inner.ReadAsStreamAsync().ConfigureAwait(false), _exchange);

    protected override async Task<Stream> CreateContentReadStreamAsync(CancellationToken cancellationToken) =>
        new CopyingStream(await _inner.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false), _exchange);

    protected override Stream CreateContentReadStream(CancellationToken cancellationToken) =>
        new CopyingStream(_inner.ReadAsStream(cancellationToken), _exchange);

    protected override Task SerializeToStreamAsync(Stream stream, TransportContext? context) =>
        SerializeToStreamAsync(stream, context, CancellationToken.None);

    protected override async Task SerializeToStreamAsync(Stream stream, TransportContext? context, CancellationToken cancellationToken)
    {
        await using var body = new CopyingStream(await _inner.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false), _exchange);
        await body.CopyToAsync(stream, cancellationToken).ConfigureAwait(false);
    }

    protected override void SerializeToStream(Stream stream, TransportContext? context, CancellationToken cancellationToken)
    {
        using var body = new CopyingStream(_inner.ReadAsStream(cancellationToken), _exchange);
        body.CopyTo(stream);
    }

    protected override bool TryComputeLength(out long length)
    {
        length = 0;
        return false; // the provider's own Content-Length, if any, was copied with the headers
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing) _inner.Dispose(); // also ends a read that is still waiting
        base.Dispose(disposing);
    }

    private sealed class CopyingStream(Stream inner, WireCapture.Exchange exchange) : Stream
    {
        public override int Read(Span<byte> buffer)
        {
            var n = inner.Read(buffer);
            exchange.Append(buffer[..n]);
            return n;
        }

        public override int Read(byte[] buffer, int offset, int count) => Read(buffer.AsSpan(offset, count));

        public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            var n = await inner.ReadAsync(buffer, cancellationToken).ConfigureAwait(false);
            exchange.Append(buffer.Span[..n]);
            return n;
        }

        public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken) =>
            ReadAsync(buffer.AsMemory(offset, count), cancellationToken).AsTask();

        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
        public override void Flush() { }
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();

        protected override void Dispose(bool disposing)
        {
            if (disposing) inner.Dispose();
            base.Dispose(disposing);
        }

        public override async ValueTask DisposeAsync()
        {
            await inner.DisposeAsync().ConfigureAwait(false);
            await base.DisposeAsync().ConfigureAwait(false);
        }
    }
}

/// <summary>
/// Replaces images and audio in a wire body with <see cref="BodyRecorder.ImageMarker"/> and leaves every other
/// character as it was sent: data URLs anywhere, and the plain base64 fields of each wire format. Takes a JSON
/// document, server-sent events or JSON lines, cut short or not.
/// </summary>
internal static partial class WireRedactor
{
    /// <summary>Shorter keys are placeholders for local servers ("ollama", "lm-studio") and may be ordinary words in the body.</summary>
    private const int MinKeyLength = 16;

    private static readonly byte[] MarkerJson = Encoding.UTF8.GetBytes("\"" + BodyRecorder.ImageMarker + "\"");

    public static string Redact(byte[] body, string? apiKey)
    {
        var text = Json(body) ?? Lines(body);
        // A key is only ever sent in a header, but a server may quote it in its error.
        return apiKey is { Length: >= MinKeyLength } ? text.Replace(apiKey, "(key not recorded)", StringComparison.Ordinal) : text;
    }

    private static string Lines(byte[] body)
    {
        var sb = new StringBuilder(body.Length);
        ReadOnlySpan<byte> rest = body;
        while (rest.Length > 0)
        {
            var end = rest.IndexOf((byte)'\n');
            var line = end < 0 ? rest : rest[..(end + 1)];
            rest = rest[line.Length..];
            var start = line.IndexOfAny((byte)'{', (byte)'[');
            var prefix = start < 0 ? line : line[..start];
            if (start >= 0 && (prefix.Trim(" \t"u8).IsEmpty || prefix.Trim(" \t"u8).SequenceEqual("data:"u8)) && Json(line[start..]) is { } json)
                sb.Append(Encoding.UTF8.GetString(prefix)).Append(json);
            else
                sb.Append(Loose(Encoding.UTF8.GetString(line)));
        }
        return sb.ToString();
    }

    /// <summary>For text that is not whole JSON, where fields can't be told apart: no data URL and no long run of base64 stays.</summary>
    private static string Loose(string text) => LongBase64().Replace(DataUrl().Replace(text, BodyRecorder.ImageMarker), BodyRecorder.ImageMarker);

    // Slashes and pluses may be escaped, as "\/" or by code point.
    [GeneratedRegex(@"data:[^,\s""']{0,200};base64,(?:[A-Za-z0-9+/=_-]|\\+/|\\+u002[BbFf]|%2[BbFf]|%3[Dd])*", RegexOptions.IgnoreCase)]
    private static partial Regex DataUrl();

    [GeneratedRegex(@"(?:[A-Za-z0-9+/=_-]|\\/|\\u002[BbFf]){256,}")]
    private static partial Regex LongBase64();

    private sealed class Frame(string? key, bool isArray)
    {
        public readonly string? Key = key;
        public readonly bool IsArray = isArray;
        public string? Property;
        public string? Type;
        public (int Start, int End)? Data;
    }

    /// <summary>The document with its images replaced, or null when it is not exactly one valid JSON document.</summary>
    private static string? Json(ReadOnlySpan<byte> json)
    {
        var cuts = new List<(int Start, int End, byte[] With)>();
        var stack = new List<Frame>();
        try
        {
            var reader = new Utf8JsonReader(json, new JsonReaderOptions { MaxDepth = 1000 });
            while (reader.Read())
            {
                var top = stack.Count > 0 ? stack[^1] : null;
                switch (reader.TokenType)
                {
                    case JsonTokenType.StartObject or JsonTokenType.StartArray:
                        stack.Add(new Frame(top?.Property, reader.TokenType == JsonTokenType.StartArray));
                        break;
                    case JsonTokenType.EndObject or JsonTokenType.EndArray:
                        // Anthropic's {"type":"base64","data":…}, whichever comes first.
                        if (top is { Type: "base64", Data: { } data }) cuts.Add((data.Start, data.End, MarkerJson));
                        stack.RemoveAt(stack.Count - 1);
                        break;
                    case JsonTokenType.PropertyName:
                        top!.Property = reader.GetString();
                        break;
                    case JsonTokenType.String:
                        var (start, end) = ((int)reader.TokenStartIndex, (int)reader.BytesConsumed);
                        if (top is { IsArray: false, Property: "type" }) top.Type = reader.GetString();
                        if (IsMedia(stack))
                            cuts.Add((start, end, MarkerJson));
                        else if (reader.ValueSpan.IndexOf("data:"u8) >= 0 && reader.GetString() is { } value && DataUrl().IsMatch(value))
                            cuts.Add((start, end, Encoding.UTF8.GetBytes("\"" + JavaScriptEncoder.UnsafeRelaxedJsonEscaping.Encode(DataUrl().Replace(value, BodyRecorder.ImageMarker)) + "\"")));
                        else if (top is { IsArray: false, Property: "data" })
                            top.Data = (start, end);
                        break;
                }
            }
        }
        catch (Exception e) when (e is JsonException or InvalidOperationException) // the latter: a broken surrogate pair
        {
            return null;
        }

        var sb = new StringBuilder(json.Length);
        var at = 0;
        foreach (var (start, end, with) in cuts.OrderBy(c => c.Start))
        {
            sb.Append(Encoding.UTF8.GetString(json[at..start])).Append(Encoding.UTF8.GetString(with));
            at = end;
        }
        return sb.Append(Encoding.UTF8.GetString(json[at..])).ToString();
    }

    /// <summary>Whether the string just read is a field that holds plain base64 in one of the wire formats.</summary>
    private static bool IsMedia(List<Frame> stack)
    {
        if (stack.Count == 0) return false;
        var top = stack[^1];
        if (top.IsArray)
            // Ollama: messages[].images[], and message.images[] in an answer. Elsewhere "images" may be a tool's own argument.
            return top.Key == "images" && (stack is [_, { Key: "messages", IsArray: true }, { IsArray: false }, _] or [_, { Key: "message", IsArray: false }, _]);
        return top.Property switch
        {
            "data" => top.Key is "inlineData" or "inline_data" or "input_audio" or "audio", // Gemini; OpenAI audio in and out
            "b64_json" or "file_data" => true,
            _ => false,
        };
    }
}
