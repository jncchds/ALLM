using System.Globalization;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Allm.Http;

namespace Allm.Images;

/// <summary>One image server's protocol, with nothing around it. <see cref="ImageClient"/> adds the rest.</summary>
internal interface IImageBackend
{
    /// <summary>Gets the server ready (Unsloth Studio: load the model). Runs before the per-image deadline.</summary>
    Task PrepareAsync(CancellationToken ct);

    Task<GeneratedImage> GenerateAsync(ImageRequest request, CancellationToken ct);

    Task<ImageHealth> CheckHealthAsync(CancellationToken ct);
}

internal abstract class ImageBackend : IImageBackend
{
    protected static readonly byte[] PngSignature = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];

    protected ImageBackend(ImageEndpoint endpoint, HttpMessageHandler? handler, Uri root)
    {
        Endpoint = endpoint;
        Root = AllmHttp.WithSlash(root);
        Http = AllmHttp.CreateClient(handler, endpoint.Kind.ToString());
    }

    protected ImageEndpoint Endpoint { get; }
    protected Uri Root { get; }
    protected HttpClient Http { get; }

    public virtual Task PrepareAsync(CancellationToken ct) => Task.CompletedTask;
    public abstract Task<GeneratedImage> GenerateAsync(ImageRequest request, CancellationToken ct);
    public abstract Task<ImageHealth> CheckHealthAsync(CancellationToken ct);

    /// <summary>
    /// A request to <paramref name="path"/> under the root. The key goes on the request, not on
    /// the client, so it never reaches a different host (an image URL on a CDN).
    /// </summary>
    protected HttpRequestMessage Request(HttpMethod method, string path, JsonNode? body = null)
    {
        var uri = new Uri(Root, path.TrimStart('/'));
        var msg = new HttpRequestMessage(method, uri);
        if (body is not null)
            // A sized body: not every server behind a proxy accepts chunked uploads (abook).
            msg.Content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json");
        if (uri.Host == Root.Host && uri.Port == Root.Port)
        {
            if (!string.IsNullOrWhiteSpace(Endpoint.ApiKey)) msg.Headers.Authorization = new AuthenticationHeaderValue("Bearer", Endpoint.ApiKey.Trim());
            if (Endpoint.Headers is { } h)
                foreach (var (k, v) in h)
                    msg.Headers.TryAddWithoutValidation(k, v);
        }
        return msg;
    }

    protected async Task<JsonDocument> SendJsonAsync(HttpRequestMessage msg, string call, CancellationToken ct)
    {
        using (msg)
        {
            using var resp = await Http.SendAsync(msg, ct).ConfigureAwait(false);
            var text = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            try
            {
                var doc = JsonDocument.Parse(text);
                if (ErrorClassifier.FromErrorIn200(text, Endpoint.Kind.ToString()) is { } error)
                {
                    doc.Dispose();
                    throw error;
                }
                return doc;
            }
            catch (JsonException e)
            {
                throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: /{call} did not answer JSON.", e) { ErrorBody = LlmException.Cap(text, ErrorClassifier.MaxErrorBody) };
            }
        }
    }

    protected async Task<byte[]> GetBytesAsync(string pathOrUrl, CancellationToken ct)
    {
        using var msg = Request(HttpMethod.Get, pathOrUrl);
        using var resp = await Http.SendAsync(msg, ct).ConfigureAwait(false);
        return await resp.Content.ReadAsByteArrayAsync(ct).ConfigureAwait(false);
    }

    protected byte[] EnsurePng(byte[] bytes)
    {
        if (bytes.Length < PngSignature.Length || !bytes.AsSpan(0, PngSignature.Length).SequenceEqual(PngSignature))
            throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: {bytes.Length} bytes came back that are not a PNG image.");
        return bytes;
    }

    protected static string? Str(JsonElement e, string name) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    protected static long? Long(JsonElement e, string name) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt64(out var l) ? l : null;

    protected static bool Bool(JsonElement e, string name) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.True;

    /// <summary>A seed that survives a JSON round trip (≤ 2^53 - 1).</summary>
    protected const long MaxSeed = (1L << 53) - 1;
}

/// <summary>
/// The self-hosted Z-Image API (adate compose/zimage): <c>POST /generate</c> holds the connection
/// for the whole render and returns an image id, fetched from <c>GET /images/{id}</c>. No auth.
/// </summary>
internal sealed class ZImageBackend(ImageEndpoint endpoint, HttpMessageHandler? handler)
    : ImageBackend(endpoint, handler, endpoint.BaseUrl!)
{
    public const int DefaultSteps = 8;
    public const double DefaultGuidance = 1.0;

    internal JsonObject Body(ImageRequest r) => new()
    {
        ["prompt"] = r.Prompt,
        ["negative_prompt"] = r.NegativePrompt ?? "",
        // The server needs a seed; one is picked here when the caller gives none, and returned.
        ["seed"] = (r.Seed ?? Random.Shared.NextInt64(0, MaxSeed)) & MaxSeed,
        ["num_inference_steps"] = r.Steps ?? Endpoint.DefaultSteps ?? DefaultSteps,
        ["cfg_scale"] = r.Guidance ?? Endpoint.DefaultGuidance ?? DefaultGuidance,
        ["width"] = r.Width,
        ["height"] = r.Height,
    };

    public override async Task<GeneratedImage> GenerateAsync(ImageRequest request, CancellationToken ct)
    {
        var body = Body(request);
        using var doc = await SendJsonAsync(Request(HttpMethod.Post, "generate", body), "generate", ct).ConfigureAwait(false);
        var id = Str(doc.RootElement, "image_id");
        if (string.IsNullOrWhiteSpace(id))
            throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: /generate returned no image_id.");
        var bytes = EnsurePng(await GetBytesAsync($"images/{Uri.EscapeDataString(id)}", ct).ConfigureAwait(false));
        return new GeneratedImage(bytes, "image/png", Long(doc.RootElement, "seed") ?? body["seed"]!.GetValue<long>());
    }

    public override async Task<ImageHealth> CheckHealthAsync(CancellationToken ct)
    {
        using var doc = await SendJsonAsync(Request(HttpMethod.Get, "health"), "health", ct).ConfigureAwait(false);
        var root = doc.RootElement;
        return new ImageHealth(Bool(root, "pipeline_ready"), Str(root, "status") ?? "unknown", Str(root, "model"));
    }
}

/// <summary>
/// Unsloth Studio's native image API under <c>/api/inference/images</c>. Its OpenAI-shaped route
/// ignores seed, steps, guidance and negatives, so it is not used. Studio keeps one heavy model on
/// the GPU: when no image model is loaded and <see cref="ImageEndpoint.Model"/> is set, it is
/// loaded first and polled until ready, failed, or <see cref="ImageEndpoint.LoadTimeout"/>.
/// </summary>
internal sealed class UnslothStudioBackend(ImageEndpoint endpoint, HttpMessageHandler? handler, Func<TimeSpan, CancellationToken, Task> delay)
    : ImageBackend(endpoint, handler, BaseEndpoint(endpoint.BaseUrl!))
{
    private const string Api = "api/inference/images/";

    /// <summary>Studio's routes are at the root; an address pasted with /v1, /api or /api/inference is accepted.</summary>
    internal static Uri BaseEndpoint(Uri u)
    {
        var s = u.ToString().TrimEnd('/');
        foreach (var suffix in new[] { "/v1", "/api/inference", "/api" })
            if (s.EndsWith(suffix, StringComparison.OrdinalIgnoreCase)) return new Uri(s[..^suffix.Length] + "/");
        return new Uri(s + "/");
    }

    /// <summary><c>owner/repo</c> or <c>owner/repo:file.gguf|.safetensors</c>. A Windows path keeps its drive colon.</summary>
    internal static (string Path, string? File)? ParseModel(string? model)
    {
        if (string.IsNullOrWhiteSpace(model)) return null;
        model = model.Trim();
        var colon = model.LastIndexOf(':');
        if (colon > 0 && colon < model.Length - 1)
        {
            var file = model[(colon + 1)..].Trim();
            if (file.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) || file.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
                return (model[..colon].Trim(), file);
        }
        return (model, null);
    }

    /// <summary>Unset steps and guidance are left out so Studio applies its own defaults (9 steps, guidance 0 for Z-Image Turbo).</summary>
    internal JsonObject Body(ImageRequest r)
    {
        var o = new JsonObject { ["prompt"] = r.Prompt, ["width"] = r.Width, ["height"] = r.Height };
        if (!string.IsNullOrWhiteSpace(r.NegativePrompt)) o["negative_prompt"] = r.NegativePrompt;
        if ((r.Steps ?? Endpoint.DefaultSteps) is { } steps and > 0) o["steps"] = steps;
        if ((r.Guidance ?? Endpoint.DefaultGuidance) is { } g and > 0) o["guidance"] = g;
        if (r.Seed is { } seed) o["seed"] = seed & MaxSeed;
        return o;
    }

    private async Task<(bool Loaded, string? Name)> StatusAsync(CancellationToken ct)
    {
        using var doc = await SendJsonAsync(Request(HttpMethod.Get, Api + "status"), "images/status", ct).ConfigureAwait(false);
        var r = doc.RootElement;
        var repo = Str(r, "display_repo_id") ?? Str(r, "repo_id");
        var file = Str(r, "gguf_filename");
        return (Bool(r, "loaded"), repo is null ? null : file is null ? repo : $"{repo}:{file}");
    }

    public override async Task PrepareAsync(CancellationToken ct)
    {
        if ((await StatusAsync(ct).ConfigureAwait(false)).Loaded) return;
        var model = ParseModel(Endpoint.Model) ?? throw new LlmException(LlmErrorKind.Configuration,
            $"{Endpoint}: Unsloth Studio has no image model loaded. Load one on its Images page, or set the endpoint's Model to load.");

        var load = new JsonObject { ["model_path"] = model.Path };
        if (model.File is { } f) load["gguf_filename"] = f;
        using (var started = await SendJsonAsync(Request(HttpMethod.Post, Api + "load", load), "images/load", ct).ConfigureAwait(false))
            if (Bool(started.RootElement, "loaded")) return;

        // The load runs on Studio's side; poll until it lands, fails or runs out of time.
        var deadline = DateTimeOffset.UtcNow + Endpoint.LoadTimeout;
        while (DateTimeOffset.UtcNow < deadline)
        {
            await delay(Endpoint.LoadPollInterval, ct).ConfigureAwait(false);
            if ((await StatusAsync(ct).ConfigureAwait(false)).Loaded) return;
            // Read raw: a failed load answers {"phase":"error","error":"…"}, which is the message
            // we want, not a generic error-in-200. Progress is optional; a failed request is ignored.
            string? text = null;
            try
            {
                using var msg = Request(HttpMethod.Get, Api + "load-progress");
                using var resp = await Http.SendAsync(msg, ct).ConfigureAwait(false);
                text = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            }
            catch (LlmException)
            {
            }
            if (text is not null && TryProgressError(text) is { } loadError)
                throw new LlmException(LlmErrorKind.ServerError, $"{Endpoint}: Unsloth Studio could not load {Endpoint.Model}: {loadError}")
                {
                    ProviderMessage = loadError,
                };
        }
        throw new LlmException(LlmErrorKind.Timeout, $"{Endpoint}: Unsloth Studio did not finish loading {Endpoint.Model} within {Endpoint.LoadTimeout.TotalMinutes:0} minutes.");
    }

    private static string? TryProgressError(string text)
    {
        try
        {
            using var doc = JsonDocument.Parse(text);
            return Str(doc.RootElement, "phase") == "error" ? Str(doc.RootElement, "error") ?? "unknown error" : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    public override async Task<GeneratedImage> GenerateAsync(ImageRequest request, CancellationToken ct)
    {
        using var doc = await SendJsonAsync(Request(HttpMethod.Post, Api + "generate", Body(request)), "images/generate", ct).ConfigureAwait(false);
        if (!doc.RootElement.TryGetProperty("images", out var images) || images.ValueKind != JsonValueKind.Array || images.GetArrayLength() == 0)
            throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: /images/generate returned no image.");
        var first = images[0];
        var url = Str(first, "url");
        if (string.IsNullOrWhiteSpace(url))
            throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: /images/generate returned an image without a URL.");
        // Root-relative; without the leading slash any reverse-proxy prefix is kept.
        var bytes = EnsurePng(await GetBytesAsync(url.TrimStart('/'), ct).ConfigureAwait(false));
        return new GeneratedImage(bytes, "image/png", Long(first, "seed") ?? request.Seed);
    }

    public override async Task<ImageHealth> CheckHealthAsync(CancellationToken ct)
    {
        var (loaded, name) = await StatusAsync(ct).ConfigureAwait(false);
        if (loaded) return new ImageHealth(true, "ready", name);
        return ParseModel(Endpoint.Model) is null
            ? new ImageHealth(false, "no image model loaded", "Load one on Unsloth Studio's Images page, or set the image model to load.")
            : new ImageHealth(true, "idle", $"{Endpoint.Model!.Trim()} will be loaded before the first image");
    }
}

/// <summary>
/// The OpenAI-shaped <c>POST images/generations</c> (OpenAI, LocalAI, gateways). Raw HTTP, like
/// the chat compat provider, so any server of this shape works. It has no seed, negative prompt,
/// steps or guidance: those are noted, never dropped silently.
/// </summary>
internal sealed class OpenAiImagesBackend(ImageEndpoint endpoint, HttpMessageHandler? handler)
    : ImageBackend(endpoint, handler, endpoint.BaseUrl ?? OpenAiCompatibleProvider.OpenAiUrl)
{
    private bool _noResponseFormat;

    internal JsonObject Body(ImageRequest r, string? model)
    {
        var o = new JsonObject
        {
            ["prompt"] = r.Prompt,
            ["n"] = 1,
            ["size"] = string.Create(CultureInfo.InvariantCulture, $"{r.Width}x{r.Height}"),
        };
        if (model is not null) o["model"] = model;
        // gpt-image models always answer base64 and refuse response_format; others need it to.
        if (!_noResponseFormat && model?.StartsWith("gpt-image", StringComparison.OrdinalIgnoreCase) != true) o["response_format"] = "b64_json";
        return o;
    }

    internal static List<string> Notes(ImageRequest r)
    {
        var notes = new List<string>();
        if (!string.IsNullOrWhiteSpace(r.NegativePrompt)) notes.Add("negative prompt not sent: images/generations has no such field");
        if (r.Seed is not null) notes.Add("seed not sent: images/generations has no such field");
        if (r.Steps is not null) notes.Add("steps not sent: images/generations has no such field");
        if (r.Guidance is not null) notes.Add("guidance not sent: images/generations has no such field");
        return notes;
    }

    public override async Task<GeneratedImage> GenerateAsync(ImageRequest request, CancellationToken ct)
    {
        var model = request.Model ?? Endpoint.Model;
        var notes = Notes(request);
        JsonDocument doc;
        try
        {
            doc = await SendJsonAsync(Request(HttpMethod.Post, "images/generations", Body(request, model)), "images/generations", ct).ConfigureAwait(false);
        }
        catch (LlmException e) when (e.Kind == LlmErrorKind.ParamRejected && e.RejectedParam == LlmParam.JsonMode && !_noResponseFormat)
        {
            _noResponseFormat = true; // remembered for this client
            notes.Add("response_format dropped: refused by the server");
            doc = await SendJsonAsync(Request(HttpMethod.Post, "images/generations", Body(request, model)), "images/generations", ct).ConfigureAwait(false);
        }
        using (doc)
        {
            if (!doc.RootElement.TryGetProperty("data", out var data) || data.ValueKind != JsonValueKind.Array || data.GetArrayLength() == 0)
                throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: images/generations returned no image.");
            var first = data[0];
            byte[] bytes;
            if (Str(first, "b64_json") is { Length: > 0 } b64) bytes = Convert.FromBase64String(b64);
            else if (Str(first, "url") is { Length: > 0 } url) bytes = await GetBytesAsync(url, ct).ConfigureAwait(false);
            else throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the image has neither b64_json nor url.");
            // ImageMediaType.Detect falls back to jpeg for input images; here unknown bytes are an error.
            var type = ImageMediaType.Detect(bytes);
            var known = bytes.Length >= 8 && (bytes[0] == 0xFF && bytes[1] == 0xD8 || bytes.AsSpan(0, 8).SequenceEqual(PngSignature)
                || bytes[0] == 'G' && bytes[1] == 'I' && bytes[2] == 'F' || type == "image/webp");
            if (!known)
                throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: {bytes.Length} bytes came back that are not an image.");
            if (Str(first, "revised_prompt") is { Length: > 0 } revised) notes.Add("revised prompt: " + revised);
            return new GeneratedImage(bytes, type, null) { Notes = notes };
        }
    }

    /// <summary>Lists models: costs nothing (LLM-022).</summary>
    public override async Task<ImageHealth> CheckHealthAsync(CancellationToken ct)
    {
        using var doc = await SendJsonAsync(Request(HttpMethod.Get, "models"), "models", ct).ConfigureAwait(false);
        return new ImageHealth(true, "ready", Endpoint.Model);
    }
}
