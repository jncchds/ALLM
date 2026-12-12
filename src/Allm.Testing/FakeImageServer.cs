using System.Collections.Concurrent;
using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Allm.Testing;

/// <summary>
/// An in-process fake of the image servers Allm speaks to: the Z-Image API
/// (<c>/generate</c>, <c>/images/{id}</c>, <c>/health</c>), Unsloth Studio's native image API
/// (<c>/api/inference/images/status|load|load-progress|generate</c> and its gallery URLs) and the
/// OpenAI-shaped <c>/v1/images/generations</c>. Pass it as <c>AllmClientOptions.Handler</c>.
/// </summary>
public sealed class FakeImageServer : HttpMessageHandler
{
    public const string BaseHost = "http://fake.images";

    /// <summary>A valid 1x1 PNG.</summary>
    public static readonly byte[] Png = Convert.FromBase64String(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==");

    private readonly ConcurrentQueue<FakeRequest> _requests = new();
    private readonly ConcurrentQueue<(HttpStatusCode Status, string Body)> _failures = new();
    private int _statusPolls;

    public IReadOnlyList<FakeRequest> Requests => _requests.ToArray();
    public int CallCount => _requests.Count;

    /// <summary>Unsloth Studio: whether an image model is loaded.</summary>
    public bool StudioLoaded { get; set; } = true;

    /// <summary>Unsloth Studio: status polls after a load before it reports loaded.</summary>
    public int StudioLoadPolls { get; set; } = 2;

    /// <summary>Unsloth Studio: make the load fail with this error on load-progress.</summary>
    public string? StudioLoadError { get; set; }

    /// <summary>Bytes served as the image. Default: a valid PNG.</summary>
    public byte[] ImageBytes { get; set; } = Png;

    /// <summary>Delay before a generate answers (to test timeouts).</summary>
    public TimeSpan GenerateDelay { get; set; }

    /// <summary>The API key a server requires (Bearer). Null: any.</summary>
    public string? RequiredKey { get; set; }

    /// <summary>The seed the server reports when the request carries none.</summary>
    public long ServerSeed { get; set; } = 4242;

    /// <summary>The next generate answers with this status and body (FastAPI <c>{"detail":…}</c> for example).</summary>
    public FakeImageServer FailNext(HttpStatusCode status, string body)
    {
        _failures.Enqueue((status, body));
        return this;
    }

    public static Uri BaseUrlFor(ImageProviderKind kind) => new(BaseHost + (kind == ImageProviderKind.OpenAiImages ? "/v1/" : "/"));

    public ImageEndpoint Endpoint(ImageProviderKind kind, Func<ImageEndpoint, ImageEndpoint>? configure = null)
    {
        var e = new ImageEndpoint
        {
            Kind = kind,
            BaseUrl = BaseUrlFor(kind),
            ApiKey = kind == ImageProviderKind.ZImage ? null : "image-key",
            Model = kind == ImageProviderKind.OpenAiImages ? "fake-image-model" : kind == ImageProviderKind.UnslothStudio ? "unsloth/Z-Image-Turbo-GGUF:z-image-turbo-Q4_K_M.gguf" : null,
            RetryBaseDelay = TimeSpan.FromMilliseconds(5),
            LoadPollInterval = TimeSpan.FromMilliseconds(5),
        };
        return configure is null ? e : configure(e);
    }

    protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        var body = request.Content is null ? "" : await request.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        var path = request.RequestUri!.AbsolutePath;
        JsonNode? json = null;
        try { json = body.Length > 0 ? JsonNode.Parse(body) : null; } catch (JsonException) { }
        var headers = request.Headers.ToDictionary(h => h.Key.ToLowerInvariant(), h => string.Join(",", h.Value));
        _requests.Enqueue(new FakeRequest
        {
            Method = request.Method,
            Path = path,
            Query = request.RequestUri.Query,
            Headers = headers,
            Body = body,
            Json = json,
            Dialect = FakeDialect.OpenAi,
            Operation = FakeOperation.Other,
        });

        if (RequiredKey is not null && path is not ("/gallery/1.png" or "/cdn/1.png") && headers.GetValueOrDefault("authorization") != "Bearer " + RequiredKey)
            return Json(HttpStatusCode.Unauthorized, "{\"detail\":\"Invalid API key\"}");

        bool isGenerate = path is "/generate" or "/api/inference/images/generate" or "/v1/images/generations";
        if (isGenerate)
        {
            if (GenerateDelay > TimeSpan.Zero) await Task.Delay(GenerateDelay, cancellationToken).ConfigureAwait(false);
            if (_failures.TryDequeue(out var f)) return Json(f.Status, f.Body);
        }

        long Seed() => json?["seed"]?.GetValue<long>() ?? ServerSeed;

        switch (path)
        {
            // Z-Image
            case "/generate":
                return Json(HttpStatusCode.OK, $"{{\"image_id\":\"img-1\",\"seed\":{Seed()}}}");
            case "/images/img-1":
            case "/gallery/1.png":
            case "/cdn/1.png":
                return new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(ImageBytes) };
            case "/health":
                return Json(HttpStatusCode.OK, "{\"status\":\"ok\",\"pipeline_ready\":true,\"model\":\"Z-Image-Turbo\"}");

            // Unsloth Studio
            case "/api/inference/images/status":
                if (!StudioLoaded && _loading && ++_statusPolls >= StudioLoadPolls) StudioLoaded = true;
                return Json(HttpStatusCode.OK, StudioLoaded
                    ? "{\"loaded\":true,\"repo_id\":\"unsloth/Z-Image-Turbo-GGUF\",\"gguf_filename\":\"z-image-turbo-Q4_K_M.gguf\"}"
                    : "{\"loaded\":false}");
            case "/api/inference/images/load":
                _loading = true;
                return Json(HttpStatusCode.OK, "{\"loaded\":false}");
            case "/api/inference/images/load-progress":
                return Json(HttpStatusCode.OK, StudioLoadError is { } err
                    ? $"{{\"phase\":\"error\",\"error\":{JsonSerializer.Serialize(err)}}}"
                    : "{\"phase\":\"downloading\",\"progress\":0.5}");
            case "/api/inference/images/generate":
                return Json(HttpStatusCode.OK, $"{{\"images\":[{{\"url\":\"/gallery/1.png\",\"seed\":{Seed()}}}]}}");

            // OpenAI-shaped
            case "/v1/images/generations":
                return json?["response_format"]?.GetValue<string>() == "url"
                    ? Json(HttpStatusCode.OK, "{\"data\":[{\"url\":\"" + BaseHost + "/cdn/1.png\"}]}")
                    : Json(HttpStatusCode.OK, $"{{\"created\":1,\"data\":[{{\"b64_json\":\"{Convert.ToBase64String(ImageBytes)}\",\"revised_prompt\":\"a cat, detailed\"}}]}}");
            case "/v1/models":
                return Json(HttpStatusCode.OK, "{\"data\":[{\"id\":\"fake-image-model\"}]}");
        }
        return Json(HttpStatusCode.NotFound, "{\"detail\":\"Not Found\"}");
    }

    private bool _loading;

    private static HttpResponseMessage Json(HttpStatusCode status, string body) =>
        new(status) { Content = new StringContent(body, Encoding.UTF8, "application/json") };
}
