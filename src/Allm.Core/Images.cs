namespace Allm;

/// <summary>Image generation servers Allm speaks to.</summary>
public enum ImageProviderKind
{
    /// <summary>The self-hosted Z-Image API (FastAPI over DiffSynth; adate's compose/zimage): POST /generate, GET /images/{id}.</summary>
    ZImage,

    /// <summary>Unsloth Studio's native image API under /api/inference/images, with model loading.</summary>
    UnslothStudio,

    /// <summary>
    /// The OpenAI-shaped <c>POST /v1/images/generations</c>: OpenAI, LocalAI, many gateways.
    /// Takes no seed, negative prompt, steps or guidance; those are listed in the result's Notes.
    /// </summary>
    OpenAiImages,
}

/// <summary>Where and how to reach an image server. The calling project passes the key in (D10).</summary>
public sealed record ImageEndpoint
{
    public required ImageProviderKind Kind { get; init; }

    /// <summary>The server root. For Unsloth Studio a trailing /v1, /api or /api/inference is accepted and removed.</summary>
    public Uri? BaseUrl { get; init; }

    /// <summary>Bearer token (Unsloth Studio's sk-unsloth-… keys, OpenAI keys). Z-Image has none.</summary>
    public string? ApiKey { get; init; }

    /// <summary>
    /// The model. OpenAiImages: the model id sent. UnslothStudio: the model to load when none is
    /// loaded, <c>owner/repo</c> or <c>owner/repo:file.gguf</c> (or .safetensors). Z-Image: unused.
    /// </summary>
    public string? Model { get; init; }

    /// <summary>Per image. Default 5 minutes (a render holds the connection open).</summary>
    public TimeSpan? Timeout { get; init; }

    /// <summary>How long to wait for Unsloth Studio to load a model. Default 30 minutes (a first load may download GBs).</summary>
    public TimeSpan LoadTimeout { get; init; } = TimeSpan.FromMinutes(30);

    public TimeSpan LoadPollInterval { get; init; } = TimeSpan.FromSeconds(2);

    /// <summary>Retries after a busy server, a 5xx or a timeout. Default 1: an image is expensive.</summary>
    public int MaxRetries { get; init; } = 1;

    /// <summary>Whether a timeout is retried like a busy server. False fails on the first one.</summary>
    public bool RetryTimeouts { get; init; } = true;

    public TimeSpan RetryBaseDelay { get; init; } = TimeSpan.FromSeconds(2);

    /// <summary>Steps when the request sets none. Z-Image needs a value (8 when null); Studio applies its own when null.</summary>
    public int? DefaultSteps { get; init; }

    /// <summary>Guidance (CFG) when the request sets none. Z-Image: 1.0 when null; Studio: its own when null.</summary>
    public double? DefaultGuidance { get; init; }

    public IReadOnlyDictionary<string, string>? Headers { get; init; }

    public string? Name { get; init; }

    public TimeSpan EffectiveTimeout => Timeout is { } t && t > TimeSpan.Zero ? t : TimeSpan.FromMinutes(5);

    public override string ToString() => Name ?? $"{Kind}:{BaseUrl?.Host ?? "default"}";
}

/// <summary>One image to make.</summary>
public sealed record ImageRequest
{
    public required string Prompt { get; init; }

    /// <summary>What to keep out. Not sent by OpenAiImages (noted).</summary>
    public string? NegativePrompt { get; init; }

    public int Width { get; init; } = 1024;
    public int Height { get; init; } = 1024;

    /// <summary>The same seed and prompt give the same picture: what keeps a character consistent. Null lets the server pick.</summary>
    public long? Seed { get; init; }

    public int? Steps { get; init; }
    public double? Guidance { get; init; }

    /// <summary>Overrides <see cref="ImageEndpoint.Model"/> for OpenAiImages.</summary>
    public string? Model { get; init; }

    /// <summary>For records and budgets, for example "illustration".</summary>
    public string? Purpose { get; init; }
}

/// <summary>A generated image. <see cref="Seed"/> is the seed the server used, when it says.</summary>
public sealed record GeneratedImage(byte[] Data, string MediaType, long? Seed)
{
    /// <summary>What Allm did that the caller should know, for example request fields the server takes no value for.</summary>
    public IReadOnlyList<string> Notes { get; init; } = [];
}

/// <summary>A health check that renders nothing (LLM-022).</summary>
public sealed record ImageHealth(bool Ready, string Status, string? Detail);

/// <summary>An image generation server.</summary>
public interface ILlmImageGenerator
{
    ImageEndpoint Endpoint { get; }

    Task<GeneratedImage> GenerateAsync(ImageRequest request, CancellationToken cancellationToken = default);

    /// <summary>Ready means an image can be made now, or a model will be loaded first (status "idle").</summary>
    Task<ImageHealth> CheckHealthAsync(CancellationToken cancellationToken = default);
}

/// <summary>
/// Frees a text model's memory, for example before an image render on the same GPU (abook).
/// Ollama unloads on request; other servers return false.
/// </summary>
public interface ILlmModelUnloader
{
    /// <summary>True when the server was asked to unload <paramref name="model"/> (the endpoint's model when null).</summary>
    Task<bool> UnloadAsync(string? model = null, CancellationToken cancellationToken = default);
}
