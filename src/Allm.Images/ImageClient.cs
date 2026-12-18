using System.Diagnostics;
using Allm.Http;

namespace Allm.Images;

/// <summary>
/// The image generator projects call. Wraps one server backend with a deadline per attempt
/// (renders hold the connection open; Unsloth Studio's model load has its own, longer limit),
/// retries after busy, 5xx, timeout and unreachable (one by default: images are expensive),
/// error classification shared with chat, and one record per call to the recorder.
/// </summary>
public sealed class ImageClient : ILlmImageGenerator
{
    private readonly IImageBackend _backend;
    private readonly AllmClientOptions _options;

    public ImageClient(ImageEndpoint endpoint, AllmClientOptions? options = null)
    {
        Endpoint = endpoint;
        _options = options ?? AllmClientOptions.Default;
        if (endpoint.BaseUrl is null && endpoint.Kind != ImageProviderKind.OpenAiImages)
            throw new LlmException(LlmErrorKind.Configuration, $"{endpoint}: no image server address is set.");
        _backend = endpoint.Kind switch
        {
            ImageProviderKind.ZImage => new ZImageBackend(endpoint, _options.Handler),
            ImageProviderKind.UnslothStudio => new UnslothStudioBackend(endpoint, _options.Handler, _options.Delay),
            _ => new OpenAiImagesBackend(endpoint, _options.Handler),
        };
    }

    public ImageEndpoint Endpoint { get; }

    public async Task<GeneratedImage> GenerateAsync(ImageRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(request.Prompt);
        var start = Stopwatch.GetTimestamp();
        var startedAt = DateTimeOffset.UtcNow;
        var attempts = 0;
        GeneratedImage? image = null;
        Exception? error = null;
        try
        {
            if (_options.Budget is { } budget)
                await budget.CheckAsync(new LlmBudgetContext(LlmOperation.GenerateImage, ImageBudgetEndpoint, request.Model ?? Endpoint.Model, request.Purpose, 0), cancellationToken).ConfigureAwait(false);
            await _backend.PrepareAsync(cancellationToken).ConfigureAwait(false);
            var busy = 0;
            while (true)
            {
                attempts++;
                using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                cts.CancelAfter(Endpoint.EffectiveTimeout);
                try
                {
                    image = await _backend.GenerateAsync(request, cts.Token).ConfigureAwait(false);
                    if (_options.Budget is { } b)
                        await b.ChargeAsync(new LlmBudgetContext(LlmOperation.GenerateImage, ImageBudgetEndpoint, request.Model ?? Endpoint.Model, request.Purpose, 0), new LlmUsage(0, 0), cancellationToken).ConfigureAwait(false);
                    return image;
                }
                catch (Exception e) when (!cancellationToken.IsCancellationRequested)
                {
                    var le = cts.IsCancellationRequested
                        ? new LlmException(LlmErrorKind.Timeout, $"{Endpoint}: no image within {Endpoint.EffectiveTimeout.TotalSeconds:0} s.", e)
                        : e as LlmException ?? ErrorClassifier.FromTransport(e, Endpoint.Kind.ToString());
                    if (busy >= Endpoint.MaxRetries || (le.Kind == LlmErrorKind.Timeout && !Endpoint.RetryTimeouts) || le.Kind is not (LlmErrorKind.Busy or LlmErrorKind.ServerError or LlmErrorKind.Timeout or LlmErrorKind.Unreachable or LlmErrorKind.RateLimited))
                        throw le;
                    var delay = le.RetryAfter is { } ra && ra < TimeSpan.FromMinutes(1) ? ra : Endpoint.RetryBaseDelay * Math.Pow(2, busy);
                    busy++;
                    await _options.Delay(delay, cancellationToken).ConfigureAwait(false);
                }
            }
        }
        catch (Exception e)
        {
            error = e;
            if (e is LlmException le) le.Attempts = Math.Max(attempts, 1);
            throw;
        }
        finally
        {
            await RecordAsync(request, image, error, attempts, startedAt, Stopwatch.GetElapsedTime(start), cancellationToken).ConfigureAwait(false);
        }
    }

    public async Task<ImageHealth> CheckHealthAsync(CancellationToken cancellationToken = default)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        cts.CancelAfter(TimeSpan.FromSeconds(15));
        try
        {
            return await _backend.CheckHealthAsync(cts.Token).ConfigureAwait(false);
        }
        catch (LlmException e) when (e.Kind == LlmErrorKind.Auth)
        {
            return new ImageHealth(false, "unauthorized", "Check the image API key. " + e.ProviderMessage);
        }
        catch (LlmException e)
        {
            return new ImageHealth(false, e.HttpStatus is { } s ? $"HTTP {s}" : e.Kind.ToString(), e.ProviderMessage ?? e.Message);
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            return new ImageHealth(false, "timeout", "No answer within 15 s.");
        }
    }

    /// <summary>The budget hook takes an LlmEndpoint; image calls describe themselves with this one.</summary>
    private LlmEndpoint ImageBudgetEndpoint => new() { Kind = LlmProviderKind.OpenAiCompatible, BaseUrl = Endpoint.BaseUrl, Model = Endpoint.Model, Name = Endpoint.ToString() };

    private async Task RecordAsync(ImageRequest request, GeneratedImage? image, Exception? error, int attempts, DateTimeOffset startedAt, TimeSpan duration, CancellationToken ct)
    {
        if (_options.Recorder is not { } recorder) return;
        try
        {
            var le = error as LlmException;
            var cancelled = error is OperationCanceledException && ct.IsCancellationRequested;
            await recorder.RecordAsync(new LlmCallRecord
            {
                Operation = LlmOperation.GenerateImage,
                ImageProvider = Endpoint.Kind,
                Endpoint = AllmHttp.Describe(Endpoint.BaseUrl),
                Purpose = request.Purpose,
                RequestedModel = request.Model ?? Endpoint.Model,
                Model = request.Model ?? Endpoint.Model,
                StartedAt = startedAt,
                Duration = duration,
                Status = error is null ? LlmCallStatus.Ok : cancelled ? LlmCallStatus.Cancelled : LlmCallStatus.Failed,
                Attempts = attempts,
                InputCount = 1,
                ErrorKind = cancelled ? null : le?.Kind,
                HttpStatus = le?.HttpStatus,
                ErrorMessage = cancelled ? null : le?.ProviderMessage ?? error?.Message,
                Notes = image?.Notes ?? [],
                Exception = cancelled ? null : error,
            }).ConfigureAwait(false);
        }
        catch (Exception e)
        {
            _options.OnRecorderError?.Invoke(e);
        }
    }
}
