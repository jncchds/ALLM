using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using Allm.Output;

namespace Allm.Http;

/// <summary>
/// The client projects call. It wraps one <see cref="ILlmProvider"/> with everything the
/// projects each wrote by hand: a deadline per attempt and an idle timer for streams (LLM-001),
/// retries with separate busy and rate-limit budgets honouring Retry-After (LLM-005), parameter
/// fallback remembered per endpoint and model (LLM-004), the quota gate, the budget hook, usage
/// estimation, embedding batching, prefixes and order checks (LLM-016), and one record per call
/// to the recorder, failures included (LLM-025). User cancellation is never retried or reported
/// as an error (LLM-018).
/// </summary>
public sealed class LlmClient : ILlmChatClient, ILlmEmbeddingClient, ILlmModelLister, ILlmTranscriptionClient, ILlmModelUnloader, ILlmModelPuller
{
    private readonly AllmClientOptions _options;

    public LlmClient(ILlmProvider provider, AllmClientOptions? options = null)
    {
        Provider = provider;
        _options = options ?? AllmClientOptions.Default;
    }

    public ILlmProvider Provider { get; }
    public LlmEndpoint Endpoint => Provider.Endpoint;

    // ------------------------------------------------------------------ chat

    public async Task<LlmResponse> CompleteAsync(LlmRequest request, CancellationToken cancellationToken = default)
    {
        var call = new CallState(this, LlmOperation.Chat, request.Purpose, request.Model ?? Endpoint.Model, RecordBodies(request));
        try
        {
            var model = RequireModel(request.Model, "chat");
            call.Model = model;
            await BeforeCallAsync(model, request.Purpose, TokenEstimate.Count(request.Messages), call, cancellationToken).ConfigureAwait(false);
            var req = Prepare(request, model, call.Notes);
            var fallbacks = 0;
            while (true)
            {
                try
                {
                    var response = await RetryAsync(ct => Provider.CompleteAsync(req, model, ct), Endpoint.EffectiveTimeout, call, cancellationToken).ConfigureAwait(false);
                    response = Finish(req, response, call.Notes);
                    call.Response = response;
                    await ChargeAsync(model, request.Purpose, response.Usage, call, cancellationToken).ConfigureAwait(false);
                    return response;
                }
                catch (LlmException e) when (CanFallBack(e, ref req, model, call.Notes, ref fallbacks))
                {
                }
            }
        }
        catch (Exception e)
        {
            throw call.Fail(e, cancellationToken);
        }
        finally
        {
            call.Request = request;
            await call.RecordAsync().ConfigureAwait(false);
        }
    }

    public async IAsyncEnumerable<LlmStreamChunk> StreamAsync(LlmRequest request, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var call = new CallState(this, LlmOperation.Stream, request.Purpose, request.Model ?? Endpoint.Model, RecordBodies(request)) { Request = request };
        var s = new StreamState();
        try
        {
            try
            {
                var model = RequireModel(request.Model, "chat");
                call.Model = model;
                s.Model = model;
                await BeforeCallAsync(model, request.Purpose, TokenEstimate.Count(request.Messages), call, cancellationToken).ConfigureAwait(false);
                s.Request = Prepare(request, model, call.Notes);
            }
            catch (Exception e)
            {
                throw call.Fail(e, cancellationToken);
            }

            while (true)
            {
                var (ok, chunk) = await NextChunkAsync(s, call, cancellationToken).ConfigureAwait(false);
                if (!ok) break;
                yield return chunk!;
            }
        }
        finally
        {
            if (s.Enumerator is not null) await DisposeQuietly(s).ConfigureAwait(false);
            s.Cts?.Dispose();
            if (call.Status == LlmCallStatus.Ok && call.Response is null && call.Error is null) call.Status = LlmCallStatus.Cancelled; // consumer stopped early
            await call.RecordAsync().ConfigureAwait(false);
        }
    }

    private sealed class StreamState
    {
        public LlmRequest Request = null!;
        public string Model = "";
        public IAsyncEnumerator<LlmStreamChunk>? Enumerator;
        public CancellationTokenSource? Cts;
        public int Yielded;
        public int BusyRetries;
        public int RateRetries;
        public int Fallbacks;
        public bool Completed;
    }

    private async Task<(bool, LlmStreamChunk?)> NextChunkAsync(StreamState s, CallState call, CancellationToken userCt)
    {
        while (true)
        {
            try
            {
                if (s.Completed) return (false, null);
                if (s.Enumerator is null)
                {
                    call.Attempts++;
                    s.Cts?.Dispose();
                    s.Cts = CancellationTokenSource.CreateLinkedTokenSource(userCt);
                    s.Cts.CancelAfter(Endpoint.EffectiveTimeout);
                    s.Enumerator = Provider.StreamAsync(s.Request, s.Model, s.Cts.Token).GetAsyncEnumerator(s.Cts.Token);
                }
                bool has;
                using (WireCapture.Use(call.Wire)) has = await s.Enumerator.MoveNextAsync().ConfigureAwait(false);
                if (!has)
                    throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the stream ended without a final chunk.");
                var chunk = s.Enumerator.Current;
                s.Yielded++;
                s.Cts!.CancelAfter(Endpoint.EffectiveIdleTimeout);
                if (chunk.Completed is { } done)
                {
                    var finished = Finish(s.Request, done, call.Notes);
                    call.Response = finished;
                    s.Completed = true;
                    await ChargeAsync(s.Model, call.Purpose, finished.Usage, call, userCt).ConfigureAwait(false);
                    chunk = chunk with { Completed = finished };
                }
                return (true, chunk);
            }
            catch (Exception e)
            {
                await DisposeQuietly(s).ConfigureAwait(false);
                // Cancelling closes the connection, which can surface as an IOException first.
                if (userCt.IsCancellationRequested) throw call.Fail(e as OperationCanceledException ?? new OperationCanceledException(userCt), userCt);
                var le = MapException(e, s.Cts, userCt, Endpoint.EffectiveIdleTimeout, streaming: true);
                if (s.Yielded == 0)
                {
                    var req = s.Request;
                    if (CanFallBack(le, ref req, s.Model, call.Notes, ref s.Fallbacks))
                    {
                        s.Request = req;
                        continue;
                    }
                    if (RetryDelay(le, ref s.BusyRetries, ref s.RateRetries) is { } delay)
                    {
                        await _options.Delay(delay, userCt).ConfigureAwait(false);
                        continue;
                    }
                }
                throw call.Fail(le, userCt);
            }
        }
    }

    private static async Task DisposeQuietly(StreamState s)
    {
        var en = s.Enumerator;
        s.Enumerator = null;
        await DisposeQuietly(en).ConfigureAwait(false);
    }

    private static async Task DisposeQuietly(IAsyncDisposable? en)
    {
        if (en is null) return;
        try { await en.DisposeAsync().ConfigureAwait(false); }
        catch (Exception) { /* the stream is already failed or finished */ }
    }

    // ------------------------------------------------------------------ embeddings

    public async Task<EmbeddingResponse> EmbedAsync(EmbeddingRequest request, CancellationToken cancellationToken = default)
    {
        var call = new CallState(this, LlmOperation.Embed, request.Purpose, request.Model ?? Endpoint.Model, false) { InputCount = request.Inputs.Count };
        try
        {
            var model = RequireModel(request.Model, "embedding");
            call.Model = model;
            if (!Provider.SupportsEmbeddings) throw ProviderSupport.NotSupported(Provider.Name, "embeddings");
            if (request.Inputs.Count == 0) return new EmbeddingResponse([], model, null);
            await BeforeCallAsync(model, request.Purpose, request.Inputs.Sum(TokenEstimate.Count), call, cancellationToken).ConfigureAwait(false);

            var inputs = request.ApplyTaskPrefix ? EmbeddingPrefixes.Apply(request.Inputs, model, request.Role) : request.Inputs;
            var vectors = new List<float[]>(inputs.Count);
            int? inTokens = null;
            var batch = Math.Max(1, request.BatchSize);
            string answered = model;
            for (var i = 0; i < inputs.Count; i += batch)
            {
                var slice = inputs.Skip(i).Take(batch).ToList();
                var r = await RetryAsync(ct => Provider.EmbedAsync(slice, model, request.Dimensions, ct), Endpoint.EffectiveTimeout, call, cancellationToken).ConfigureAwait(false);
                if (r.Vectors.Count != slice.Count)
                    throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: {r.Vectors.Count} vectors for {slice.Count} inputs.");
                if (r.Vectors.Any(v => v.Length == 0))
                    throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: an empty vector came back.");
                vectors.AddRange(r.Vectors);
                answered = r.Model;
                if (r.Usage?.InputTokens is { } t) inTokens = (inTokens ?? 0) + t;
            }
            var usage = inTokens is null
                ? _options.EstimateMissingUsage ? new LlmUsage(request.Inputs.Sum(TokenEstimate.Count), 0, Estimated: true) : null
                : new LlmUsage(inTokens, 0);
            var result = new EmbeddingResponse(vectors, answered, usage);
            call.Usage = usage;
            call.AnsweredModel = answered;
            await ChargeAsync(model, request.Purpose, usage, call, cancellationToken).ConfigureAwait(false);
            return result;
        }
        catch (Exception e)
        {
            throw call.Fail(e, cancellationToken);
        }
        finally
        {
            await call.RecordAsync().ConfigureAwait(false);
        }
    }

    // ------------------------------------------------------------------ models, transcription

    public async Task<IReadOnlyList<LlmModelInfo>> ListModelsAsync(CancellationToken cancellationToken = default)
    {
        var call = new CallState(this, LlmOperation.ListModels, null, null, false);
        try
        {
            return await RetryAsync(ct => Provider.ListModelsAsync(ct), Endpoint.EffectiveTimeout, call, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception e)
        {
            throw call.Fail(e, cancellationToken);
        }
        finally
        {
            await call.RecordAsync().ConfigureAwait(false);
        }
    }

    public async Task<TranscriptionResponse> TranscribeAsync(TranscriptionRequest request, CancellationToken cancellationToken = default)
    {
        var call = new CallState(this, LlmOperation.Transcribe, request.Purpose, request.Model ?? Endpoint.Model, false);
        try
        {
            var model = RequireModel(request.Model, "transcription");
            call.Model = model;
            if (!Provider.SupportsTranscription) throw ProviderSupport.NotSupported(Provider.Name, "transcription");
            await BeforeCallAsync(model, request.Purpose, 0, call, cancellationToken).ConfigureAwait(false);
            return await RetryAsync(ct => Provider.TranscribeAsync(request, model, ct), Endpoint.EffectiveTimeout, call, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception e)
        {
            throw call.Fail(e, cancellationToken);
        }
        finally
        {
            await call.RecordAsync().ConfigureAwait(false);
        }
    }

    /// <summary>Asks the server to free the model's memory. False when the provider has no such request.</summary>
    public async Task<bool> UnloadAsync(string? model = null, CancellationToken cancellationToken = default)
    {
        if (Provider is not IModelUnloadingProvider unloading) return false;
        var call = new CallState(this, LlmOperation.Unload, null, model ?? Endpoint.Model, false);
        try
        {
            var m = RequireModel(model, "unload");
            call.Model = m;
            await RetryAsync(async ct => { await unloading.UnloadAsync(m, ct).ConfigureAwait(false); return true; }, TimeSpan.FromSeconds(60), call, cancellationToken).ConfigureAwait(false);
            return true;
        }
        catch (Exception e)
        {
            throw call.Fail(e, cancellationToken);
        }
        finally
        {
            await call.RecordAsync().ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Downloads a model to the server, with progress. <see cref="LlmEndpoint.Timeout"/> limits the wait for the
    /// first line and <see cref="LlmEndpoint.IdleTimeout"/> the gap between lines, never the whole download.
    /// After a line without byte counts ("verifying sha256 digest") the longer of the two applies, because the
    /// server works in silence then. Retried only until the first line.
    /// </summary>
    public async IAsyncEnumerable<LlmPullProgress> PullAsync(string? model = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var call = new CallState(this, LlmOperation.Pull, null, model ?? Endpoint.Model, false);
        var s = new PullState();
        try
        {
            while (await NextPullAsync(s, model, call, cancellationToken).ConfigureAwait(false) is { } progress)
                yield return progress;
        }
        finally
        {
            await DisposeQuietly(s.Enumerator).ConfigureAwait(false);
            s.Cts?.Dispose();
            if (call.Status == LlmCallStatus.Ok && !s.Succeeded) call.Status = LlmCallStatus.Cancelled; // consumer stopped early
            await call.RecordAsync().ConfigureAwait(false);
        }
    }

    private sealed class PullState
    {
        public IAsyncEnumerator<LlmPullProgress>? Enumerator;
        public CancellationTokenSource? Cts;
        public TimeSpan Wait;
        public bool Started;
        public bool Succeeded;
        public int BusyRetries;
        public int RateRetries;
    }

    /// <summary>The next progress line, or null after the download succeeded.</summary>
    private async Task<LlmPullProgress?> NextPullAsync(PullState s, string? requested, CallState call, CancellationToken userCt)
    {
        if (s.Succeeded) return null;
        while (true)
        {
            try
            {
                if (s.Enumerator is null)
                {
                    var model = call.Model = RequireModel(requested, "pull");
                    if (Provider is not IModelPullingProvider pulling) throw ProviderSupport.NotSupported(Provider.Name, "model downloads");
                    call.Attempts++;
                    s.Cts?.Dispose();
                    s.Cts = CancellationTokenSource.CreateLinkedTokenSource(userCt);
                    s.Wait = Endpoint.EffectiveTimeout;
                    s.Enumerator = pulling.PullAsync(model, s.Cts.Token).GetAsyncEnumerator(s.Cts.Token);
                }
                s.Cts!.CancelAfter(s.Wait);
                if (!await s.Enumerator.MoveNextAsync().ConfigureAwait(false))
                    throw new LlmException(LlmErrorKind.BadResponse, $"{Endpoint}: the download ended before the server reported success.");
                s.Cts.CancelAfter(Timeout.InfiniteTimeSpan); // the caller's own work between lines doesn't count
                var progress = s.Enumerator.Current;
                s.Started = true;
                s.Succeeded = progress.Status == LlmPullProgress.Success;
                s.Wait = progress.Total is null && Endpoint.EffectiveTimeout > Endpoint.EffectiveIdleTimeout ? Endpoint.EffectiveTimeout : Endpoint.EffectiveIdleTimeout;
                return progress;
            }
            catch (Exception e)
            {
                var en = s.Enumerator;
                s.Enumerator = null;
                await DisposeQuietly(en).ConfigureAwait(false);
                // Cancelling closes the connection, which can surface as an IOException first.
                if (userCt.IsCancellationRequested) throw call.Fail(e as OperationCanceledException ?? new OperationCanceledException(userCt), userCt);
                var le = s.Cts is { IsCancellationRequested: true }
                    ? new LlmException(LlmErrorKind.Timeout, $"{Endpoint}: no progress for {s.Wait.TotalSeconds:0.#} s. The download stalled.", e)
                    : MapException(e, null, userCt, s.Wait, streaming: true);
                if (s.Started || RetryDelay(le, ref s.BusyRetries, ref s.RateRetries) is not { } delay) throw call.Fail(le, userCt);
                try { await _options.Delay(delay, userCt).ConfigureAwait(false); }
                catch (OperationCanceledException c) { throw call.Fail(c, userCt); }
            }
        }
    }

    // ------------------------------------------------------------------ pipeline pieces

    private string RequireModel(string? requested, string what)
    {
        var model = string.IsNullOrWhiteSpace(requested) ? Endpoint.Model : requested;
        if (string.IsNullOrWhiteSpace(model))
            throw new LlmException(LlmErrorKind.Configuration, $"{Endpoint}: no {what} model is set.");
        return model.Trim();
    }

    private bool RecordBodies(LlmRequest r) => r.RecordBodies ?? Endpoint.RecordBodies;

    private async Task BeforeCallAsync(string model, string? purpose, int estimatedTokens, CallState call, CancellationToken ct)
    {
        _options.QuotaGate.ThrowIfBlocked(Endpoint, model);
        if (_options.Budget is { } b)
            await b.CheckAsync(new LlmBudgetContext(call.Operation, Endpoint, model, purpose, estimatedTokens), ct).ConfigureAwait(false);
    }

    private async Task ChargeAsync(string model, string? purpose, LlmUsage? usage, CallState call, CancellationToken ct)
    {
        if (_options.Budget is { } b && usage is not null)
            await b.ChargeAsync(new LlmBudgetContext(call.Operation, Endpoint, model, purpose, usage.InputTokens ?? 0), usage, ct).ConfigureAwait(false);
    }

    /// <summary>Removes remembered refusals and notes parameters the provider cannot send.</summary>
    private LlmRequest Prepare(LlmRequest request, string model, List<string> notes)
    {
        var req = request;
        foreach (var p in _options.ParamMemory.Refused(Endpoint, model))
            if (Without(ref req, p)) notes.Add($"{p} not sent: refused earlier by {Endpoint} for {model}");
        notes.AddRange(ProviderSupport.UnsupportedNotes(req, Provider.SupportedParams, Provider.Name));
        return req;
    }

    private bool CanFallBack(LlmException e, ref LlmRequest req, string model, List<string> notes, ref int fallbacks)
    {
        if (e.Kind != LlmErrorKind.ParamRejected || e.RejectedParam is not { } p) return false;
        if (fallbacks >= _options.MaxParamFallbacks) return false;
        // A server that names its one format field ("format", "response_format") refuses both
        // schema and JSON mode: drop structured output altogether and remember both.
        var dropped = new List<LlmParam> { p };
        if (p == LlmParam.JsonMode && req.Output.Kind == LlmOutputKind.JsonSchema) dropped.Insert(0, LlmParam.JsonSchema);
        if (p == LlmParam.JsonSchema && req.Output.Kind == LlmOutputKind.JsonObject) dropped[0] = LlmParam.JsonMode;
        if (!Without(ref req, dropped[^1])) return false;
        fallbacks++;
        foreach (var d in dropped) _options.ParamMemory.Remember(Endpoint, model, d);
        notes.Add($"{string.Join(" and ", dropped)} dropped: refused by the server ({e.ProviderMessage})");
        return true;
    }

    /// <summary>The request without <paramref name="p"/>. False when it did not carry it (or it cannot be dropped).</summary>
    internal static bool Without(ref LlmRequest r, LlmParam p)
    {
        var before = r;
        r = p switch
        {
            // Without the effort the model may still think; a server that refused one thinking setting is not offered another.
            LlmParam.ReasoningEffort when r.ReasoningEffort is not null => r with { ReasoningEffort = null, IncludeReasoning = false },
            // Refused only where no effort was set: a set effort brings its own thinking settings.
            LlmParam.IncludeReasoning when r.IncludeReasoning && r.ReasoningEffort is null => r with { IncludeReasoning = false },
            LlmParam.JsonSchema when r.Output.Kind == LlmOutputKind.JsonSchema => r with { Output = LlmOutputFormat.JsonObject },
            LlmParam.JsonMode when r.Output.Kind != LlmOutputKind.Text => r with { Output = LlmOutputFormat.Text },
            LlmParam.Temperature when r.Temperature is not null => r with { Temperature = null },
            LlmParam.TopP when r.TopP is not null => r with { TopP = null },
            LlmParam.FrequencyPenalty when r.FrequencyPenalty is not null => r with { FrequencyPenalty = null },
            LlmParam.PresencePenalty when r.PresencePenalty is not null => r with { PresencePenalty = null },
            LlmParam.Stop when r.Stop is not null => r with { Stop = null },
            LlmParam.Seed when r.Seed is not null => r with { Seed = null },
            LlmParam.ToolChoice when r.ToolChoice is not null && r.ToolChoice.Kind != LlmToolChoiceKind.Auto => r with { ToolChoice = null },
            _ => r,
        };
        return !ReferenceEquals(before, r);
    }

    private LlmResponse Finish(LlmRequest req, LlmResponse response, List<string> notes)
    {
        var usage = response.Usage;
        if ((usage is null || usage is { InputTokens: null, OutputTokens: null }) && _options.EstimateMissingUsage)
            usage = TokenEstimate.Estimate(req.Messages, response.Text + response.Reasoning);
        return response with { Usage = usage, Notes = notes.Concat(response.Notes).Distinct().ToList() };
    }

    private async Task<T> RetryAsync<T>(Func<CancellationToken, Task<T>> attempt, TimeSpan timeout, CallState call, CancellationToken userCt)
    {
        var busy = 0;
        var rate = 0;
        while (true)
        {
            call.Attempts++;
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(userCt);
            cts.CancelAfter(timeout);
            try
            {
                using var wire = WireCapture.Use(call.Wire);
                return await attempt(cts.Token).ConfigureAwait(false);
            }
            catch (Exception e)
            {
                if (e is OperationCanceledException && userCt.IsCancellationRequested) throw;
                if (userCt.IsCancellationRequested) throw new OperationCanceledException(userCt);
                var le = MapException(e, cts, userCt, timeout, streaming: false);
                if (RetryDelay(le, ref busy, ref rate) is not { } delay) throw le;
                await _options.Delay(delay, userCt).ConfigureAwait(false);
            }
        }
    }

    private LlmException MapException(Exception e, CancellationTokenSource? cts, CancellationToken userCt, TimeSpan limit, bool streaming)
    {
        if (cts is { IsCancellationRequested: true } && !userCt.IsCancellationRequested)
            return new LlmException(LlmErrorKind.Timeout, streaming
                ? $"{Endpoint}: no data for {limit.TotalSeconds:0.#} s. The stream stalled, or a local model is still loading."
                : $"{Endpoint}: no answer within {limit.TotalSeconds:0.#} s. A local model may still be loading from disk.", e);
        return e switch
        {
            LlmException l => l,
            _ => ErrorClassifier.FromTransport(e, Provider.Name),
        };
    }

    /// <summary>The wait before the next attempt, or null when <paramref name="e"/> must not be retried.</summary>
    private TimeSpan? RetryDelay(LlmException e, ref int busy, ref int rate)
    {
        if (e.RetryAfter is { } ra && ra > Endpoint.MaxRetryAfter) return null;
        if (e.Kind == LlmErrorKind.Timeout && !Endpoint.RetryTimeouts) return null;
        switch (e.Kind)
        {
            case LlmErrorKind.RateLimited when rate < Endpoint.MaxRateLimitRetries:
                var wait = Backoff(rate++); // counted also when the server names the wait
                return e.RetryAfter ?? wait;
            case LlmErrorKind.Busy or LlmErrorKind.ServerError or LlmErrorKind.Timeout or LlmErrorKind.Unreachable when busy < Endpoint.MaxRetries:
                var b = Backoff(busy++);
                return e.RetryAfter is { } r && r > b ? r : b;
            default:
                return null;
        }
    }

    private TimeSpan Backoff(int attempt) =>
        Endpoint.RetryBaseDelay * Math.Pow(2, Math.Min(attempt, 6)) + TimeSpan.FromMilliseconds(Random.Shared.Next(0, 100));

    // ------------------------------------------------------------------ recording

    private sealed class CallState(LlmClient client, LlmOperation operation, string? purpose, string? requestedModel, bool bodies)
    {
        private readonly long _start = Stopwatch.GetTimestamp();
        private readonly DateTimeOffset _startedAt = DateTimeOffset.UtcNow;
        public LlmOperation Operation { get; } = operation;

        /// <summary>Set only when somebody will read the bodies: nothing is captured otherwise.</summary>
        public WireCapture? Wire { get; } = bodies && client._options.Recorder is not null ? new WireCapture() : null;
        public string? Purpose { get; } = purpose;
        public string? Model { get; set; }
        public string? AnsweredModel { get; set; }
        public List<string> Notes { get; } = [];
        public int Attempts { get; set; }
        public LlmRequest? Request { get; set; }
        public LlmResponse? Response { get; set; }
        public LlmUsage? Usage { get; set; }
        public int? InputCount { get; init; }
        public LlmException? Error { get; private set; }
        public Exception? Raw { get; private set; }
        public LlmCallStatus Status { get; set; } = LlmCallStatus.Ok;

        /// <summary>Maps any exception, records it, and returns what to throw.</summary>
        public Exception Fail(Exception e, CancellationToken userCt)
        {
            if (e is OperationCanceledException && userCt.IsCancellationRequested)
            {
                Status = LlmCallStatus.Cancelled;
                Raw = e;
                return e;
            }
            var le = e as LlmException ?? ErrorClassifier.FromTransport(e, client.Provider.Name);
            if (le.Kind == LlmErrorKind.QuotaExhausted && le.Attempts > 0)
                client._options.QuotaGate.Block(client.Endpoint, Model, le);
            if (le.Kind == LlmErrorKind.RateLimited && le.RetryAfter is { } ra && ra > client.Endpoint.MaxRetryAfter)
                client._options.QuotaGate.Block(client.Endpoint, Model, le);
            le.Attempts = Math.Max(Attempts, le.Attempts == 0 ? 0 : 1);
            Status = LlmCallStatus.Failed;
            Error = le;
            Raw = e;
            return le;
        }

        public async Task RecordAsync()
        {
            if (client._options.Recorder is not { } recorder) return;
            try
            {
                var r = Response;
                var record = new LlmCallRecord
                {
                    Operation = Operation,
                    Provider = client.Endpoint.Kind,
                    Endpoint = AllmHttp.Describe(client.Endpoint.BaseUrl),
                    Purpose = Purpose,
                    RequestedModel = requestedModel,
                    Model = r?.Model ?? AnsweredModel ?? Model,
                    StartedAt = _startedAt,
                    Duration = Stopwatch.GetElapsedTime(_start),
                    Status = Status,
                    Attempts = Math.Max(Attempts, Status == LlmCallStatus.Ok ? 1 : 0),
                    SystemFingerprint = r?.SystemFingerprint,
                    Usage = r?.Usage ?? Usage,
                    FinishReason = r?.FinishReason,
                    ToolCallCount = r?.ToolCalls.Count ?? 0,
                    InputCount = InputCount,
                    ErrorKind = Error?.Kind,
                    HttpStatus = Error?.HttpStatus ?? r?.HttpStatus,
                    ErrorMessage = Error?.ProviderMessage ?? Error?.Message,
                    Notes = r?.Notes ?? Notes,
                    RequestBody = bodies && Request is not null ? BodyRecorder.Request(Request) : null,
                    ResponseBody = bodies ? (r is not null ? BodyRecorder.Response(r) : Error?.ErrorBody) : null,
                    WireRequest = Wire?.Request(client.Endpoint.ApiKey),
                    WireResponse = Wire?.Response(client.Endpoint.ApiKey),
                    Exception = Status == LlmCallStatus.Failed ? Error : null,
                };
                await recorder.RecordAsync(record).ConfigureAwait(false);
            }
            catch (Exception e)
            {
                client._options.OnRecorderError?.Invoke(e);
            }
        }
    }
}

/// <summary>Serialises requests and answers for the recorder, with images and keys left out (D9, LLM-024).</summary>
public static class BodyRecorder
{
    public const string ImageMarker = "(image not recorded)";

    public static string Request(LlmRequest r)
    {
        var o = new JsonObject
        {
            ["model"] = r.Model,
            ["purpose"] = r.Purpose,
            ["temperature"] = r.Temperature,
            ["top_p"] = r.TopP,
            ["max_tokens"] = r.MaxTokens,
            ["reasoning_effort"] = r.ReasoningEffort?.ToString(),
            ["output"] = r.Output.Kind.ToString(),
            ["tools"] = r.Tools is null ? null : new JsonArray(r.Tools.Select(t => (JsonNode)t.Name).ToArray()),
            ["messages"] = new JsonArray(r.Messages.Select(m =>
            {
                var mo = new JsonObject { ["role"] = m.Role.ToString().ToLowerInvariant(), ["text"] = m.Text };
                if (m.Images is { Count: > 0 }) mo["images"] = new JsonArray(m.Images.Select(_ => (JsonNode)ImageMarker).ToArray());
                if (m.ToolCalls is { Count: > 0 }) mo["tool_calls"] = new JsonArray(m.ToolCalls.Select(c => (JsonNode)new JsonObject { ["id"] = c.Id, ["name"] = c.Name, ["arguments"] = c.ArgumentsJson }).ToArray());
                if (m.ToolCallId is not null) mo["tool_call_id"] = m.ToolCallId;
                return (JsonNode)mo;
            }).ToArray()),
        };
        return o.ToJsonString(new JsonSerializerOptions { DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull });
    }

    public static string Response(LlmResponse r) => new JsonObject
    {
        ["text"] = r.Text,
        ["reasoning"] = r.Reasoning,
        ["finish"] = r.FinishReason.ToString(),
        ["tool_calls"] = new JsonArray(r.ToolCalls.Select(c => (JsonNode)new JsonObject { ["id"] = c.Id, ["name"] = c.Name, ["arguments"] = c.ArgumentsJson }).ToArray()),
    }.ToJsonString();
}
