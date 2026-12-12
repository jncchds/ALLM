using System.Text.Json;

namespace Allm.Testing;

/// <summary>
/// Runs one <see cref="ConformanceQuirk"/> against a client. Test-framework neutral: it returns
/// the reason a case failed, or null when the client handled it.
/// <code>
/// [Theory, MemberData(nameof(Quirks.Names), MemberType = typeof(Quirks))]
/// public async Task Handles(string name)
/// {
///     var server = new FakeLlmServer();
///     var client = MyFactory.Create(server.Endpoint(LlmProviderKind.OpenAiCompatible), server);
///     Assert.Null(await Conformance.CheckAsync(Quirks.Get(name), server, client));
/// }
/// </code>
/// </summary>
public static class Conformance
{
    /// <summary>The tool offered when a case needs tools.</summary>
    public static readonly LlmToolDefinition Tool = LlmToolDefinition.Create(Quirks.ToolName, "Looks something up.",
        "{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\"}},\"required\":[\"query\"]}");

    /// <summary>The schema asked for when a case needs JSON.</summary>
    public static readonly JsonElement Schema = JsonDocument.Parse(
        "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},\"age\":{\"type\":\"integer\"}},\"required\":[\"name\",\"age\"]}").RootElement.Clone();

    /// <summary>
    /// The request a case sends: a user question, temperature and reasoning effort set (so the
    /// rejection cases have something to reject), tools and a JSON schema when the case needs them.
    /// </summary>
    public static LlmRequest RequestFor(ConformanceQuirk quirk) => new()
    {
        Messages = [LlmMessage.System("You answer briefly."), LlmMessage.User("What is the answer?")],
        Temperature = 0.3f,
        ReasoningEffort = ReasoningEffort.Low,
        MaxTokens = 2000,
        Tools = quirk.NeedsTools ? [Tool] : null,
        Output = quirk.NeedsJson ? LlmOutputFormat.JsonSchema("person", Schema) : LlmOutputFormat.Text,
        Purpose = "conformance:" + quirk.Name,
    };

    public static readonly IReadOnlyList<string> EmbeddingInputs = ["alpha", "a much longer second input", "mid length"];

    /// <summary>Arranges the server, runs the case, and returns why it failed, or null.</summary>
    public static async Task<string?> CheckAsync(ConformanceQuirk quirk, FakeLlmServer server, ILlmChatClient? chat, ILlmEmbeddingClient? embed = null, CancellationToken cancellationToken = default)
    {
        quirk.Arrange(server);
        var before = server.CallCount;
        LlmResponse? response = null;
        EmbeddingResponse? embeddings = null;
        Exception? error = null;
        try
        {
            switch (quirk.Operation)
            {
                case QuirkOperation.Chat:
                    response = await (chat ?? throw new ArgumentNullException(nameof(chat))).CompleteAsync(RequestFor(quirk), cancellationToken).ConfigureAwait(false);
                    break;
                case QuirkOperation.Stream:
                    response = await (chat ?? throw new ArgumentNullException(nameof(chat))).StreamToEndAsync(RequestFor(quirk), cancellationToken: cancellationToken).ConfigureAwait(false);
                    break;
                case QuirkOperation.Embed:
                    embeddings = await (embed ?? throw new ArgumentNullException(nameof(embed)))
                        .EmbedAsync(new EmbeddingRequest { Inputs = EmbeddingInputs, ApplyTaskPrefix = false, Purpose = "conformance:" + quirk.Name }, cancellationToken).ConfigureAwait(false);
                    break;
            }
        }
        catch (Exception e) when (e is not OperationCanceledException || !cancellationToken.IsCancellationRequested)
        {
            error = e;
        }

        var calls = server.CallCount - before;
        if (quirk.MaxCalls is { } max && calls > max) return $"{quirk}: {calls} HTTP calls, at most {max} expected.";
        if (quirk.MinCalls is { } min && calls < min) return $"{quirk}: {calls} HTTP calls, at least {min} expected.";

        if (quirk.ExpectedErrors.Count > 0)
        {
            if (error is null) return $"{quirk}: succeeded, but should fail with {string.Join(" or ", quirk.ExpectedErrors)}.";
            if (error is not LlmException le) return $"{quirk}: threw {error.GetType().Name} ({error.Message}), not an LlmException.";
            return quirk.ExpectedErrors.Contains(le.Kind) ? null : $"{quirk}: failed with {le.Kind}, expected {string.Join(" or ", quirk.ExpectedErrors)}. {le.Message}";
        }

        if (error is not null) return $"{quirk}: should succeed, threw {error.GetType().Name}: {error.Message}";
        if (response is not null && quirk.ExpectAnswer is { } expect && !expect(response))
            return $"{quirk}: answer not as expected. Text='{response.Text}' Reasoning='{response.Reasoning}' Calls={response.ToolCalls.Count} Finish={response.FinishReason} Notes=[{string.Join("; ", response.Notes)}]";
        if (embeddings is not null && quirk.ExpectEmbeddings is { } expectE && !expectE(EmbeddingInputs, embeddings))
            return $"{quirk}: embeddings not as expected.";
        return null;
    }
}
