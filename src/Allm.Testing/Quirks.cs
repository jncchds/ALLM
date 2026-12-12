using Allm.Output;

namespace Allm.Testing;

public enum QuirkOperation { Chat, Stream, Embed }

/// <summary>
/// One conformance case: a provider quirk from the known-issue catalogue, how to make the fake
/// produce it, and what a correct client does with it. A project runs its own LLM entry point
/// against each case (<c>[Theory] [MemberData]</c> over <see cref="Quirks.All"/>); a new catalogue
/// entry adds a case, so a project that updates Allm.Testing sees a new failing test until it
/// handles it.
/// </summary>
public sealed record ConformanceQuirk
{
    public required string Name { get; init; }

    /// <summary>The catalogue id, for example LLM-007.</summary>
    public required string IssueId { get; init; }

    public required string Description { get; init; }

    public required Action<FakeLlmServer> Arrange { get; init; }

    public QuirkOperation Operation { get; init; } = QuirkOperation.Chat;

    /// <summary>The request should offer the tool <see cref="Quirks.ToolName"/>.</summary>
    public bool NeedsTools { get; init; }

    /// <summary>The request should ask for JSON.</summary>
    public bool NeedsJson { get; init; }

    /// <summary>The kinds a correct client fails with, or empty when it should succeed.</summary>
    public IReadOnlyList<LlmErrorKind> ExpectedErrors { get; init; } = [];

    /// <summary>What a correct answer satisfies (null when the case should fail).</summary>
    public Func<LlmResponse, bool>? ExpectAnswer { get; init; }

    /// <summary>What a correct embedding result satisfies, for <see cref="QuirkOperation.Embed"/> cases.</summary>
    public Func<IReadOnlyList<string>, EmbeddingResponse, bool>? ExpectEmbeddings { get; init; }

    /// <summary>The most HTTP calls a correct client makes. Null means not checked.</summary>
    public int? MaxCalls { get; init; }

    /// <summary>The fewest HTTP calls a correct client makes. Null means not checked.</summary>
    public int? MinCalls { get; init; }

    /// <summary>Dialects the case applies to. Empty means all.</summary>
    public IReadOnlyList<FakeDialect> Dialects { get; init; } = [];

    public bool AppliesTo(FakeDialect d) => Dialects.Count == 0 || Dialects.Contains(d);

    public override string ToString() => $"{IssueId} {Name}";
}

/// <summary>The conformance cases.</summary>
public static class Quirks
{
    public const string Answer = "The answer is 42.";
    public const string Thought = "First I consider the question carefully.";
    public const string Json = "{\"name\":\"Ada\",\"age\":36}";
    public const string ToolName = "lookup";
    public const string ToolArgs = "{\"query\":\"weather\"}";

    private static bool IsAnswer(LlmResponse r) => r.Text.Trim() == Answer;

    public static readonly IReadOnlyList<ConformanceQuirk> All =
    [
        new()
        {
            Name = "ErrorIn200", IssueId = "LLM-007",
            Description = "HTTP 200 whose body is {\"error\":...} (OpenRouter, LiteLLM).",
            Arrange = s => s.Enqueue(new FakeReply { Text = Answer, Quirks = FakeQuirk.ErrorIn200 }),
            ExpectedErrors = [LlmErrorKind.BadResponse, LlmErrorKind.ServerError],
            Dialects = [FakeDialect.OpenAi],
        },
        new()
        {
            Name = "EmptyChoices", IssueId = "LLM-007",
            Description = "HTTP 200 with choices: [] / candidates: [].",
            Arrange = s => s.Enqueue(new FakeReply { Text = Answer, Quirks = FakeQuirk.EmptyChoices }),
            ExpectedErrors = [LlmErrorKind.BadResponse],
            Dialects = [FakeDialect.OpenAi, FakeDialect.Gemini],
        },
        new()
        {
            Name = "EmptyToolCallsBesideContent", IssueId = "LLM-008",
            Description = "\"tool_calls\": [] next to plain content (LM Studio).",
            Arrange = s => s.Enqueue(new FakeReply { Text = Answer, Quirks = FakeQuirk.EmptyToolCallsBesideContent }),
            NeedsTools = true,
            ExpectAnswer = r => IsAnswer(r) && r.ToolCalls.Count == 0,
            Dialects = [FakeDialect.OpenAi],
        },
        new()
        {
            Name = "ToolCallAsText", IssueId = "LLM-009",
            Description = "Tool call written into content as <|tool_call|>call:name({...})<|tool_call|> (LM Studio + Gemma).",
            Arrange = s => s.Enqueue(new FakeReply { Text = Answer, ToolCalls = [new(ToolName, ToolArgs)], Quirks = FakeQuirk.ToolCallAsText }),
            NeedsTools = true,
            ExpectAnswer = r => r.ToolCalls.Count == 1 && r.ToolCalls[0].Name == ToolName && !r.Text.Contains("tool_call", StringComparison.Ordinal),
        },
        new()
        {
            Name = "MalformedToolArguments", IssueId = "LLM-010",
            Description = "One tool call's arguments are not JSON.",
            Arrange = s => s.Enqueue(new FakeReply { ToolCalls = [new(ToolName, ToolArgs)], Quirks = FakeQuirk.MalformedToolArguments }),
            NeedsTools = true,
            ExpectAnswer = r => r.ToolCalls.Count == 1 && r.ToolCalls[0].Arguments is null,
            Dialects = [FakeDialect.OpenAi],
        },
        new()
        {
            Name = "ThinkInContent", IssueId = "LLM-015",
            Description = "<think>...</think> inline before the answer.",
            Arrange = s => s.Enqueue(new FakeReply { Text = Answer, Reasoning = Thought, Quirks = FakeQuirk.ThinkInContent }),
            ExpectAnswer = r => IsAnswer(r) && r.Reasoning?.Contains(Thought, StringComparison.Ordinal) == true,
        },
        new()
        {
            Name = "LoneCloseThink", IssueId = "LLM-015",
            Description = "Reasoning, then a lone </think> (the template opened the block).",
            Arrange = s => s.Enqueue(new FakeReply { Text = Answer, Reasoning = Thought, Quirks = FakeQuirk.LoneCloseThink }),
            ExpectAnswer = r => IsAnswer(r) && r.Reasoning?.Contains(Thought, StringComparison.Ordinal) == true,
        },
        new()
        {
            Name = "ReasoningSeparate", IssueId = "LLM-015",
            Description = "Reasoning in the provider's own field (reasoning_content, thinking, thought parts, thinking blocks).",
            Arrange = s => s.Enqueue(FakeReply.WithReasoning(Answer, Thought)),
            ExpectAnswer = r => IsAnswer(r) && r.Reasoning?.Contains(Thought, StringComparison.Ordinal) == true,
        },
        new()
        {
            Name = "ReasoningField", IssueId = "LLM-015",
            Description = "OpenAI-shaped reasoning in \"reasoning\" instead of \"reasoning_content\".",
            Arrange = s => s.Enqueue(new FakeReply { Text = Answer, Reasoning = Thought, Quirks = FakeQuirk.ReasoningField }),
            ExpectAnswer = r => IsAnswer(r) && r.Reasoning?.Contains(Thought, StringComparison.Ordinal) == true,
            Dialects = [FakeDialect.OpenAi],
        },
        new()
        {
            Name = "FencedAndProseJson", IssueId = "LLM-013",
            Description = "JSON inside a ```json fence with prose around it.",
            Arrange = s => s.Enqueue(new FakeReply { Text = Json, Quirks = FakeQuirk.FencedJson | FakeQuirk.ProseAroundJson }),
            NeedsJson = true,
            ExpectAnswer = r => JsonExtract.Find(r.Text) is { } j && j.Contains("Ada", StringComparison.Ordinal),
        },
        new()
        {
            Name = "Truncated", IssueId = "LLM-006",
            Description = "Answer cut by the token cap (finish_reason=length, MAX_TOKENS, max_tokens).",
            Arrange = s => s.Enqueue(FakeReply.Truncated("{\"items\":[{\"a\":1},{\"a\":2},{\"a\":")),
            NeedsJson = true,
            ExpectAnswer = r => r.IsTruncated && PartialJson.SalvageArray(r.Text, "items").Items.Count == 2,
        },
        new()
        {
            Name = "QuotaPerDay", IssueId = "LLM-005",
            Description = "429 for a spent per-day quota. Must not be retried.",
            Arrange = s => s.Enqueue(FakeReply.Fail(FakeErrorKind.QuotaPerDay, TimeSpan.FromSeconds(30))),
            ExpectedErrors = [LlmErrorKind.QuotaExhausted],
            MaxCalls = 1,
        },
        new()
        {
            Name = "RateLimitedThenOk", IssueId = "LLM-005",
            Description = "429 per-minute with Retry-After, then success. Retried after the wait.",
            Arrange = s => s.Enqueue(FakeReply.Fail(FakeErrorKind.RateLimited, TimeSpan.FromMilliseconds(10)), FakeReply.Ok(Answer)),
            ExpectAnswer = IsAnswer,
            MinCalls = 2,
            MaxCalls = 2,
        },
        new()
        {
            Name = "BusyThenOk", IssueId = "LLM-005",
            Description = "503 / 529 overloaded, then success. Retried with backoff.",
            Arrange = s => s.Enqueue(FakeReply.Fail(FakeErrorKind.Busy), FakeReply.Ok(Answer)),
            ExpectAnswer = IsAnswer,
            MinCalls = 2,
            MaxCalls = 2,
        },
        new()
        {
            Name = "ContextTooLong", IssueId = "LLM-006",
            Description = "400 context length exceeded: a clear kind, not a generic 400.",
            Arrange = s => s.Enqueue(FakeReply.Fail(FakeErrorKind.ContextTooLong)),
            ExpectedErrors = [LlmErrorKind.ContextTooLong],
            MaxCalls = 1,
        },
        new()
        {
            Name = "Unauthorized", IssueId = "LLM-019",
            Description = "401 from the provider: Auth, not retried.",
            Arrange = s => s.Enqueue(FakeReply.Fail(FakeErrorKind.Unauthorized)),
            ExpectedErrors = [LlmErrorKind.Auth],
            MaxCalls = 1,
        },
        new()
        {
            Name = "ReasoningParamRejected", IssueId = "LLM-004",
            Description = "The server refuses the reasoning parameter. Resent once without it.",
            Arrange = s => s.RejectParam(LlmParam.ReasoningEffort),
            ExpectAnswer = r => r.Notes.Any(n => n.Contains("ReasoningEffort", StringComparison.Ordinal)),
            MaxCalls = 2,
        },
        new()
        {
            Name = "TemperatureRejected", IssueId = "LLM-004",
            Description = "The server refuses temperature (reasoning models). Resent once without it.",
            Arrange = s => s.RejectParam(LlmParam.Temperature),
            ExpectAnswer = r => r.Notes.Any(n => n.Contains("Temperature", StringComparison.Ordinal)),
            MaxCalls = 2,
        },
        new()
        {
            Name = "JsonSchemaRejected", IssueId = "LLM-004",
            Description = "The server refuses json_schema. Resent in JSON-object mode.",
            Arrange = s => s.RejectParam(LlmParam.JsonSchema),
            NeedsJson = true,
            ExpectAnswer = r => r.Notes.Any(n => n.Contains("JsonSchema", StringComparison.Ordinal)),
            MaxCalls = 2,
            Dialects = [FakeDialect.OpenAi, FakeDialect.Gemini, FakeDialect.Ollama],
        },
        new()
        {
            Name = "StreamStalls", IssueId = "LLM-001",
            Description = "The stream sends a few chunks, then nothing. The idle timer ends it.",
            Operation = QuirkOperation.Stream,
            Arrange = s => s.Enqueue(new FakeReply { Text = Answer + Answer + Answer, StallAfterChunks = 3, ChunkSize = 2 }),
            ExpectedErrors = [LlmErrorKind.Timeout],
            MaxCalls = 1,
        },
        new()
        {
            Name = "StreamDrops", IssueId = "LLM-018",
            Description = "The connection drops mid-stream. A failure, never retried after the first byte.",
            Operation = QuirkOperation.Stream,
            Arrange = s => s.Enqueue(new FakeReply { Text = Answer + Answer, DropAfterChunks = 3, ChunkSize = 2 }),
            ExpectedErrors = [LlmErrorKind.Unreachable, LlmErrorKind.BadResponse],
            MaxCalls = 1,
        },
        new()
        {
            Name = "StreamErrorEvent", IssueId = "LLM-007",
            Description = "An {\"error\":...} event in the middle of an OpenAI-shaped stream.",
            Operation = QuirkOperation.Stream,
            Arrange = s => s.Enqueue(new FakeReply { Text = Answer + Answer, Quirks = FakeQuirk.ErrorEventMidStream }),
            ExpectedErrors = [LlmErrorKind.BadResponse, LlmErrorKind.ServerError],
            MaxCalls = 1,
            Dialects = [FakeDialect.OpenAi],
        },
        new()
        {
            Name = "StreamOk", IssueId = "LLM-001",
            Description = "A normal stream, slow between chunks but within the idle limit.",
            Operation = QuirkOperation.Stream,
            Arrange = s => s.Enqueue(new FakeReply { Text = Answer, Reasoning = Thought, ChunkDelay = TimeSpan.FromMilliseconds(5) }),
            ExpectAnswer = r => IsAnswer(r) && r.Reasoning?.Contains(Thought, StringComparison.Ordinal) == true && r.Usage?.OutputTokens > 0,
        },
        new()
        {
            Name = "ShuffledEmbeddings", IssueId = "LLM-016",
            Description = "Embedding data[] in reverse order; vectors must follow index.",
            Operation = QuirkOperation.Embed,
            Arrange = s => s.Enqueue(new FakeReply { Quirks = FakeQuirk.ShuffledEmbeddings }),
            ExpectEmbeddings = (inputs, r) => r.Vectors.Count == inputs.Count
                && inputs.Select((t, i) => r.Vectors[i][0] >= t.Length).All(x => x),
            Dialects = [FakeDialect.OpenAi],
        },
        new()
        {
            Name = "MissingEmbedding", IssueId = "LLM-016",
            Description = "Fewer vectors than inputs: a failure, never a silent short list.",
            Operation = QuirkOperation.Embed,
            Arrange = s => s.Enqueue(new FakeReply { Quirks = FakeQuirk.MissingEmbedding }),
            ExpectedErrors = [LlmErrorKind.BadResponse],
        },
    ];

    /// <summary>For xUnit <c>[MemberData]</c>: one row per case name.</summary>
    public static IEnumerable<object[]> Names => All.Select(q => new object[] { q.Name });

    public static ConformanceQuirk Get(string name) => All.First(q => q.Name == name);
}
