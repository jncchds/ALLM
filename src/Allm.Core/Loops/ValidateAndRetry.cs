using System.Text;

namespace Allm.Loops;

/// <summary>What a validator says about an answer.</summary>
public sealed record Validation<T>(T? Value, IReadOnlyList<string> Problems)
{
    public bool Ok => Problems.Count == 0 && Value is not null;
    public static Validation<T> Accept(T value) => new(value, []);
    public static Validation<T> Reject(params string[] problems) => new(default, problems);
}

public sealed record ValidateResult<T>(T? Value, bool Ok, int Attempts, IReadOnlyList<string> Rejections, LlmResponse? Last);

/// <summary>
/// Ask, validate, and on rejection ask again with "your previous answer was rejected because..."
/// feedback (adate writers, DebtBot). A truncated answer (LLM-006) is a rejection with its own
/// reason. Quota errors stop at once; other transient errors are retried by the client pipeline.
/// </summary>
public static class ValidateAndRetry
{
    public static async Task<ValidateResult<T>> RunAsync<T>(
        ILlmChatClient client,
        LlmRequest request,
        Func<LlmResponse, Validation<T>> validate,
        int maxRetries = 2,
        CancellationToken cancellationToken = default)
    {
        var rejections = new List<string>();
        LlmResponse? last = null;
        var messages = request.Messages.ToList();
        for (var attempt = 1; attempt <= maxRetries + 1; attempt++)
        {
            last = await client.CompleteAsync(request with { Messages = messages }, cancellationToken).ConfigureAwait(false);
            Validation<T> v;
            if (last.IsTruncated) v = Validation<T>.Reject("The answer was cut off at the length limit. Write a shorter answer.");
            else
            {
                try { v = validate(last); }
                catch (LlmException e) { v = Validation<T>.Reject(e.Message); }
            }
            if (v.Ok) return new ValidateResult<T>(v.Value, true, attempt, rejections, last);

            rejections.AddRange(v.Problems);
            if (attempt > maxRetries) break;
            messages = request.Messages.ToList();
            messages.Add(LlmMessage.Assistant(last.Text));
            messages.Add(LlmMessage.User(Feedback(v.Problems)));
        }
        return new ValidateResult<T>(default, false, maxRetries + 1, rejections, last);
    }

    public static string Feedback(IEnumerable<string> problems)
    {
        var sb = new StringBuilder("## Your previous answer was rejected\n");
        foreach (var p in problems) sb.Append("- ").AppendLine(p);
        sb.Append("Answer again, fixing these problems.");
        return sb.ToString();
    }
}
