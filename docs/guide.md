# Guide

## Configuration

- Keep one `LlmEndpoint` per role: generation, utility, embedding, vision, transcription. Let an empty utility endpoint fall back to generation.
- Clients are cheap to make; connections are pooled for the whole process. Share one `AllmClientOptions`.
- Set `ReasoningEffort` explicitly on JSON tasks, usually `None`: a thinking model can spend a tight `MaxTokens` before it writes anything (LLM-002).
- Slow local model: set a long `Timeout` and `RetryTimeouts = false`. Otherwise a timeout is retried `MaxRetries` times, and each retry sends the whole prompt again.

## Keys

Allm only sends the key it is given. In your project: encrypt it at rest, never return it to the browser (show a masked tail), and require HTTPS for hosts that aren't local.

## Errors

| `LlmException.Kind` | What to do |
|---|---|
| `Busy`, `RateLimited`, `ServerError`, `Timeout`, `Unreachable` | Already retried (`Timeout` only with `RetryTimeouts`, the default). Offer "try again" |
| `QuotaExhausted` | Not retried. Further calls with the same key fail at once until the quota resets; say so |
| `ContextTooLong` | Shorten the history and call again |
| `Auth` | The provider refused the key. Don't pass a 401 on to your own web client, which would sign the user out; return 502 with a reason (LLM-019) |
| `Filtered` | The provider blocked the prompt |
| `BadResponse` | The answer was unusable: an error in a 200, no choices, broken stream |

Show users your own text. `ProviderMessage` is capped and fit for logs; `ErrorBody` may echo the prompt.

## Tools

- Offer tools only to calls that need them. Some local models answer nothing at all when offered a list they have no use for (LLM-011).
- Keep schemas flat for local servers; nested ones have crashed LM Studio (LLM-012).
- Send the assistant message back with `response.ToAssistantMessage()`. It carries the Gemini and Anthropic signatures those APIs check.
- `ToolLoop` does this for you, answers malformed calls as refused, and falls back to tools described in the prompt when a provider has none.

## JSON answers

Check `IsTruncated` first (LLM-006). Then `JsonExtract.Find`, `LenientJson` for parsing, and your own validation: a schema is a request, not a promise (LLM-013). `PartialJson.SalvageArray` keeps the finished elements of a cut array; `SalvageArrayJson` returns them as JSON text. `ValidateAndRetry` sends the reason for a rejection back to the model. Count answers you couldn't parse; never treat them as "nothing found" (LLM-014).

## Streaming

`LlmStreamChunk.FinishReason` arrives on a chunk of its own after the last delta, when the model has finished; `Completed` follows with usage, sometimes noticeably later. If the user stops in between, the text is already complete, so count it as completed and not as stopped. Cancelling still throws `OperationCanceledException` and the call is recorded as cancelled, without usage.

To show one field of a JSON answer while it streams, push each `TextDelta` into a `StreamingJsonField("reply")` and show what it returns. With `PassPlainText = true` an answer that ignored the format is shown as it is. `Value` keeps the text so far if the stream is stopped.

## Downloading a model (Ollama)

```csharp
await foreach (var p in client.PullAsync("qwen3:8b", ct))
    Show(p.Status, p.Completed, p.Total); // bytes of the current layer; null when Ollama sends none
```

- The loop ends normally only when the download succeeded. An unknown model is `NotFound`; other failures Ollama reports are `BadResponse`, with its words in `ProviderMessage`.
- `Timeout` limits the wait for the first line and `IdleTimeout` the gap between lines, not the download. While Ollama verifies a big model it says nothing; the longer of the two applies then, so don't set both short.
- Cancelling stops the download. Pulling again resumes it.
- Other providers throw `NotSupported`.

## Recording and privacy

Implement `ILlmCallRecorder` and write to your own table. Records hold the model, duration, status, tokens and notes. Prompts and answers are in them only with `RecordBodies = true`, and images and keys never are. If you store bodies, delete them after a while (LLM-024).

Each record with bodies has them twice. `RequestBody` and `ResponseBody` are Allm's own form, the same for every provider. `WireRequest` and `WireResponse` (chat only) are what went over the wire, to debug a prompt:

- They are the JSON as sent and received, tool schemas included, for the last attempt. Only images, audio and other base64 files are replaced, by `(image not recorded)`.
- A failed call has the request that failed and the provider's error body. After a timeout `WireResponse` is null, or what a stream had sent until it stalled.
- For a stream `WireResponse` is the raw stream text. Recording it doesn't delay the chunks.

`SystemFingerprint`, on the record and on `LlmResponse`, is the `system_fingerprint` of OpenAI-shaped providers. Many send none; it is null then. Store it beside `Model` when you need to know which build answered.

## Caching answers

Include the model, the prompt version and all inputs in the cache key (LLM-023).

## Language

Text in languages other than English takes more tokens; raise caps for it. Keep ids and enum values out of "answer in language X" instructions (LLM-021).

## Known issues

`known-issues/catalogue.json` lists every provider bug the projects hit: when it applies, the symptom, the fix, and patterns to find it. To check a project that doesn't use Allm yet:

`node tools/allm-check.mjs <project folder>`

A hit means "look here", not "this is a bug".

## Testing your own client

`FakeLlmServer` is an `HttpMessageHandler` (or a local listener) that speaks all four wire formats. Pass it as `AllmClientOptions.Handler`. `Quirks.All` with `Conformance.CheckAsync` runs every catalogued quirk against your client. `FakeReply.Pull`, `PullFails` and `PullEndsEarly` script model downloads.
