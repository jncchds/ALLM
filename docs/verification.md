# What was measured

Questions that decided the design, answered by tests in `tests/Allm.Providers.Tests/VerificationTests.cs` over a real local socket.

| Question | Answer | What Allm does |
|---|---|---|
| Does `HttpClient.Timeout` cut a streamed body? | No. With `ResponseHeadersRead` a 3 s body is read to the end under a 1 s timeout. It doesn't catch a stalled stream either | Its own timer: a limit for the first chunk, then an idle limit between chunks |
| Does the OpenAI SDK retry a 429 by itself? | Yes, 3 retries (4 requests), for a spent daily quota too | Turns SDK retries off; a spent quota costs one call |

## Verified against real servers

| Date | Provider | Version | Passed |
|---|---|---|---|
| 2026-12-18 | LM Studio (`OpenAiCompatible`), `gemma-4-12b-it-qat` and `text-embedding-nomic-embed-text-v2-moe`, run by the abook project | 0.1.0 packages | Model list; embeddings (identical to the raw API with `ApplyTaskPrefix = false`); streaming with separate reasoning and real usage; a JSON schema answer; cancel |

## Not verified against real providers

Everything is tested against the fake server in `Allm.Testing`, which follows the providers' documented formats and the quirks our projects hit. This repository's tests never call a real provider, and none but the one above has been tried live, so the Gemini changes in 0.1.1 are tested against the fake server only. Try each provider once when a project adopts it.
