# What was measured

Questions that decided the design, answered by tests in `tests/Allm.Providers.Tests/VerificationTests.cs` over a real local socket.

| Question | Answer | What Allm does |
|---|---|---|
| Does `HttpClient.Timeout` cut a streamed body? | No. With `ResponseHeadersRead` a 3 s body is read to the end under a 1 s timeout. It doesn't catch a stalled stream either | Its own timer: a limit for the first chunk, then an idle limit between chunks |
| Does the OpenAI SDK retry a 429 by itself? | Yes, 3 retries (4 requests), for a spent daily quota too | Turns SDK retries off; a spent quota costs one call |

## Not verified against real providers

Everything is tested against the fake server in `Allm.Testing`, which follows the providers' documented formats and the quirks our projects hit. No provider has been called with a real key or a real local server in this repository's tests. Try each provider once when a project adopts it.
