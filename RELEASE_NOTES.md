# Release Notes

## v0.1.4 — 2027-01-01

- feat: `LlmResponse.SystemFingerprint` and `LlmCallRecord.SystemFingerprint`: the `system_fingerprint` an OpenAI-shaped provider sent, streamed or not
- feat: `LlmCallRecord.WireRequest` and `WireResponse`: the JSON as sent to and received from the provider, for chat with every provider, failures included. Only with `RecordBodies`; images, audio and keys are left out
- feat: `FakeReply.SystemFingerprint` in `FakeLlmServer`
- fix: a provider that keeps answering 429 with `Retry-After` no longer makes a call retry forever; `MaxRateLimitRetries` counts those too (fixes LLM-005)

## v0.1.3 — 2026-12-20

- feat: `StreamingJsonField.PassPlainText` passes an answer that isn't JSON through unchanged
- feat: `StreamingJsonField.IsJson` and `Value`: whether a JSON object was found, and the text read so far, for answers that were stopped or broken
- fix: `StreamingJsonField` reads only a top-level key, not the same name in a nested object or inside a string
- fix: `StreamingJsonField` no longer throws on a malformed `\u` escape; it gives U+FFFD
- fix: `StreamingJsonField` no longer rereads everything on each push while it looks for the key

## v0.1.2 — 2026-12-20

- feat: streams tell that the model has finished as soon as the provider says so, before usage arrives: `LlmStreamChunk.FinishReason` and `RawFinishReason` on a chunk of their own, for every provider
- feat: `ResponseBuilder.FinishKnown` gives that chunk to your own `ILlmProvider`
- fix: cancelling during a stream always throws `OperationCanceledException`, also when the closed connection fails first; it could come out as `Unreachable` (fixes LLM-018)

## v0.1.1 — 2026-12-18

- fix: a spent quota blocks only the API key that spent it, not every user of the same endpoint (fixes LLM-005)
- fix: streams no longer lose the end of a text that looks like the start of a think tag, such as a last `<` (fixes LLM-015)
- fix: Gemini returns its thoughts when no `ReasoningEffort` is set; `LlmRequest.IncludeReasoning = false` turns that off (fixes LLM-015)
- fix: Gemini accepts a request that has only system messages
- fix: `PartialJson.SalvageArray` finds the array of objects behind brackets in prose, such as "the [requested] list" (fixes LLM-013)
- fix: OpenAI-compatible endpoints accept an address that ends in `/chat/completions`
- feat: `RetryTimeouts = false` on `LlmEndpoint` and `ImageEndpoint` fails on the first timeout instead of sending the prompt again
- feat: `PartialJson.SalvageArrayJson` returns the salvaged array as JSON text
- feat: `LenientJson.Text` and `LenientJson.Int` read a field however the model wrote it: lists as text, "Chapter 3" as 3
- feat: `LlmModelInfo.SizeBytes`, filled for Ollama
- feat: `PullAsync` (`ILlmModelPuller`) downloads a model on Ollama and reports its progress
- feat: `FakeLlmServer` answers Ollama's `/api/pull`: `FakeReply.Pull`, `PullFails` and `PullEndsEarly`

## v0.1.0 — 2026-12-12

- feat: one client (`AllmFactory.Create`) for OpenAI-compatible servers (LM Studio, llama.cpp, vLLM), OpenAI, OpenRouter, Ollama, Gemini (native and its OpenAI layer) and Anthropic
- feat: chat, streaming, tools, image input, JSON schema output, reasoning, embeddings, transcription and model listing, each where the provider has it
- feat: timeouts with an idle timer for streams, retries with separate budgets for busy servers and rate limits, a gate after a spent quota, and parameters a server refuses dropped and remembered
- feat: hooks for recording calls and for budgets; prompts and answers are recorded only when asked for
- feat: helpers for think tags, JSON in prose, truncated JSON, tool calls written as text, a tool loop and validate-and-retry
- feat: `Allm.Images`: image generation with Z-Image, Unsloth Studio and OpenAI-style servers
- feat: `Allm.Extensions.AI`: any client as a Microsoft.Extensions.AI `IChatClient` or embedding generator
- feat: `Allm.Testing`: a fake server that reproduces provider quirks, and conformance cases for your own client
