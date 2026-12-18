# SDK choices

An official or established SDK is used wherever it covers what the projects need. Raw HTTP is used where it doesn't. Versions are pinned in `Directory.Packages.props`.

| Provider | Transport | Why |
|---|---|---|
| OpenAI | `OpenAI` SDK | Covers everything used: chat, streaming, tools, images, schemas, embeddings, transcription, models |
| OpenAI-compatible, OpenRouter, Gemini's OpenAI layer | raw HTTP | These servers send what the SDK drops or rejects: `reasoning_content` and `reasoning`, an error object in a 200, `tool_calls: []` beside text, tool calls as text. They also need body fields the SDK has no place for (OpenRouter `models` and `reasoning`) |
| Ollama | `OllamaSharp` | Covers chat, thinking, tools, images, schemas, embeddings, models. Unloading a model is one raw call. Downloading one is raw too: Ollama reports a failed download inside a 200 stream, and its own words must reach the caller |
| Gemini | `Google.GenAI` | Covers chat, streaming, thinking budgets, thought signatures, tools, images, JSON schemas, embeddings, models |
| Anthropic | `Anthropic` SDK | Covers chat, streaming, thinking, effort, tools, images, schemas, models. The request body is built as JSON and handed to the SDK, so schemas pass unchanged and `ExtraBody` can add any field |
| Z-Image, Unsloth Studio, OpenAI-style images | raw HTTP | The first two have no SDK; the third is one call |

The same rules hold for every SDK:

- It gets Allm's `HttpClient`, so all share one socket pool (LLM-017) and errors are classified before the SDK sees them.
- Its own retries are off and its timeout is infinite. Allm's pipeline owns both (LLM-001, LLM-005).
- The key is passed in explicitly, so no SDK picks one up from environment variables.

## What each provider cannot send

Allm never drops a parameter silently: `LlmResponse.Notes` names what was left out.

| Provider | Not sent |
|---|---|
| Ollama | `ToolChoice` |
| Gemini | thinking settings for Gemma, Gemini 1.x and 2.0, which refuse them; `ExtraBody` |
| Anthropic | `Temperature` and `TopP` (removed in API version 2026-10-21, which the SDK uses), both penalties, `Seed`. JSON mode without a schema is asked for in the system prompt |

## Reasoning effort

| Provider | None | Low | Medium | High |
|---|---|---|---|---|
| OpenAI, compatible, Gemini's OpenAI layer | `reasoning_effort` `none` | `low` | `medium` | `high` |
| OpenRouter | `reasoning.enabled: false` | `effort: low` | `medium` | `high` |
| Ollama | `think: false` (gpt-oss: `low`) | `think: true` (gpt-oss: `low`) | `true` / `medium` | `true` / `high` |
| Gemini thinking budget, added to `maxOutputTokens` | 0 (128 for Pro) | 1024 | 8192 | 24576 |
| Anthropic, Claude 4.6 and later | effort `low` | adaptive thinking, effort `low` | `medium` | `high` |
| Anthropic, older models: thinking budget, added to `max_tokens` | no thinking | 1024 | 8192 | 24576 |

A null effort leaves the model's own default in place. Only Gemini 2.5 and later get anything then: `includeThoughts` without a budget, because they think anyway and hide it otherwise. A model that refuses it gets the request again without it; `IncludeReasoning = false` never asks. On recent Claude models "none" still allows some thinking, because they can't switch it off.
