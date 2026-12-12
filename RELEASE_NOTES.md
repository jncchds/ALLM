# Release Notes

## v0.1.0 — 2026-12-12

- feat: one client (`AllmFactory.Create`) for OpenAI-compatible servers (LM Studio, llama.cpp, vLLM), OpenAI, OpenRouter, Ollama, Gemini (native and its OpenAI layer) and Anthropic
- feat: chat, streaming, tools, image input, JSON schema output, reasoning, embeddings, transcription and model listing, each where the provider has it
- feat: timeouts with an idle timer for streams, retries with separate budgets for busy servers and rate limits, a gate after a spent quota, and parameters a server refuses dropped and remembered
- feat: hooks for recording calls and for budgets; prompts and answers are recorded only when asked for
- feat: helpers for think tags, JSON in prose, truncated JSON, tool calls written as text, a tool loop and validate-and-retry
- feat: `Allm.Images`: image generation with Z-Image, Unsloth Studio and OpenAI-style servers
- feat: `Allm.Extensions.AI`: any client as a Microsoft.Extensions.AI `IChatClient` or embedding generator
- feat: `Allm.Testing`: a fake server that reproduces provider quirks, and conformance cases for your own client
