using System.Text;
using System.Text.Json.Nodes;
using Allm.Output;

namespace Allm.Testing;

/// <summary>Writes a <see cref="FakeReply"/> in the request's dialect.</summary>
internal static class FakeRenderer
{
    private static readonly DateTimeOffset Created = new(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);

    public static HttpResponseMessage Render(FakeRequest req, FakeReply reply, CancellationToken ct)
    {
        if (reply.RawStatus is { } rs) return HttpHelpers.Json(rs, reply.RawBody ?? "", reply.Headers);
        if (reply.Error is { } kind) return RenderError(req, reply, kind);

        return req.Operation switch
        {
            FakeOperation.Embeddings => HttpHelpers.Json(200, Embeddings(req, reply).ToJsonString(), reply.Headers),
            FakeOperation.Models => HttpHelpers.Json(200, Models(req, reply).ToJsonString(), reply.Headers),
            FakeOperation.Transcription => HttpHelpers.Json(200, new JsonObject { ["text"] = reply.Transcript ?? reply.Text ?? "" }.ToJsonString(), reply.Headers),
            FakeOperation.Chat when reply.Quirks.HasFlag(FakeQuirk.ErrorIn200) && !req.Stream =>
                HttpHelpers.Json(200, ErrorIn200Body(req, reply), reply.Headers),
            FakeOperation.Chat when req.Stream => Stream(req, reply, ct),
            FakeOperation.Chat => HttpHelpers.Json(200, Complete(req, reply).ToJsonString(), reply.Headers),
            FakeOperation.Pull when req.Stream => Send(PullLines(reply), "application/x-ndjson", reply),
            FakeOperation.Pull => reply.PullError is { } error
                ? HttpHelpers.Json(500, new JsonObject { ["error"] = error }.ToJsonString(), reply.Headers)
                : HttpHelpers.Json(200, "{\"status\":\"success\"}", reply.Headers),
            _ => HttpHelpers.Json(404, "{\"error\":\"not found\"}"),
        };
    }

    // ---------- shared pieces ----------

    private static string ModelOf(FakeRequest req, FakeReply reply) => reply.Model ?? req.Model ?? "fake-model";

    private static string Finish(FakeReply reply) => reply.Finish ?? (reply.ToolCalls.Count > 0 && !reply.Quirks.HasFlag(FakeQuirk.ToolCallAsText) ? "tool_calls" : "stop");

    /// <summary>The visible content after quirks.</summary>
    internal static string Content(FakeReply reply)
    {
        var content = reply.Text ?? "";
        var q = reply.Quirks;
        if (q.HasFlag(FakeQuirk.FencedJson)) content = "```json\n" + content + "\n```";
        if (q.HasFlag(FakeQuirk.ProseAroundJson)) content = "Here is the answer you asked for:\n" + content + "\nLet me know if you need anything else.";
        if (q.HasFlag(FakeQuirk.ThinkInContent)) content = "<think>" + (reply.Reasoning ?? "Let me think.") + "</think>\n" + content;
        if (q.HasFlag(FakeQuirk.LoneCloseThink)) content = (reply.Reasoning ?? "Let me think.") + "\n</think>\n" + content;
        if (q.HasFlag(FakeQuirk.ToolCallAsText))
            foreach (var c in reply.ToolCalls)
                content += $"<|tool_call|>call:{c.Name}({BareKeys(c.ArgumentsJson)})<|tool_call|>";
        return content;
    }

    /// <summary>Reasoning sent in a separate field (none when it is inline).</summary>
    private static string? SeparateReasoning(FakeReply reply) =>
        reply.Quirks.HasFlag(FakeQuirk.ThinkInContent) || reply.Quirks.HasFlag(FakeQuirk.LoneCloseThink) ? null : reply.Reasoning;

    private static IReadOnlyList<FakeToolCall> NativeCalls(FakeReply reply) =>
        reply.Quirks.HasFlag(FakeQuirk.ToolCallAsText) ? [] : reply.ToolCalls;

    private static string Args(FakeReply reply, int i, FakeToolCall c) =>
        i == 0 && reply.Quirks.HasFlag(FakeQuirk.MalformedToolArguments) ? "{\"query\": unquoted text" : c.ArgumentsJson;

    private static string CallId(FakeToolCall c, int i) => c.Id ?? $"call_{i + 1}";

    private static string BareKeys(string json)
    {
        var node = JsonNode.Parse(json) as JsonObject;
        if (node is null) return json;
        return "{" + string.Join(",", node.Select(kv => $"{kv.Key}:{kv.Value?.ToJsonString()}")) + "}";
    }

    private static IEnumerable<string> Pieces(string text, int size)
    {
        size = Math.Max(1, size);
        for (var i = 0; i < text.Length; i += size) yield return text.Substring(i, Math.Min(size, text.Length - i));
    }

    // ---------- non-streamed chat ----------

    private static JsonNode Complete(FakeRequest req, FakeReply reply) => req.Dialect switch
    {
        FakeDialect.Ollama => OllamaComplete(req, reply),
        FakeDialect.Gemini => GeminiComplete(req, reply),
        FakeDialect.Anthropic => AnthropicComplete(req, reply),
        _ => OpenAiComplete(req, reply),
    };

    private static JsonObject OpenAiUsage(FakeReply r) => new()
    {
        ["prompt_tokens"] = r.InputTokens,
        ["completion_tokens"] = r.OutputTokens,
        ["total_tokens"] = r.InputTokens + r.OutputTokens,
        ["completion_tokens_details"] = new JsonObject { ["reasoning_tokens"] = r.ReasoningTokens ?? 0 },
    };

    private static JsonObject OpenAiComplete(FakeRequest req, FakeReply reply)
    {
        var root = new JsonObject
        {
            ["id"] = "chatcmpl-fake",
            ["object"] = "chat.completion",
            ["created"] = Created.ToUnixTimeSeconds(),
            ["model"] = ModelOf(req, reply),
        };
        if (reply.SystemFingerprint is { } fingerprint) root["system_fingerprint"] = fingerprint;
        if (reply.Quirks.HasFlag(FakeQuirk.EmptyChoices))
        {
            root["choices"] = new JsonArray();
            return root;
        }
        var message = new JsonObject { ["role"] = "assistant", ["content"] = Content(reply) };
        if (SeparateReasoning(reply) is { } r)
            message[reply.Quirks.HasFlag(FakeQuirk.ReasoningField) ? "reasoning" : "reasoning_content"] = r;
        var calls = NativeCalls(reply);
        if (calls.Count > 0)
            message["tool_calls"] = new JsonArray(calls.Select((c, i) => (JsonNode)new JsonObject
            {
                ["id"] = CallId(c, i),
                ["type"] = "function",
                ["function"] = new JsonObject { ["name"] = c.Name, ["arguments"] = Args(reply, i, c) },
            }).ToArray());
        else if (reply.Quirks.HasFlag(FakeQuirk.EmptyToolCallsBesideContent))
            message["tool_calls"] = new JsonArray();
        root["choices"] = new JsonArray(new JsonObject
        {
            ["index"] = 0,
            ["message"] = message,
            ["logprobs"] = null,
            ["finish_reason"] = Finish(reply),
        });
        if (!reply.Quirks.HasFlag(FakeQuirk.NoUsage)) root["usage"] = OpenAiUsage(reply);
        return root;
    }

    private static string OllamaFinish(FakeReply r) => Finish(r) == "length" ? "length" : "stop";

    private static JsonObject OllamaMessage(FakeReply reply, string content, bool withCalls)
    {
        var m = new JsonObject { ["role"] = "assistant", ["content"] = content };
        if (SeparateReasoning(reply) is { } r && withCalls) m["thinking"] = r;
        var calls = NativeCalls(reply);
        if (withCalls && calls.Count > 0)
            m["tool_calls"] = new JsonArray(calls.Select((c, i) => (JsonNode)new JsonObject
            {
                ["function"] = new JsonObject
                {
                    ["name"] = c.Name,
                    ["arguments"] = JsonNode.Parse(i == 0 && reply.Quirks.HasFlag(FakeQuirk.MalformedToolArguments) ? "{}" : c.ArgumentsJson),
                },
            }).ToArray());
        return m;
    }

    private static JsonObject OllamaComplete(FakeRequest req, FakeReply reply)
    {
        var root = new JsonObject
        {
            ["model"] = ModelOf(req, reply),
            ["created_at"] = Created.ToString("O"),
            ["message"] = OllamaMessage(reply, reply.Quirks.HasFlag(FakeQuirk.EmptyChoices) ? "" : Content(reply), true),
            ["done"] = true,
            ["done_reason"] = OllamaFinish(reply),
            ["total_duration"] = 1000,
        };
        if (!reply.Quirks.HasFlag(FakeQuirk.NoUsage))
        {
            root["prompt_eval_count"] = reply.InputTokens;
            root["eval_count"] = reply.OutputTokens;
        }
        return root;
    }

    private static string GeminiFinish(FakeReply r) => Finish(r) switch
    {
        "length" => "MAX_TOKENS",
        "content_filter" => "SAFETY",
        _ => "STOP",
    };

    private static JsonObject GeminiUsage(FakeReply r) => new()
    {
        ["promptTokenCount"] = r.InputTokens,
        ["candidatesTokenCount"] = r.OutputTokens,
        ["totalTokenCount"] = r.InputTokens + r.OutputTokens + (r.ReasoningTokens ?? 0),
        ["thoughtsTokenCount"] = r.ReasoningTokens ?? 0,
    };

    private static JsonArray GeminiParts(FakeReply reply, string? reasoning, string content, bool calls)
    {
        var parts = new JsonArray();
        if (reasoning is { Length: > 0 }) parts.Add(new JsonObject { ["text"] = reasoning, ["thought"] = true });
        if (content.Length > 0) parts.Add(new JsonObject { ["text"] = content });
        if (calls)
            foreach (var (c, i) in NativeCalls(reply).Select((c, i) => (c, i)))
                parts.Add(new JsonObject
                {
                    ["functionCall"] = new JsonObject
                    {
                        ["id"] = CallId(c, i),
                        ["name"] = c.Name,
                        ["args"] = JsonNode.Parse(c.ArgumentsJson),
                    },
                });
        return parts;
    }

    private static JsonObject GeminiComplete(FakeRequest req, FakeReply reply)
    {
        var root = new JsonObject { ["modelVersion"] = ModelOf(req, reply), ["responseId"] = "fake-response" };
        if (reply.Blocked)
        {
            root["promptFeedback"] = new JsonObject { ["blockReason"] = "SAFETY" };
            root["usageMetadata"] = new JsonObject { ["promptTokenCount"] = reply.InputTokens, ["totalTokenCount"] = reply.InputTokens };
            return root;
        }
        if (reply.Quirks.HasFlag(FakeQuirk.EmptyChoices))
        {
            root["candidates"] = new JsonArray();
            return root;
        }
        root["candidates"] = new JsonArray(new JsonObject
        {
            ["content"] = new JsonObject { ["role"] = "model", ["parts"] = GeminiParts(reply, SeparateReasoning(reply), Content(reply), true) },
            ["finishReason"] = GeminiFinish(reply),
            ["index"] = 0,
        });
        if (!reply.Quirks.HasFlag(FakeQuirk.NoUsage)) root["usageMetadata"] = GeminiUsage(reply);
        return root;
    }

    private static string AnthropicStop(FakeReply r) => Finish(r) switch
    {
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        "content_filter" => "refusal",
        _ => "end_turn",
    };

    private static JsonObject AnthropicUsage(FakeReply r) => new()
    {
        ["input_tokens"] = r.InputTokens,
        ["output_tokens"] = r.OutputTokens,
        ["cache_creation_input_tokens"] = 0,
        ["cache_read_input_tokens"] = 0,
    };

    private static JsonObject AnthropicComplete(FakeRequest req, FakeReply reply)
    {
        var content = new JsonArray();
        if (SeparateReasoning(reply) is { } r)
            content.Add(new JsonObject { ["type"] = "thinking", ["thinking"] = r, ["signature"] = "fake-signature" });
        var text = reply.Quirks.HasFlag(FakeQuirk.EmptyChoices) ? "" : Content(reply);
        if (text.Length > 0) content.Add(new JsonObject { ["type"] = "text", ["text"] = text });
        foreach (var (c, i) in NativeCalls(reply).Select((c, i) => (c, i)))
            content.Add(new JsonObject
            {
                ["type"] = "tool_use",
                ["id"] = c.Id ?? $"toolu_{i + 1}",
                ["name"] = c.Name,
                ["input"] = JsonNode.Parse(c.ArgumentsJson),
            });
        return new JsonObject
        {
            ["id"] = "msg_fake",
            ["type"] = "message",
            ["role"] = "assistant",
            ["model"] = ModelOf(req, reply),
            ["content"] = content,
            ["stop_reason"] = AnthropicStop(reply),
            ["stop_sequence"] = null,
            ["usage"] = AnthropicUsage(reply),
        };
    }

    // ---------- streamed chat ----------

    private static HttpResponseMessage Stream(FakeRequest req, FakeReply reply, CancellationToken ct)
    {
        var (events, contentType) = req.Dialect switch
        {
            FakeDialect.Ollama => (OllamaStream(req, reply), "application/x-ndjson"),
            FakeDialect.Gemini => (GeminiStream(req, reply), "text/event-stream"),
            FakeDialect.Anthropic => (AnthropicStream(req, reply), "text/event-stream"),
            _ => (OpenAiStream(req, reply), "text/event-stream"),
        };
        return Send(events, contentType, reply);
    }

    private static HttpResponseMessage Send(List<string> events, string contentType, FakeReply reply)
    {
        var stream = new ProducerStream();
        _ = Task.Run(async () =>
        {
            var w = stream.Writer;
            try
            {
                var n = 0;
                foreach (var e in events)
                {
                    if (reply.StallAfterChunks is { } stall && n >= stall)
                    {
                        await Task.Delay(TimeSpan.FromMinutes(2), CancellationToken.None).ConfigureAwait(false);
                        w.TryComplete(new IOException("stalled stream timed out in the fake"));
                        return;
                    }
                    if (reply.DropAfterChunks is { } drop && n >= drop)
                    {
                        w.TryComplete(new IOException("The fake server dropped the connection mid-stream."));
                        return;
                    }
                    if (n > 0 && reply.ChunkDelay > TimeSpan.Zero) await Task.Delay(reply.ChunkDelay, CancellationToken.None).ConfigureAwait(false);
                    await w.WriteAsync(Encoding.UTF8.GetBytes(e), CancellationToken.None).ConfigureAwait(false);
                    n++;
                }
                w.TryComplete();
            }
            catch (Exception e)
            {
                w.TryComplete(e);
            }
        }, CancellationToken.None);
        var resp = HttpHelpers.Streaming(stream, contentType);
        HttpHelpers.AddHeaders(resp, reply.Headers);
        return resp;
    }

    // ---------- model download ----------

    private static readonly LlmPullProgress[] OrdinaryPull =
    [
        new("pulling manifest"),
        new("pulling 0123456789ab", 1000, null, "sha256:0123456789ab"),
        new("pulling 0123456789ab", 1000, 400, "sha256:0123456789ab"),
        new("pulling 0123456789ab", 1000, 1000, "sha256:0123456789ab"),
        new("verifying sha256 digest"),
        new("writing manifest"),
    ];

    private static List<string> PullLines(FakeReply reply)
    {
        var lines = (reply.PullSteps ?? OrdinaryPull).Select(p =>
        {
            var o = new JsonObject { ["status"] = p.Status };
            if (p.Digest is { } d) o["digest"] = d;
            if (p.Total is { } t) o["total"] = t;
            if (p.Completed is { } c) o["completed"] = c;
            return o;
        }).ToList();
        if (reply.PullError is { } error) lines.Add(new JsonObject { ["error"] = error });
        else if (!reply.PullCutOff) lines.Add(new JsonObject { ["status"] = LlmPullProgress.Success });
        return lines.Select(o => o.ToJsonString() + "\n").ToList();
    }

    private static string Sse(JsonNode data, string? evt = null) =>
        (evt is null ? "" : $"event: {evt}\n") + "data: " + data.ToJsonString() + "\n\n";

    private static List<string> OpenAiStream(FakeRequest req, FakeReply reply)
    {
        var model = ModelOf(req, reply);
        JsonObject Chunk(JsonObject delta, string? finish = null) => new()
        {
            ["id"] = "chatcmpl-fake",
            ["object"] = "chat.completion.chunk",
            ["created"] = Created.ToUnixTimeSeconds(),
            ["model"] = model,
            ["choices"] = new JsonArray(new JsonObject { ["index"] = 0, ["delta"] = delta, ["logprobs"] = null, ["finish_reason"] = finish }),
        };
        var list = new List<string>();
        if (reply.Quirks.HasFlag(FakeQuirk.ErrorIn200))
        {
            list.Add("data: " + ErrorIn200Body(req, reply) + "\n\n");
            return list;
        }
        list.Add(Sse(Chunk(new JsonObject { ["role"] = "assistant", ["content"] = "" })));
        if (!reply.Quirks.HasFlag(FakeQuirk.EmptyChoices))
        {
            var field = reply.Quirks.HasFlag(FakeQuirk.ReasoningField) ? "reasoning" : "reasoning_content";
            if (SeparateReasoning(reply) is { } r)
                foreach (var p in Pieces(r, reply.ChunkSize)) list.Add(Sse(Chunk(new JsonObject { [field] = p })));
            var content = Content(reply);
            var pieces = Pieces(content, reply.ChunkSize).ToList();
            for (var i = 0; i < pieces.Count; i++)
            {
                if (reply.Quirks.HasFlag(FakeQuirk.ErrorEventMidStream) && i == pieces.Count / 2)
                {
                    list.Add("data: {\"error\":{\"message\":\"Upstream provider failed mid-stream\",\"code\":502}}\n\n");
                    return list;
                }
                var delta = new JsonObject { ["content"] = pieces[i] };
                if (reply.Quirks.HasFlag(FakeQuirk.EmptyToolCallsBesideContent)) delta["tool_calls"] = new JsonArray();
                list.Add(Sse(Chunk(delta)));
            }
            foreach (var (c, i) in NativeCalls(reply).Select((c, i) => (c, i)))
            {
                list.Add(Sse(Chunk(new JsonObject
                {
                    ["tool_calls"] = new JsonArray(new JsonObject
                    {
                        ["index"] = i, ["id"] = CallId(c, i), ["type"] = "function",
                        ["function"] = new JsonObject { ["name"] = c.Name, ["arguments"] = "" },
                    }),
                })));
                foreach (var p in Pieces(Args(reply, i, c), 6))
                    list.Add(Sse(Chunk(new JsonObject
                    {
                        ["tool_calls"] = new JsonArray(new JsonObject { ["index"] = i, ["function"] = new JsonObject { ["arguments"] = p } }),
                    })));
            }
            list.Add(Sse(Chunk(new JsonObject(), Finish(reply))));
        }
        var includeUsage = req.Json?["stream_options"]?["include_usage"]?.GetValue<bool>() == true;
        if (includeUsage && !reply.Quirks.HasFlag(FakeQuirk.NoUsage))
            list.Add(Sse(new JsonObject
            {
                ["id"] = "chatcmpl-fake", ["object"] = "chat.completion.chunk", ["created"] = Created.ToUnixTimeSeconds(),
                ["model"] = model, ["choices"] = new JsonArray(), ["usage"] = OpenAiUsage(reply),
            }));
        if (reply.SystemFingerprint is { } fingerprint)
            list = list.Select(e => "data: {\"system_fingerprint\":" + JsonValue.Create(fingerprint).ToJsonString() + "," + e["data: {".Length..]).ToList();
        list.Add("data: [DONE]\n\n");
        return list;
    }

    private static List<string> OllamaStream(FakeRequest req, FakeReply reply)
    {
        var model = ModelOf(req, reply);
        var list = new List<string>();
        JsonObject Line(JsonObject message, bool done = false) => new()
        {
            ["model"] = model, ["created_at"] = Created.ToString("O"), ["message"] = message, ["done"] = done,
        };
        if (SeparateReasoning(reply) is { } r)
            foreach (var p in Pieces(r, reply.ChunkSize))
                list.Add(Line(new JsonObject { ["role"] = "assistant", ["content"] = "", ["thinking"] = p }).ToJsonString() + "\n");
        if (!reply.Quirks.HasFlag(FakeQuirk.EmptyChoices))
            foreach (var p in Pieces(Content(reply), reply.ChunkSize))
                list.Add(Line(new JsonObject { ["role"] = "assistant", ["content"] = p }).ToJsonString() + "\n");
        if (NativeCalls(reply).Count > 0)
        {
            var m = OllamaMessage(reply with { Reasoning = null }, "", true);
            list.Add(Line(m).ToJsonString() + "\n");
        }
        var final = Line(new JsonObject { ["role"] = "assistant", ["content"] = "" }, done: true);
        final["done_reason"] = OllamaFinish(reply);
        final["total_duration"] = 1000;
        if (!reply.Quirks.HasFlag(FakeQuirk.NoUsage))
        {
            final["prompt_eval_count"] = reply.InputTokens;
            final["eval_count"] = reply.OutputTokens;
        }
        list.Add(final.ToJsonString() + "\n");
        return list;
    }

    private static List<string> GeminiStream(FakeRequest req, FakeReply reply)
    {
        var model = ModelOf(req, reply);
        var list = new List<string>();
        JsonObject Event(JsonArray parts, string? finish = null, bool usage = false)
        {
            var cand = new JsonObject { ["content"] = new JsonObject { ["role"] = "model", ["parts"] = parts }, ["index"] = 0 };
            if (finish is not null) cand["finishReason"] = finish;
            var o = new JsonObject { ["candidates"] = new JsonArray(cand), ["modelVersion"] = model, ["responseId"] = "fake-response" };
            if (usage && !reply.Quirks.HasFlag(FakeQuirk.NoUsage)) o["usageMetadata"] = GeminiUsage(reply);
            return o;
        }
        if (reply.Blocked)
        {
            list.Add(Sse(new JsonObject { ["promptFeedback"] = new JsonObject { ["blockReason"] = "SAFETY" }, ["modelVersion"] = model }));
            return list;
        }
        if (SeparateReasoning(reply) is { } r)
            foreach (var p in Pieces(r, Math.Max(reply.ChunkSize, 16)))
                list.Add(Sse(Event(new JsonArray(new JsonObject { ["text"] = p, ["thought"] = true }))));
        if (!reply.Quirks.HasFlag(FakeQuirk.EmptyChoices))
            foreach (var p in Pieces(Content(reply), Math.Max(reply.ChunkSize, 8)))
                list.Add(Sse(Event(new JsonArray(new JsonObject { ["text"] = p }))));
        var callParts = GeminiParts(reply, null, "", true);
        list.Add(Sse(Event(callParts, GeminiFinish(reply), usage: true)));
        return list;
    }

    private static List<string> AnthropicStream(FakeRequest req, FakeReply reply)
    {
        var model = ModelOf(req, reply);
        var list = new List<string>();
        list.Add(Sse(new JsonObject
        {
            ["type"] = "message_start",
            ["message"] = new JsonObject
            {
                ["id"] = "msg_fake", ["type"] = "message", ["role"] = "assistant", ["model"] = model,
                ["content"] = new JsonArray(), ["stop_reason"] = null, ["stop_sequence"] = null,
                ["usage"] = new JsonObject { ["input_tokens"] = reply.InputTokens, ["output_tokens"] = 1, ["cache_creation_input_tokens"] = 0, ["cache_read_input_tokens"] = 0 },
            },
        }, "message_start"));
        var index = 0;
        if (SeparateReasoning(reply) is { } r)
        {
            list.Add(Sse(new JsonObject { ["type"] = "content_block_start", ["index"] = index, ["content_block"] = new JsonObject { ["type"] = "thinking", ["thinking"] = "", ["signature"] = "" } }, "content_block_start"));
            foreach (var p in Pieces(r, reply.ChunkSize))
                list.Add(Sse(new JsonObject { ["type"] = "content_block_delta", ["index"] = index, ["delta"] = new JsonObject { ["type"] = "thinking_delta", ["thinking"] = p } }, "content_block_delta"));
            list.Add(Sse(new JsonObject { ["type"] = "content_block_delta", ["index"] = index, ["delta"] = new JsonObject { ["type"] = "signature_delta", ["signature"] = "fake-signature" } }, "content_block_delta"));
            list.Add(Sse(new JsonObject { ["type"] = "content_block_stop", ["index"] = index }, "content_block_stop"));
            index++;
        }
        var content = reply.Quirks.HasFlag(FakeQuirk.EmptyChoices) ? "" : Content(reply);
        if (content.Length > 0)
        {
            list.Add(Sse(new JsonObject { ["type"] = "content_block_start", ["index"] = index, ["content_block"] = new JsonObject { ["type"] = "text", ["text"] = "" } }, "content_block_start"));
            foreach (var p in Pieces(content, reply.ChunkSize))
                list.Add(Sse(new JsonObject { ["type"] = "content_block_delta", ["index"] = index, ["delta"] = new JsonObject { ["type"] = "text_delta", ["text"] = p } }, "content_block_delta"));
            list.Add(Sse(new JsonObject { ["type"] = "content_block_stop", ["index"] = index }, "content_block_stop"));
            index++;
        }
        foreach (var (c, i) in NativeCalls(reply).Select((c, i) => (c, i)))
        {
            list.Add(Sse(new JsonObject
            {
                ["type"] = "content_block_start", ["index"] = index,
                ["content_block"] = new JsonObject { ["type"] = "tool_use", ["id"] = c.Id ?? $"toolu_{i + 1}", ["name"] = c.Name, ["input"] = new JsonObject() },
            }, "content_block_start"));
            foreach (var p in Pieces(c.ArgumentsJson, 6))
                list.Add(Sse(new JsonObject { ["type"] = "content_block_delta", ["index"] = index, ["delta"] = new JsonObject { ["type"] = "input_json_delta", ["partial_json"] = p } }, "content_block_delta"));
            list.Add(Sse(new JsonObject { ["type"] = "content_block_stop", ["index"] = index }, "content_block_stop"));
            index++;
        }
        list.Add(Sse(new JsonObject
        {
            ["type"] = "message_delta",
            ["delta"] = new JsonObject { ["stop_reason"] = AnthropicStop(reply), ["stop_sequence"] = null },
            ["usage"] = new JsonObject { ["output_tokens"] = reply.OutputTokens },
        }, "message_delta"));
        list.Add(Sse(new JsonObject { ["type"] = "message_stop" }, "message_stop"));
        return list;
    }

    // ---------- embeddings, models ----------

    /// <summary>The vector the fake returns for a text: [length, first char, checksum % 997, 1].</summary>
    public static float[] VectorFor(string text) =>
        [text.Length, text.Length > 0 ? text[0] : 0, text.Aggregate(0, (a, c) => (a * 31 + c) % 997), 1f];

    private static List<string> EmbedInputs(FakeRequest req)
    {
        var j = req.Json;
        if (j is null) return [];
        if (req.Dialect == FakeDialect.Gemini)
        {
            if (j["requests"] is JsonArray reqs)
                return reqs.Select(r => string.Concat((r?["content"]?["parts"] as JsonArray ?? []).Select(p => p?["text"]?.GetValue<string>()))).ToList();
            return [string.Concat((j["content"]?["parts"] as JsonArray ?? []).Select(p => p?["text"]?.GetValue<string>()))];
        }
        return j["input"] switch
        {
            JsonArray a => a.Select(x => x?.GetValue<string>() ?? "").ToList(),
            JsonValue v => [v.GetValue<string>()],
            _ => [],
        };
    }

    private static JsonNode Embeddings(FakeRequest req, FakeReply reply)
    {
        var inputs = EmbedInputs(req);
        var vectors = reply.Embeddings?.ToList() ?? inputs.Select(VectorFor).ToList();
        if (reply.Quirks.HasFlag(FakeQuirk.MissingEmbedding) && vectors.Count > 0) vectors.RemoveAt(vectors.Count - 1);
        static JsonArray Arr(float[] v) => new(v.Select(x => (JsonNode)JsonValue.Create(x)).ToArray());
        var model = ModelOf(req, reply);
        switch (req.Dialect)
        {
            case FakeDialect.Ollama:
                return new JsonObject { ["model"] = model, ["embeddings"] = new JsonArray(vectors.Select(v => (JsonNode)Arr(v)).ToArray()), ["prompt_eval_count"] = reply.InputTokens };
            case FakeDialect.Gemini when req.Path.Contains(":batchEmbedContents", StringComparison.Ordinal):
                return new JsonObject { ["embeddings"] = new JsonArray(vectors.Select(v => (JsonNode)new JsonObject { ["values"] = Arr(v) }).ToArray()) };
            case FakeDialect.Gemini:
                return new JsonObject { ["embedding"] = new JsonObject { ["values"] = Arr(vectors.FirstOrDefault() ?? []) } };
            default:
                var data = vectors.Select((v, i) => (JsonNode)new JsonObject { ["object"] = "embedding", ["index"] = i, ["embedding"] = Arr(v) }).ToList();
                if (reply.Quirks.HasFlag(FakeQuirk.ShuffledEmbeddings)) data.Reverse();
                var root = new JsonObject { ["object"] = "list", ["data"] = new JsonArray(data.ToArray()), ["model"] = model };
                if (reply.Quirks.HasFlag(FakeQuirk.ErrorIn200)) return JsonNode.Parse(ErrorIn200Body(req, reply))!;
                if (!reply.Quirks.HasFlag(FakeQuirk.NoUsage)) root["usage"] = new JsonObject { ["prompt_tokens"] = reply.InputTokens, ["total_tokens"] = reply.InputTokens };
                return root;
        }
    }

    private static JsonNode Models(FakeRequest req, FakeReply reply)
    {
        var ids = reply.Models ?? ["fake-model", "fake-embed"];
        return req.Dialect switch
        {
            FakeDialect.Ollama => new JsonObject
            {
                ["models"] = new JsonArray(ids.Select(id => (JsonNode)new JsonObject
                {
                    ["name"] = id, ["model"] = id, ["modified_at"] = Created.ToString("O"), ["size"] = 1, ["digest"] = "sha256:fake",
                    ["details"] = new JsonObject { ["format"] = "gguf", ["family"] = "fake", ["parameter_size"] = "1B", ["quantization_level"] = "Q4" },
                }).ToArray()),
            },
            FakeDialect.Gemini => new JsonObject
            {
                ["models"] = new JsonArray(ids.Select(id => (JsonNode)new JsonObject
                {
                    ["name"] = "models/" + id, ["displayName"] = id, ["inputTokenLimit"] = 1048576, ["outputTokenLimit"] = 65536,
                    ["supportedGenerationMethods"] = new JsonArray("generateContent", "countTokens"),
                }).ToArray()),
            },
            FakeDialect.Anthropic => new JsonObject
            {
                ["data"] = new JsonArray(ids.Select(id => (JsonNode)new JsonObject
                {
                    ["type"] = "model", ["id"] = id, ["display_name"] = id, ["created_at"] = Created.ToString("O"),
                }).ToArray()),
                ["has_more"] = false, ["first_id"] = ids.FirstOrDefault(), ["last_id"] = ids.LastOrDefault(),
            },
            _ => new JsonObject
            {
                ["object"] = "list",
                ["data"] = new JsonArray(ids.Select(id => (JsonNode)new JsonObject { ["id"] = id, ["object"] = "model", ["created"] = 0, ["owned_by"] = "fake" }).ToArray()),
            },
        };
    }

    // ---------- errors ----------

    private static string ErrorIn200Body(FakeRequest req, FakeReply reply) =>
        new JsonObject
        {
            ["error"] = new JsonObject
            {
                ["message"] = reply.ErrorMessage ?? "Provider returned error",
                ["code"] = 502,
                ["metadata"] = new JsonObject { ["raw"] = "upstream connection reset", ["provider_name"] = "FakeUpstream" },
            },
        }.ToJsonString();

    private static HttpResponseMessage RenderError(FakeRequest req, FakeReply reply, FakeErrorKind kind)
    {
        var d = req.Dialect;
        var param = reply.RejectedParam is { } p ? FakeParams.WireName(d, p) : null;
        var headers = new Dictionary<string, string>(reply.Headers ?? new Dictionary<string, string>());
        if (reply.RetryAfter is { } ra) headers["retry-after"] = ((int)Math.Ceiling(ra.TotalSeconds)).ToString(System.Globalization.CultureInfo.InvariantCulture);

        var (status, message, code) = kind switch
        {
            FakeErrorKind.QuotaPerDay => d switch
            {
                FakeDialect.Anthropic => (400, "Your credit balance is too low to access the Anthropic API.", "invalid_request_error"),
                FakeDialect.Gemini => (429, "You exceeded your current quota, please check your plan and billing details.", "RESOURCE_EXHAUSTED"),
                _ => (429, "You exceeded your current quota, please check your plan and billing details.", "insufficient_quota"),
            },
            FakeErrorKind.RateLimited => (429, "Rate limit reached for requests per minute. Please try again later.", d == FakeDialect.Anthropic ? "rate_limit_error" : d == FakeDialect.Gemini ? "RESOURCE_EXHAUSTED" : "rate_limit_exceeded"),
            FakeErrorKind.Busy => d switch
            {
                FakeDialect.Anthropic => (529, "Overloaded", "overloaded_error"),
                FakeDialect.Ollama => (503, "server busy, please try again.  maximum pending requests exceeded", null),
                _ => (503, "The model is overloaded. Please try again later.", "UNAVAILABLE"),
            },
            FakeErrorKind.ServerError => (500, "Internal error encountered.", d == FakeDialect.Anthropic ? "api_error" : "INTERNAL"),
            FakeErrorKind.ContextTooLong => (400, d == FakeDialect.Anthropic ? "prompt is too long: 250000 tokens > 200000 maximum" : "This model's maximum context length is 8192 tokens. However, your messages resulted in 9000 tokens.", "context_length_exceeded"),
            FakeErrorKind.Unauthorized => (401, "Incorrect API key provided.", d == FakeDialect.Anthropic ? "authentication_error" : "invalid_api_key"),
            FakeErrorKind.ModelNotFound => (404, "The model `nope` does not exist.", d == FakeDialect.Anthropic ? "not_found_error" : "model_not_found"),
            FakeErrorKind.ParamRejected => (400, ParamMessage(d, param ?? "unknown"), d == FakeDialect.Anthropic ? "invalid_request_error" : "unsupported_parameter"),
            _ => (400, "Bad request.", "invalid_request_error"),
        };
        message = reply.ErrorMessage ?? message;

        string body = d switch
        {
            FakeDialect.Ollama => new JsonObject { ["error"] = message }.ToJsonString(),
            FakeDialect.Anthropic => new JsonObject { ["type"] = "error", ["error"] = new JsonObject { ["type"] = code, ["message"] = message } }.ToJsonString(),
            FakeDialect.Gemini => GeminiError(status, message, kind, reply.RetryAfter).ToJsonString(),
            _ => new JsonObject
            {
                ["error"] = new JsonObject
                {
                    ["message"] = message,
                    ["type"] = kind == FakeErrorKind.QuotaPerDay ? "insufficient_quota" : kind == FakeErrorKind.RateLimited ? "requests" : "invalid_request_error",
                    ["param"] = param,
                    ["code"] = code,
                },
            }.ToJsonString(),
        };
        return HttpHelpers.Json(status, body, headers);
    }

    private static string ParamMessage(FakeDialect d, string param) => d switch
    {
        FakeDialect.Ollama => $"\"fake-model\" does not support {param}",
        FakeDialect.Gemini => $"Invalid JSON payload received. Unknown name \"{param}\": Cannot find field.",
        FakeDialect.Anthropic => $"{param}: this parameter is not supported for this model.",
        _ => $"Unsupported parameter: '{param}' is not supported with this model.",
    };

    private static JsonObject GeminiError(int status, string message, FakeErrorKind kind, TimeSpan? retryAfter)
    {
        var details = new JsonArray();
        if (kind == FakeErrorKind.QuotaPerDay)
            details.Add(new JsonObject
            {
                ["@type"] = "type.googleapis.com/google.rpc.QuotaFailure",
                ["violations"] = new JsonArray(new JsonObject { ["quotaMetric"] = "generativelanguage.googleapis.com/generate_content_free_tier_requests", ["quotaId"] = "GenerateRequestsPerDayPerProjectPerModel-FreeTier" }),
            });
        if (kind == FakeErrorKind.RateLimited)
            details.Add(new JsonObject
            {
                ["@type"] = "type.googleapis.com/google.rpc.QuotaFailure",
                ["violations"] = new JsonArray(new JsonObject { ["quotaId"] = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier" }),
            });
        if (retryAfter is { } ra)
            details.Add(new JsonObject { ["@type"] = "type.googleapis.com/google.rpc.RetryInfo", ["retryDelay"] = $"{(int)Math.Ceiling(ra.TotalSeconds)}s" });
        var statusText = status switch
        {
            429 => "RESOURCE_EXHAUSTED",
            503 => "UNAVAILABLE",
            401 => "UNAUTHENTICATED",
            404 => "NOT_FOUND",
            >= 500 => "INTERNAL",
            _ => "INVALID_ARGUMENT",
        };
        return new JsonObject { ["error"] = new JsonObject { ["code"] = status, ["message"] = message, ["status"] = statusText, ["details"] = details } };
    }
}
