using System.Text.Json;
using Allm.Output;
using Xunit;

namespace Allm.Core.Tests;

public class ThinkStripperTests
{
    [Theory]
    [InlineData("<think>plan</think>Answer", "Answer", "plan")]
    [InlineData("<thinking>\nplan\n</thinking>\n\nAnswer", "Answer", "plan")]
    [InlineData("<thought>plan</thought>Answer", "Answer", "plan")]
    [InlineData("plan</think>Answer", "Answer", "plan")]
    [InlineData("Answer with a < sign", "Answer with a < sign", null)]
    [InlineData("Answer <b>bold</b>", "Answer <b>bold</b>", null)]
    [InlineData("", "", null)]
    public void Splits(string input, string text, string? reasoning)
    {
        var (t, r) = ThinkStripper.Split(input);
        Assert.Equal(text, t);
        Assert.Equal(reasoning, r);
    }

    [Fact]
    public void Streaming_tag_split_across_deltas()
    {
        var s = new ThinkSplitter();
        var text = "";
        var reasoning = "";
        foreach (var d in new[] { "<thi", "nk>pl", "an</th", "ink>Ans", "wer" })
        {
            var (t, r) = s.Push(d);
            text += t;
            reasoning += r;
        }
        var (t2, r2) = s.Flush();
        Assert.Equal("Answer", text + t2);
        Assert.Equal("plan", reasoning + r2);
    }

    [Fact]
    public void Unclosed_think_is_all_reasoning()
    {
        var (t, r) = ThinkStripper.Split("<think>still thinking when the cap hit");
        Assert.Equal("", t);
        Assert.Equal("still thinking when the cap hit", r);
    }
}

public class JsonExtractTests
{
    [Theory]
    [InlineData("{\"a\":1}", "{\"a\":1}")]
    [InlineData("Here you go:\n```json\n{\"a\":1}\n```\nThanks", "{\"a\":1}")]
    [InlineData("Sure! {\"a\":1} and also {\"b\":2}", "{\"a\":1}")]
    [InlineData("Prose with {braces} then {\"a\":\"x}\"}", "{\"a\":\"x}\"}")]
    [InlineData("[1,2,3] trailing", "[1,2,3]")]
    [InlineData("<think>{\"no\":true}</think>{\"yes\":true}", "{\"yes\":true}")]
    [InlineData("{\"a\":1,}", "{\"a\":1,}")]
    public void Finds(string input, string expected) => Assert.Equal(expected, JsonExtract.Find(input));

    [Theory]
    [InlineData("")]
    [InlineData("no json here")]
    [InlineData("{\"a\": ")]
    public void Finds_nothing(string input) => Assert.Null(JsonExtract.Find(input));

    private sealed record Chapter(int Number, string Title, double Score);

    [Fact]
    public void Deserializes_leniently()
    {
        var c = JsonExtract.Deserialize<Chapter>("```json\n{\"number\": 1.0, \"title\": \"One\", \"score\": \"0.5\",}\n```");
        Assert.Equal(1, c.Number);
        Assert.Equal("One", c.Title);
        Assert.Equal(0.5, c.Score);
    }

    [Fact]
    public void No_json_is_a_failure_not_null()
    {
        var e = Assert.Throws<LlmException>(() => JsonExtract.Deserialize<Chapter>("I cannot help with that."));
        Assert.Equal(LlmErrorKind.BadResponse, e.Kind);
        Assert.False(JsonExtract.TryDeserialize<Chapter>("nope", out _, out var error));
        Assert.NotNull(error);
    }
}

public class LenientJsonTests
{
    [Fact]
    public void Reads_numbers_in_many_forms()
    {
        using var doc = JsonDocument.Parse("{\"a\":1.0,\"b\":\"2\",\"c\":\"x\",\"d\":true,\"e\":\"yes\"}");
        var r = doc.RootElement;
        Assert.Equal(1, LenientJson.GetInt(r.GetProperty("a")));
        Assert.Equal(2, LenientJson.GetInt(r.GetProperty("b")));
        Assert.Null(LenientJson.GetInt(r.GetProperty("c")));
        Assert.True(LenientJson.GetBool(r.GetProperty("d")));
        Assert.True(LenientJson.GetBool(r.GetProperty("e")));
        Assert.True(LenientJson.TryGet(r, "A", out _));
    }
}

public class PartialJsonTests
{
    [Fact]
    public void Salvages_complete_elements_of_a_cut_array()
    {
        var (items, complete) = PartialJson.SalvageArray("[{\"a\":1},{\"a\":\"x]\"},{\"a\":");
        Assert.False(complete);
        Assert.Equal(2, items.Count);
        Assert.Equal("x]", items[1].GetProperty("a").GetString());
    }

    [Fact]
    public void Salvages_inside_a_property()
    {
        var (items, complete) = PartialJson.SalvageArray("```json\n{\"chapters\": [{\"n\":1}, {\"n\":2}]}", "chapters");
        Assert.True(complete);
        Assert.Equal(2, items.Count);
    }

    private sealed record N(int Num);

    [Fact]
    public void Typed_salvage_skips_bad_elements()
    {
        var (items, complete) = PartialJson.SalvageArray<N>("[{\"num\":1},{\"num\":\"two\"},{\"num\":3}]");
        Assert.Equal([1, 3], items.Select(i => i.Num));
        Assert.False(complete);
    }

    [Fact]
    public void Scalars()
    {
        var (items, complete) = PartialJson.SalvageArray("[1, \"two\", true, 4");
        Assert.Equal(3, items.Count);
        Assert.False(complete);
    }
}

public class ToolTextSalvageTests
{
    [Fact]
    public void Gemma_marker_with_bare_keys()
    {
        var (text, calls) = ToolTextSalvage.Extract("Let me start.<|tool_call|>call:startCombat({enemy:\"orc\",count:2})<|tool_call|>", ["startCombat"]);
        Assert.Equal("Let me start.", text);
        var c = Assert.Single(calls);
        Assert.Equal("startCombat", c.Name);
        Assert.Equal("orc", c.Arguments!.Value.GetProperty("enemy").GetString());
        Assert.True(c.Salvaged);
    }

    [Fact]
    public void Hermes_and_mistral_forms()
    {
        var (t1, c1) = ToolTextSalvage.Extract("<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":1}}</tool_call>", ["lookup"]);
        Assert.Equal("", t1);
        Assert.Single(c1);
        var (t2, c2) = ToolTextSalvage.Extract("ok [TOOL_CALLS][{\"name\":\"lookup\",\"arguments\":{\"q\":1}}]", ["lookup"]);
        Assert.Equal("ok", t2);
        Assert.Single(c2);
    }

    [Fact]
    public void Unknown_tool_names_are_left_alone_but_markers_removed()
    {
        var (text, calls) = ToolTextSalvage.Extract("x<|tool_call|>call:other({a:1})<|tool_call|>", ["lookup"]);
        Assert.Empty(calls);
        Assert.DoesNotContain("<|tool_call|>", text, StringComparison.Ordinal);
    }
}

public class StreamingJsonFieldTests
{
    [Fact]
    public void Relays_the_field_as_it_streams()
    {
        var f = new StreamingJsonField("reply");
        var output = "";
        foreach (var d in new[] { "{\"mood\":\"ok\",\"rep", "ly\": \"Hel", "lo\\n wor", "ld \\u00e9\", \"x\":1}" })
            output += f.Push(d);
        Assert.Equal("Hello\n world é", output);
        Assert.True(f.Done);
    }
}

public class HelperTests
{
    [Theory]
    [InlineData("This model's maximum context length is 8192 tokens", true)]
    [InlineData("the request exceeds the available context size (n_ctx)", true)]
    [InlineData("prompt is too long: 250000 tokens > 200000 maximum", true)]
    [InlineData("invalid api key", false)]
    public void Context_length(string text, bool expected) => Assert.Equal(expected, ContextLength.IsContextLengthError(text));

    [Theory]
    [InlineData("text-embedding-nomic-embed-text-v1.5", EmbeddingRole.Query, "search_query: ")]
    [InlineData("nomic-embed-text", EmbeddingRole.Document, "search_document: ")]
    [InlineData("intfloat/multilingual-e5-large", EmbeddingRole.Query, "query: ")]
    [InlineData("text-embedding-3-small", EmbeddingRole.Query, "")]
    [InlineData("gemini-embedding-001", EmbeddingRole.Query, "")]
    public void Prefixes(string model, EmbeddingRole role, string prefix) => Assert.Equal(prefix, EmbeddingPrefixes.For(model, role));

    [Fact]
    public void Prefix_is_not_doubled() =>
        Assert.Equal("search_query: x", EmbeddingPrefixes.Apply(["search_query: x"], "nomic", EmbeddingRole.Query)[0]);

    [Fact]
    public void Token_estimate_is_marked() => Assert.True(TokenEstimate.Estimate([LlmMessage.User("abcd")], "ab").Estimated);

    [Fact]
    public void Image_media_type()
    {
        Assert.Equal("image/png", ImageMediaType.Detect([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]));
        Assert.Equal("image/jpeg", ImageMediaType.Detect([0xFF, 0xD8, 0xFF, 0xE0]));
        Assert.StartsWith("data:image/png;base64,", LlmImage.FromBytes(new byte[] { 0x89, 0x50, 0x4E, 0x47, 0, 0, 0, 0 }).ToDataUrl(), StringComparison.Ordinal);
    }
}
