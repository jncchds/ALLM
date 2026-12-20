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

    [Fact]
    public void Text_takes_any_kind()
    {
        using var doc = JsonDocument.Parse("""{"s":"x","n":1.5,"b":true,"z":null,"a":["one",2,"",["three",null]],"o":{"k":1}}""");
        var r = doc.RootElement;
        Assert.Equal("x", LenientJson.Text(r, "s"));
        Assert.Equal("x", LenientJson.Text(r, "S"));
        Assert.Equal("1.5", LenientJson.Text(r, "n"));
        Assert.Equal("true", LenientJson.Text(r, "b"));
        Assert.Equal("", LenientJson.Text(r, "z"));
        Assert.Equal("one, 2, three", LenientJson.Text(r, "a"));
        Assert.Equal("{\"k\":1}", LenientJson.Text(r, "o"));
        Assert.Equal("", LenientJson.Text(r, "missing"));
        Assert.Equal("", LenientJson.Text(r.GetProperty("s"), "not an object"));
    }

    [Theory]
    [InlineData("3", 3)]
    [InlineData("1.0", 1)]
    [InlineData("2.6", 3)]
    [InlineData("-4", -4)]
    [InlineData("\" 7 \"", 7)]
    [InlineData("\"2.6\"", 3)]
    [InlineData("\"Chapter 3\"", 3)]
    [InlineData("\"Chapter-3\"", 3)]
    [InlineData("\"about -2 degrees\"", -2)]
    [InlineData("\"none\"", null)]
    [InlineData("\"\"", null)]
    [InlineData("null", null)]
    [InlineData("true", null)]
    [InlineData("[3]", null)]
    [InlineData("99999999999", null)]
    [InlineData("\"no. 99999999999\"", null)]
    [InlineData("1e999", null)]
    public void Int_finds_the_number(string json, int? expected)
    {
        using var doc = JsonDocument.Parse($"{{\"v\":{json}}}");
        Assert.Equal(expected, LenientJson.Int(doc.RootElement, "v"));
        Assert.Null(LenientJson.Int(doc.RootElement, "missing"));
        Assert.Null(LenientJson.Int(doc.RootElement.GetProperty("v"), "v"));
    }
}

public class PartialJsonTests
{
    /// <summary>abook's own cases for its PartialJson, with the text it returned.</summary>
    [Theory]
    [InlineData("""[{"name":"Ana"},{"name":"Bo"}]""", """[{"name":"Ana"},{"name":"Bo"}]""", true)]
    [InlineData("""[{"name":"Ana","arc":"grows"},{"name":"Bo","arc":"fal""", """[{"name":"Ana","arc":"grows"}]""", false)]
    [InlineData("""[{"name":"Ana"},{"name":"Bo"},""", """[{"name":"Ana"},{"name":"Bo"}]""", false)]
    [InlineData("""[{"notes":"uses [brackets] and {braces}"},{"name":"Bo""", """[{"notes":"uses [brackets] and {braces}"}]""", false)]
    [InlineData("""[{"notes":"she said \"go\" [now]"},{"name":"B""", """[{"notes":"she said \"go\" [now]"}]""", false)]
    [InlineData("""[{"n":1,"who":["Ana","Bo"]},{"n":2,"who":["Ana""", """[{"n":1,"who":["Ana","Bo"]}]""", false)]
    [InlineData("```json\n[{\"name\":\"Ana\"}]\n```", """[{"name":"Ana"}]""", true)]
    [InlineData("""<think>I will list [two] characters</think>[{"name":"Ana"}]""", """[{"name":"Ana"}]""", true)]
    [InlineData("<think>let me plan the [list] of characters", "", false)]
    [InlineData("""Sure — here is the [requested] list: [{"name":"Ana"}]""", """[{"name":"Ana"}]""", true)]
    [InlineData("""["one","two"]""", "", false)]
    [InlineData("""[{"name":"Ana"}]  Hope this helps!""", """[{"name":"Ana"}]""", true)]
    [InlineData("""[{"name":"An""", "", false)]
    [InlineData("no json at all", "", false)]
    [InlineData("", "", false)]
    [InlineData("[]", "[]", true)]
    // Beyond abook's: wrapped twice, a cut first element with a list in it, and JSON a strict parser refuses.
    [InlineData("""[[{"name":"Ana"}]]""", """[{"name":"Ana"}]""", true)]
    [InlineData("""[{"name":"Ana","knows":[{"who":"Bo"}],"arc":"unfin""", "", false)]
    [InlineData("""[{"name":"Žofie",},]""", """[{"name":"Žofie"}]""", true)]
    public void Salvages_as_json_text(string raw, string json, bool complete) =>
        Assert.Equal((json, complete), PartialJson.SalvageArrayJson(raw));

    [Fact]
    public void Salvages_a_named_property_as_json_text() =>
        Assert.Equal(("""["a","b"]""", false), PartialJson.SalvageArrayJson("""{"rows":[{"x":1}],"tags":["a","b","c""", "tags"));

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

    [Theory]
    [InlineData("Sure, here is the [requested] list: [{\"a\":1}]", 1, true)]
    [InlineData("As [1] and [2] say: [{\"a\":1},{\"a\":2},{\"a\"", 2, false)]
    [InlineData("Using {name} as asked: [{\"a\":1}]", 1, true)]
    [InlineData("[] is wrong, so: [{\"a\":1}]", 1, true)]
    [InlineData("Format [{\"a\": ...}]: [{\"a\":1}]", 1, true)]
    [InlineData("the [requested] list is empty: []", 0, true)]
    public void Prose_in_brackets_does_not_hide_the_array(string raw, int count, bool complete)
    {
        var (items, done) = PartialJson.SalvageArray(raw);
        Assert.Equal(count, items.Count);
        Assert.Equal(complete, done);
        Assert.All(items, i => Assert.Equal(JsonValueKind.Object, i.ValueKind));
    }

    [Theory]
    [InlineData("[[{\"a\":1}],[{\"a\":2}]]", 2, true)] // an array of arrays is not replaced by its first row
    [InlineData("{\"note\":\"see [1]\"}", 0, false)]
    [InlineData("[\"a\",\"b\"] as asked", 2, true)]
    public void Arrays_that_worked_in_0_1_0_still_do(string raw, int count, bool complete)
    {
        var (items, done) = PartialJson.SalvageArray(raw);
        Assert.Equal(count, items.Count);
        Assert.Equal(complete, done);
    }

    [Fact]
    public void A_list_inside_the_cut_first_element_is_not_the_answer()
    {
        var (items, complete) = PartialJson.SalvageArray("[{\"name\":\"Ana\",\"knows\":[{\"who\":\"Bo\"}],\"arc\":\"unfin");
        Assert.Empty(items);
        Assert.False(complete);
    }

    [Fact]
    public void A_named_property_is_the_only_place_looked_at()
    {
        var (items, _) = PartialJson.SalvageArray("{\"tags\":[\"a\"],\"rows\":[{\"x\":1}]}", "tags");
        Assert.Equal("a", Assert.Single(items).GetString());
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
        Assert.True(f.IsJson);
        Assert.Equal(output, f.Value);
    }

    private static StreamingJsonField Read(string raw, int chunk, bool plain = false)
    {
        var f = new StreamingJsonField("reply") { PassPlainText = plain };
        var output = "";
        for (var i = 0; i < raw.Length; i += chunk) output += f.Push(raw.Substring(i, Math.Min(chunk, raw.Length - i)));
        Assert.Equal(output, f.Value);
        return f;
    }

    /// <summary>Each answer in chunks of 1, 3 and whole.</summary>
    private static TheoryData<int, string, string> Chunked(params (string Raw, string Expected)[] cases)
    {
        var data = new TheoryData<int, string, string>();
        foreach (var (raw, expected) in cases)
            foreach (var chunk in new[] { 1, 3, 10_000 }) data.Add(chunk, raw, expected);
        return data;
    }

    public static TheoryData<int, string, string> Json => Chunked(
        ("""{"reply": "Hi \"you\"\nline2 \u00e9 \\ \/", "mood": "calm"}""", "Hi \"you\"\nline2 é \\ /"),
        ("""{"x":{"reply":"no"},"reply":"a"}""", "a"),
        ("""{"x":[{"reply":"no"},["]}\""]],"reply":"a"}""", "a"),
        ("""{"x":"the \"reply\": \"no\"","reply":"a"}""", "a"),
        ("""{"x":"reply","y":1,"z":null,"reply":"a"}""", "a"),
        ("""{"re\u0070ly" : "a"}""", "a"),
        ("""{"reply":"a","reply":"b"}""", "a"),
        ("""{"x":"no comma" "reply":"a"}""", "a"),
        ("""{{"reply":"a"}}""", "a"),
        ("```json\n{\"reply\":\"a\"}\n```", "a"),
        ("\n``` json\n\n{\"reply\":\"a\"}\n```", "a"),
        ("```\n{\"reply\":\"a\"}\n```", "a"),
        ("```json {\"reply\":\"a\"}```", "a"),
        ("""{"reply":""}""", ""),
        ("""{"reply":null,"x":"reply"}""", ""),
        ("""{"reply":{"reply":"no"}}""", ""));

    [Theory]
    [MemberData(nameof(Json))]
    public void Reads_only_the_top_level_field(int chunk, string raw, string expected)
    {
        foreach (var plain in new[] { false, true })
        {
            var f = Read(raw, chunk, plain);
            Assert.Equal((expected, true, true), (f.Value, f.Done, f.IsJson));
        }
    }

    public static TheoryData<int, string, string> Broken => Chunked(
        ("""{"reply":"half a thou""", "half a thou"),
        ("""{"reply":"cut \u00e""", "cut "),
        ("""{"reply":"cut \""", "cut "),
        ("""{"mood":"x"}""", ""),
        ("""{"x":{"reply":"no"}}""", ""));

    [Theory]
    [MemberData(nameof(Broken))]
    public void Cut_or_missing_value_is_not_done(int chunk, string raw, string expected)
    {
        var f = Read(raw, chunk, plain: true);
        Assert.Equal((expected, false, true), (f.Value, f.Done, f.IsJson));
    }

    public static TheoryData<int, string, string> BadEscapes => Chunked(
        ("""{"reply":"a \uZZZZ b"}""", "a \uFFFDZZZZ b"),
        ("""{"reply":"a \u12","x":"y"}""", "a \uFFFD"),
        ("""{"reply":"a \u12\n b"}""", "a \uFFFD\n b"),
        ("""{"x":"\u-001","reply":"a"}""", "a"));

    [Theory]
    [MemberData(nameof(BadEscapes))]
    public void Malformed_unicode_escape_does_not_throw(int chunk, string raw, string expected)
    {
        var f = Read(raw, chunk);
        Assert.Equal((expected, true), (f.Value, f.Done));
    }

    public static TheoryData<int, string> Plain
    {
        get
        {
            var data = new TheoryData<int, string>();
            foreach (var raw in new[] { "just text", "\n  text with {\"reply\":\"x\"} in it", "`code` first", "``two`` ticks", "``` ticks``` inline", "```hi``` there", "```python\nprint({})\n```", "```\n\n text\n```", "[1]" })
                foreach (var chunk in new[] { 1, 3, 10_000 }) data.Add(chunk, raw);
            return data;
        }
    }

    [Theory]
    [MemberData(nameof(Plain))]
    public void Plain_text_passes_unchanged_when_asked_for(int chunk, string raw)
    {
        var f = Read(raw, chunk, plain: true);
        Assert.Equal((raw, false, false), (f.Value, f.Done, f.IsJson));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(10_000)]
    public void Prose_before_the_object_is_skipped_by_default(int chunk)
    {
        Assert.Equal("a", Read("Sure, {as asked}: {\"reply\":\"a\"}", chunk).Value);
        var f = Read("just text", chunk);
        Assert.Equal(("", false), (f.Value, f.IsJson));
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
