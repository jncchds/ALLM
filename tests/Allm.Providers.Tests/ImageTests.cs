using System.Net;
using Allm.Http;
using Allm.Images;
using Allm.Testing;
using Xunit;

namespace Allm.Providers.Tests;

public class ImageTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private static ImageClient Client(FakeImageServer server, ImageProviderKind kind, Func<ImageEndpoint, ImageEndpoint>? configure = null, ILlmCallRecorder? recorder = null) =>
        new(server.Endpoint(kind, configure), new AllmClientOptions { Handler = server, Recorder = recorder, ParamMemory = new(), QuotaGate = new(), Delay = (_, _) => Task.CompletedTask });

    private static readonly ImageRequest Portrait = new()
    {
        Prompt = "a knight, oil painting",
        NegativePrompt = "blurry",
        Width = 768,
        Height = 1152,
        Seed = 123,
        Purpose = "illustration",
    };

    [Fact]
    public async Task ZImage_sends_every_field_and_fetches_the_png()
    {
        var server = new FakeImageServer();
        var img = await Client(server, ImageProviderKind.ZImage).GenerateAsync(Portrait with { Steps = 12, Guidance = 2.5 }, Ct);
        var gen = server.Requests[0];
        Assert.Equal("/generate", gen.Path);
        Assert.Equal("a knight, oil painting", gen.Json!["prompt"]!.GetValue<string>());
        Assert.Equal("blurry", gen.Json!["negative_prompt"]!.GetValue<string>());
        Assert.Equal(123, gen.Json!["seed"]!.GetValue<long>());
        Assert.Equal(12, gen.Json!["num_inference_steps"]!.GetValue<int>());
        Assert.Equal(2.5, gen.Json!["cfg_scale"]!.GetValue<double>());
        Assert.Equal(768, gen.Json!["width"]!.GetValue<int>());
        Assert.Equal(1152, gen.Json!["height"]!.GetValue<int>());
        Assert.Null(gen.Header("Authorization"));
        Assert.Equal("/images/img-1", server.Requests[1].Path);
        Assert.Equal(FakeImageServer.Png, img.Data);
        Assert.Equal("image/png", img.MediaType);
        Assert.Equal(123, img.Seed);
    }

    [Fact]
    public async Task ZImage_defaults_steps_and_guidance_and_picks_a_seed()
    {
        var server = new FakeImageServer();
        var img = await Client(server, ImageProviderKind.ZImage).GenerateAsync(new ImageRequest { Prompt = "x" }, Ct);
        var gen = server.Requests[0].Json!;
        Assert.Equal(8, gen["num_inference_steps"]!.GetValue<int>());
        Assert.Equal(1.0, gen["cfg_scale"]!.GetValue<double>());
        Assert.Equal(gen["seed"]!.GetValue<long>(), img.Seed);
        Assert.Equal("", gen["negative_prompt"]!.GetValue<string>());
    }

    [Fact]
    public async Task Not_a_png_is_a_bad_response()
    {
        var server = new FakeImageServer { ImageBytes = "<html>oops</html>"u8.ToArray() };
        var e = await Assert.ThrowsAsync<LlmException>(() => Client(server, ImageProviderKind.ZImage).GenerateAsync(Portrait, Ct));
        Assert.Equal(LlmErrorKind.BadResponse, e.Kind);
    }

    [Fact]
    public async Task FastApi_detail_is_the_error_message_and_422_is_not_retried()
    {
        var server = new FakeImageServer().FailNext(HttpStatusCode.UnprocessableEntity, "{\"detail\":[{\"msg\":\"width must be a multiple of 16\"}]}");
        var e = await Assert.ThrowsAsync<LlmException>(() => Client(server, ImageProviderKind.ZImage).GenerateAsync(Portrait, Ct));
        Assert.Contains("multiple of 16", e.ProviderMessage, StringComparison.Ordinal);
        Assert.Equal(1, server.CallCount);
    }

    [Fact]
    public async Task Busy_server_is_retried_once()
    {
        var server = new FakeImageServer().FailNext(HttpStatusCode.ServiceUnavailable, "{\"detail\":\"pipeline busy\"}");
        var img = await Client(server, ImageProviderKind.ZImage).GenerateAsync(Portrait, Ct);
        Assert.NotNull(img);
        Assert.Equal(3, server.CallCount); // failed generate, generate, fetch
    }

    [Fact]
    public async Task Slow_render_times_out()
    {
        var server = new FakeImageServer { GenerateDelay = TimeSpan.FromSeconds(30) };
        var e = await Assert.ThrowsAsync<LlmException>(() => Client(server, ImageProviderKind.ZImage, x => x with { Timeout = TimeSpan.FromMilliseconds(100), MaxRetries = 0 }).GenerateAsync(Portrait, Ct));
        Assert.Equal(LlmErrorKind.Timeout, e.Kind);
    }

    [Theory]
    [InlineData(true, 2)]
    [InlineData(false, 1)]
    public async Task RetryTimeouts_decides_whether_a_slow_render_is_tried_again(bool retry, int calls)
    {
        var server = new FakeImageServer { GenerateDelay = TimeSpan.FromSeconds(30) };
        var e = await Assert.ThrowsAsync<LlmException>(() => Client(server, ImageProviderKind.ZImage, x => x with { Timeout = TimeSpan.FromMilliseconds(100), RetryTimeouts = retry }).GenerateAsync(Portrait, Ct));
        Assert.Equal(LlmErrorKind.Timeout, e.Kind);
        Assert.Equal(calls, server.CallCount);
    }

    [Fact]
    public async Task A_busy_image_server_is_retried_without_RetryTimeouts()
    {
        var server = new FakeImageServer().FailNext(HttpStatusCode.ServiceUnavailable, "{\"detail\":\"pipeline busy\"}");
        Assert.NotNull(await Client(server, ImageProviderKind.ZImage, x => x with { RetryTimeouts = false }).GenerateAsync(Portrait, Ct));
        Assert.Equal(3, server.CallCount); // failed generate, generate, fetch
    }

    [Fact]
    public async Task Studio_native_body_leaves_unset_steps_out_and_caps_the_seed()
    {
        var server = new FakeImageServer { RequiredKey = "image-key" };
        var img = await Client(server, ImageProviderKind.UnslothStudio).GenerateAsync(Portrait with { Seed = long.MaxValue }, Ct);
        var gen = server.Requests.Single(r => r.Path == "/api/inference/images/generate");
        Assert.Equal("Bearer image-key", gen.Header("Authorization"));
        Assert.Null(gen.Json!["steps"]);
        Assert.Null(gen.Json!["guidance"]);
        Assert.Equal("blurry", gen.Json!["negative_prompt"]!.GetValue<string>());
        Assert.Equal((1L << 53) - 1, gen.Json!["seed"]!.GetValue<long>());
        Assert.Equal(FakeImageServer.Png, img.Data);
        Assert.Equal((1L << 53) - 1, img.Seed);
    }

    [Theory]
    [InlineData("http://studio.test:8888/v1")]
    [InlineData("http://studio.test:8888/api/inference/")]
    [InlineData("http://studio.test:8888")]
    public void Studio_accepts_the_text_model_address(string url) =>
        Assert.Equal("http://studio.test:8888/", UnslothStudioBackend.BaseEndpoint(new Uri(url)).ToString());

    [Theory]
    [InlineData("unsloth/Z-Image-Turbo-GGUF:z-image-turbo-Q4_K_M.gguf", "unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf")]
    [InlineData("Tongyi-MAI/Z-Image-Turbo", "Tongyi-MAI/Z-Image-Turbo", null)]
    [InlineData(@"C:\models\z-image", @"C:\models\z-image", null)]
    public void Studio_model_names(string model, string path, string? file)
    {
        var m = UnslothStudioBackend.ParseModel(model)!.Value;
        Assert.Equal(path, m.Path);
        Assert.Equal(file, m.File);
    }

    [Fact]
    public async Task Studio_loads_the_model_when_none_is_loaded_and_waits()
    {
        var server = new FakeImageServer { StudioLoaded = false, StudioLoadPolls = 3 };
        var img = await Client(server, ImageProviderKind.UnslothStudio).GenerateAsync(Portrait, Ct);
        Assert.NotNull(img);
        var load = server.Requests.Single(r => r.Path == "/api/inference/images/load");
        Assert.Equal("unsloth/Z-Image-Turbo-GGUF", load.Json!["model_path"]!.GetValue<string>());
        Assert.Equal("z-image-turbo-Q4_K_M.gguf", load.Json!["gguf_filename"]!.GetValue<string>());
        Assert.True(server.Requests.Count(r => r.Path == "/api/inference/images/status") >= 3);
    }

    [Fact]
    public async Task Studio_load_failure_and_missing_model_are_reported()
    {
        var failing = new FakeImageServer { StudioLoaded = false, StudioLoadPolls = 1000, StudioLoadError = "out of memory" };
        var e = await Assert.ThrowsAsync<LlmException>(() => Client(failing, ImageProviderKind.UnslothStudio).GenerateAsync(Portrait, Ct));
        Assert.Contains("out of memory", e.Message, StringComparison.Ordinal);

        var none = new FakeImageServer { StudioLoaded = false };
        var e2 = await Assert.ThrowsAsync<LlmException>(() => Client(none, ImageProviderKind.UnslothStudio, x => x with { Model = null }).GenerateAsync(Portrait, Ct));
        Assert.Equal(LlmErrorKind.Configuration, e2.Kind);
        Assert.DoesNotContain(none.Requests, r => r.Path.EndsWith("/generate", StringComparison.Ordinal));
    }

    [Fact]
    public async Task Studio_health_says_idle_when_a_model_will_be_loaded()
    {
        var server = new FakeImageServer { StudioLoaded = false };
        var h = await Client(server, ImageProviderKind.UnslothStudio).CheckHealthAsync(Ct);
        Assert.True(h.Ready);
        Assert.Equal("idle", h.Status);
        var bad = await Client(new FakeImageServer { RequiredKey = "other" }, ImageProviderKind.UnslothStudio).CheckHealthAsync(Ct);
        Assert.False(bad.Ready);
        Assert.Equal("unauthorized", bad.Status);
    }

    [Fact]
    public async Task OpenAi_images_decodes_base64_and_notes_what_it_cannot_send()
    {
        var server = new FakeImageServer();
        var img = await Client(server, ImageProviderKind.OpenAiImages).GenerateAsync(Portrait with { Steps = 4 }, Ct);
        var gen = server.LastOrDefault();
        Assert.Equal("/v1/images/generations", gen.Path);
        Assert.Equal("768x1152", gen.Json!["size"]!.GetValue<string>());
        Assert.Equal("fake-image-model", gen.Json!["model"]!.GetValue<string>());
        Assert.Equal("b64_json", gen.Json!["response_format"]!.GetValue<string>());
        Assert.Null(gen.Json!["seed"]);
        Assert.Equal("Bearer image-key", gen.Header("Authorization"));
        Assert.Equal(FakeImageServer.Png, img.Data);
        Assert.Contains(img.Notes, n => n.StartsWith("seed not sent", StringComparison.Ordinal));
        Assert.Contains(img.Notes, n => n.StartsWith("negative prompt not sent", StringComparison.Ordinal));
        Assert.Contains(img.Notes, n => n.StartsWith("steps not sent", StringComparison.Ordinal));
        Assert.Contains(img.Notes, n => n.Contains("revised prompt", StringComparison.Ordinal));
    }

    [Fact]
    public async Task OpenAi_gpt_image_gets_no_response_format()
    {
        var server = new FakeImageServer();
        await Client(server, ImageProviderKind.OpenAiImages, x => x with { Model = "gpt-image-1" }).GenerateAsync(new ImageRequest { Prompt = "x" }, Ct);
        Assert.Null(server.LastOrDefault().Json!["response_format"]);
    }

    [Fact]
    public async Task Recorder_gets_image_calls()
    {
        var server = new FakeImageServer().FailNext(HttpStatusCode.BadRequest, "{\"detail\":\"bad prompt\"}");
        var recorder = new ListRecorder();
        var client = Client(server, ImageProviderKind.ZImage, recorder: recorder);
        await Assert.ThrowsAsync<LlmException>(() => client.GenerateAsync(Portrait, Ct));
        await client.GenerateAsync(Portrait, Ct);
        Assert.Equal(2, recorder.Records.Count);
        Assert.All(recorder.Records, r => Assert.Equal(LlmOperation.GenerateImage, r.Operation));
        Assert.All(recorder.Records, r => Assert.Equal(ImageProviderKind.ZImage, r.ImageProvider));
        Assert.Equal(LlmCallStatus.Failed, recorder.Records[0].Status);
        Assert.Equal(LlmCallStatus.Ok, recorder.Records[1].Status);
        Assert.Equal("illustration", recorder.Records[1].Purpose);
    }

    [Fact]
    public async Task Ollama_unload_sends_keep_alive_zero_and_takes_a_v1_address()
    {
        var server = new FakeLlmServer();
        var client = TestClients.Create(server, LlmProviderKind.Ollama, e => e with { BaseUrl = new Uri(FakeLlmServer.BaseHost + "/v1"), Model = "qwen3:8b" });
        Assert.True(await client.UnloadAsync(cancellationToken: Ct));
        Assert.Equal("/api/generate", server.LastRequest.Path);
        Assert.Equal(0, server.LastRequest.Json!["keep_alive"]!.GetValue<int>());
        Assert.Equal("qwen3:8b", server.LastRequest.Json!["model"]!.GetValue<string>());
        Assert.False(await TestClients.Create(new FakeLlmServer(), LlmProviderKind.OpenAiCompatible).UnloadAsync(cancellationToken: Ct));
    }
}

internal static class FakeImageServerExtensions
{
    public static FakeRequest LastOrDefault(this FakeImageServer s) => s.Requests[^1];
}
