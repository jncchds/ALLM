using Allm.Anthropic;
using Allm.Gemini;
using Allm.Http;
using Allm.Ollama;
using Allm.OpenAI;

namespace Allm;

/// <summary>Builds the client for an endpoint, whatever its provider.</summary>
public static class AllmFactory
{
    /// <summary>
    /// A client for <paramref name="endpoint"/>. Cheap to make: connections live in a pool shared by
    /// all clients, so one per call is fine. Share one <paramref name="options"/> instance.
    /// </summary>
    public static LlmClient Create(LlmEndpoint endpoint, AllmClientOptions? options = null) =>
        new(CreateProvider(endpoint, options?.Handler), options);

    /// <summary>The bare provider, without retries, timeouts or recording.</summary>
    public static ILlmProvider CreateProvider(LlmEndpoint endpoint, HttpMessageHandler? handler = null) => endpoint.Kind switch
    {
        LlmProviderKind.OpenAiCompatible or LlmProviderKind.OpenRouter or LlmProviderKind.GeminiOpenAi => new OpenAiCompatibleProvider(endpoint, handler),
        LlmProviderKind.OpenAi => new OpenAiProvider(endpoint, handler),
        LlmProviderKind.Ollama => new OllamaProvider(endpoint, handler),
        LlmProviderKind.Gemini => new GeminiProvider(endpoint, handler),
        LlmProviderKind.Anthropic => new AnthropicProvider(endpoint, handler),
        _ => throw new LlmException(LlmErrorKind.Configuration, $"Unknown provider kind {endpoint.Kind}."),
    };
}
