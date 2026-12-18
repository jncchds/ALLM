# Allm

One .NET client for many LLM providers, with the fixes every project ends up writing again: timeouts that don't cut long streams, retries that don't burn a spent quota, errors hidden in a 200, reasoning in five different fields, JSON wrapped in prose.

| Provider | Kind | Chat, stream, tools, images | Embeddings | Transcription |
|---|---|---|---|---|
| LM Studio, llama.cpp, vLLM and other `/v1` servers | `OpenAiCompatible` | yes | yes | yes |
| OpenAI | `OpenAi` | yes | yes | yes |
| OpenRouter | `OpenRouter` | yes, with model fallbacks | yes | no |
| Ollama (native API) | `Ollama` | yes | yes | no |
| Google Gemini (native API) | `Gemini` | yes | yes | no |
| Google Gemini (OpenAI layer) | `GeminiOpenAi` | yes | yes | no |
| Anthropic | `Anthropic` | yes | no | no |

.NET 10. MIT license.

## Packages

All packages share one version.

| Package | What it is |
|---|---|
| `Allm` | The factory and every provider. Most projects need only this |
| `Allm.Core` | Contracts, errors, output helpers, tool loop. No dependencies |
| `Allm.Http` | The call pipeline and the OpenAI-compatible provider |
| `Allm.OpenAI`, `Allm.Ollama`, `Allm.Gemini`, `Allm.Anthropic` | One provider each |
| `Allm.Images` | Image generation: Z-Image, Unsloth Studio, OpenAI-style servers |
| `Allm.Extensions.AI` | Adapters to Microsoft.Extensions.AI |
| `Allm.Testing` | A fake model server and conformance cases for your tests |

## Install

The packages are on GitHub Packages, which asks for a login even for public packages. Put a `nuget.config` next to your solution:

```xml
<?xml version="1.0" encoding="utf-8"?>
<configuration>
  <packageSources>
    <clear />
    <add key="nuget.org" value="https://api.nuget.org/v3/index.json" />
    <add key="allm" value="https://nuget.pkg.github.com/jncchds/index.json" />
  </packageSources>
  <packageSourceMapping>
    <packageSource key="nuget.org"><package pattern="*" /></packageSource>
    <packageSource key="allm"><package pattern="Allm" /><package pattern="Allm.*" /></packageSource>
  </packageSourceMapping>
</configuration>
```

Pin an exact version (the newest is at the top of [RELEASE_NOTES.md](RELEASE_NOTES.md)): `<PackageReference Include="Allm" Version="0.1.1" />`.

Then log in. Never commit the token.

- **Your machine,** once: make a classic personal access token with only `read:packages`, then set it for your user:
  `dotnet nuget add source https://nuget.pkg.github.com/jncchds/index.json --name allm --username <you> --password <token> --store-password-in-clear-text --configfile ~/.nuget/NuGet/NuGet.Config`
- **GitHub Actions:** give the job `permissions: packages: read` (and `contents: read`), and the restore step this environment:
  `NuGetPackageSourceCredentials_allm: Username=${{ github.actor }};Password=${{ github.token }}`.
  If a private package is refused, open its settings on GitHub and add the repository under "Manage Actions access".
- **Docker builds:** pass the same variable as a build secret, not as an `ARG`:
  `RUN --mount=type=secret,id=nuget,env=NuGetPackageSourceCredentials_allm dotnet restore`.

Without a login, download the `.nupkg` files from the repository's [Releases](https://github.com/jncchds/ALLM/releases) into a folder and use that folder as the source.

## Use

```csharp
using Allm;
using Allm.Http;

var options = new AllmClientOptions { Recorder = myRecorder }; // one per app

var client = AllmFactory.Create(new LlmEndpoint
{
    Kind = LlmProviderKind.OpenAiCompatible,
    BaseUrl = new Uri("http://localhost:1234/v1"),
    Model = "google/gemma-4-12b",
    ApiKey = settings.ApiKey, // yours to store; Allm only sends it
}, options);

// One answer
var answer = await client.CompleteAsync("You answer briefly.", "Why is the sky blue?");
Console.WriteLine(answer.Text);

// Streamed
var full = await client.StreamToEndAsync(LlmRequest.From(null, "Tell me a story."), onText: Console.Write);

// JSON, with an image
var request = new LlmRequest
{
    Messages = [LlmMessage.User("Read this receipt.", LlmImage.FromBytes(bytes))],
    Output = LlmOutputFormat.JsonSchema("receipt", schemaJson),
    ReasoningEffort = ReasoningEffort.None,
    MaxTokens = 4000,
    Purpose = "receipt",
};
var receipt = await client.CompleteAsync(request);
if (receipt.IsTruncated) { /* cut by the token cap: see PartialJson.SalvageArray */ }
var json = JsonExtract.Find(receipt.Text); // using Allm.Output

// Embeddings
var vectors = await client.EmbedAsync(new EmbeddingRequest { Inputs = texts, Model = "nomic-embed-text" });
```

Every failure is an `LlmException` with a `Kind` (`Busy`, `QuotaExhausted`, `ContextTooLong`, `Auth`, `Timeout`...). Cancelling the token throws `OperationCanceledException` as usual. `answer.Notes` says what Allm left out or changed, for example a parameter the server refused.

More: [the guide](docs/guide.md), [which SDK each provider uses and why](docs/sdk-choices.md), [what was measured](docs/verification.md).

## Build and release

`dotnet build Allm.slnx`, `dotnet test Allm.slnx`. The tests run against a fake server and need no network.

| Workflow | Runs on | Result |
|---|---|---|
| `ci.yml` | push to `main`, pull requests | build, tests, packages as a run artifact |
| `release.yml` | push to a `release/X.Y.Z` branch (must match `VERSION`) | packages on GitHub Packages, GitHub Release `vX.Y.Z` with the `.nupkg` files |

To release, check that `VERSION` and the top section of `RELEASE_NOTES.md` are right on `main`, then run `git push origin main:release/X.Y.Z`. That section becomes the release's notes. A released version can't be replaced: to change it, bump `VERSION`.
