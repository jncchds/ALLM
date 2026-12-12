# Allm

Shared LLM library for .NET, published as NuGet packages to GitHub Packages. `README.md` has the packages and how to use them; `docs/` has the design choices and the guide.

Build and test: `dotnet build Allm.slnx -m:1`, `dotnet test Allm.slnx --no-build -m:1`. Tests need no network: they run against `Allm.Testing.FakeLlmServer`.

## Versioning and release notes

`VERSION` at the repo root is the single source of truth: every package gets that version (`Directory.Build.props` reads it). `RELEASE_NOTES.md` has one `## vX.Y.Z — YYYY-MM-DD` section per version, newest first. With every commit that changes what users of the packages get:

1. `git fetch`, then check whether `origin/release/<VERSION>` exists, i.e. the version is already released.
2. If it does, bump `VERSION` and add a section on top: the next patch for fixes and small changes, the next minor for a major feature or a breaking change.
3. If it doesn't, add to the existing top section; never bump a version nobody has seen.
4. Set the top section's date to today. One short, user-facing line per change, prefixed `feat:` or `fix:`. Name the catalogue id a fix covers (`fixes LLM-007`).

Changes to CI, docs, tests or the build alone need no bump and no note.

Releasing (only when the user asks): `git push origin main:release/X.Y.Z`. The workflow stops if the branch doesn't match `VERSION`, the version has no notes, or the version was already released from another commit (a NuGet version can't be replaced).
