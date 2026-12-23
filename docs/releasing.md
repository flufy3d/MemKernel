# Cutting a release

The `build` workflow builds, tests and packages the CPU binaries (Windows, Linux on x86_64 and aarch64) and the Metal binaries (macOS). Pushing a `v*` tag also puts them in a **draft** release. The CUDA archives are built and tested on your own machine and added to the draft by hand.

## 1. Prepare `main`

1. Set the new version in all of these places. The tag build stops if one is missed:
   - `pyproject.toml`: `version`
   - `memkernel/__init__.py`: `__version__`
   - `include/memkernel.h`: `MK_VERSION_MAJOR`, `MK_VERSION_MINOR`, `MK_VERSION_PATCH` and `MK_VERSION_STRING`
2. Add a `## v<version>` section to `CHANGELOG.md`. It becomes the first draft of the release notes.
3. If the llama.cpp commit changes, update `LLAMA_CPP_COMMIT` in `.github/workflows/build.yml` and the commit in the READMEs and `docs/c_api.md`.
4. Push to `main` and wait for the `build` workflow to pass. It covers Windows and Linux only.
5. Start a full run, which adds macOS and the release assets, and wait for it to pass: `gh workflow run build --ref main`

Changes to documentation alone start no build. macOS runners can take an hour or more to become free, so the Mac build runs only for a tag or when started by hand.

## 2. Tag

```bash
git tag v1.2.0
git push origin v1.2.0
```

When the workflow finishes, the draft holds four wheels, four SDK archives, the source archive and `SHA256SUMS.txt`. Nobody else can see it yet.

If GitHub had no free macOS runner ("The job was not acquired by Runner"), choose **Re-run failed jobs**; nothing else needs repeating. If the build itself failed, delete the tag, fix the problem and tag again. If a draft already exists, delete it first: the workflow never overwrites a release.

## 3. Add the CUDA archives

Build the tagged commit with CUDA as in the [README](../README.md#1a-native-windows-msvc-2022--cuda--ninja--zero-wsl-dependency), using Python 3.12, and run `pytest` with the real models. Then package the build.

Windows, in the x64 Native Tools Command Prompt:

```bat
.venv-win\Scripts\python.exe scripts\package_release.py sdk --variant cuda13-sm86_120-py312
.venv-win\Scripts\python.exe scripts\package_release.py check dist\memkernel-1.2.0-win-x64-cuda13-sm86_120-py312.zip
```

Linux / WSL2 (needs `patchelf`):

```bash
python3.12 scripts/package_release.py sdk --variant cuda13-sm86_120-py312
python3.12 scripts/package_release.py check dist/memkernel-1.2.0-linux-x86_64-cuda13-sm86_120-py312.tar.gz
```

The text files in an archive come from the current commit and the binaries from the build directories, so check out the tag and rebuild before packaging. `--build-dir`, `--llama-bin` and `--native` select other build directories.

Collect everything in one empty directory, write the checksums again and upload:

```bash
mkdir release
gh release download v1.2.0 -D release
cp dist/memkernel-1.2.0-*cuda13* release/
python scripts/package_release.py checksums --out release
gh release upload v1.2.0 release/*cuda13* release/SHA256SUMS.txt --clobber
```

## 4. Publish

Edit the notes in the draft, including what was tested and what was not, check that it lists twelve assets, then publish it on GitHub or with:

```bash
gh release edit v1.2.0 --draft=false
```

## What CI does and does not test

Each platform runs `test_capi` and `pytest`. It then installs the finished wheel in a clean environment, compiles `test_capi.c` against the finished SDK archive, and checks that no binary depends on a build path or an unexpected library.

CI has no GGUF models and no real GPU, so the tests that load models skip themselves. Embedding and reranking on CUDA, on Metal and on the CPU have to be checked by hand.

The macOS binaries are built for macOS 14 (`MACOSX_DEPLOYMENT_TARGET` in the workflow) and carry an ad-hoc signature. They are not notarized.

## The DeepSeek Harness plugin

The plugin in `integrations/dsh` has its own version and goes to npm as `dsh-memkernel`. The `dsh release` workflow publishes it; npm trusts that workflow, so no token is stored.

1. Run the end-to-end check described in the [plugin README](../integrations/dsh/README.md#development).
2. Set the new version: `cd integrations/dsh && npm version 0.1.1 --no-git-tag-version`. Commit and push it.
3. Tag it: `git tag dsh-v0.1.1 && git push origin dsh-v0.1.1`. The workflow stops if the tag and `package.json` differ.

If you rename `.github/workflows/dsh-release.yml`, set up the trusted publisher again: `npm trust list dsh-memkernel`, `npm trust revoke`, then `npm trust github dsh-memkernel --file dsh-release.yml --repo flufy3d/MemKernel --allow-publish`.
