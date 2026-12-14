# qwen4-metal-llama.cpp

> **100% lossless Qwen4-35B-A3B (`AD-IQ2_XS` stock GGUF) Metal & speculative serving fork of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) for Apple Silicon.**
> **Zero Xcode required · Zero disk modification · `~14.5 GiB` RSS · `0 MB` swap on a 32 GB M1 Pro · Drop-in `llama-server` with 8 concurrent streams.**

### Measured Results on Apple M1 Pro 32 GB (`Apple7`, 16 GPU cores, 200 GB/s)

Stock public `Qwen4-35B-A3B-Uncensored-AD-IQ2_XS` (22.56 GiB GGUF) + `dflash2-Qwen4-35B-A3B-cf-Q4_K` (`-fa on -ctk q4_0 -ctv q4_0 -c 32768`, `0 MB` swap growth verified per run):

| Engine / Build | Peak RAM / Swap | Plain `tg32` (no spec) | Code / Cached Code | Thinking | Prose | Agentic Refactor | 26.7K 3-Needle NIAH | `-np 8` Aggregate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Upstream `llama.cpp` (pre-opt) | ~14 GiB / 0 MB | ~21.6 t/s | ~21.6 / ~21.6 | ~21.6 | ~21.6 | ~21.6 | 3/3 | — |
| `mometal` (MIT, MLX 4-bit) | ~18.2 GiB wired | **Crashes on M1 Pro** | — | — | — | — | — | 1 stream |
| `Splash-M1 1.8.0-m1` (Apache-2.0) | 15.78 GiB arena floor; `+1.4 GB` swap @ 17G cap | N/A (spec-only) | `6.9 t/s` (@ 17G cap) / `32–35 t/s` README (@ ~27 GB) | — | — | — | — | 1 stream |
| **This fork (`qwen4-opt-p5`, default)** | **14.5 GiB / 0 MB** | **38.3 t/s** *(39.1 peak)* | **56.8 / 65.8 t/s** | **48.3 t/s** | **39.4 t/s** *(42.6 Dyn)* | **134.4 t/s** *(142.3 Dyn)* | **3/3 PASS** (`306.2 pp / 49.6 tg`) | **84.5 t/s** *(94.2 peak)* |

- **Verification**: `4,623/4,623` `test-backend-ops -b MTL0` PASS · `156/156` + `253/253` FP64 Metal verifiers PASS · `llama-perplexity --kl-divergence` within unmodified `-ub 256` self-variance (PPL `4.536` vs `4.571`) · `6/6` bit-exact SHA parity across W1–W5 + 26.7K NIAH for the 10-slot graph cache · `8/8` (100%) deployed tool-call suite PASS (`1,487 ms` steady median, `53.9 tok/s` mean).
- **Serving profiles & security**: single-user desktop uses `-np 1 --cache-ram 1024 --spec-type ngram-simple,draft-dflash2 --spec-draft-n-max 7`; concurrent multi-agent uses `-np 8 -c 32768 --cache-ram 0 --spec-type draft-dflash2 --spec-draft-n-max 3`. Always bind `--host 127.0.0.1 --cors-origins localhost --api-key-file <key>` for local desktop daemons.
- **Full technical writeup, negative results & env knobs**: [`docs/qwen4-apple-silicon-sota.md`](docs/qwen4-apple-silicon-sota.md)
- **Quick build & 1-command reproduction (no Xcode needed)**:
  ```bash
  cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON
  cmake --build build --target llama-server llama-bench llama-perplexity test-backend-ops -j4
  ./scripts/bench-qwen4-apple-silicon.sh /path/to/Qwen4-35B-A3B-AD-IQ2_XS-00001-of-00002.gguf /path/to/dflash2-Qwen4-35B-A3B-cf-Q4_K.gguf
  ```

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
