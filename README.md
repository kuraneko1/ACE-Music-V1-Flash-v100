# ACE Music V1 Flash — NVIDIA Tesla V100 (`sm_70`) Fork

[![V100 Guide](https://img.shields.io/badge/Docs-V100.md-blue)](V100.md)
[![Hugging Face GGUF](https://img.shields.io/badge/Hugging%20Face-v100--GGUF-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/higa2515/ACE-Music-V1-Flash-v100-GGUF)
[![Upstream](https://img.shields.io/badge/Upstream-ACE--Music--V1--Flash-111111)](https://github.com/ACE-Music/ACE-Music-V1-Flash)

> **Honest Scope Notice — Volta (`sm_70`) Only**
> This fork is **specifically built and tuned for NVIDIA Volta (`sm_70`: Tesla V100 32GB / 16GB and Tesla PG500-216)**, where the official upstream release (`54cc099`) crashes on DiT (`flash_attn_ext_f16` arch 700 unsupported) and runs AudioDecoder/LM slowly.
> **It is NOT intended to speed up newer GPU generations (Turing `sm_75`, Ampere `sm_80`/`sm_86`, Ada `sm_89`, Hopper `sm_90`, or Blackwell `sm_100+`).** Newer GPUs already have native `BF16` and modern MMA FlashAttention in upstream — please use the official [ACE-Music/ACE-Music-V1-Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) repository if you are not on Volta.

### Pre-Converted Model (Non-Quantized FP16/FP32 GGUF)

Drop-in FP16/FP32 GGUF weights + tokenizers/configs: **[higa2515/ACE-Music-V1-Flash-v100-GGUF](https://huggingface.co/higa2515/ACE-Music-V1-Flash-v100-GGUF)** (`11.54 GiB` GGUF total).

- **Not quantization — and zero BF16 conversion overhead at inference**: This is **not** lossy integer/block quantization (`Q8_0` / `Q4_K_M`). Because Volta (`sm_70`) has no hardware `BF16` instructions or `BF16` Tensor Cores, running `BF16` weights directly would force slow software `FP32` fallback (or fail) on every inference step. Pre-converting the weights to `FP16/FP32` GGUF lets Volta's `FP16` Tensor Cores (`FP16` input + `FP32` accumulation) compute directly with **no runtime BF16→FP16 conversion**.
- **Official model compatibility**: You can also use the official [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) safetensors directly — `acemusic --bits 16` converts them once on first launch to the exact same `F16/F32` GGUF format (identical inference speed afterward). Downloading `v100-GGUF` simply skips the initial ~12 GB safetensors download and one-time local conversion.

### Key Changes from Upstream (`54cc099`)

- **Volta `sm_70` CUDA/C++ Engine (`src/cpp/llama.patch`, `dit.h`, `audio-decoder.h`)**: Fixes the `sm_70` DiT FlashAttention crash, restores Volta FP16 Tensor Core GEMM paths, tunes CUDA kernels (gated to `sm_70`) for V100 HBM2 bandwidth, aligns `dit.h` q/k normalization to `x * rsqrt(sum(x^2) + 1e-6)`, and fixes a CUDA null-mask dereference in `fattn.cu` (`503f4dd`).
- **LM & AudioDecoder Optimizations (`d97f66e`, Bit-Exact vs. `build-sm70`)**: Adds GPU Sparse Top-K Markov head correction (`markov_gpu.cu`), GPU `argmax`/`concat`, and AudioDecoder `Bias+Snake` / `Residual Add+Bias` graph fusions (100% bit-exact relative to the earlier V100 `build-sm70` build only).
- **SheetSage2 V100 Patch (`patches/sheetsage2-v100.patch`)**: Volta FP16 auto-selection + CUDA Graph decoder (`23.8 s -> 6.0 s`, `4.0×` speedup, matching token output on tested 2m26s track).
- **WebUI PWA (`src/web/`)**: Adds web app manifest, service worker, and icons.

### Speed Comparison & Mathematical Equivalence (V100 / PG500-216 `sm_70`, 30s FP16, `seed=42`, `--draft-text 7 --draft-music 7`)

| Stage | Official Upstream (`54cc099`) | Earlier V100 (`build-sm70`) | Latest (`d97f66e`) | Generation Speed (Latest) | Speedup vs. Official | Mathematical Equivalence |
| --- | --- | --- | --- | --- | --- | --- |
| **LM** (187 Plan + 750 Music = 937 tok) | `9.911 s` (`95 tok/s`) | `4.068 s` (`230 tok/s`) | **`3.910 s`** | **`240 tok/s`** (Music: `~245 tok/s`) | **2.53×** (`-60.5%`) | vs. `build-sm70` only: **100% bit-exact** (187/187 Plan, 750/750 Music) · vs. Official: Plan 187/187 & Metadata exact; Music diverges at frame `22` (FP16 Tensor Core rounding) |
| **DiT** (`750` frames, 12 steps) | **Crashes** (`EXIT=134`, arch 700 error) | `0.796 s` (`37.7× RT`) | **`0.796 s`** | **`37.7× real-time`** (`942 frames/s`) | **Fixes `sm_70` crash** | vs. `build-sm70` only: **100% bit-exact** (`max_abs = 0.0`) · vs. Official (MLX/PyTorch): `dit.h` q/k norm aligned to `x * rsqrt(sum(x^2) + 1e-6)`; SNR vs. official reference pending V100 re-measurement |
| **AudioDecoder** (`48 kHz stereo 30s`) | `97.342 s` (`0.31× RT`) | `1.337 s` (`22.4× RT`) | **`1.284 s`** | **`23.4× real-time`** | **75.8×** (`-98.7%`) | vs. `build-sm70` only: **100% bit-exact** (`max_abs = 0.0`) · vs. Official FP32: **`SNR 63.15 dB`**, **`cos = 0.99999976`** (`max_abs = 2.668e-03`) |
| **Total (30 s song compute)** | **N/A** (`107.25 s+`, DiT crashes) | `6.201 s` (`4.8× RT`) | **`5.990 s`** | **`5.0× real-time`** | **>17.9×** (and actually runs on V100) | End-to-end 100% bit-exact vs. earlier V100 `build-sm70` only |

*Note: "100% bit-exact" applies strictly to comparisons against the earlier V100 `build-sm70` build, not against official upstream FP32/BF16 outputs. For DiT, `dit.h` aligns q/k normalization to the same `x * rsqrt(sum(x^2) + 1e-6)` formula as the MLX/PyTorch reference implementations; DiT SNR against the official MLX/PyTorch reference has not yet been re-measured on V100 (only comparison against `build-sm70` is measured above).*

### Actual VRAM Usage, ~10-Min Song & 16GB / 8GB Floor (`acemusic serve`, FP16)

Measured on live `V100-PCIE-32GB` and `cudaMalloc`-clamped `PG500-216` (`build-sm70-new`):

| Configuration (`--backend cpp --lm-backend cpp --bits 16`) | Peak VRAM (Free Req.) | Measured Speed | Notes |
| --- | --- | --- | --- |
| **32GB Resident + `draft 7/7`** (9m 43.6s / `583.64 s` lyric song, `--duration 600`) | **`16,742 MiB` (`16.35 GiB`)** | **`155.28 s` compute (`3.76× RT`)** (`187.28 s` incl. FLAC) | Constant VRAM across entire ~10-min song (8m00s inst.: `104.45 s` compute / `4.60× RT`) |
| **16GB Clamped: Resident + `draft 7/7`** | `16,656 MiB` (`16.27 GiB`) req. | **FAIL (OOM)** | Exceeds `16.00 GiB` by ~270 MiB at `decode` warmup |
| **16GB Clamped: Resident + `draft 0/0`** *(16GB Streaming Sweet Spot)* | **`14,766 MiB` (`14.42 GiB`)** | **`11.37 s` wall / 30s (`3.3× RT`)** | Full FP16 streaming with ~1.6 GiB headroom (LM `158.5 tok/s`) |
| **16GB Clamped: `--staged` + `draft 7/7`** *(16GB Long-Form / Headroom)* | **`8,756 MiB` (`8.55 GiB`)** | **`14.88 s` wall / 30s (`2.4× RT`)** | Stage-by-stage offload with ~7.5 GiB headroom (LM `218.6 tok/s`) |
| **Minimum Floor (`--staged` + `draft 0/0`)** | **`8,090 MiB` (`7.90 GiB` net / `8.00 GiB` free)** | **`15.35 s` wall / 30s (`2.3× RT`)** | Hard floor (`7.75 GiB` OOMs in `acemusic-audio`); `draft 7/7` needs **`8.50 GiB`** |

*Takeaway: **16 GB VRAM** is the practical sweet spot for lossless FP16 (use `--draft-text 0 --draft-music 0` for streaming at `14.42 GiB`, or `--staged --draft-text 7 --draft-music 7` at `8.55 GiB`); **`8.00 GiB` free** (`--staged --draft-text 0 --draft-music 0`) is the bare minimum floor with virtually zero headroom. Note that `src/cpp/llama.patch` moves `LLM_TENSOR_LOOP` to `LLM_TENSOR_LAYER_OUTPUT`, keeping loop tensors such as `loop_initial [n_embd, n_ctx_train]` resident on the GPU (~96–192 MiB additional VRAM) to avoid per-token CPU-GPU synchronization.*

### Quick Start (`sm_70`)

```bash
# 1. Build for Volta (sm_70)
cmake -S src/cpp -B src/cpp/build-sm70 \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF
cmake --build src/cpp/build-sm70 -j$(nproc)

# 2. Download pre-converted FP16/FP32 GGUF models
hf download higa2515/ACE-Music-V1-Flash-v100-GGUF --local-dir ./models/ACE-Music-V1-Flash

# 3. Serve
ACEMUSIC_CPP_DIR=./src/cpp/build-sm70 ./target/release/acemusic serve \
  --backend cpp --lm-backend cpp --bits 16 \
  --draft-text 7 --draft-music 7 \
  --models ./models/ACE-Music-V1-Flash --out ./outputs --port 23765
```

For full technical details, tensor conversion breakdown, SheetSage2 patch instructions, and troubleshooting, see **[V100.md](V100.md)**.

<!-- V100_FORK_HEADER_END -->

<p align="center"><img src="docs/images/flash-logo.jpg" alt="ACE Music v1 Flash" width="160"></p>
<h1 align="center">ACE Music V1 Flash</h1>
<h3 align="center">Loop Is All You Need for SOTA Music Generation</h3>
<p align="center">
    <a href="https://acemusic.ai"><img src="https://img.shields.io/badge/ACE%20Music-acemusic.ai-111111" alt="ACE Music"></a>
    <a href="https://huggingface.co/ACE-Music/ACE-Music-V1-Flash"><img src="https://img.shields.io/badge/Hugging%20Face-model-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face"></a>
    <a href="https://huggingface.co/spaces/ACE-Music/ACE-Music-V1-Flash"><img src="https://img.shields.io/badge/Hugging%20Face-Space-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face Space"></a>
    <a href="https://modelscope.cn/models/acemusic/ACE-Music-V1-Flash"><img src="https://img.shields.io/badge/ModelScope-model-624AFF?logo=modelscope&logoColor=white" alt="ModelScope"></a>
    <a href="https://acemusic.ai/acemusic-v1-flash/"><img src="https://img.shields.io/badge/Project-page-2EA44F" alt="Project page"></a>
    <a href="https://discord.gg/PeWDxrkdj7"><img src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
</p>

English · [简体中文](docs/i18n/zh/README.md) · [日本語](docs/i18n/ja/README.md) · [한국어](docs/i18n/ko/README.md)

**ACE Music v1 Flash** is the edition of ACE Music v1 trained specifically for local inference; ACE Music v1 is ranked first on [AA](https://artificialanalysis.ai/music/leaderboard/vocals). Flash combines fast inference with the highest scores for song quality and prompt adherence among the open-weight models we compared on [WSB](https://huggingface.co/datasets/m-a-p/WildSongBench) and [ASB](docs/RESULTS.md#ace-song-bench-asb). It is built on [Qwen3.5 2B](https://huggingface.co/Qwen/Qwen3.5-2B-Base) modified into a [**looped transformer**](https://arxiv.org/abs/2610.23036), and it streams whole songs on your own machine faster than they play. Open source, free, local first. If you would rather not install anything, try it online at [acemusic.ai](https://acemusic.ai/acemusic-v1-flash/).

<p align="center">
  <a href="#install"><b>Install</b></a> ·
  <a href="#evaluation"><b>Evaluation</b></a> ·
  <a href="#architecture"><b>Architecture</b></a> ·
  <a href="#docs"><b>Docs</b></a>
</p>

<p align="center">
  <img src="docs/images/overview.png" alt="WildSongBench overall index against time to first audio for eleven systems: Flash is the fastest, and every system except Mureka 9 is both slower and lower" width="56%">
  <a href="https://artificialanalysis.ai/music/leaderboard/vocals"><img src="docs/images/aa-vocal-leaderboard.png" alt="Artificial Analysis vocal leaderboard, 3 December 2026: the hosted ACE Music v1 is first with Elo 1158" width="41%"></a>
</p>

<p align="center">
  <img src="docs/images/app-page.gif" alt="The acemusic page running locally: Compose on the left, the song library in the middle, the current song on the right, and a song playing in the player along the bottom" width="100%">
</p>

- 🎤 **A whole song from one prompt.** Up to 10 minutes of 48 kHz stereo, sung in 30 languages or instrumental, from a description and optional lyrics.
- ⚡ **You hear it while it is written.** First audio after 4.4 s on an RTX 5090 and 10.7 s on an M5 Max; a 3 min 40 s song is finished in 55 s.
- 💻 **Your hardware is enough.** Apple silicon, NVIDIA, AMD, Vulkan or CPU, down to an 8 GB laptop GPU.
- 🎼 **The score is yours to edit.** Flash can write melody and chords in ABC notation first, follow your changes, and cover a song you give it.
- 🧰 **One program for every use.** `acemusic` is a desktop app, a web page, a command line, a background service with an HTTP API, and an agent skill.

## Install

**Download the app.** The [latest release](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest) has installers: `.dmg` for macOS, setup `.exe` or `.msi` for Windows, `.deb`, `.rpm` or `.AppImage` for Linux. The first launch picks the configuration for your GPU and downloads the models.

**macOS says "ACE Music" is damaged and can't be opened?** The app is not signed by Apple yet. Move it to Applications, run this in Terminal, then open it again:

```sh
xattr -cr "/Applications/ACE Music.app"
```

**Or install from a terminal.** One line installs the program, its Python environment and the models for your GPU:

```sh
curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.sh | sh    # macOS (Apple silicon), Linux (x86-64)
```

```powershell
irm https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.ps1 | iex         # Windows
```

Then make a song from one of the 200 built-in examples (`acemusic examples` lists them), or from your own description:

```sh
acemusic run --example 009 -o duet.flac
acemusic run "your description of the song" --lyrics-file lyrics.txt -o song.flac
```

The first run starts a background service. Open http://127.0.0.1:23765 for the page: it plays the song as it arrives, shows its score and keeps every version.

📖 **[Install guide](docs/INSTALL.md)**: what each machine needs (about 13 GB of disk, from 8 GB of GPU memory), every backend and precision, and installing from source.

## Evaluation

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/quality-dark.svg">
    <img src="docs/images/quality-light.svg" alt="SongBench mean on WildSongBench for ten open-weight models: Flash is highest at 6.582, then YuE2 at 6.494" width="49%">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/control-dark.svg">
    <img src="docs/images/control-light.svg" alt="Q3O prompt adherence on WildSongBench for ten open-weight models: Flash is highest at 4.791, then YuE2 at 4.682" width="49%">
  </picture>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img src="docs/images/speed-light.svg" alt="Time to first audio and real-time factor on eleven machines; every one is faster than real time" width="100%">
</picture>

- **Overall.** On WildSongBench, Flash has the fastest first audio and the highest overall index of any open-weight model: 83.28, averaging the quality and text-alignment indices computed as in the YuE2 paper. Only Mureka 9 scores higher (83.94), and it takes 16 s to start. The inputs are in [Results](docs/RESULTS.md#quality-and-speed-overview).
- **Quality.** On WildSongBench, the benchmark of the YuE2 paper, Flash has the highest SongBench score of the open-weight models: 6.582, ahead of YuE2 at 6.494.
- **Control.** Flash also follows its prompt most closely: 4.791 on Q3O, where Qwen3-Omni rates how well each song matches its description. No system in the YuE2 paper's tables, hosted or open, scores higher.
- **Speed.** Every machine we measured writes a song faster than it plays, from 8 times faster on an RTX 5090 to 1.2 times on a 16 GB Radeon.

[Results](docs/RESULTS.md) has every table, including all rows of the YuE2 paper. [Reproduce the results](docs/REPRODUCE.md) lists the prompts, seeds and scorers.

## Architecture

**The looped transformer.** The language model is Qwen3.5 2B with its 24 layers used as 32, in the prelude–recurrent block–coda layout of [Towards Looped Models Done Right](https://arxiv.org/abs/2610.23036). The middle 8 layers, the recurrent block, run twice per token by default. The same weights support one, two or three passes. Before each pass an input write mixes the prelude's output into the state kept from the previous pass, so the second pass refines the first. Flash gets the depth of a larger model for the weights and memory of a smaller one, which is what lets it run on a laptop.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/loop-dark.svg">
  <img src="docs/images/loop-light.svg" alt="One token passes the eight prelude layers, the eight recurrent-block layers twice, and the eight coda layers" width="100%">
</picture>

<p align="center"><sub>One token (the dot) passes the 8 prelude layers, the 8 recurrent-block layers twice (orange), and the 8 coda layers.</sub></p>

**Passes through the recurrent block.** The default is two passes. The weights were trained at all three depths. The WildSongBench mean is 6.463, 6.484 and 6.509 at one, two and three passes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/second-pass-dark.svg">
  <img src="docs/images/second-pass-light.svg" alt="WildSongBench results with one, two and three passes: SongBench mean 6.463, 6.484 and 6.509; Q3O 4.787, 4.741 and 4.756; SongBench musicality 5.629, 5.658 and 5.677" width="100%">
</picture>

<p align="center"><sub>Same weights and decoder, 192 prompts with a score, two candidates per prompt. <a href="docs/RESULTS.md#passes-through-the-core">Every metric</a>.</sub></p>

**From a prompt to audio.** Three models run in a chain, and the audio is streamed while the song is still being written:

- **The looped language model** writes a plan, an optional score in ABC notation, then 25 music tokens per second.
- **DSpark**, a draft model, proposes several tokens at once; the language model keeps the ones it would have sampled.
- **A 2B DiT and a convolutional decoder** turn tokens into audio one 30.72 s window at a time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/pipeline-dark.svg">
  <img src="docs/images/pipeline-light.svg" alt="Description and lyrics pass the language model, the DiT and the audio decoder; streamed windows overlap" width="100%">
</picture>

<p align="center"><sub>Orange: the language model and what it writes. Blue: the DiT and the audio decoder. Bottom: streaming windows; light blue is rendered again so each window continues the last.</sub></p>

[How it works](docs/HOW_IT_WORKS.md) has the details.

## Usage

| Command | What it does |
| --- | --- |
| `acemusic run DESCRIPTION` | make a song; `--lyrics-file`, `--duration`, `--seed`, `--abc` (write a score first), `--cover SONG_OR_FILE`, `-o FILE` |
| `acemusic examples` | 200 example prompts in 30 languages; use one with `run --example ID` |
| `acemusic list` / `show SONG` | the library, and one song's plan, lyrics and score |
| `acemusic retake SONG --at 30` | keep the first 30 s and write the rest again |
| `acemusic export SONG -o song.mp3` | save a song as FLAC, MP3 or WAV |
| `acemusic service start` / `stop` | load the models in the background, or release them |
| `acemusic profile` | benchmark this computer |

Coding agents can install and drive `acemusic` through the bundled skill, [skills/acemusic](skills/acemusic/SKILL.md):

```sh
npx skills add ACE-Music/ACE-Music-V1-Flash
```

In Claude Code: `/plugin marketplace add ACE-Music/ACE-Music-V1-Flash`, then `/plugin install acemusic@acemusic`. For Gemini: `gemini skills install https://github.com/ACE-Music/ACE-Music-V1-Flash.git --path skills/acemusic`.

## Docs

| Document | What it covers |
| --- | --- |
| [Install and models](docs/INSTALL.md) | every machine and precision, the 8 GB mode, installing from source, where the models go |
| [Moore Threads GPUs](docs/MUSA.md) | preparing a MUSA environment by hand: PyTorch, vLLM and MATE, and the precisions the card runs |
| [Command line](docs/CLI.md) and the [command reference](skills/acemusic/references/cli.md) | every command by task, and every option |
| [App guide](docs/APP.md) and [desktop client](docs/desktop.md) | the page and the desktop app: making, editing and covering songs, the library, settings |
| [HTTP API](docs/API.md) | every request the service accepts, with examples |
| [Covers](docs/COVER.md) | covering a song from its transcribed score |
| [Writing prompts](docs/PROMPTING.md) | how to write the description and lyrics, and the settings that override them |
| [How it works](docs/HOW_IT_WORKS.md) | the three models, the looped transformer, streaming |
| [Results](docs/RESULTS.md) and [reproducing them](docs/REPRODUCE.md) | every quality and speed table, the YuE2 paper's rows, prompts, seeds and scorers |
| [Benchmark your machine](docs/PROFILE.md) | `acemusic profile` and how to read it |
| [Development](docs/DEVELOPMENT.md) | building from source, the folders, tests and the internal interfaces |
| [Acknowledgements and third-party code](docs/ACKNOWLEDGEMENTS.md) | the work this model builds on, and the licences of the code it includes |

## License

The source code in this repository is licensed under the [Apache License 2.0](LICENSE). The model weights are released under the [ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE). Third-party components retain their respective licenses, listed in [Acknowledgements and third-party code](docs/ACKNOWLEDGEMENTS.md).

## Citation

If Flash is useful in your work, please cite it:

```BibTeX
@misc{acemusic2026flash,
	title={ACE Music v1 Flash: Loop Is All You Need for SOTA Music Generation},
	author={Junmin Gong, Yulin Song, Wenxiao Zhao, Sen Wang, Shengyuan Xu, Jing Guo, Ruibin Yuan, Junyan Jiang},
	howpublished={\url{https://github.com/ACE-Music/ACE-Music-V1-Flash}},
	year={2026},
	note={GitHub repository}
}
```

Flash builds on looped transformers, Qwen3.5, DSpark, YuE2, εar-VAE2, SheetSage2, ACE-Step 1.5 and others: see [Acknowledgements and third-party code](docs/ACKNOWLEDGEMENTS.md).
