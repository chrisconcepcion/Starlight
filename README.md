# Starlight

**Starlight runs large language models on affordable graphics cards.**

Starlight is an inference engine for large models that do not fit comfortably on a 16 GB card. The models it serves today are the **Qwen 3.8** family: the **27B** model and the **Flash-Next** mixture-of-experts model. It is written in C++ with CUDA and HIP kernels, serves an OpenAI-compatible HTTP API (so the coding tools you already use can talk to it), and uses speculative decoding to write answers faster.

**What to expect.** This project is an attempt to get a high yield of performance from affordable hardware. We do not claim in any way to provide the most accurate or the highest-quality quants. What we aim for is something usable for day-to-day agentic coding. The speed of every supported card is on the [benchmark page](BENCHMARKS.md).

[Get started](#get-started) | [Supported cards](#supported-cards) | [The Launcher](#the-launcher) | [Models](#models) | [Build details](#build-details) | [What you need](#what-you-need) | [Flash with less memory (CAR)](#qwen-flash-with-less-memory-cache-aware-routing-car) | [Benchmarks](BENCHMARKS.md) | [Helping out](#helping-out)

## Get started

The Launcher and the engine program are used together, so here is the whole setup in one place:

```bash
git clone https://github.com/chrisconcepcion/Starlight.git
cd Starlight
bash tools/package/build_apps.sh ~/starlight-apps     # the Launcher

# the engine program - NVIDIA cards:
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)" --target starlight-engine
python3 tools/one_program/install_one_program.py build/apps/starlight-engine

# the engine program - AMD RX 9070 XT (for the RX 7900 XTX use --arch gfx1100):
python3 tools/one_program/amd/join_amd_programs.py --arch gfx1201 --rocm /opt/rocm-7.2.0
python3 tools/one_program/amd/install_one_program_amd.py ~/engine_build/one-amd-gfx1201/one/starlight-engine

mkdir -p ~/models        # download one model file into it (the Models table below links each one)
~/starlight-apps/starlight-launcher      # the page is http://127.0.0.1:8190/launcher/
```

Then, on the **Start the model** panel: tick your graphics card, pick the model file, pick the speed mode and the context length, and press Start. The page offers only the files and speed modes your card can run, and the installers above put the engine program where the Launcher looks for it (`~/artifacts_bin/`). [What you need](#what-you-need) lists the compilers and drivers; [build details](#build-details) has the options behind these commands.

## Supported cards

| Card | Memory | Architecture | Speeds measured on it |
|---|---|---|---|
| NVIDIA RTX 5070 Ti | 16 GB | `sm_120a` | [benchmarks](BENCHMARKS.md#rtx-5070-ti-16-gb-one-card) |
| NVIDIA RTX 5060 Ti, one card | 16 GB | `sm_120a` | [benchmarks](BENCHMARKS.md#rtx-5060-ti-16-gb-one-card) |
| NVIDIA RTX 5060 Ti, two cards together | 16 GB each | `sm_120a` | [benchmarks](BENCHMARKS.md#2-x-rtx-5060-ti-16-gb-each-two-cards-together) |
| AMD Radeon RX 9070 XT | 16 GB | `gfx1201` | [benchmarks](BENCHMARKS.md#rx-9070-xt-16-gb-one-card) |
| AMD Radeon RX 7900 XTX | 24 GB | `gfx1100` | [benchmarks](BENCHMARKS.md#rx-7900-xtx-24-gb-one-card) |

## The Launcher

Starlight is used through the **Launcher**, a small desktop app (written in Go) whose page opens in a window of its own (or in your default browser). It finds the engine program and the model file that belong to your card, starts the engine with settings that fit, sits between your coding tool and the engine to repair the usual local-model slips, and has a benchmark built in, so the numbers you see are numbers you can repeat on your own card. The Launcher recognizes the model files by their checksum, so the file name does not matter, and more model folders can be added in step 2 of the page (*Model folders*). A program can also be picked by hand under *Advanced*.

The whole job is done from this one page, with no engine flags to remember and no config file to edit. Here is a walk through it.

**Start the model.** Pick the card, the model file, the speed mode and the context length, then press Start. This part of the page shows the engine features of a Qwen Flash run on two RTX 5060 Ti cards (cache-aware routing is on) and the line that says what Start is about to do.

![The Start tab: engine features of a Flash run on two RTX 5060 Ti cards, and the line that says what Start will do](assets/launcher/start.png)

**Use it.** The address, model name and key your coding tool needs, a button that sets up `pi` for you, and a box to ask the model something right on the page.

![The Use it tab: the Try it box and the Connect your tool panel](assets/launcher/use-it.png)

**People.** Give each person who uses your model a key of their own and a share of the cache. The three names in this picture are examples.

![The People tab: three example people, each with a key and a share of the cache](assets/launcher/people.png)

**Tune.** Sampling presets and boxes (an empty box means the engine's own value) and the chat-template switch for the 27B.

![The Tune tab: sampling presets and boxes, and the chat template switch](assets/launcher/tune.png)

**Repairs.** Every repair the proxy makes between your tool and the engine is a switch, with a *Why?* next to it that explains what it does.

![The Repairs panel: loop guard, thinking that goes round, tool calls, summaries and the other switches](assets/launcher/repairs.png)

**Measure.** The benchmark that is built in: decode speed, prompt-processing speed and several requests at once, run on the engine you just started.

![The Measure tab: the benchmark settings and the Earlier runs list](assets/launcher/measure.png)

Also on the page: **Requirements** (checks the machine and says what is missing), **Failures** (every broken answer, repaired or not, kept to read), **Launch profiles** (save and load a whole set of settings), **Requests, live** and **Look** (colours). You can also let other computers on your network use the model from the *Use it* panel.

You can also run the engine program by hand; the build details below show how.

## Models

The model files are **not** in git. They are on my Hugging Face page, **[huggingface.co/feverdoingwork](https://huggingface.co/feverdoingwork)**. Download one into `~/models/` (or any folder the Launcher knows).

| Model file | Size | Family | Measured on (see the [benchmark page](BENCHMARKS.md)) |
|---|---|---|---|
| [Qwen3.8-27B-IQ-A-Starlight](https://huggingface.co/feverdoingwork/Qwen3.8-27B-IQ-A-Starlight) | 11.9 GiB | 27B | RTX 5070 Ti, RX 9070 XT |
| [Qwen3.8-27B-NVFP4-mini-Starlight](https://huggingface.co/feverdoingwork/Qwen3.8-27B-NVFP4-mini-Starlight) | 12.6 GiB | 27B | RTX 5070 Ti |
| [Qwen3.8-27B-Q4-mix-Starlight](https://huggingface.co/feverdoingwork/Qwen3.8-27B-Q4-mix-Starlight) | 13.3 GiB | 27B | RX 7900 XTX |
| [Qwen3.8-Flash-Next-iq3_s_turbo-Starlight](https://huggingface.co/feverdoingwork/Qwen3.8-Flash-Next-iq3_s_turbo-Starlight) | 64.8 GiB | Flash-Next | RTX 5070 Ti, RTX 5060 Ti (one and two cards), RX 9070 XT |
| [Qwen3.8-Flash-Next-iq3_xxs_turbo-Starlight](https://huggingface.co/feverdoingwork/Qwen3.8-Flash-Next-iq3_xxs_turbo-Starlight) | 54.7 GiB | Flash-Next | RTX 5070 Ti, RX 9070 XT |
| [Qwen3.8-Flash-Next-iq3_xxs_turbo_mini-Starlight](https://huggingface.co/feverdoingwork/Qwen3.8-Flash-Next-iq3_xxs_turbo_mini-Starlight) | 50.0 GiB | Flash-Next | RTX 5070 Ti, RX 9070 XT |

The 27B files fit on the card. The Flash-Next files are much bigger than the card: the engine keeps most of the experts in system RAM and moves the ones in use to the card (see [Flash with less memory](#qwen-flash-with-less-memory-cache-aware-routing-car)).

## Build details

[Get started](#get-started) above is the whole setup; this section is the detail behind those commands. On every card Starlight is **one program**, `starlight-engine`: it holds both engines (the 27B and Flash-Next), and the model you start decides which one runs. The installer stores the one file under the two names the Launcher looks for, one for each model family (the second name is a link where the disk allows it, so it takes no extra room), so you only have to build it once.

| Cards | Model family | Engine program | How to build it |
|---|---|---|---|
| NVIDIA | 27B (IQ-A, NVFP4-mini) and Flash-Next | `starlight-engine` | the CMake target `starlight-engine`, then the installer (below) |
| AMD RX 9070 XT (`gfx1201`) | 27B (IQ-A) and Flash-Next | `starlight-engine` | the AMD join tool, then the AMD installer (below) |
| AMD RX 7900 XTX (`gfx1100`) | 27B (Q4-mix) and Flash-Next | `starlight-engine` | the AMD join tool, then the AMD installer (below) |

**NVIDIA: both model families in one program**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)" --target starlight-engine
python3 tools/one_program/install_one_program.py build/apps/starlight-engine
```

The build takes about 10 minutes on a machine with 20 threads. The installer copies the program into `~/artifacts_bin/` under the two names the Launcher looks for, one for each model family (the second name is a link where the disk allows it, so it takes no extra room), after asking the program a few questions that do not touch a card. `--bank FOLDER` puts it in another folder instead. If you want only one family, the 27B engine builds on its own with `--target starlight-serve`, and the Flash engine with `bash tools/ops/build_flash_engine.sh --nvidia`.

Add `-DSTARLIGHT_WITH_NCCL=OFF` to the first line to build without NCCL (one card only). Example, two RTX 5060 Ti with speculative decoding (a `.starlight` file starts the 27B engine; `--family 27b` or `--family flash` says it outright):

```bash
./build/apps/starlight-engine /path/to/model.starlight \
  --port 8091 --devices 0,1 --spec mtp --draft-tokens 3 \
  --kv-dtype int8 --kv-capacity 100000
curl -s http://127.0.0.1:8091/v1/models
```

**Both families on AMD, one program** (`gfx1201` is the RX 9070 XT, `gfx1100` is the RX 7900 XTX)

```bash
python3 tools/one_program/amd/join_amd_programs.py --arch gfx1201 --rocm /opt/rocm-7.2.0
python3 tools/one_program/amd/install_one_program_amd.py <build-root>/one/starlight-engine
```

The join tool builds the two engines the way their projects build them today and links them into the one program (use `--arch gfx1100` for the RX 7900 XTX; `--rocm` points at your ROCm 7.2.x). The installer asks the program a few questions that do not touch a card, then stores it in `~/artifacts_bin/` under the two names the Launcher looks for, one for each model family (the second name is a link, so it takes no extra room). `--bank FOLDER` puts it in another folder instead. There is nothing to select under *Advanced*: the Launcher finds the program by those names.

## What you need

Linux on x86-64, and:

| For | You need |
|---|---|
| Every build | CMake 3.28 or newer, a C++20 compiler (GCC 13 is what we used), `pkg-config`, the libcurl development files (7.81 or newer; 7.85 or newer for AMD) |
| NVIDIA cards | the NVIDIA driver and the CUDA Toolkit. `starlight-engine` (and the 27B program built on its own) refuses to build with anything older than **CUDA 13.1**; the Flash program built on its own needs **CUDA 12.8 or newer** (we have built and run it with 13.1 and 13.2). NCCL for two cards. |
| AMD cards | **ROCm 7.2.x** with its `clang++` (we used 7.2.0 and 7.2.4), and the FFmpeg 6 or newer development libraries (the AMD builds need them; on NVIDIA they are optional and add image and video input) |
| The Launcher | Go 1.22 or newer |
| Model files | not in git: [huggingface.co/feverdoingwork](https://huggingface.co/feverdoingwork) |

**Setups we have tested on, with details.** More are being added. Other setups may work too, and if you try one I would like to hear about it.

| Setup | System | GPU software |
|---|---|---|
| 2 x RTX 5060 Ti | Linux kernel 6.8, Intel Core i9-12900K, 62.5 GiB RAM, PCIe 5.0 x8 per card, peer-to-peer between the cards switched on | CUDA 13.1, NVIDIA driver 610.57.04 with the community open-kernel-module patch [aikitoria/open-gpu-kernel-modules](https://github.com/aikitoria/open-gpu-kernel-modules) that allows peer-to-peer on GeForce cards |
| RX 7900 XTX | Linux Mint 22.3 (Ubuntu 24.04 base), kernel 7.2.6, Ryzen 7 7800X3D, 93 GiB RAM | ROCm 7.2.0 (HIP 7.2.26015, clang 22), CMake 3.28.3, GCC 13.3.0, Go 1.22.2 |

## Qwen Flash with less memory: cache-aware routing (CAR)

Flash-Next is a mixture-of-experts model: for every word a router picks a few of its many experts. All the experts together are far bigger than a 16 GB card, so the engine keeps most of them in **system RAM** and copies the ones in use to the card. Each expert that is not already on the card costs a copy, and those copies are what slow the model down.

**CAR cuts the copies.** When the router is choosing between experts that score about the same, it prefers the ones already on the card. The trade is a bias: the experts it picks are not exactly the plain router's, a very small change in the answers. CAR is on by default, at strength 0.4.

If your PC has less memory, these are the levers (all in the Launcher's *Start the model* panel, under the engine features):

- **A smaller file**: `iq3_xxs_turbo` (54.7 GiB) and `iq3_xxs_turbo_mini` (50.0 GiB) instead of `iq3_s_turbo` (64.8 GiB).
- **Less system RAM for the experts**: the setting "System RAM for the model's experts (GiB)" (48 GiB on a 16 GB card). Fewer experts fit in RAM, so more of them have to come from disk. I expect CAR to matter more the less RAM you give, because every expert it avoids fetching is then a slow read avoided. I have not published a RAM sweep with the current files; the measurements below are at 48 GiB.
- **An experts file** (optional): a second model file with the expert weights in a smaller format, about 10 GiB smaller in RAM.
- **CAR strength**: higher is faster and a little further from the plain router. 0.2 to 0.6 is the range that was measured; the default is 0.4. If exactness matters more to you than speed, switch CAR off (the checkbox next to it).

**What it bought in our tests.** On the RTX 5070 Ti and the RX 9070 XT, with 48 GiB of RAM for the experts, CAR made the three Flash files 19 to 34 % faster than the plain router. The gain was the biggest on the biggest file, which has the most experts outside the card. The tables are on the [benchmark page](BENCHMARKS.md). I have not published a quality measurement of CAR.

## Benchmarks

[BENCHMARKS.md](BENCHMARKS.md) has the decode speed of every supported card, measured through the Launcher's own benchmark with temperature 1.0, top-p 0.95, top-k 20 and thinking on, three passes. Every number on that page is read from a saved receipt; a cell that says "not measured yet" has no qualified measurement.

## Helping out

The goal of this project is to make affordable hardware capable of being used with AI, and company on the way is welcome.

- **Contributors and testers wanted.** Different cards, drivers, ROCm and CUDA versions, Linux distributions: if you try Starlight and it works (or breaks), tell me. Open an issue or a pull request, or find me on Reddit.
- **Open to merging with other projects** that share the goal.
- **Gifts of API usage or subscriptions help a lot.** Maintaining the engine is a lot of work and a lot of tokens. If you would like to help that way, say hello on Reddit.
- **Tips:** [ko-fi.com/feverdoingwork](https://ko-fi.com/feverdoingwork)

Find me on Reddit: [u/feverdoingwork](https://www.reddit.com/user/feverdoingwork). Models: [Hugging Face](https://huggingface.co/feverdoingwork).

## Where things are

| Folder | What it holds |
|---|---|
| `src/`, `include/` | the engine: runtime, kernels (CUDA and HIP), serving layer |
| `apps/` | `starlight-serve` (the 27B engine), `starlight-engine` (both engines in one program, NVIDIA), the CLI and the Launcher |
| `tools/` | converters, packaging and build scripts, the engine's own tool sources |
| `tests/` | unit tests and device checks |
| `bench/`, `eval/` | micro-benchmarks and the evaluation harness |
| `examples/` | example requests for the CLI |
| `third_party/` | bundled libraries (see `THIRD_PARTY_NOTICES.md`) |

## License

- Upstream lineage: a heavily modified fork; see [`NOTICE`](NOTICE).
- License: [`LICENSE`](LICENSE) (Apache-2.0).
