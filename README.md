# Odd DLSS

Faster **DLSS 4 Preset K** and **DLSS 4.5 Preset M** optimized for **NVIDIA RTX 50-series (Blackwell / SM 12.0)** and **RTX 40-series (Ada Lovelace / SM 8.9)** GPUs — **one single drop-in `nvngx.dll`** for D3D12 and D3D11 single-player games with OptiScaler.

> **No NVIDIA weights are included.** On first launch, `nvngx.dll` automatically extracts and caches the model weights once locally from your own `nvngx_dlss.dll` (`310.5+`) into `%LOCALAPPDATA%\OddDLSS\` (~0.3 seconds). Every launch and every other game after that loads instantly from cache.

---

## Quick Setup (2 Steps)

1. **Download** `Odd-DLSS-v1.1.zip` from [Releases](../../releases) and drop **`nvngx.dll`** into your game folder (next to the game `.exe`, OptiScaler, and stock `nvngx_dlss.dll` `310.5+`).
   - **Keep the game's original `nvngx_dlss.dll` untouched.**
2. **Launch the game** → press **`Insert`** (OptiScaler) → enable **Render Presets Override** → pick **Preset A**, **Preset N**, or **Preset O**.
   - *(On older OptiScaler versions, if `blackwell_nvngx.log` isn't created, set `NvngxPath=nvngx.dll` under `[Libraries]` in `OptiScaler.ini`.)*

---

## Which Preset Is What?

| OptiScaler Preset | What It Runs | Best For |
| :--- | :--- | :--- |
| **Preset A (`1`)** | **DLSS 4 Preset K — Turbo FP8 (Mode 16)** | Fastest option (`1.42×–1.55×` faster than stock K) with crisp fine-texture reconstruction (`0.993×` sharpness, `50.03 dB`). |
| **Preset N (`14`)** | **DLSS 4.5 Preset M — v1.6.1 Exact (Pure-FP8)** | Near-lossless Preset M quality (`52.94 dB`, `0` outliers) at `~1.20×–1.22×` faster than stock M. |
| **Preset O (`15`)** | **DLSS 4.5 Preset M — v1.6.1 Fast (Pure-FP8)** | Faster Preset M (`~1.34×–1.38×` faster than stock M) with `48.46 dB` parity. |
| **Presets B–M / Default** | **Stock NVIDIA DLSS** | 100% unmodified passthrough (native DLSS Frame Generation works untouched). |
| **`F9` Key (In-Game)** | **Live A/B Toggle** | Instant toggle vs Stock DLSS (`Preset A ↔ Stock K`, `Preset N / O ↔ Stock M`). |

---

## Benchmarks & Image Quality (PSNR)

### Hardware & Test Setup
- **GPU:** NVIDIA GeForce **RTX 5060 Laptop GPU** (Blackwell, `SM 12.0`)
- **Stock Reference:** NVIDIA DLSS **`310.9.1.0`** (`nvngx_dlss.dll`)
- **IQ Benchmark:** Real 4-frame **Cyberpunk 2077 HDR** capture (`1280×800 → 1920×1200`, Quality, `AutoExposure=1`) tested on both **D3D12** and **Native D3D11**
- **Timing:** GPU hardware timestamp queries on RTX 5060 Laptop

### Per-Preset Quality & Speed (`1280×800 → 1920×1200` Quality)

| Preset | Engine | Reference | sRGB PSNR | Linear PSNR | sRGB MAE | Outliers / NaNs | D3D11 ↔ D3D12 Parity | 1200p Qual Speedup |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Preset A (`1`)** | **Preset K FP8 Turbo (Mode 16)** | Stock DLSS 4 Preset K | **50.03 dB** | **52.16 dB** | `0.00154` (~0.39/255) | `0` / `0` | **999.00 dB** (bit-exact) | **1.43× – 1.48×** (`0.82–0.86 ms` vs `1.21–1.25 ms`) |
| **Preset N (`14`)** | **Preset M v1.6.1 Exact (Pure-FP8)** | Stock DLSS 4.5 Preset M | **52.94 dB** | **66.90 dB** | `0.00129` (~0.33/255) | `0` / `0` | **71.3 – 72.6 dB** (~0.02/255) | **1.20× – 1.22×** (`1.84 ms` vs `2.11–2.28 ms`) |
| **Preset O (`15`)** | **Preset M v1.6.1 Fast (Pure-FP8)** | Stock DLSS 4.5 Preset M | **48.46 dB** | **63.35 dB** | `0.00208` (~0.53/255) | `3` / `0` | **71.5 dB** (~0.02/255) | **1.34× – 1.38×** (`1.54 ms` vs `2.13 ms`) |

### Preset A (Preset K Turbo Mode 16) — Multi-Resolution Timing (RTX 5060 Laptop)
Interleaved 3-run median GPU time vs Stock NVIDIA DLSS 4 Preset K (`310.9.1.0`):

| Mode | Render → Output | Stock Preset K | Odd DLSS Preset A | Speedup |
| :--- | :--- | :---: | :---: | :---: |
| **1080p Quality** | `1280×720 → 1920×1080` | 1.119 ms | **0.787 ms** | **1.42×** |
| **1200p Quality** | `1280×800 → 1920×1200` | 1.225 ms | **0.855 ms** | **1.43×** |
| **1440p Quality** | `1707×960 → 2560×1440` | 1.900 ms | **1.285 ms** | **1.48×** |
| **1440p Performance** | `1280×720 → 2560×1440` | 1.875 ms | **1.217 ms** | **1.54×** |
| **4K Quality** | `2560×1440 → 3840×2160` | 4.078 ms | **2.739 ms** | **1.49×** |
| **4K Performance** | `1920×1080 → 3840×2160` | 3.981 ms | **2.563 ms** | **1.55×** |

---

## Requirements & Notes
- **GPU:** NVIDIA **RTX 50-series (Blackwell / SM 12.0)** and **RTX 40-series (Ada Lovelace / SM 8.9 — Beta)** *(not compatible with RTX 20/30; unsupported GPUs automatically fall back to stock NVIDIA DLSS)*.
  - `nvngx.dll` embeds native `SM 12.0` and `SM 8.9` CUBINs and auto-selects the right architecture at runtime via NVAPI.
  - *Note:* RTX 50-series is verified end-to-end on RTX 5060 Laptop; RTX 40-series native `SM 8.9` CUBINs compile cleanly with identical FP8 Tensor Core instructions (`mma.m16n8k32` FP16-acc) and are currently marked Beta pending community real-hardware benchmarks.
- **API:** DirectX 12 (`D3D12`) and DirectX 11 (`D3D11`).
- **OptiScaler:** Recommended (`v0.9.5+` auto-loads local `nvngx.dll`).
- **Single-player games only** — never drop unsigned DLLs into multiplayer/anti-cheat games.
- **No NVIDIA weights redistributed** — weights are extracted automatically once on the user's own PC from their legally obtained `nvngx_dlss.dll` (`310.5+`) and cached in `%LOCALAPPDATA%\OddDLSS\`.

---

## Building from Source

### Prerequisites
- **Visual Studio 2022** (or Build Tools 2022) with **Desktop development with C++** (`cl`, `ml64`, `rc`, `link`)
- **NVIDIA CUDA Toolkit 12.8+** (or 13.x) with `nvcc` and `ptxas` on `PATH` for `sm_120`
- **NVIDIA DLSS SDK headers** (cloned locally, not redistributed in this MIT repo)

### Build Steps
```bat
git clone https://github.com/Oddalliance204/Odd-DLSS.git
cd Odd-DLSS
git clone --depth 1 https://github.com/NVIDIA/DLSS third_party\DLSS
build.bat
```
The compiled single-file proxy DLL is written to `out\nvngx.dll`.

---

## License
MIT — see [LICENSE](LICENSE). This repository contains original C++/CUDA code only and redistributes zero proprietary NVIDIA binaries, SDK headers, or neural network weights.
