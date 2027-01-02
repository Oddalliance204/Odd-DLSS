# ODD DLSS v2.0

Faster **DLSS 4 Preset K**, **DLSS 4.5 Preset M**, and **DLSS 4.5 Preset L** optimized for **NVIDIA RTX 50-series (Blackwell / `SM 12.0`)** and **RTX 40-series (Ada Lovelace / `SM 8.9`)** GPUs — a single weight-free `nvngx.dll` with a native **OptiScaler `v10.0.1+` (latest test build and above) Custom Upscaler & UI tab** (plus backwards-compatible `v0.9.5` proxy support).

> **No NVIDIA weights are included.** On first use of each model, `nvngx.dll` automatically extracts and caches the weights once locally from your own `nvngx_dlss.dll` (`310.5+`) into `%LOCALAPPDATA%\OddDLSS\` (~0.2–0.3s). Every launch and every other game after that loads instantly from cache.

---

## What's New in v2.0

- **DLSS 4.5 Preset L (`Exact L` & `Fast L`)**: Full native Pure-FP8 Tensor Core implementation for both **RTX 50 (`SM 12.0`)** and **RTX 40 (`SM 8.9`)** with **0 register spills**, runtime FP16 RMSNorm `gamma` for rock-solid temporal stability on dark/reflective surfaces, and bit-exact D3D11↔D3D12 parity (`999.00 dB`).
- **Native OptiScaler `v10.0.1+` Custom Upscaler & Sidebar Tab**: Works with the **latest OptiScaler test builds (`v10.0.1` and above)** — adds **`ODD DLSS`** as a dedicated upscaler alongside stock `DLSS` plus an **`ODD DLSS`** sidebar tab to live-switch between **`K (FP8)`**, **`Exact M`**, **`Fast M`**, **`Exact L`**, and **`Fast L`** on the fly.
- **Multi-Frame-in-Flight D3D12 Stability**: Zero-ref 256-slot D3D12 descriptor handle cache across all engines for Reflex / Frame Generation stability.

---

## Quick Setup — OptiScaler `v10.0.1+` (Recommended)

> **Requires OptiScaler `v10.0.1` or above** (the current latest OptiScaler test builds with the `OptiScaler\custom\` upscaler loader and Plugin SDK sidebar) for the **`ODD DLSS`** upscaler dropdown entry and **`ODD DLSS`** sidebar preset menu.  
> *(Still on **OptiScaler `v0.9.5`**? Use the [Legacy `v0.9.5` Setup](#legacy-setup--optiscaler-v095) below.)*

1. **Install OptiScaler `v10.0.1` or above** into your game folder (keep the game's original `nvngx_dlss.dll` `310.5+` untouched).
   - *Upgrading from ODD DLSS `v1.2`?* Delete any old `nvngx.dll` in the root game folder and set `NvngxPath=auto` in `OptiScaler.ini` so stock `DLSS` stays untouched.
2. **Download** `Odd-DLSS-v2.0.zip` from [Releases](../../releases) and **extract it directly into your game folder** so the DLL sits at:
   ```
   <GameFolder>\OptiScaler\custom\ODD DLSS\dlss\nvngx.dll
   ```
   *(If your OptiScaler setup does not have an `OptiScaler\` subfolder and uses a root `custom\` folder instead, place `ODD DLSS\dlss\nvngx.dll` inside `<GameFolder>\custom\`.)*
3. **Launch the game** → press **`Insert`** to open OptiScaler (`v10.0.1+`):
   - In the **Upscaling** tab → **Upscalers**, select **`ODD DLSS`**.
   - In the **left sidebar** (below `Status`), click the **`ODD DLSS`** tab.
   - Pick your preset from the **Preset** dropdown (**`K (FP8)`**, **`Exact M`**, **`Fast M`**, **`Exact L`**, or **`Fast L`**) — it applies live on the very next frame!
   - Click **Save** (or OptiScaler's **Save Settings**) to persist your choice in `[Plugin.ODD DLSS]` of `OptiScaler.ini`.

---

## Legacy Setup — OptiScaler `v0.9.5`

OptiScaler `v0.9.5` does not include the `custom\` loader or Plugin SDK sidebar. All 5 engines still work using the same `nvngx.dll`:

1. Copy `nvngx.dll` (from `OptiScaler\custom\ODD DLSS\dlss\nvngx.dll`) directly into the **root game folder** (next to the game `.exe` and stock `nvngx_dlss.dll` `310.5+`).
2. Launch the game → press **`Insert`** → enable **Render Presets Override** → pick:
   - **Preset A (`1`)** → **`K (FP8)`**
   - **Preset B (`2`)** → **`Exact L`**
   - **Preset C (`3`)** → **`Fast L`**
   - **Preset N (`14`)** → **`Exact M`**
   - **Preset O (`15`)** → **`Fast M`**
   - **Presets D–M / Default** → 100% unmodified **Stock NVIDIA DLSS** passthrough.

---

## Presets & Benchmarks

### Hardware & Test Setup
- **GPU:** NVIDIA GeForce **RTX 5060 Laptop GPU** (Blackwell, `SM 12.0`, 26 SMs)
- **Stock Reference:** NVIDIA DLSS **`310.9.1.0`** (`nvngx_dlss.dll`)
- **IQ & Timing:** Real 4-frame **Cyberpunk 2077 HDR** capture (`1280×800 → 1920×1200` Quality) + **4K Ultra Performance** (`1280×720 → 3840×2160`) on both **D3D12** and **Native D3D11**

| Preset | Engine | Reference | 1200p Quality sRGB / Out | 1200p Speedup | 4K Speedup / sRGB | D3D11 ↔ D3D12 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`K (FP8)`** | DLSS 4 Preset K — FP8 Turbo (Mode 16) | Stock Preset K | `50.03 dB` / `0` | **1.43× – 1.48×** (`0.83 ms`) | **1.49× – 1.55×** (4K Q/P) | **999.00 dB** (bit-exact) |
| **`Exact M`** | DLSS 4.5 Preset M — v1.6.1 Exact (Pure-FP8) | Stock Preset M | `52.94 dB` / `0` | **1.20× – 1.22×** (`1.84–1.88 ms`) | — | `69–72 dB` |
| **`Fast M`** | DLSS 4.5 Preset M — v1.6.1 Fast (Pure-FP8) | Stock Preset M | `48.46 dB` / `3` | **1.34× – 1.38×** (`1.54 ms`) | — | `68–71 dB` |
| **`Exact L`** | DLSS 4.5 Preset L — Exact `4×4`+Cat5+`5×5` (Pure-FP8) | Stock Preset L | **`53.57 dB`** / `0` | **1.11× – 1.14×** (`2.66–2.74 ms`) | **1.16× – 1.34×** (`4.03–4.14 ms`, **`60.82 dB`** / `0` out) | **999.00 dB** (bit-exact) |
| **`Fast L`** | DLSS 4.5 Preset L — Turbo `2×2`+1tap−H2+TEX (Pure-FP8) | Stock Preset L | `47.49 dB` / `0` | **1.26× – 1.27×** (`2.39–2.42 ms`) | **1.62× – 2.13×** (`2.92–2.96 ms`, **`59.77 dB`** / `0` out) | **999.00 dB** (bit-exact) |
| **`Follow OptiScaler Preset`** | Maps OptiScaler's Render Preset dropdown | Stock K / M / L | — | — | `A`=`K (FP8)`, `N`=`Exact M`, `O`=`Fast M`, `L`/`B`=`Exact L`, `C`=`Fast L` | — |

---

## Requirements & Notes
- **GPU:** NVIDIA **RTX 50-series (Blackwell / `SM 12.0`)** and **RTX 40-series (Ada Lovelace / `SM 8.9`)** *(not compatible with RTX 20/30; unsupported GPUs automatically fall back to stock NVIDIA DLSS)*.
  - `nvngx.dll` embeds native `SM 12.0` and `SM 8.9` CUBINs for all 5 presets (zero register spills on Preset L across both architectures) and auto-selects the right architecture at runtime via NVAPI.
- **API:** Native **DirectX 12 (`D3D12`)**, native **DirectX 11 (`D3D11`)**, and **Vulkan** (via OptiScaler's `DLSS_on12` bridge).
- **OptiScaler:** **Latest OptiScaler test build `v10.0.1` and above** required for the custom `ODD DLSS` upscaler dropdown & `ODD DLSS` sidebar tab (`v0.9.5` supported via legacy root `nvngx.dll` + Render Presets Override).
- **Frame Generation:** Stock `DLSS-G`, `XeFG`, and `FSR FG` stay 100% untouched when installed under `OptiScaler\custom\ODD DLSS\dlss\`.
- **Single-player games only** — never drop unsigned DLLs into multiplayer/anti-cheat games.
- **No NVIDIA weights redistributed** — weights are extracted automatically once locally from your own `nvngx_dlss.dll` (`310.5+`) and cached in `%LOCALAPPDATA%\OddDLSS\`.

---

## Building from Source

### Prerequisites
- **Visual Studio 2022** (or Build Tools 2022) with **Desktop development with C++** (`cl`, `ml64`, `rc`, `link`)
- **NVIDIA CUDA Toolkit 12.8+** (or 13.x) with `nvcc` and `ptxas` on `PATH` for `sm_120` + `sm_89`
- **NVIDIA DLSS SDK headers** (cloned locally, not redistributed in this MIT repo)

### Build Steps
```bat
git clone https://github.com/Oddalliance204/Odd-DLSS.git
cd Odd-DLSS
git clone --depth 1 https://github.com/NVIDIA/DLSS third_party\DLSS
build.bat
```
The compiled single-file DLL is written to both `out\nvngx.dll` and `out\OptiScaler\custom\ODD DLSS\dlss\nvngx.dll`.

---

## License
MIT — see [LICENSE](LICENSE). This repository contains original C++/CUDA code only and redistributes zero proprietary NVIDIA binaries, SDK headers, or neural network weights.
