# Geometry-Based Large Language Model (GLLM) — 100% GPU Hollowing Sponge & Option A 3D Fluid Universe

> **A zero-weight, 100% GPU-native OpenGL 4.6 Compute Shader universe: 365 full-resolution colored 3D objects packed inside 19 non-overlapping manifolds, surrounded by a solid `96³` sponge, a self-organizing dynamic Outer Token Sphere (`R = 1.24`), `R̄`-weighted tunnel boring, and pure unfiltered 3D voxel fluid dynamics.**

<p align="center">
  <img src="docs/universe_fluid_optionA.png" alt="GLLM 100% GPU Dynamic Outer Token Sphere, Hollowing Sponge, and Option A Pure 3D Fluid Collision on 'bite apple'" width="92%" />
</p>

## What Is Included (Zero-Config, Ready Out of the Box)

Everything loaded into GPU VRAM is bundled directly inside **one self-contained binary file**—[`data/gllm_universe_v1.bin`](data/gllm_universe_v1.bin) (**68.6 MB**)—so any fresh clone reproduces the exact same 3D GPU simulation immediately with zero external downloads:

| Metric | Value |
| :--- | :--- |
| **Single Binary Dataset** | [`data/gllm_universe_v1.bin`](data/gllm_universe_v1.bin) (`GUNI` v1, **68.6 MB**) |
| **Categories (3D Manifolds)** | **19** real-world OmniObject3D categories |
| **3D Objects** | **365** full-resolution laser-scanned objects (**0** downsampling) |
| **Full-Resolution 3D Points** | **5,980,160** colored surface points (`16,384` pts/scan) |
| **Cross-Object Overlaps** | **0** (mathematically verified two-level non-overlapping packing) |
| **GPU 3D Sponge Grid** | **`96³`** (`884,736` GPU threads; `301,984` visible solid voxels + manifold fluid interiors) |
| **Dynamic Outer Token Sphere** | **`R = 1.24`** (`2,048` GPU slots, `1,020` unique Appearance tokens dynamically migrated to spherical centroids) |
| **Option A Pure 3D Fluid Engine** | **6 independent momentum-carrying channels** (`vec4(vx, vy, vz, mass)` per voxel, 18-neighbor conserved GPU diffusion, zero valves) |
| **GPU VRAM Footprint** | **387.2 MB** pinned in OpenGL VBOs + Compute SSBOs (zero CPU voxel/fluid simulation) |
| **Embedded English Annotations** | **365 / 365** human-expert descriptions (`Summary`, `Appearance`, `Material`) packed in the binary |

### 4-Stage Pure GPU Pipeline
1. **Stage 1 — Live Outer-Shell Migration (`migrate_tokens.comp`):** Streams all 365 objects' verbatim **Appearance** descriptions one by one; new words/symbols dynamically spawn above their first object and slide across `R = 1.24` toward the spherical centroid of all objects sharing them, computing pure-geometry directional concentration `R̄ = ‖mean(unit_dir)‖`.
2. **Stage 2 — Parallel GPU Repulsion Settle (`repulse_tokens.comp`):** Nudges co-located tokens slightly apart on the outer sphere in parallel (`< 2 ms`) to form clean cortical constellations above each manifold.
3. **Stage 3 — `R̄`-Weighted Direct GPU Boring (`emit_carve_rays.comp` + `carve_sponge.comp`):** Dispatches `884,736` parallel GPU threads to physically hollow short, direct tunnels through the solid sponge (`31,711 / 301,984 = 10.5%` hollowed; sphere-wide stopwords with `R̄ < 0.28` are suppressed purely by geometry, zero stopword lists) and widen multi-word shared fluid arteries.
4. **Stage 4 — Option A Pure Unfiltered 3D Fluid Query (`fluid_outsum.comp` + `fluid_step.comp` + `collect_basins.comp`):** Injects up to 6 query words at their outer-sphere ports and simulates conserved 18-neighbor fluid diffusion + directional momentum through the shared hollowed sponge, lighting up multi-word collisions in hot pink/gold and ranking all 365 individual 3D object basins.

### The 19 Bundled Category Manifolds (`365` Real 3D Scans)
`apple` (62) • `banana` (36) • `cup` (39) • `dice` (16) • `fan` (16) • `gloves` (17) • `hammer` (22) • `insole` (13) • `kettle` (12) • `laptop` (4) • `magnet` (4) • `nipple` (8) • `pan` (4) • `red_wine_glass` (21) • `scissor` (19) • `table` (24) • `umbrella` (20) • `vase` (16) • `watch` (12)

---

## Quickstart (3 Commands on Any Linux Machine)

### 1. Prerequisites
- Linux with OpenGL 4.3+ Compute Shader GPU (NVIDIA recommended; no `nvcc` required)
- `g++` (C++17), `SDL2`, `OpenGL` (`mesa` / NVIDIA GL), `libjpeg`

```bash
# Arch / CachyOS
sudo pacman -S base-devel sdl2 mesa libjpeg-turbo

# Ubuntu / Debian
sudo apt install build-essential libsdl2-dev libgl-dev libjpeg-dev
```

### 2. Clone, Build & Launch
```bash
git clone -b starting-from-fresh https://github.com/itzBawantha/geometry-based-large-language-model.git
cd geometry-based-large-language-model
./scripts/build.sh
./scripts/run.sh
```

`./scripts/run.sh` loads [`data/gllm_universe_v1.bin`](data/gllm_universe_v1.bin) straight into GPU VRAM in ~300 ms and opens the live 3D GPU Sponge & Fluid Universe window.

---

## Interactive Controls

| Key / Input | Action |
| :--- | :--- |
| **`[ START PIPELINE ]` / `Enter`** | Run / pause live Stage 1 (Outer Migration) → Stage 2 (Settle) → Stage 3 (Direct GPU Boring) |
| **`[ RESET SOLID ]` / `X`** | Reset sponge back to 100% solid uncarved & wipe outer tokens on GPU |
| **`Q:` box (click or `/`) + `[ POUR FLUID (P) ]`** | Type any words (e.g. `red apple`, `bite apple`, `pepsi cup`, `yellow banana`) to pour Option A 3D fluid |
| **Click Top-5 Basin (`#1`–`#5`) or keys `1`–`5`** | Smoothly zoom directly onto that exact 3D scan with a golden 3D cage & verbatim Appearance text |
| **Click any of the 19 categories** | Fly directly to that category manifold (`Left` / `Right` also cycles manifolds) |
| **`[ ZOOM OUT (0) ]` / `0` / `R`** | Pull back out to the full Universe Sphere |
| **`B`** | Cycle sponge view: **Hollowed Cutaway** → **Hollowed Full 360°** → **Fluid Arteries X-Ray** → **Off** |
| **`O` / `T` / `M` / `C`** | Toggle Outer Sphere / Rays / Cycle Manifolds / Cycle RGB-Cat-Normals |
| **`S` / `[` `]` / `Space` / `Esc`** | Single-step object / Adjust boring speed / Auto-rotate / Quit |

---

## Binary Data Format (`GUNI` v1 — [`include/universe_format.hpp`](include/universe_format.hpp))

[`data/gllm_universe_v1.bin`](data/gllm_universe_v1.bin) stores the entire packed universe in one sequential binary file:
1. **`UniverseBinHeader` (40 bytes):** magic `"GUNI"`, version `1`, counts (`19` categories, `365` objects, `5,980,160` points), sponge grid size (`96`), and text blob byte length.
2. **`UniverseCatRec[19]` (84 bytes each):** category name, non-overlapping sphere center `(cx, cy, cz)`, radius, manifold color, and object/point offsets.
3. **`UniverseObjRec[365]` (88 bytes each):** scan ID (`apple_001`, …), FCC-packed center & non-overlapping radius, point slice, and byte spans into the UTF-8 English annotation table.
4. **UTF-8 Annotation Blob (`109.2 KB`):** all 365 human-expert `Summary`, `Appearance`, and `Material` strings.
5. **`PackedPoint[5,980,160]` (12 bytes/point):**
   - `int16_t qx, qy, qz` — unit-sphere coordinates quantized to `[-32767, +32767]` (`65,535³` precision)
   - `int8_t nx, ny, nz` — unit 3D surface normals in `[-127, +127]`
   - `uint8_t r, g, b` — exact 8-bit RGB surface colors baked from the original textured scans

---

## Extending the Dataset (Baking More OmniObject3D Categories)

To stream-bake additional textured categories from OmniObject3D (downloading each raw mesh archive, baking 16,384-point colored `.ply` files with [`src/bake_obj_pcd.cpp`](src/bake_obj_pcd.cpp), and immediately deleting the multi-GB raw archive):

```bash
# 1. Stream-bake additional categories (resumable via completed_categories.txt)
python3 scripts/stream_bake_omni3d.py --workers 6 --categories egg,orange,dinosaur,chair

# 2. Re-pack all completed categories into the single binary file
./bin/pack_universe <colored_ply_dir> <annotations_dir> data/gllm_universe_v1.bin
```

---

## Repository Layout

- [`data/gllm_universe_v1.bin`](data/gllm_universe_v1.bin) — Single self-contained binary universe (**68.6 MB**, 19 categories, 365 full-res 3D scans, 5.98M points + English annotations)
- [`data/omniobject3d_drive_index.json`](data/omniobject3d_drive_index.json) — File catalog for streaming additional OmniObject3D categories
- [`include/universe_format.hpp`](include/universe_format.hpp) — Shared `GUNI` v1 packed binary header definitions
- [`src/universe_manifold_viz.cpp`](src/universe_manifold_viz.cpp) — 100% GPU-VRAM OpenGL Solid Sponge & 19-Manifold Universe visualizer
- [`src/pack_universe.cpp`](src/pack_universe.cpp) — Packs colored `.ply` scans + human annotations into `data/gllm_universe_v1.bin`
- [`src/bake_obj_pcd.cpp`](src/bake_obj_pcd.cpp) — Fast C++17 textured `Scan.obj` + `Scan.jpg` → 16,384-pt colored binary `.ply` baker
- [`scripts/stream_bake_omni3d.py`](scripts/stream_bake_omni3d.py) — Resumable stream-baking downloader for OmniObject3D textured scans
- [`scripts/build.sh`](scripts/build.sh) & [`scripts/run.sh`](scripts/run.sh) — One-command build and launch scripts
- [`src/ply_lattice_viz.cpp`](src/ply_lattice_viz.cpp) & [`src/lattice_viz.cpp`](src/lattice_viz.cpp) — Single-object 3D PLY and 2D gradient-lattice inspection tools
