# Geometry-Based Large Language Model (GLLM) — 3D Solid Sponge Concept Universe

> **A zero-weight, 100% GPU-VRAM geometric representation of real-world 3D objects packed without overlap inside a single spherical lattice, surrounded by a solid uncarved 3D sponge.**

<p align="center">
  <img src="docs/universe_solid_sponge.png" alt="GLLM 100% GPU-VRAM 3D Solid Sponge Universe with 19 Category Manifolds and 365 Full-Res Objects" width="90%" />
</p>

## What Is Included (Zero-Config, Ready Out of the Box)

Everything loaded into GPU VRAM is bundled directly inside **one self-contained binary file**—[`data/gllm_universe_v1.bin`](data/gllm_universe_v1.bin) (**68.6 MB**)—so any fresh clone reproduces the exact same 3D scene immediately with zero external downloads:

| Metric | Value |
| :--- | :--- |
| **Single Binary Dataset** | [`data/gllm_universe_v1.bin`](data/gllm_universe_v1.bin) (`GUNI` v1, **68.6 MB**) |
| **Categories (3D Manifolds)** | **19** real-world OmniObject3D categories |
| **3D Objects** | **365** full-resolution laser-scanned objects (**0** downsampling) |
| **Full-Resolution 3D Points** | **5,980,160** colored surface points (`16,384` pts/scan) |
| **Cross-Object Overlaps** | **0** (mathematically verified two-level non-overlapping packing) |
| **Solid Uncarved Sponge** | **301,984** solid `96³` voxels filling the entire sphere outside the 19 manifolds (**0 holes**) |
| **GPU VRAM Footprint** | **143.1 MB** pinned in OpenGL `GL_STATIC_DRAW` VBOs (~262 MiB total GPU memory, zero CPU streaming) |
| **Embedded English Annotations** | **365 / 365** human-expert descriptions (`Summary`, `Appearance`, `Material`) packed in the binary |

### The 19 Bundled Category Manifolds (`365` Real 3D Scans)
`apple` (62) • `banana` (36) • `cup` (39) • `dice` (16) • `fan` (16) • `gloves` (17) • `hammer` (22) • `insole` (13) • `kettle` (12) • `laptop` (4) • `magnet` (4) • `nipple` (8) • `pan` (4) • `red_wine_glass` (21) • `scissor` (19) • `table` (24) • `umbrella` (20) • `vase` (16) • `watch` (12)

---

## Quickstart (3 Commands on Any Linux Machine)

### 1. Prerequisites
- Linux with OpenGL GPU (NVIDIA recommended; works on standard desktop OpenGL 2.1+ with VBO support)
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

`./scripts/run.sh` loads [`data/gllm_universe_v1.bin`](data/gllm_universe_v1.bin) straight into GPU VRAM in ~250 ms and opens the live 3D Solid Sponge Universe window.

---

## Interactive Controls

| Key / Input | Action |
| :--- | :--- |
| **Mouse Drag / Scroll** | Orbit 360° around the sphere / Zoom straight into any chamber |
| **`B`** | Cycle solid sponge view: **Solid Cutaway (0 holes)** → **Full 360° Solid Translucent Sponge** → **Off** |
| **`Left` / `Right`** | Smoothly fly through all **19** category manifolds (`apple` → `watch`) |
| **`1`–`9`** | Jump directly to manifolds `#1`–`#9` |
| **`0` / `R`** | Fly back out to the full Universe Sphere |
| **`M`** | Cycle category manifolds (*Membrane + Wireframe* → *Wireframe Only* → *Off*) |
| **`C`** | Cycle object coloring (*Normal-Shaded True RGB* → *Category-Tinted* → *3D Surface Normals*) |
| **`L` / `Space` / `Esc`** | Toggle outer sphere shell / Auto-rotate / Quit |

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
