#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${ROOT}/bin"

SDL_FLAGS="$(sdl2-config --cflags --libs)"

echo "[BUILD] Compiling pack_universe..."
g++ -O3 -std=c++17 "${ROOT}/src/pack_universe.cpp" -o "${ROOT}/bin/pack_universe" -lm

echo "[BUILD] Compiling universe_manifold_viz (100% GPU-VRAM Solid Sponge Universe)..."
g++ -O3 -std=c++17 "${ROOT}/src/universe_manifold_viz.cpp" -o "${ROOT}/bin/universe_manifold_viz" ${SDL_FLAGS} -lGL -lm

echo "[BUILD] Compiling bake_obj_pcd (OBJ+JPG -> Binary Colored PLY)..."
g++ -O3 -std=c++17 "${ROOT}/src/bake_obj_pcd.cpp" -o "${ROOT}/bin/bake_obj_pcd" -ljpeg -lm

echo "[BUILD] Compiling ply_lattice_viz & lattice_viz..."
g++ -O2 -std=c++17 "${ROOT}/src/ply_lattice_viz.cpp" -o "${ROOT}/bin/ply_lattice_viz" ${SDL_FLAGS} -lGL -lm
g++ -O2 -std=c++17 "${ROOT}/src/lattice_viz.cpp" -o "${ROOT}/bin/lattice_viz" ${SDL_FLAGS} -lGL -ljpeg -lm

echo "[BUILD] Done! Binaries ready in ${ROOT}/bin/"
