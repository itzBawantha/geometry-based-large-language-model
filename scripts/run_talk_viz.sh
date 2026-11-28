#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -x "${ROOT}/bin/gllm_talk_viz" ]]; then
    "${ROOT}/scripts/build.sh"
fi

# Auto-fetch the Phase 5 GGEN v3 pure generative sponge (815,266 Q&As, 0 stored strings)
# from the official GitHub Release on first run if not already present locally.
GEN_SPONGE="${ROOT}/data/gllm_gen_sponge.bin"
GEN_RELEASE_URL="https://github.com/itzBawantha/geometry-based-large-language-model/releases/download/v3.0-ggen-sponge/gllm_gen_sponge.bin.gz"
if [[ ! -f "${GEN_SPONGE}" ]] && [[ ! -f "/run/media/liveuser/GLLM_DATA/gllm_datasets/extracted/talk_index/gllm_gen_sponge.bin" ]]; then
    if command -v curl >/dev/null 2>&1 && command -v gunzip >/dev/null 2>&1; then
        echo "[GLLM] Downloading Phase 5 GGEN v3 generative sponge from GitHub Release v3.0-ggen-sponge..."
        mkdir -p "${ROOT}/data"
        if curl -fSL --progress-bar "${GEN_RELEASE_URL}" -o "${GEN_SPONGE}.gz"; then
            gunzip -f "${GEN_SPONGE}.gz"
            echo "[GLLM] Ready: ${GEN_SPONGE}"
        else
            rm -f "${GEN_SPONGE}.gz"
            echo "[GLLM] Notice: could not download v3.0-ggen-sponge release asset; checking 816k fallback..."
        fi
    fi
fi

# Fallback: auto-fetch the 816k MS MARCO + Clean OpenHermes-2.5 sponge if neither generative nor 816k sponge is present.
SPONGE_816K="${ROOT}/data/msmarco_openhermes_clean_sponge.bin"
RELEASE_URL="https://github.com/itzBawantha/geometry-based-large-language-model/releases/download/v2.0-816k-sponge/msmarco_openhermes_clean_sponge.bin.gz"
if [[ ! -f "${GEN_SPONGE}" ]] && [[ ! -f "/run/media/liveuser/GLLM_DATA/gllm_datasets/extracted/talk_index/gllm_gen_sponge.bin" ]] && [[ ! -f "${SPONGE_816K}" ]] && [[ ! -f "/run/media/liveuser/GLLM_DATA/gllm_datasets/extracted/talk_index/msmarco_openhermes_clean_sponge.bin" ]]; then
    if command -v curl >/dev/null 2>&1 && command -v gunzip >/dev/null 2>&1; then
        echo "[GLLM] Downloading 816k MS MARCO + OpenHermes-2.5 sponge from GitHub Release v2.0-816k-sponge..."
        mkdir -p "${ROOT}/data"
        if curl -fSL --progress-bar "${RELEASE_URL}" -o "${SPONGE_816K}.gz"; then
            gunzip -f "${SPONGE_816K}.gz"
            echo "[GLLM] Ready: ${SPONGE_816K}"
        else
            rm -f "${SPONGE_816K}.gz"
            echo "[GLLM] Notice: could not download 816k release asset; falling back to bundled data/msmarco_sponge.bin"
        fi
    fi
fi

export __NV_PRIME_RENDER_OFFLOAD="${__NV_PRIME_RENDER_OFFLOAD:-1}"
export __GLX_VENDOR_LIBRARY_NAME="${__GLX_VENDOR_LIBRARY_NAME:-nvidia}"
export SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-x11}"
cd "${ROOT}"
exec "${ROOT}/bin/gllm_talk_viz" "$@"
