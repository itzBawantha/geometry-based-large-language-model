// =============================================================================
// GLLM — 100% GPU-Native Dynamic Outer Token Sphere, Hollowing Sponge Carving,
//        & Option A Pure Unfiltered 3D Voxel Fluid Diffusion + Momentum!
//
// Everything runs PURELY on the NVIDIA GPU (OpenGL 4.6 Compute Shaders + SSBOs):
//   1. Pins all 365 full-res 3D scans (5,980,160 colored points) from
//      `data/gllm_universe_v1.bin` into GPU VRAM VBOs.
//   2. Initializes a 96^3 (884,736-voxel) 100% SOLID UNCARVED 3D sponge in VRAM.
//   3. Clicking [ START CARVING ] streams every object's verbatim Appearance
//      text purely on GPU: dynamically allocating new words/symbols onto the
//      Outer Token Sphere (R = 1.24), physically hollowing tunnels through the
//      solid sponge, hydraulically widening multi-word shared arteries, and
//      recording 3D directional flow vectors (`flow_xyz`) inside every voxel.
//   4. OPTION A PURE 3D FLUID QUERY (`Q:` box + [ POUR FLUID ]):
//      - Injects distinctly tagged fluid streams (up to 6 query words) at their
//        dynamically allocated outer-sphere ports into the shared 96^3 sponge.
//      - ZERO per-word cheat valves! Every query word flows strictly through the
//        EXACT same shared hollowed sponge using conserved 18-neighbor 3D voxel
//        diffusion + directional momentum inertia + hydraulic width conductance.
//      - Streams physically split at forks, retain momentum across crossings,
//        collide in 3D (pink/gold collision plumes), and fill the 365 individual
//        3D object basins inside the manifolds!
// =============================================================================

#include "../include/universe_format.hpp"

#include <SDL2/SDL.h>
#include <GL/gl.h>
#include <GL/glext.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

using namespace gllm;

// -----------------------------------------------------------------------------
// OpenGL 4.3+ Compute / SSBO / Shader Function Pointers
// -----------------------------------------------------------------------------
static PFNGLGENBUFFERSPROC              p_glGenBuffers              = nullptr;
static PFNGLBINDBUFFERPROC              p_glBindBuffer              = nullptr;
static PFNGLBINDBUFFERBASEPROC          p_glBindBufferBase          = nullptr;
static PFNGLBUFFERDATAPROC              p_glBufferData              = nullptr;
static PFNGLBUFFERSUBDATAPROC           p_glBufferSubData           = nullptr;
static PFNGLGETBUFFERSUBDATAPROC        p_glGetBufferSubData        = nullptr;
static PFNGLDELETEBUFFERSPROC           p_glDeleteBuffers           = nullptr;
static PFNGLCREATESHADERPROC            p_glCreateShader            = nullptr;
static PFNGLSHADERSOURCEPROC            p_glShaderSource            = nullptr;
static PFNGLCOMPILESHADERPROC           p_glCompileShader           = nullptr;
static PFNGLGETSHADERIVPROC             p_glGetShaderiv             = nullptr;
static PFNGLGETSHADERINFOLOGPROC        p_glGetShaderInfoLog        = nullptr;
static PFNGLDELETESHADERPROC            p_glDeleteShader            = nullptr;
static PFNGLCREATEPROGRAMPROC           p_glCreateProgram           = nullptr;
static PFNGLATTACHSHADERPROC            p_glAttachShader            = nullptr;
static PFNGLLINKPROGRAMPROC             p_glLinkProgram             = nullptr;
static PFNGLGETPROGRAMIVPROC            p_glGetProgramiv            = nullptr;
static PFNGLGETPROGRAMINFOLOGPROC       p_glGetProgramInfoLog       = nullptr;
static PFNGLUSEPROGRAMPROC              p_glUseProgram              = nullptr;
static PFNGLDELETEPROGRAMPROC           p_glDeleteProgram           = nullptr;
static PFNGLGETUNIFORMLOCATIONPROC      p_glGetUniformLocation      = nullptr;
static PFNGLUNIFORM1IPROC               p_glUniform1i               = nullptr;
static PFNGLUNIFORM1UIPROC              p_glUniform1ui              = nullptr;
static PFNGLUNIFORM1FPROC               p_glUniform1f               = nullptr;
static PFNGLUNIFORMMATRIX4FVPROC        p_glUniformMatrix4fv        = nullptr;
static PFNGLDISPATCHCOMPUTEPROC         p_glDispatchCompute         = nullptr;
static PFNGLMEMORYBARRIERPROC           p_glMemoryBarrier           = nullptr;
static PFNGLGENVERTEXARRAYSPROC         p_glGenVertexArrays         = nullptr;
static PFNGLBINDVERTEXARRAYPROC         p_glBindVertexArray         = nullptr;
static PFNGLDELETEVERTEXARRAYSPROC      p_glDeleteVertexArrays      = nullptr;

template <typename T>
static bool load_gl(T& fn, const char* name) {
    fn = reinterpret_cast<T>(SDL_GL_GetProcAddress(name));
    if (!fn) std::cerr << "[GL ERROR] Missing symbol: " << name << "\n";
    return fn != nullptr;
}

static bool init_gl_procs() {
    bool ok = true;
    ok &= load_gl(p_glGenBuffers,        "glGenBuffers");
    ok &= load_gl(p_glBindBuffer,        "glBindBuffer");
    ok &= load_gl(p_glBindBufferBase,    "glBindBufferBase");
    ok &= load_gl(p_glBufferData,        "glBufferData");
    ok &= load_gl(p_glBufferSubData,     "glBufferSubData");
    ok &= load_gl(p_glGetBufferSubData,  "glGetBufferSubData");
    ok &= load_gl(p_glDeleteBuffers,     "glDeleteBuffers");
    ok &= load_gl(p_glCreateShader,      "glCreateShader");
    ok &= load_gl(p_glShaderSource,      "glShaderSource");
    ok &= load_gl(p_glCompileShader,     "glCompileShader");
    ok &= load_gl(p_glGetShaderiv,       "glGetShaderiv");
    ok &= load_gl(p_glGetShaderInfoLog,  "glGetShaderInfoLog");
    ok &= load_gl(p_glDeleteShader,      "glDeleteShader");
    ok &= load_gl(p_glCreateProgram,     "glCreateProgram");
    ok &= load_gl(p_glAttachShader,      "glAttachShader");
    ok &= load_gl(p_glLinkProgram,       "glLinkProgram");
    ok &= load_gl(p_glGetProgramiv,      "glGetProgramiv");
    ok &= load_gl(p_glGetProgramInfoLog, "glGetProgramInfoLog");
    ok &= load_gl(p_glUseProgram,        "glUseProgram");
    ok &= load_gl(p_glDeleteProgram,     "glDeleteProgram");
    ok &= load_gl(p_glGetUniformLocation,"glGetUniformLocation");
    ok &= load_gl(p_glUniform1i,         "glUniform1i");
    ok &= load_gl(p_glUniform1ui,        "glUniform1ui");
    ok &= load_gl(p_glUniform1f,         "glUniform1f");
    ok &= load_gl(p_glUniformMatrix4fv,  "glUniformMatrix4fv");
    ok &= load_gl(p_glDispatchCompute,   "glDispatchCompute");
    ok &= load_gl(p_glMemoryBarrier,     "glMemoryBarrier");
    ok &= load_gl(p_glGenVertexArrays,   "glGenVertexArrays");
    ok &= load_gl(p_glBindVertexArray,   "glBindVertexArray");
    ok &= load_gl(p_glDeleteVertexArrays,"glDeleteVertexArrays");
    return ok;
}

static GLuint compile_shader(GLenum type, const char* src, const char* label) {
    GLuint sh = p_glCreateShader(type);
    p_glShaderSource(sh, 1, &src, nullptr);
    p_glCompileShader(sh);
    GLint ok = 0;
    p_glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096] = {};
        p_glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
        std::cerr << "[SHADER COMPILE ERROR: " << label << "]\n" << log << "\n";
        p_glDeleteShader(sh);
        return 0;
    }
    return sh;
}

static GLuint link_compute_program(const char* src, const char* label) {
    GLuint cs = compile_shader(GL_COMPUTE_SHADER, src, label);
    if (!cs) return 0;
    GLuint prog = p_glCreateProgram();
    p_glAttachShader(prog, cs);
    p_glLinkProgram(prog);
    p_glDeleteShader(cs);
    GLint ok = 0;
    p_glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096] = {};
        p_glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
        std::cerr << "[COMPUTE LINK ERROR: " << label << "]\n" << log << "\n";
        p_glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

static GLuint link_render_program(const char* vs_src, const char* fs_src, const char* label) {
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src, label);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src, label);
    if (!vs || !fs) {
        if (vs) p_glDeleteShader(vs);
        if (fs) p_glDeleteShader(fs);
        return 0;
    }
    GLuint prog = p_glCreateProgram();
    p_glAttachShader(prog, vs);
    p_glAttachShader(prog, fs);
    p_glLinkProgram(prog);
    p_glDeleteShader(vs);
    p_glDeleteShader(fs);
    GLint ok = 0;
    p_glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096] = {};
        p_glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
        std::cerr << "[PROGRAM LINK ERROR: " << label << "]\n" << log << "\n";
        p_glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

// -----------------------------------------------------------------------------
// GPU Data Structures (std430 aligned for OpenGL Compute & Render Shaders)
// -----------------------------------------------------------------------------
static constexpr uint32_t kSpongeGrid       = 96u;
static constexpr uint32_t kSpongeTotalVox   = kSpongeGrid * kSpongeGrid * kSpongeGrid; // 884,736
static constexpr uint32_t kOuterTokenCap    = 2048u;
static constexpr uint32_t kHashTableSize    = 8192u;
static constexpr uint32_t kMaxActiveRays    = 256u;
static constexpr uint32_t kMaxQueryWords    = 6u;
static constexpr float    kOuterSphereR     = 1.24f;

#pragma pack(push, 1)
struct GpuPos   { float x, y, z; };
struct GpuRGBA8 { uint8_t r, g, b, a; };
#pragma pack(pop)

struct alignas(16) GpuCatData { float cx, cy, cz, radius; float cr, cg, cb, pad; };
struct alignas(16) GpuObjData { float cx, cy, cz, radius; uint32_t cat_idx, tok_off, tok_cnt, pad; };
struct alignas(16) GpuAppToken { uint32_t hash_lo, hash_hi, is_punct, pad; };
struct alignas(16) GpuHashSlot { uint32_t key_lo, key_hi, slot_id, pad; };
struct alignas(16) GpuOuterToken {
    float px, py, pz, r_bar;      // xyz = outer-sphere pos (R=1.24), w = spherical concentration R_bar in [0,1]
    float sx, sy, sz, pad_s;      // xyz = running centroid sum of normalize(P_obj)
    float cr, cg, cb, pad0;
    uint32_t allocated, hits, last_obj, is_punct;
};
static_assert(sizeof(GpuOuterToken) == 64, "GpuOuterToken must be 64 bytes");
struct alignas(16) GpuCarveRay {
    float ax, ay, az, aw;
    float bx, by, bz, bw;
    float cr, cg, cb, cw;
};
struct alignas(16) GpuSpongeVoxel {
    float px, py, pz, solid_mask; // 0=outside, 1=visible solid sponge, 2=invisible manifold fluid interior
    float base_r, base_g, base_b, base_alpha;
    float tun_r, tun_g, tun_b, carve;
    float fx, fy, fz, flow_mag;
    uint32_t hits, flags, last_obj, state_bits;
};
static_assert(sizeof(GpuSpongeVoxel) == 80, "GpuSpongeVoxel must be 80 bytes");

struct alignas(16) GpuStats {
    uint32_t allocated_tokens;
    uint32_t solid_voxels;
    uint32_t hollowed_voxels;
    uint32_t eroded_wall_vox;
    uint32_t active_rays;
    uint32_t total_rays_emitted;
    uint32_t wide_artery_vox;
    uint32_t pad1;
};

// Option A Multi-Channel Fluid Cell (6 independent query-word channels, each vec4(vx, vy, vz, mass))
struct alignas(16) GpuFluidCell {
    float ch[kMaxQueryWords * 4];
};
static_assert(sizeof(GpuFluidCell) == 96, "GpuFluidCell must be 96 bytes");

struct alignas(16) GpuQueryWord {
    uint32_t hash_lo, hash_hi, slot_id, found;
    float    entry_x, entry_y, entry_z, specificity;
};
static_assert(sizeof(GpuQueryWord) == 32, "GpuQueryWord must be 32 bytes");

struct alignas(16) GpuObjectBasin {
    float    ch[4];              // query words 0..3 accumulated fluid
    float    ch4, ch5, score, total_mass;
    uint32_t colliding_words, obj_idx, pad0, pad1;
};
static_assert(sizeof(GpuObjectBasin) == 48, "GpuObjectBasin must be 48 bytes");

struct alignas(16) GpuFluidStats {
    uint32_t active_fluid_vox;
    uint32_t collision_vox;      // voxels where >= 2 distinct query words physically collide!
    uint32_t found_words;
    uint32_t fluid_steps;
    uint32_t query_rays;
    uint32_t pad0, pad1, pad2;
};
static_assert(sizeof(GpuFluidStats) == 32, "GpuFluidStats must be 32 bytes");

// -----------------------------------------------------------------------------
// GLSL 4.60 Compute Shaders — Carving + Option A Pure 3D Fluid Physics!
// -----------------------------------------------------------------------------

// 1. Initialize 96^3 Solid Sponge (1.0=visible sponge, 2.0=manifold fluid interior)
static const char* kInitSpongeCompSrc = R"GLSL(
#version 460 core
layout(local_size_x = 8, local_size_y = 8, local_size_z = 8) in;

struct CatData { vec4 center_rad; vec4 color_pad; };
struct SpongeVoxel {
    vec4 pos_valid;
    vec4 base_rgba;
    vec4 tun_rgb_carve;
    vec4 flow_xyz_mag;
    uvec4 meta;
};
struct Stats {
    uint allocated_tokens, solid_voxels, hollowed_voxels, eroded_wall_vox;
    uint active_rays, total_rays_emitted, wide_artery_vox, pad1;
};

layout(std430, binding = 0) readonly buffer CatBuf { CatData cats[]; };
layout(std430, binding = 1) buffer SpongeBuf      { SpongeVoxel vox[]; };
layout(std430, binding = 5) buffer StatsBuf       { Stats stats; };

uniform uint uGrid;
uniform uint uNumCats;

uint hash3(uvec3 p) {
    uint h = p.x * 73856093u ^ p.y * 19349663u ^ p.z * 83492791u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15;
    return h;
}

void main() {
    uvec3 gid = gl_GlobalInvocationID;
    if (gid.x >= uGrid || gid.y >= uGrid || gid.z >= uGrid) return;
    uint idx = (gid.z * uGrid + gid.y) * uGrid + gid.x;

    vec3 p = ((vec3(gid) + 0.5) / float(uGrid)) * 2.0 - 1.0;
    float r2 = dot(p, p);

    SpongeVoxel sv;
    sv.pos_valid     = vec4(p, 0.0);
    sv.base_rgba     = vec4(0.0);
    sv.tun_rgb_carve = vec4(0.0);
    sv.flow_xyz_mag  = vec4(0.0);
    sv.meta          = uvec4(0u, 0u, 0xFFFFFFFFu, 0u);

    if (r2 <= 0.97 * 0.97) {
        float min_d = 1e9;
        int near_c = -1;
        bool in_manifold = false;
        for (uint ci = 0u; ci < uNumCats; ++ci) {
            float d = length(p - cats[ci].center_rad.xyz) - (cats[ci].center_rad.w + 0.015);
            if (d < 0.0) { in_manifold = true; break; }
            if (d < min_d) { min_d = d; near_c = int(ci); }
        }
        if (in_manifold) {
            // Invisible manifold chamber interior: never drawn as golden sponge,
            // but carvable so Option A fluid flows all the way into individual 3D objects!
            sv.pos_valid = vec4(p, 2.0);
        } else {
            float r_sph = sqrt(r2);
            float grain = 0.86 + 0.28 * (float(hash3(gid) & 255u) / 255.0);
            vec3 out_n  = (r_sph > 1e-4) ? (p / r_sph) : vec3(0.0, 1.0, 0.0);
            vec3 ldir   = normalize(vec3(0.50, 0.72, 0.48));
            float shade = (0.50 + 0.46 * max(0.0, dot(out_n, ldir))) * grain;

            vec3 col = vec3(0.84, 0.70, 0.44) * shade;
            if (near_c >= 0 && min_d < 0.055) {
                float w = 1.0 - min_d / 0.055;
                w = w * w * 0.50;
                col = mix(col, cats[near_c].color_pad.rgb * 0.85, w);
            }
            float alpha_full = (r_sph > 0.91) ? 0.18 : ((near_c >= 0 && min_d < 0.045) ? 0.28 : 0.085);
            uint flags = 0u;
            if (p.z <= 0.04 && p.z > 0.005) flags |= 1u;
            if (r_sph > 0.935)              flags |= 2u;
            if (min_d < 0.032)              flags |= 4u;
            if (((gid.x + gid.y + gid.z) & 1u) == 0u) flags |= 8u;

            sv.pos_valid = vec4(p, 1.0);
            sv.base_rgba = vec4(col, alpha_full);
            sv.meta      = uvec4(0u, flags, 0xFFFFFFFFu, 0u);
            atomicAdd(stats.solid_voxels, 1u);
        }
    }
    vox[idx] = sv;
}
)GLSL";

// 2. Initialize Dynamic Outer Token Sphere + Clear Hash Table
static const char* kInitOuterCompSrc = R"GLSL(
#version 460 core
layout(local_size_x = 128) in;

struct HashSlot   { uint key_lo, key_hi, slot_id, pad; };
struct OuterToken { vec4 pos_rbar; vec4 sum_dir; vec4 col_pad; uvec4 meta; };

layout(std430, binding = 2) buffer HashBuf  { HashSlot htable[]; };
layout(std430, binding = 3) buffer OuterBuf { OuterToken otoks[]; };

uniform uint  uTokenCap;
uniform uint  uHashCap;
uniform float uOuterR;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < uHashCap) htable[i] = HashSlot(0u, 0u, 0xFFFFFFFFu, 0u);
    if (i < uTokenCap) {
        uint perm = (i * 797u + 131u) % uTokenCap;
        float fi = float(perm) + 0.5;
        float t  = fi / float(uTokenCap);
        float y  = 1.0 - 2.0 * t;
        float rr = sqrt(max(0.0, 1.0 - y * y));
        float th = 2.39996322972865332 * fi;
        vec3 pos = vec3(cos(th) * rr, y, sin(th) * rr) * uOuterR;
        otoks[i].pos_rbar = vec4(pos, 0.0);
        otoks[i].sum_dir  = vec4(0.0);
        otoks[i].col_pad  = vec4(0.22, 0.36, 0.52, 0.0);
        otoks[i].meta     = uvec4(0u, 0u, 0xFFFFFFFFu, 0u);
    }
}
)GLSL";

// 3A. STAGE 1 — Live Outer-Shell Migration (Sequential 1 -> 365 on GPU!)
//     Spawns new words directly above their first object and dynamically slides
//     shared words along the outer sphere toward the spherical centroid of all
//     target objects while computing pure-geometry concentration R_bar = ||sum_dir||/hits!
static const char* kMigrateTokensCompSrc = R"GLSL(
#version 460 core
layout(local_size_x = 1) in;

struct CatData    { vec4 center_rad; vec4 color_pad; };
struct ObjData    { vec4 center_rad; uvec4 meta; };
struct AppToken   { uint hash_lo, hash_hi, is_punct, pad; };
struct HashSlot   { uint key_lo, key_hi, slot_id, pad; };
struct OuterToken { vec4 pos_rbar; vec4 sum_dir; vec4 col_pad; uvec4 meta; };
struct CarveRay   { vec4 a; vec4 b; vec4 col; };
struct Stats {
    uint allocated_tokens, solid_voxels, hollowed_voxels, eroded_wall_vox;
    uint active_rays, total_rays_emitted, wide_artery_vox, pad1;
};

layout(std430, binding = 0) readonly buffer CatBuf { CatData cats[]; };
layout(std430, binding = 2) buffer HashBuf         { HashSlot htable[]; };
layout(std430, binding = 3) buffer OuterBuf        { OuterToken otoks[]; };
layout(std430, binding = 4) buffer RayBuf          { CarveRay rays[]; };
layout(std430, binding = 5) buffer StatsBuf        { Stats stats; };
layout(std430, binding = 6) readonly buffer ObjBuf { ObjData objs[]; };
layout(std430, binding = 7) readonly buffer TokBuf { AppToken atoks[]; };

uniform uint  uObjIdx;
uniform uint  uTokenCap;
uniform uint  uHashMask;
uniform uint  uMaxRays;
uniform float uOuterR;

vec3 hash_jitter(uint h1, uint h2) {
    float a = float((h1 & 1023u)) / 1023.0 * 2.0 - 1.0;
    float b = float(((h1 >> 10) & 1023u)) / 1023.0 * 2.0 - 1.0;
    float c = float((h2 & 1023u)) / 1023.0 * 2.0 - 1.0;
    return vec3(a, b, c) * 0.045;
}

void main() {
    ObjData od = objs[uObjIdx];
    vec3 obj_pos = od.center_rad.xyz;
    vec3 obj_dir = (length(obj_pos) > 1e-4) ? normalize(obj_pos) : vec3(0.0, 1.0, 0.0);
    vec3 cat_col = cats[od.meta.x].color_pad.rgb;
    uint off = od.meta.y;
    uint cnt = od.meta.z;

    uint rcnt = 0u;
    uint seen_slots[256];
    for (uint t = 0u; t < cnt; ++t) {
        AppToken tk = atoks[off + t];
        uint h_lo = tk.hash_lo | 1u;
        uint h_hi = tk.hash_hi;

        uint idx = h_lo & uHashMask;
        uint slot_id = 0xFFFFFFFFu;
        for (uint probe = 0u; probe < 512u; ++probe) {
            HashSlot hs = htable[idx];
            if (hs.key_lo == 0u) {
                if (stats.allocated_tokens < uTokenCap) {
                    slot_id = stats.allocated_tokens;
                    stats.allocated_tokens += 1u;
                    htable[idx] = HashSlot(h_lo, h_hi, slot_id, 0u);
                    vec3 jdir = normalize(obj_dir + hash_jitter(h_lo, h_hi));
                    otoks[slot_id].sum_dir  = vec4(obj_dir, 0.0);
                    otoks[slot_id].pos_rbar = vec4(jdir * uOuterR, 1.0);
                    otoks[slot_id].meta     = uvec4(1u, 1u, uObjIdx, tk.is_punct);
                    otoks[slot_id].col_pad  = (tk.is_punct != 0u)
                        ? vec4(1.0, 0.78, 0.24, 1.0)
                        : vec4(0.22, 0.94, 1.0, 1.0);
                }
                break;
            } else if (hs.key_lo == h_lo && hs.key_hi == h_hi) {
                slot_id = hs.slot_id;
                break;
            }
            idx = (idx + 1u) & uHashMask;
        }

        if (slot_id >= uTokenCap) continue;

        // Deduplicate repeated occurrences of same word within ONE object
        bool dup = false;
        for (uint k = 0u; k < rcnt; ++k) {
            if (seen_slots[k] == slot_id) { dup = true; break; }
        }
        if (dup) continue;

        // If this token was allocated on an earlier object, migrate it smoothly toward shared centroid!
        if (otoks[slot_id].meta.z != uObjIdx) {
            uint new_hits = otoks[slot_id].meta.y + 1u;
            vec3 new_sum  = otoks[slot_id].sum_dir.xyz + obj_dir;
            float sum_len = length(new_sum);
            float r_bar   = clamp(sum_len / float(new_hits), 0.0, 1.0);
            vec3 cdir     = (sum_len > 1e-4) ? normalize(new_sum) : normalize(otoks[slot_id].pos_rbar.xyz);
            otoks[slot_id].sum_dir  = vec4(new_sum, 0.0);
            otoks[slot_id].pos_rbar = vec4(cdir * uOuterR, r_bar);
            otoks[slot_id].meta.y   = new_hits;
            otoks[slot_id].meta.z   = uObjIdx;
            // Pure-geometry visual cue: focused words glow cyan/gold; dispersed stopwords dim!
            vec3 base_c = (otoks[slot_id].meta.w != 0u) ? vec3(1.0, 0.78, 0.24) : vec3(0.22, 0.94, 1.0);
            otoks[slot_id].col_pad = vec4(mix(vec3(0.32, 0.40, 0.50), base_c, smoothstep(0.22, 0.70, r_bar)), 1.0);
        }

        if (rcnt < uMaxRays) {
            seen_slots[rcnt] = slot_id;
            rays[rcnt].a   = vec4(otoks[slot_id].pos_rbar.xyz, otoks[slot_id].pos_rbar.w);
            rays[rcnt].b   = vec4(obj_pos, float(otoks[slot_id].meta.y));
            rays[rcnt].col = vec4(mix(otoks[slot_id].col_pad.rgb, cat_col, 0.45), 1.0);
            rcnt += 1u;
        }
    }
    stats.active_rays = rcnt;
}
)GLSL";

// 3B. STAGE 2 — Parallel GPU Surface Repulsion Settle (All 1,020 tokens in parallel!)
//     Prevents words sharing the same manifold from stacking on one pixel while
//     keeping each token anchored tightly around its true spherical centroid!
static const char* kRepulseTokensCompSrc = R"GLSL(
#version 460 core
layout(local_size_x = 128) in;

struct OuterToken { vec4 pos_rbar; vec4 sum_dir; vec4 col_pad; uvec4 meta; };
struct Stats {
    uint allocated_tokens, solid_voxels, hollowed_voxels, eroded_wall_vox;
    uint active_rays, total_rays_emitted, wide_artery_vox, pad1;
};

layout(std430, binding = 3) buffer OuterBuf         { OuterToken otoks[]; };
layout(std430, binding = 5) readonly buffer StatsBuf { Stats stats; };

uniform float uOuterR;

void main() {
    uint i = gl_GlobalInvocationID.x;
    uint n = stats.allocated_tokens;
    if (i >= n) return;

    OuterToken me = otoks[i];
    if (me.meta.x == 0u) return;

    vec3 p = me.pos_rbar.xyz;
    vec3 nrm = normalize(p);
    float slen = length(me.sum_dir.xyz);
    vec3 anchor = ((slen > 1e-4) ? normalize(me.sum_dir.xyz) : nrm) * uOuterR;

    vec3 disp = vec3(0.0);
    const float min_d = 0.068;
    for (uint j = 0u; j < n; ++j) {
        if (j == i) continue;
        vec3 diff = p - otoks[j].pos_rbar.xyz;
        float d2 = dot(diff, diff);
        if (d2 > 1e-10 && d2 < min_d * min_d) {
            float d = sqrt(d2);
            disp += (diff / d) * ((min_d - d) * 0.22);
        }
    }
    // Gentle spring tether back to exact centroid + project cleanly onto R = uOuterR
    disp += (anchor - p) * 0.14;
    // Project tangential displacement onto sphere
    disp -= nrm * dot(disp, nrm);
    vec3 np = normalize(p + disp) * uOuterR;
    otoks[i].pos_rbar.xyz = np;
}
)GLSL";

// 3C. STAGE 3A — Emit Locked Direct Carve Rays from Settled Outer Ports (0 Ghost Paths!)
static const char* kEmitCarveRaysCompSrc = R"GLSL(
#version 460 core
layout(local_size_x = 1) in;

struct CatData    { vec4 center_rad; vec4 color_pad; };
struct ObjData    { vec4 center_rad; uvec4 meta; };
struct AppToken   { uint hash_lo, hash_hi, is_punct, pad; };
struct HashSlot   { uint key_lo, key_hi, slot_id, pad; };
struct OuterToken { vec4 pos_rbar; vec4 sum_dir; vec4 col_pad; uvec4 meta; };
struct CarveRay   { vec4 a; vec4 b; vec4 col; };
struct Stats {
    uint allocated_tokens, solid_voxels, hollowed_voxels, eroded_wall_vox;
    uint active_rays, total_rays_emitted, wide_artery_vox, pad1;
};

layout(std430, binding = 0) readonly buffer CatBuf { CatData cats[]; };
layout(std430, binding = 2) readonly buffer HashBuf { HashSlot htable[]; };
layout(std430, binding = 3) buffer OuterBuf         { OuterToken otoks[]; };
layout(std430, binding = 4) buffer RayBuf           { CarveRay rays[]; };
layout(std430, binding = 5) buffer StatsBuf         { Stats stats; };
layout(std430, binding = 6) readonly buffer ObjBuf  { ObjData objs[]; };
layout(std430, binding = 7) readonly buffer TokBuf  { AppToken atoks[]; };

uniform uint uObjIdx;
uniform uint uTokenCap;
uniform uint uHashMask;
uniform uint uMaxRays;

void main() {
    ObjData od = objs[uObjIdx];
    vec3 obj_pos = od.center_rad.xyz;
    vec3 cat_col = cats[od.meta.x].color_pad.rgb;
    uint off = od.meta.y;
    uint cnt = od.meta.z;

    uint rcnt = 0u;
    uint seen_slots[256];
    for (uint t = 0u; t < cnt; ++t) {
        AppToken tk = atoks[off + t];
        uint h_lo = tk.hash_lo | 1u;
        uint h_hi = tk.hash_hi;
        uint idx = h_lo & uHashMask;
        uint slot_id = 0xFFFFFFFFu;
        for (uint probe = 0u; probe < 512u; ++probe) {
            HashSlot hs = htable[idx];
            if (hs.key_lo == 0u) break;
            if (hs.key_lo == h_lo && hs.key_hi == h_hi) { slot_id = hs.slot_id; break; }
            idx = (idx + 1u) & uHashMask;
        }
        if (slot_id >= uTokenCap) continue;
        bool dup = false;
        for (uint k = 0u; k < rcnt; ++k) if (seen_slots[k] == slot_id) { dup = true; break; }
        if (dup) continue;

        float r_bar = otoks[slot_id].pos_rbar.w;
        // Skip ultra-dispersed stopwords (pure geometry R_bar < 0.28!) from carving leaky center caverns!
        if (r_bar < 0.28) continue;

        otoks[slot_id].meta.z = uObjIdx; // pulse this settled port while boring!
        if (rcnt < uMaxRays) {
            seen_slots[rcnt] = slot_id;
            // Pack settled position + R_bar into a, target object + word_hits into b!
            rays[rcnt].a   = vec4(otoks[slot_id].pos_rbar.xyz, r_bar);
            rays[rcnt].b   = vec4(obj_pos, float(otoks[slot_id].meta.y));
            rays[rcnt].col = vec4(mix(otoks[slot_id].col_pad.rgb, cat_col, 0.55), 1.0);
            rcnt += 1u;
        }
    }
    stats.active_rays = rcnt;
    stats.total_rays_emitted += rcnt;
}
)GLSL";

// 4. STAGE 3B — Parallel 3D GPU Direct Boring (R_bar Concentration-Weighted!)
//    Short, direct tunnels from settled centroids; focused words (R_bar ~ 1.0)
//    bore crisp dedicated tubes while dispersed words barely erode the center!
static const char* kCarveSpongeCompSrc = R"GLSL(
#version 460 core
layout(local_size_x = 8, local_size_y = 8, local_size_z = 8) in;

struct SpongeVoxel {
    vec4 pos_valid;
    vec4 base_rgba;
    vec4 tun_rgb_carve;
    vec4 flow_xyz_mag;
    uvec4 meta;
};
struct CarveRay { vec4 a; vec4 b; vec4 col; };
struct Stats {
    uint allocated_tokens, solid_voxels, hollowed_voxels, eroded_wall_vox;
    uint active_rays, total_rays_emitted, wide_artery_vox, pad1;
};

layout(std430, binding = 1) buffer SpongeBuf       { SpongeVoxel vox[]; };
layout(std430, binding = 4) readonly buffer RayBuf { CarveRay rays[]; };
layout(std430, binding = 5) buffer StatsBuf        { Stats stats; };

uniform uint  uGrid;
uniform uint  uObjIdx;
uniform float uBaseTunnelRad;

void main() {
    uvec3 gid = gl_GlobalInvocationID;
    if (gid.x >= uGrid || gid.y >= uGrid || gid.z >= uGrid) return;
    uint idx = (gid.z * uGrid + gid.y) * uGrid + gid.x;

    SpongeVoxel sv = vox[idx];
    if (sv.pos_valid.w < 0.5) return;

    uint rcnt = stats.active_rays;
    vec3 p = sv.pos_valid.xyz;
    float add_carve = 0.0;
    uint  add_hits  = 0u;
    vec3  add_col   = vec3(0.0);
    vec3  add_flow  = vec3(0.0);

    float local_conv = 1.0 + clamp(log(1.0 + float(sv.meta.x)) * 0.22, 0.0, 0.85);

    for (uint r = 0u; r < rcnt; ++r) {
        vec3  a         = rays[r].a.xyz;
        float r_bar     = rays[r].a.w;           // pure-geometry concentration in [0.28, 1.0]
        vec3  b         = rays[r].b.xyz;
        float word_hits = max(rays[r].b.w, 1.0);
        vec3  ab        = b - a;
        float ab_len    = max(length(ab), 1e-6);
        vec3  dir       = ab / ab_len;
        float t         = clamp(dot(p - a, ab) / (ab_len * ab_len), 0.0, 1.0);
        vec3  q         = a + ab * t;
        float d         = length(p - q);

        // Concentration gate: high-R_bar focused words bore crisp unbroken tubes!
        float spec_gate  = smoothstep(0.28, 0.72, r_bar);
        float word_scale = 0.78 + clamp(log(word_hits) * 0.22, 0.0, 0.85);
        float rad        = min(uBaseTunnelRad * (0.65 + 0.45 * spec_gate) * word_scale * local_conv, 0.044);

        if (d < rad && spec_gate > 0.02) {
            float w = 1.0 - (d / rad);
            w = w * w;
            // Even a unique 1-object word (R_bar=1.0, e.g. 'pepsi') carves >= 0.95 at centerline!
            add_carve += w * spec_gate * (1.05 + 0.14 * min(log(word_hits), 3.0));
            add_hits  += 1u;
            add_col   += rays[r].col.rgb * w;
            add_flow  += dir * w * (0.5 + spec_gate);
        }
    }

    if (add_hits > 0u) {
        float new_carve = min(sv.tun_rgb_carve.w + add_carve, 50.0);
        vec3  norm_col  = add_col / max(add_carve, 1e-4);
        float blend     = clamp(add_carve / max(new_carve, 1e-4), 0.12, 0.72);
        sv.tun_rgb_carve = vec4(mix(sv.tun_rgb_carve.rgb, norm_col, blend), new_carve);
        sv.flow_xyz_mag.xyz += add_flow;
        sv.flow_xyz_mag.w    = length(sv.flow_xyz_mag.xyz);
        sv.meta.x += add_hits;
        sv.meta.z  = uObjIdx;

        if (sv.pos_valid.w < 1.5) {
            if (new_carve >= 0.90 && (sv.meta.w & 2u) == 0u) {
                sv.meta.w |= 2u;
                atomicAdd(stats.hollowed_voxels, 1u);
            } else if (new_carve >= 0.18 && new_carve < 0.90 && (sv.meta.w & 1u) == 0u) {
                sv.meta.w |= 1u;
                atomicAdd(stats.eroded_wall_vox, 1u);
            }
            if (sv.meta.x >= 6u && (sv.meta.w & 4u) == 0u) {
                sv.meta.w |= 4u;
                atomicAdd(stats.wide_artery_vox, 1u);
            }
        }
        vox[idx] = sv;
    }
}
)GLSL";

// -----------------------------------------------------------------------------
// OPTION A — PURE UNFILTERED 3D VOXEL FLUID DIFFUSION + DIRECTIONAL MOMENTUM!
// -----------------------------------------------------------------------------

// 5. Resolve Query Words against GPU Hash Table & Emit Injection Port Metadata
static const char* kResolveQueryCompSrc = R"GLSL(
#version 460 core
layout(local_size_x = 1) in;

struct HashSlot   { uint key_lo, key_hi, slot_id, pad; };
struct OuterToken { vec4 pos_rbar; vec4 sum_dir; vec4 col_pad; uvec4 meta; };
struct CarveRay   { vec4 a; vec4 b; vec4 col; };
struct QueryWord  { uvec4 hash_slot; vec4 entry_spec; }; // hash_slot=(hlo, hhi, slot, found), entry_spec=(ex,ey,ez,spec)
struct FluidStats { uint active_vox, collision_vox, found_words, steps, qrays, p0, p1, p2; };

layout(std430, binding = 2) readonly buffer HashBuf  { HashSlot htable[]; };
layout(std430, binding = 3) readonly buffer OuterBuf { OuterToken otoks[]; };
layout(std430, binding = 4) buffer RayBuf            { CarveRay rays[]; };
layout(std430, binding = 12) buffer QWordBuf         { QueryWord qwords[]; };
layout(std430, binding = 13) buffer FStatsBuf        { FluidStats fstats; };

uniform uint uNumQWords;
uniform uint uHashMask;
uniform uint uTotalObjs;

void main() {
    uint found = 0u;
    uint rcnt  = 0u;
    for (uint k = 0u; k < uNumQWords; ++k) {
        uint h_lo = qwords[k].hash_slot.x | 1u;
        uint h_hi = qwords[k].hash_slot.y;
        uint idx  = h_lo & uHashMask;
        uint sid  = 0xFFFFFFFFu;
        for (uint probe = 0u; probe < 512u; ++probe) {
            HashSlot hs = htable[idx];
            if (hs.key_lo == 0u) break;
            if (hs.key_lo == h_lo && hs.key_hi == h_hi) { sid = hs.slot_id; break; }
            idx = (idx + 1u) & uHashMask;
        }
        if (sid != 0xFFFFFFFFu) {
            vec3  wpos  = otoks[sid].pos_rbar.xyz;
            float r_bar = otoks[sid].pos_rbar.w;
            vec3  entry = normalize(wpos) * 0.94;
            float whits = max(float(otoks[sid].meta.y), 1.0);
            // Pure-geometry specificity pressure: focused (high R_bar) + rare words inject strongest!
            float spec  = (0.20 + 1.80 * r_bar) * (0.65 + log(float(max(uTotalObjs, 2u)) / whits));
            qwords[k].hash_slot.z = sid;
            qwords[k].hash_slot.w = 1u;
            qwords[k].entry_spec  = vec4(entry, spec);
            found += 1u;

            // Visual injection beam from outer-sphere word port to sponge entry!
            vec3 qcol = (k == 0u) ? vec3(0.18, 0.94, 1.0)
                      : (k == 1u) ? vec3(1.0, 0.35, 0.78)
                      : (k == 2u) ? vec3(1.0, 0.85, 0.25)
                      : (k == 3u) ? vec3(0.45, 1.0, 0.55)
                                  : vec3(0.75, 0.55, 1.0);
            rays[rcnt].a   = vec4(wpos, 1.0);
            rays[rcnt].b   = vec4(entry, 1.0);
            rays[rcnt].col = vec4(qcol, 1.0);
            rcnt += 1u;
        } else {
            qwords[k].hash_slot.z = 0xFFFFFFFFu;
            qwords[k].hash_slot.w = 0u;
            qwords[k].entry_spec  = vec4(0.0);
        }
    }
    fstats.found_words = found;
    fstats.qrays       = rcnt;
}
)GLSL";

// 6. Clear Fluid Grids & Object Basins on GPU
static const char* kClearFluidCompSrc = R"GLSL(
#version 460 core
layout(local_size_x = 128) in;

struct FluidCell { vec4 ch[6]; };
struct ObjectBasin { vec4 ch03; vec4 ch45_sm; uvec4 meta; };

layout(std430, binding = 8)  buffer FluidA { FluidCell fa[]; };
layout(std430, binding = 9)  buffer FluidB { FluidCell fb[]; };
layout(std430, binding = 11) buffer BasinBuf { ObjectBasin basins[]; };

uniform uint uTotalVox;
uniform uint uNumObjs;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < uTotalVox) {
        for (int k = 0; k < 6; ++k) {
            fa[i].ch[k] = vec4(0.0);
            fb[i].ch[k] = vec4(0.0);
        }
    }
    if (i < uNumObjs) {
        basins[i].ch03    = vec4(0.0);
        basins[i].ch45_sm = vec4(0.0);
        basins[i].meta    = uvec4(0u, i, 0u, 0u);
    }
}
)GLSL";

// 7. Inject Tagged Query-Word Fluid Drops Into Carved Entry Ports on GPU
static const char* kInjectFluidCompSrc = R"GLSL(
#version 460 core
layout(local_size_x = 8, local_size_y = 8, local_size_z = 8) in;

struct SpongeVoxel { vec4 pos_valid; vec4 base_rgba; vec4 tun_rgb_carve; vec4 flow_xyz_mag; uvec4 meta; };
struct FluidCell   { vec4 ch[6]; };
struct QueryWord   { uvec4 hash_slot; vec4 entry_spec; };

layout(std430, binding = 1) readonly buffer SpongeBuf { SpongeVoxel vox[]; };
layout(std430, binding = 8) buffer FluidA             { FluidCell fa[]; };
layout(std430, binding = 12) readonly buffer QWordBuf { QueryWord qwords[]; };

uniform uint  uGrid;
uniform uint  uNumQWords;
uniform float uInjectScale;

void main() {
    uvec3 gid = gl_GlobalInvocationID;
    if (gid.x >= uGrid || gid.y >= uGrid || gid.z >= uGrid) return;
    uint idx = (gid.z * uGrid + gid.y) * uGrid + gid.x;

    SpongeVoxel sv = vox[idx];
    // Solid uncarved sponge is IMPERMEABLE — fluid can ONLY enter carved pores!
    if (sv.pos_valid.w < 0.5 || sv.tun_rgb_carve.w < 0.14) return;

    vec3 p = sv.pos_valid.xyz;
    vec3 tun_dir = (sv.flow_xyz_mag.w > 1e-4) ? normalize(sv.flow_xyz_mag.xyz) : normalize(-p);

    for (uint k = 0u; k < uNumQWords; ++k) {
        if (qwords[k].hash_slot.w == 0u) continue;
        vec3 entry = qwords[k].entry_spec.xyz;
        float d = length(p - entry);
        if (d < 0.082) {
            float w = 1.0 - d / 0.082;
            float add_m = w * w * qwords[k].entry_spec.w * uInjectScale;
            vec3 init_v = normalize(mix(normalize(-entry), tun_dir, 0.72));
            vec4 cur = fa[idx].ch[k];
            float tot = cur.w + add_m;
            vec3 nv = (tot > 1e-6) ? normalize(cur.xyz * cur.w + init_v * add_m) : init_v;
            fa[idx].ch[k] = vec4(nv, min(tot, 8.0));
        }
    }
}
)GLSL";

// 8A. Option A Pass 1 — Compute Exact Outgoing Conductance Sum per Voxel (Mass Conservation!)
//     18-connectivity (6 face + 12 edge neighbors), PURE unfiltered shared sponge + momentum!
static const char* kFluidOutSumCompSrc = R"GLSL(
#version 460 core
layout(local_size_x = 8, local_size_y = 8, local_size_z = 8) in;

struct SpongeVoxel { vec4 pos_valid; vec4 base_rgba; vec4 tun_rgb_carve; vec4 flow_xyz_mag; uvec4 meta; };
struct FluidCell   { vec4 ch[6]; };

layout(std430, binding = 1) readonly buffer SpongeBuf { SpongeVoxel vox[]; };
layout(std430, binding = 8) readonly buffer FluidIn   { FluidCell fin[]; };
layout(std430, binding = 10) buffer OutSumBuf         { float outsum[]; };

uniform uint uGrid;
uniform uint uNumQWords;

const ivec3 kNb[18] = ivec3[18](
    ivec3( 1, 0, 0), ivec3(-1, 0, 0), ivec3( 0, 1, 0), ivec3( 0,-1, 0), ivec3( 0, 0, 1), ivec3( 0, 0,-1),
    ivec3( 1, 1, 0), ivec3( 1,-1, 0), ivec3(-1, 1, 0), ivec3(-1,-1, 0),
    ivec3( 1, 0, 1), ivec3( 1, 0,-1), ivec3(-1, 0, 1), ivec3(-1, 0,-1),
    ivec3( 0, 1, 1), ivec3( 0, 1,-1), ivec3( 0,-1, 1), ivec3( 0,-1,-1)
);

void main() {
    uvec3 gid = gl_GlobalInvocationID;
    if (gid.x >= uGrid || gid.y >= uGrid || gid.z >= uGrid) return;
    uint idx = (gid.z * uGrid + gid.y) * uGrid + gid.x;

    FluidCell fc = fin[idx];
    uint base_out = idx * 6u;

    for (uint k = 0u; k < uNumQWords; ++k) {
        vec4 c = fc.ch[k];
        if (c.w < 1e-6) { outsum[base_out + k] = 1.0; continue; }
        vec3 vq = (dot(c.xyz, c.xyz) > 1e-6) ? normalize(c.xyz) : vec3(0.0);
        float sum_w = 0.14; // gentle self-retention so waves stay smooth & coherent

        for (int n = 0; n < 18; ++n) {
            ivec3 np = ivec3(gid) + kNb[n];
            if (np.x < 0 || np.y < 0 || np.z < 0 || np.x >= int(uGrid) || np.y >= int(uGrid) || np.z >= int(uGrid)) continue;
            uint nidx = (uint(np.z) * uGrid + uint(np.y)) * uGrid + uint(np.x);
            SpongeVoxel nsv = vox[nidx];
            // IMPERMEABLE WALLS: solid uncarved sponge blocks flow completely!
            if (nsv.pos_valid.w < 0.5 || nsv.tun_rgb_carve.w < 0.16) continue;

            vec3 d_qp = normalize(vec3(kNb[n]));
            float dist_w = (n < 6) ? 1.0 : 0.7071;
            // Hydraulic conductance scales with carved tunnel width!
            float cond_p = clamp(nsv.tun_rgb_carve.w / 2.4, 0.12, 1.0);
            // Option A Directional Momentum Inertia (carries straight across 90-deg crossings!)
            float mom = max(0.0, dot(vq, d_qp));
            float mom_w = 0.10 + 0.90 * mom * mom;
            // Local carved tunnel flow direction bias
            vec3 p_flow = (nsv.flow_xyz_mag.w > 1e-4) ? normalize(nsv.flow_xyz_mag.xyz) : d_qp;
            float tun_w = 0.30 + 0.70 * max(0.0, dot(p_flow, d_qp));

            sum_w += dist_w * cond_p * mom_w * tun_w;
        }
        outsum[base_out + k] = max(sum_w, 1e-5);
    }
}
)GLSL";

// 8B. Option A Pass 2 — Conserved 3D Voxel Fluid Gather + Momentum Advection!
static const char* kFluidStepCompSrc = R"GLSL(
#version 460 core
layout(local_size_x = 8, local_size_y = 8, local_size_z = 8) in;

struct SpongeVoxel { vec4 pos_valid; vec4 base_rgba; vec4 tun_rgb_carve; vec4 flow_xyz_mag; uvec4 meta; };
struct FluidCell   { vec4 ch[6]; };
struct FluidStats  { uint active_vox, collision_vox, found_words, steps, qrays, p0, p1, p2; };

layout(std430, binding = 1) readonly buffer SpongeBuf { SpongeVoxel vox[]; };
layout(std430, binding = 8) readonly buffer FluidIn   { FluidCell fin[]; };
layout(std430, binding = 9) buffer FluidOut           { FluidCell fout[]; };
layout(std430, binding = 10) readonly buffer OutSum   { float outsum[]; };
layout(std430, binding = 13) buffer FStatsBuf         { FluidStats fstats; };

uniform uint uGrid;
uniform uint uNumQWords;

const ivec3 kNb[18] = ivec3[18](
    ivec3( 1, 0, 0), ivec3(-1, 0, 0), ivec3( 0, 1, 0), ivec3( 0,-1, 0), ivec3( 0, 0, 1), ivec3( 0, 0,-1),
    ivec3( 1, 1, 0), ivec3( 1,-1, 0), ivec3(-1, 1, 0), ivec3(-1,-1, 0),
    ivec3( 1, 0, 1), ivec3( 1, 0,-1), ivec3(-1, 0, 1), ivec3(-1, 0,-1),
    ivec3( 0, 1, 1), ivec3( 0, 1,-1), ivec3( 0,-1, 1), ivec3( 0,-1,-1)
);

void main() {
    uvec3 gid = gl_GlobalInvocationID;
    if (gid.x >= uGrid || gid.y >= uGrid || gid.z >= uGrid) return;
    uint idx = (gid.z * uGrid + gid.y) * uGrid + gid.x;

    SpongeVoxel sv = vox[idx];
    if (sv.pos_valid.w < 0.5 || sv.tun_rgb_carve.w < 0.16) {
        for (uint k = 0u; k < 6u; ++k) fout[idx].ch[k] = vec4(0.0);
        return;
    }

    float cond_p = clamp(sv.tun_rgb_carve.w / 2.4, 0.12, 1.0);
    vec3  p_flow = (sv.flow_xyz_mag.w > 1e-4) ? normalize(sv.flow_xyz_mag.xyz) : vec3(0.0);
    FluidCell self_c = fin[idx];

    uint active_ch = 0u;
    float tot_m = 0.0;

    for (uint k = 0u; k < uNumQWords; ++k) {
        float self_os = outsum[idx * 6u + k];
        float m_acc   = self_c.ch[k].w * (0.14 / max(self_os, 1e-5));
        vec3  v_acc   = self_c.ch[k].xyz * m_acc;

        for (int n = 0; n < 18; ++n) {
            // Neighbor q -> p has step direction d_qp = -kNb[n]
            ivec3 qp = ivec3(gid) + kNb[n];
            if (qp.x < 0 || qp.y < 0 || qp.z < 0 || qp.x >= int(uGrid) || qp.y >= int(uGrid) || qp.z >= int(uGrid)) continue;
            uint qidx = (uint(qp.z) * uGrid + uint(qp.y)) * uGrid + uint(qp.x);
            vec4 qc = fin[qidx].ch[k];
            if (qc.w < 1e-6) continue;

            vec3 d_qp  = normalize(-vec3(kNb[n]));
            vec3 vq    = (dot(qc.xyz, qc.xyz) > 1e-6) ? normalize(qc.xyz) : d_qp;
            float dist_w = (n < 6) ? 1.0 : 0.7071;
            float mom   = max(0.0, dot(vq, d_qp));
            float mom_w = 0.10 + 0.90 * mom * mom;
            float tun_w = (dot(p_flow, p_flow) > 0.1) ? (0.30 + 0.70 * max(0.0, dot(p_flow, d_qp))) : 0.65;

            float w = dist_w * cond_p * mom_w * tun_w;
            float flux = qc.w * (w / max(outsum[qidx * 6u + k], 1e-5));
            m_acc += flux;
            // Advect momentum smoothly (preserve inertia through intersections!)
            vec3 step_v = normalize(mix(d_qp, vq, 0.58));
            v_acc += step_v * flux;
        }

        // Gentle viscous dissipation (0.988)
        m_acc *= 0.988;
        vec3 out_v = (m_acc > 1e-6 && dot(v_acc, v_acc) > 1e-12) ? normalize(v_acc) : vec3(0.0);
        fout[idx].ch[k] = vec4(out_v, m_acc);

        if (m_acc > 0.0025) active_ch += 1u;
        tot_m += m_acc;
    }
    for (uint k = uNumQWords; k < 6u; ++k) fout[idx].ch[k] = vec4(0.0);

    if (tot_m > 0.003) {
        atomicAdd(fstats.active_vox, 1u);
        if (active_ch >= 2u) atomicAdd(fstats.collision_vox, 1u);
    }
}
)GLSL";

// 9. Collect Arriving Option A Fluid Into All 365 Individual 3D Object Basins (365 GPU threads!)
static const char* kCollectBasinsCompSrc = R"GLSL(
#version 460 core
layout(local_size_x = 64) in;

struct ObjData     { vec4 center_rad; uvec4 meta; };
struct FluidCell   { vec4 ch[6]; };
struct ObjectBasin { vec4 ch03; vec4 ch45_sm; uvec4 meta; };
struct QueryWord   { uvec4 hash_slot; vec4 entry_spec; };

layout(std430, binding = 6) readonly buffer ObjBuf    { ObjData objs[]; };
layout(std430, binding = 8) readonly buffer FluidCur  { FluidCell fcur[]; };
layout(std430, binding = 11) buffer BasinBuf          { ObjectBasin basins[]; };
layout(std430, binding = 12) readonly buffer QWordBuf { QueryWord qwords[]; };

uniform uint uGrid;
uniform uint uNumObjs;
uniform uint uNumQWords;

void main() {
    uint oi = gl_GlobalInvocationID.x;
    if (oi >= uNumObjs) return;

    ObjData od = objs[oi];
    vec3  c   = od.center_rad.xyz;
    float rad = max(od.center_rad.w * 1.15, 0.058);

    // Map object's 3D bounding box to 96^3 voxel indices
    vec3 bmin = clamp(((c - vec3(rad)) * 0.5 + 0.5) * float(uGrid), vec3(0.0), vec3(float(uGrid - 1u)));
    vec3 bmax = clamp(((c + vec3(rad)) * 0.5 + 0.5) * float(uGrid), vec3(0.0), vec3(float(uGrid - 1u)));
    ivec3 i0 = ivec3(floor(bmin));
    ivec3 i1 = ivec3(ceil(bmax));

    float acc[6] = float[6](0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (int iz = i0.z; iz <= i1.z; ++iz) {
        float vz = ((float(iz) + 0.5) / float(uGrid)) * 2.0 - 1.0;
        for (int iy = i0.y; iy <= i1.y; ++iy) {
            float vy = ((float(iy) + 0.5) / float(uGrid)) * 2.0 - 1.0;
            for (int ix = i0.x; ix <= i1.x; ++ix) {
                float vx = ((float(ix) + 0.5) / float(uGrid)) * 2.0 - 1.0;
                float d = length(vec3(vx, vy, vz) - c);
                if (d > rad) continue;
                float w = 1.0 - 0.5 * (d / rad);
                uint vidx = (uint(iz) * uGrid + uint(iy)) * uGrid + uint(ix);
                FluidCell fc = fcur[vidx];
                for (uint k = 0u; k < uNumQWords; ++k) acc[k] += fc.ch[k].w * w;
            }
        }
    }

    // Accumulate arriving fluid over wave propagation time (filling the object's basin!)
    ObjectBasin b = basins[oi];
    b.ch03.x    += acc[0];
    b.ch03.y    += acc[1];
    b.ch03.z    += acc[2];
    b.ch03.w    += acc[3];
    b.ch45_sm.x += acc[4];
    b.ch45_sm.y += acc[5];

    float vals[6] = float[6](b.ch03.x, b.ch03.y, b.ch03.z, b.ch03.w, b.ch45_sm.x, b.ch45_sm.y);
    uint  hit_words = 0u;
    float sum_m = 0.0;
    float prod_score = 1.0;
    uint  valid_q = 0u;
    for (uint k = 0u; k < uNumQWords; ++k) {
        if (qwords[k].hash_slot.w == 0u) continue;
        valid_q += 1u;
        float v = vals[k];
        sum_m += v;
        if (v > 0.002) hit_words += 1u;
        // Multi-word collision amplification (pure geometric coincidence across arriving streams!)
        prod_score *= (0.0005 + v);
    }
    float geom_score = (valid_q > 0u) ? pow(prod_score, 1.0 / float(valid_q)) : 0.0;
    // Reward objects where ALL/MORE distinct query streams physically collided!
    b.ch45_sm.z = geom_score * (1.0 + 2.0 * float(hit_words));
    b.ch45_sm.w = sum_m;
    b.meta.x    = hit_words;
    b.meta.y    = oi;
    basins[oi]  = b;
}
)GLSL";

// -----------------------------------------------------------------------------
// GLSL 4.60 Render Shaders (Sponge, Outer Sphere, Rays, AND Live 3D Fluid Wave!)
// -----------------------------------------------------------------------------

static const char* kSpongeVertSrc = R"GLSL(
#version 460 core
struct SpongeVoxel { vec4 pos_valid; vec4 base_rgba; vec4 tun_rgb_carve; vec4 flow_xyz_mag; uvec4 meta; };
layout(std430, binding = 1) readonly buffer SpongeBuf { SpongeVoxel vox[]; };

uniform mat4  uMVP;
uniform int   uSpongeMode; // 0=Hollowed Cutaway Slab, 1=Hollowed Full 360, 2=Fluid Arteries X-Ray
uniform float uBasePtSize;
uniform uint  uCurObj;
uniform float uDimFactor;  // dims sponge slightly when fluid wave is glowing!

out vec4 vColor;

void main() {
    SpongeVoxel sv = vox[gl_VertexID];
    // Only render visible sponge (pos_valid.w == 1.0); manifold interiors (2.0) stay invisible!
    if (sv.pos_valid.w < 0.5 || sv.pos_valid.w > 1.5) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vColor = vec4(0.0); return;
    }

    vec3  p     = sv.pos_valid.xyz;
    float carve = sv.tun_rgb_carve.w;
    uint  flags = sv.meta.y;

    bool is_hollow = (carve >= 0.90);
    bool is_wall   = (carve >= 0.18 && carve < 0.90);
    bool fresh     = (sv.meta.z == uCurObj);

    if (uSpongeMode == 2) {
        if (carve < 0.45) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vColor = vec4(0.0); return; }
        float width_t = clamp((carve - 0.45) / 8.5, 0.0, 1.0);
        vec3 col = (width_t < 0.42)
            ? mix(vec3(0.18, 0.86, 1.00), vec3(1.00, 0.80, 0.24), width_t / 0.42)
            : mix(vec3(1.00, 0.80, 0.24), vec3(1.00, 0.28, 0.72), (width_t - 0.42) / 0.58);
        if (fresh) col = mix(col, vec3(1.0), 0.55);
        vColor = vec4(col, clamp((0.12 + 0.52 * width_t + (fresh ? 0.28 : 0.0)) * uDimFactor, 0.04, 0.90));
        gl_Position  = uMVP * vec4(p, 1.0);
        gl_PointSize = uBasePtSize * (0.62 + 0.82 * width_t);
        return;
    }

    // Physically REMOVE hollowed-out voxels in Cutaway & Full 360 views!
    if (is_hollow) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vColor = vec4(0.0); return; }
    if (uSpongeMode == 0 && (p.z > 0.04 || p.z < -0.28)) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vColor = vec4(0.0); return;
    }

    if (is_wall) {
        float w_t = clamp((carve - 0.22) / 0.93, 0.0, 1.0);
        vec3 wall_col = mix(sv.base_rgba.rgb * 1.1, mix(sv.tun_rgb_carve.rgb, vec3(1.0, 0.88, 0.42), 0.45), 0.65);
        if (fresh) wall_col = mix(wall_col, vec3(1.0), 0.55);
        float alpha = ((uSpongeMode == 0) ? (0.45 + 0.34 * w_t) : (0.20 + 0.28 * w_t)) * uDimFactor;
        vColor = vec4(wall_col, alpha);
        gl_Position  = uMVP * vec4(p, 1.0);
        gl_PointSize = uBasePtSize * (fresh ? 1.25 : 1.0);
        return;
    }

    if (uSpongeMode == 0) {
        bool cut_face     = ((flags & 1u) != 0u);
        bool outer_skin   = ((flags & 2u) != 0u);
        bool chamber_wall = ((flags & 4u) != 0u);
        bool checker      = ((flags & 8u) != 0u);
        if (!(cut_face || outer_skin || chamber_wall || checker)) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vColor = vec4(0.0); return;
        }
        float boost = cut_face ? 1.24 : 1.0;
        float alpha = (cut_face ? 0.92 : (chamber_wall ? 0.62 : (outer_skin ? 0.48 : 0.20))) * uDimFactor;
        vColor = vec4(sv.base_rgba.rgb * boost, alpha);
        gl_Position  = uMVP * vec4(p, 1.0);
        gl_PointSize = uBasePtSize * (cut_face ? 1.26 : 1.0);
    } else {
        vColor = vec4(sv.base_rgba.rgb, sv.base_rgba.a * uDimFactor);
        gl_Position  = uMVP * vec4(p, 1.0);
        gl_PointSize = uBasePtSize * 0.95;
    }
}
)GLSL";

static const char* kPointFragSrc = R"GLSL(
#version 460 core
in  vec4 vColor;
out vec4 fragColor;
void main() {
    if (vColor.a <= 0.002) discard;
    vec2 d = gl_PointCoord - vec2(0.5);
    float r2 = dot(d, d);
    if (r2 > 0.25) discard;
    float soft = 1.0 - smoothstep(0.14, 0.25, r2);
    fragColor = vec4(vColor.rgb, vColor.a * soft);
}
)GLSL";

// Live 3D Option A Fluid Wave Renderer (Single-word = electric cyan/blue, 2+ colliding words = hot pink/gold!)
static const char* kFluidVertSrc = R"GLSL(
#version 460 core
struct SpongeVoxel { vec4 pos_valid; vec4 base_rgba; vec4 tun_rgb_carve; vec4 flow_xyz_mag; uvec4 meta; };
struct FluidCell   { vec4 ch[6]; };

layout(std430, binding = 1) readonly buffer SpongeBuf { SpongeVoxel vox[]; };
layout(std430, binding = 8) readonly buffer FluidCur  { FluidCell fcur[]; };

uniform mat4  uMVP;
uniform uint  uNumQWords;
uniform float uBasePtSize;

out vec4 vColor;

void main() {
    uint idx = uint(gl_VertexID);
    FluidCell fc = fcur[idx];

    float tot_m = 0.0;
    uint  act   = 0u;
    vec3  mix_c = vec3(0.0);

    const vec3 kPal[6] = vec3[6](
        vec3(0.16, 0.92, 1.00), // word 0: electric cyan
        vec3(0.32, 0.62, 1.00), // word 1: bright cobalt
        vec3(0.35, 1.00, 0.68), // word 2: emerald
        vec3(0.76, 0.55, 1.00), // word 3: violet
        vec3(1.00, 0.84, 0.30), // word 4: amber
        vec3(1.00, 0.52, 0.32)  // word 5: coral
    );

    for (uint k = 0u; k < uNumQWords; ++k) {
        float m = fc.ch[k].w;
        if (m > 0.0022) {
            act   += 1u;
            tot_m += m;
            mix_c += kPal[k] * m;
        }
    }

    if (act == 0u || tot_m < 0.0025) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vColor = vec4(0.0); return;
    }

    vec3 p = vox[idx].pos_valid.xyz;
    float inten = clamp(log(1.0 + tot_m * 18.0) * 0.42, 0.15, 1.0);

    vec3 col;
    float alpha;
    float sz;
    if (act >= 2u) {
        // MULTI-WORD COLLISION PLUME -> BLAZING HOT PINK / MOLTEN GOLD!
        col   = mix(vec3(1.0, 0.22, 0.72), vec3(1.0, 0.92, 0.35), clamp(inten * 1.15, 0.0, 1.0));
        alpha = clamp(0.45 + 0.52 * inten, 0.45, 0.98);
        sz    = uBasePtSize * (1.25 + 1.15 * inten);
    } else {
        col   = mix_c / max(tot_m, 1e-5);
        alpha = clamp(0.14 + 0.50 * inten, 0.14, 0.72);
        sz    = uBasePtSize * (0.75 + 0.65 * inten);
    }

    vColor       = vec4(col, alpha);
    gl_Position  = uMVP * vec4(p, 1.0);
    gl_PointSize = sz;
}
)GLSL";

static const char* kOuterVertSrc = R"GLSL(
#version 460 core
struct OuterToken { vec4 pos_rbar; vec4 sum_dir; vec4 col_pad; uvec4 meta; };
struct QueryWord  { uvec4 hash_slot; vec4 entry_spec; };
layout(std430, binding = 3) readonly buffer OuterBuf  { OuterToken otoks[]; };
layout(std430, binding = 12) readonly buffer QWordBuf { QueryWord qwords[]; };

uniform mat4  uMVP;
uniform uint  uCurObj;
uniform uint  uNumQWords;
uniform float uScale;
out vec4 vColor;

void main() {
    uint id = uint(gl_VertexID);
    OuterToken ot = otoks[id];
    gl_Position = uMVP * vec4(ot.pos_rbar.xyz, 1.0);

    bool is_query_port = false;
    for (uint k = 0u; k < uNumQWords; ++k) {
        if (qwords[k].hash_slot.w != 0u && qwords[k].hash_slot.z == id) is_query_port = true;
    }

    if (is_query_port) {
        gl_PointSize = 16.0 * uScale;
        vColor = vec4(1.0, 0.28, 0.78, 1.0);
        return;
    }
    if (ot.meta.x == 0u) {
        gl_PointSize = 2.0 * uScale;
        vColor = vec4(0.18, 0.30, 0.44, 0.12);
    } else {
        bool active_now = (ot.meta.z == uCurObj);
        float r_bar = ot.pos_rbar.w;
        float freq  = clamp(log(1.0 + float(ot.meta.y)) * 0.26, 0.0, 1.0);
        vec3 col    = mix(ot.col_pad.rgb, vec3(1.0, 0.95, 0.72), freq * 0.38 * r_bar);
        if (active_now) col = vec3(1.0, 1.0, 1.0);
        float sz    = active_now ? 11.0 : (3.2 + 4.8 * r_bar + 2.4 * freq * r_bar);
        float alpha = active_now ? 1.0  : (0.28 + 0.65 * smoothstep(0.20, 0.75, r_bar));
        gl_PointSize = sz * uScale;
        vColor = vec4(col, alpha);
    }
}
)GLSL";

static const char* kRayVertSrc = R"GLSL(
#version 460 core
struct CarveRay { vec4 a; vec4 b; vec4 col; };
layout(std430, binding = 4) readonly buffer RayBuf { CarveRay rays[]; };
uniform mat4 uMVP;
out vec4 vColor;
void main() {
    uint ray_idx = uint(gl_VertexID) >> 1u;
    uint end_idx = uint(gl_VertexID) & 1u;
    CarveRay r = rays[ray_idx];
    gl_Position = uMVP * vec4((end_idx == 0u) ? r.a.xyz : r.b.xyz, 1.0);
    vColor = vec4(r.col.rgb, (end_idx == 0u) ? 0.85 : 0.98);
}
)GLSL";

static const char* kRayFragSrc = R"GLSL(
#version 460 core
in  vec4 vColor;
out vec4 fragColor;
void main() { fragColor = vColor; }
)GLSL";

// -----------------------------------------------------------------------------
// Math & UI Helpers
// -----------------------------------------------------------------------------
struct Vec3 { float x = 0, y = 0, z = 0; };
static inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static inline float dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline float len3(Vec3 a) { return std::sqrt(dot3(a, a)); }
static inline Vec3 norm3(Vec3 a) { float l = len3(a); return (l > 1e-8f) ? Vec3{a.x/l, a.y/l, a.z/l} : Vec3{0,1,0}; }
static inline uint8_t to_u8(float v) { return static_cast<uint8_t>(std::clamp(static_cast<int>(v * 255.0f + 0.5f), 0, 255)); }
static uint64_t fnv1a_64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= static_cast<uint64_t>(c); h *= 1099511628211ULL; }
    return h | 1ULL;
}
static void mat4_mul(const float A[16], const float B[16], float out[16]) {
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) s += A[k * 4 + r] * B[c * 4 + k];
            out[c * 4 + r] = s;
        }
}

static const uint8_t* glyph_5x7(char c) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    static const std::unordered_map<char, std::array<uint8_t, 7>> F = {
        {'A', {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}}, {'B', {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}},
        {'C', {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}}, {'D', {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}},
        {'E', {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}}, {'F', {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}},
        {'G', {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}}, {'H', {0x11,0x11,0x11,0x1F,0x11,0x11,0x11}},
        {'I', {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}}, {'J', {0x07,0x02,0x02,0x02,0x12,0x12,0x0C}},
        {'K', {0x11,0x12,0x14,0x18,0x14,0x12,0x11}}, {'L', {0x10,0x10,0x10,0x10,0x10,0x10,0x1F}},
        {'M', {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}}, {'N', {0x11,0x19,0x15,0x13,0x11,0x11,0x11}},
        {'O', {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}}, {'P', {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}},
        {'Q', {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}}, {'R', {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}},
        {'S', {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}}, {'T', {0x1F,0x04,0x04,0x04,0x04,0x04,0x04}},
        {'U', {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}}, {'V', {0x11,0x11,0x11,0x11,0x11,0x0A,0x04}},
        {'W', {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}}, {'X', {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}},
        {'Y', {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}}, {'Z', {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}},
        {'0', {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}}, {'1', {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}},
        {'2', {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F}}, {'3', {0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E}},
        {'4', {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}}, {'5', {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}},
        {'6', {0x0E,0x10,0x10,0x1E,0x11,0x11,0x0E}}, {'7', {0x1F,0x01,0x02,0x04,0x08,0x08,0x08}},
        {'8', {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}}, {'9', {0x0E,0x11,0x11,0x0F,0x01,0x01,0x0E}},
        {' ', {0x00,0x00,0x00,0x00,0x00,0x00,0x00}}, {':', {0x00,0x04,0x04,0x00,0x04,0x04,0x00}},
        {'-', {0x00,0x00,0x00,0x1F,0x00,0x00,0x00}}, {'_', {0x00,0x00,0x00,0x00,0x00,0x00,0x1F}},
        {'.', {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}}, {',', {0x00,0x00,0x00,0x00,0x04,0x04,0x08}},
        {';', {0x00,0x04,0x04,0x00,0x04,0x04,0x08}}, {'\'',{0x04,0x04,0x08,0x00,0x00,0x00,0x00}},
        {'(', {0x02,0x04,0x08,0x08,0x08,0x04,0x02}}, {')', {0x08,0x04,0x02,0x02,0x02,0x04,0x08}},
        {'[', {0x0E,0x08,0x08,0x08,0x08,0x08,0x0E}}, {']', {0x0E,0x02,0x02,0x02,0x02,0x02,0x0E}},
        {'|', {0x04,0x04,0x04,0x04,0x04,0x04,0x04}}, {'/', {0x01,0x02,0x02,0x04,0x08,0x08,0x10}},
        {'^', {0x04,0x0A,0x11,0x00,0x00,0x00,0x00}}, {'<', {0x02,0x04,0x08,0x10,0x08,0x04,0x02}},
        {'>', {0x08,0x04,0x02,0x01,0x02,0x04,0x08}}, {'%', {0x19,0x1A,0x02,0x04,0x08,0x0B,0x13}},
        {'!', {0x04,0x04,0x04,0x04,0x04,0x00,0x04}}, {'?', {0x0E,0x11,0x02,0x04,0x04,0x00,0x04}},
        {'+', {0x00,0x04,0x04,0x1F,0x04,0x04,0x00}}, {'&', {0x0C,0x12,0x14,0x08,0x15,0x12,0x0D}},
        {'#', {0x0A,0x1F,0x0A,0x0A,0x1F,0x0A,0x00}},
    };
    auto it = F.find(c);
    return (it != F.end()) ? it->second.data() : F.at(' ').data();
}

static void draw_text_2d(float x, float y, float scale, const std::string& s, float r, float g, float b, float a = 0.95f) {
    glColor4f(r, g, b, a);
    glBegin(GL_QUADS);
    float cx = x;
    for (char ch : s) {
        const uint8_t* rows = glyph_5x7(ch);
        for (int ry = 0; ry < 7; ++ry) {
            uint8_t bits = rows[ry];
            for (int rx = 0; rx < 5; ++rx) {
                if (bits & (1 << (4 - rx))) {
                    float px = cx + rx * scale, py = y + ry * scale;
                    glVertex2f(px, py); glVertex2f(px + scale, py);
                    glVertex2f(px + scale, py + scale); glVertex2f(px, py + scale);
                }
            }
        }
        cx += 6.0f * scale;
    }
    glEnd();
}

static void draw_rect_2d(float x, float y, float w, float h, float r, float g, float b, float a) {
    glColor4f(r, g, b, a);
    glBegin(GL_QUADS);
    glVertex2f(x, y); glVertex2f(x + w, y); glVertex2f(x + w, y + h); glVertex2f(x, y + h);
    glEnd();
}

static void draw_rect_border_2d(float x, float y, float w, float h, float r, float g, float b, float a) {
    glColor4f(r, g, b, a);
    glLineWidth(1.5f);
    glBegin(GL_LINE_LOOP);
    glVertex2f(x, y); glVertex2f(x + w, y); glVertex2f(x + w, y + h); glVertex2f(x, y + h);
    glEnd();
}

struct GeoMesh { std::vector<Vec3> unit_dirs; std::vector<std::array<int, 3>> tris; };
static GeoMesh build_icosphere(int subdiv) {
    GeoMesh m;
    const float t = (1.0f + std::sqrt(5.0f)) * 0.5f;
    std::vector<Vec3> v = {
        {-1, t, 0}, { 1, t, 0}, {-1,-t, 0}, { 1,-t, 0},
        { 0,-1, t}, { 0, 1, t}, { 0,-1,-t}, { 0, 1,-t},
        { t, 0,-1}, { t, 0, 1}, {-t, 0,-1}, {-t, 0, 1},
    };
    for (auto& p : v) p = norm3(p);
    std::vector<std::array<int, 3>> tris = {
        {0,11,5},{0,5,1},{0,1,7},{0,7,10},{0,10,11},
        {1,5,9},{5,11,4},{11,10,2},{10,7,6},{7,1,8},
        {3,9,4},{3,4,2},{3,2,6},{3,6,8},{3,8,9},
        {4,9,5},{2,4,11},{6,2,10},{8,6,7},{9,8,1},
    };
    for (int s = 0; s < subdiv; ++s) {
        std::map<std::pair<int, int>, int> mid_cache;
        auto get_mid = [&](int a, int b) {
            auto key = std::make_pair(std::min(a, b), std::max(a, b));
            auto it = mid_cache.find(key);
            if (it != mid_cache.end()) return it->second;
            int idx = static_cast<int>(v.size());
            v.push_back(norm3((v[a] + v[b]) * 0.5f));
            mid_cache[key] = idx;
            return idx;
        };
        std::vector<std::array<int, 3>> nt;
        nt.reserve(tris.size() * 4);
        for (const auto& tr : tris) {
            int ab = get_mid(tr[0], tr[1]), bc = get_mid(tr[1], tr[2]), ca = get_mid(tr[2], tr[0]);
            nt.push_back({tr[0], ab, ca}); nt.push_back({tr[1], bc, ab});
            nt.push_back({tr[2], ca, bc}); nt.push_back({ab, bc, ca});
        }
        tris = std::move(nt);
    }
    m.unit_dirs = std::move(v); m.tris = std::move(tris);
    return m;
}

struct CategoryManifold {
    std::string name;
    Vec3 center;
    float radius = 0.20f;
    float cr = 1, cg = 0.4f, cb = 0.4f;
    uint32_t obj_count = 0;
    std::vector<Vec3> manifold_verts;
    std::vector<Vec3> manifold_norms;
};

struct RankedBasin {
    uint32_t obj_idx = 0;
    uint32_t colliding_words = 0;
    float    score = 0.0f;
    float    pct = 0.0f;
};

struct GpuUniverse {
    std::vector<CategoryManifold> categories;
    std::vector<UniverseObjRec>   objects;
    std::vector<std::string>      obj_appearances;
    std::string                   text_blob;
    GeoMesh ico = build_icosphere(2);

    GLuint vbo_obj_pos = 0, vbo_obj_col_lit = 0, vbo_obj_col_cat = 0, vbo_obj_col_nrm = 0;

    GLuint ssbo_cats         = 0; // 0
    GLuint ssbo_sponge       = 0; // 1
    GLuint ssbo_htable       = 0; // 2
    GLuint ssbo_outer        = 0; // 3
    GLuint ssbo_rays         = 0; // 4
    GLuint ssbo_stats        = 0; // 5
    GLuint ssbo_objs         = 0; // 6
    GLuint ssbo_app_toks     = 0; // 7
    GLuint ssbo_fluid_a      = 0; // 8 or 9 (ping-pong)
    GLuint ssbo_fluid_b      = 0; // 9 or 8 (ping-pong)
    GLuint ssbo_fluid_outsum = 0; // 10
    GLuint ssbo_basins       = 0; // 11
    GLuint ssbo_qwords       = 0; // 12
    GLuint ssbo_fstats       = 0; // 13

    GLuint empty_vao         = 0;

    GLuint cs_init_sponge    = 0;
    GLuint cs_init_outer     = 0;
    GLuint cs_migrate_tokens = 0;
    GLuint cs_repulse_tokens = 0;
    GLuint cs_emit_carve     = 0;
    GLuint cs_carve_sponge   = 0;
    GLuint cs_resolve_query  = 0;
    GLuint cs_clear_fluid    = 0;
    GLuint cs_inject_fluid   = 0;
    GLuint cs_fluid_outsum   = 0;
    GLuint cs_fluid_step     = 0;
    GLuint cs_collect_basins = 0;

    GLuint prog_sponge       = 0;
    GLuint prog_fluid        = 0;
    GLuint prog_outer        = 0;
    GLuint prog_rays         = 0;

    size_t total_objects     = 0;
    size_t total_obj_pts     = 0;
    size_t total_app_tokens  = 0;
    size_t vram_bytes_total  = 0;

    GpuStats      stats{};
    GpuFluidStats fstats{};
    uint32_t      active_qwords = 0u;
    std::vector<std::string> query_tokens;
    std::vector<GpuQueryWord> h_qwords;
    std::vector<RankedBasin>  top_basins;

    bool init_shaders() {
        cs_init_sponge    = link_compute_program(kInitSpongeCompSrc,    "init_sponge.comp");
        cs_init_outer     = link_compute_program(kInitOuterCompSrc,     "init_outer.comp");
        cs_migrate_tokens = link_compute_program(kMigrateTokensCompSrc, "migrate_tokens.comp");
        cs_repulse_tokens = link_compute_program(kRepulseTokensCompSrc, "repulse_tokens.comp");
        cs_emit_carve     = link_compute_program(kEmitCarveRaysCompSrc, "emit_carve_rays.comp");
        cs_carve_sponge   = link_compute_program(kCarveSpongeCompSrc,   "carve_sponge.comp");
        cs_resolve_query  = link_compute_program(kResolveQueryCompSrc,  "resolve_query.comp");
        cs_clear_fluid    = link_compute_program(kClearFluidCompSrc,    "clear_fluid.comp");
        cs_inject_fluid   = link_compute_program(kInjectFluidCompSrc,   "inject_fluid.comp");
        cs_fluid_outsum   = link_compute_program(kFluidOutSumCompSrc,   "fluid_outsum.comp");
        cs_fluid_step     = link_compute_program(kFluidStepCompSrc,     "fluid_step.comp");
        cs_collect_basins = link_compute_program(kCollectBasinsCompSrc, "collect_basins.comp");

        prog_sponge = link_render_program(kSpongeVertSrc, kPointFragSrc, "sponge_render");
        prog_fluid  = link_render_program(kFluidVertSrc,  kPointFragSrc, "fluid_render");
        prog_outer  = link_render_program(kOuterVertSrc,  kPointFragSrc, "outer_render");
        prog_rays   = link_render_program(kRayVertSrc,    kRayFragSrc,   "rays_render");
        p_glGenVertexArrays(1, &empty_vao);
        return cs_init_sponge && cs_init_outer && cs_migrate_tokens && cs_repulse_tokens &&
               cs_emit_carve && cs_carve_sponge && cs_resolve_query && cs_clear_fluid &&
               cs_inject_fluid && cs_fluid_outsum && cs_fluid_step && cs_collect_basins &&
               prog_sponge && prog_fluid && prog_outer && prog_rays;
    }

    void release_all() {
        GLuint bufs[] = {
            vbo_obj_pos, vbo_obj_col_lit, vbo_obj_col_cat, vbo_obj_col_nrm,
            ssbo_cats, ssbo_sponge, ssbo_htable, ssbo_outer, ssbo_rays, ssbo_stats,
            ssbo_objs, ssbo_app_toks, ssbo_fluid_a, ssbo_fluid_b, ssbo_fluid_outsum,
            ssbo_basins, ssbo_qwords, ssbo_fstats
        };
        for (GLuint b : bufs) if (b) p_glDeleteBuffers(1, &b);
        GLuint progs[] = {
            cs_init_sponge, cs_init_outer, cs_migrate_tokens, cs_repulse_tokens,
            cs_emit_carve, cs_carve_sponge, cs_resolve_query, cs_clear_fluid,
            cs_inject_fluid, cs_fluid_outsum, cs_fluid_step, cs_collect_basins,
            prog_sponge, prog_fluid, prog_outer, prog_rays
        };
        for (GLuint pr : progs) if (pr) p_glDeleteProgram(pr);
        if (empty_vao) { p_glDeleteVertexArrays(1, &empty_vao); empty_vao = 0; }
    }

    void bind_all_ssbos() const {
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0,  ssbo_cats);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1,  ssbo_sponge);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2,  ssbo_htable);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3,  ssbo_outer);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4,  ssbo_rays);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5,  ssbo_stats);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6,  ssbo_objs);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7,  ssbo_app_toks);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8,  ssbo_fluid_a);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9,  ssbo_fluid_b);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, ssbo_fluid_outsum);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 11, ssbo_basins);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 12, ssbo_qwords);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 13, ssbo_fstats);
    }

    void read_stats() {
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_stats);
        p_glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GpuStats), &stats);
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    }

    void read_fluid_stats_and_basins() {
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_fstats);
        p_glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GpuFluidStats), &fstats);
        std::vector<GpuObjectBasin> hb(total_objects);
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_basins);
        p_glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, hb.size() * sizeof(GpuObjectBasin), hb.data());
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        std::sort(hb.begin(), hb.end(), [](const GpuObjectBasin& a, const GpuObjectBasin& b) {
            if (a.colliding_words != b.colliding_words) return a.colliding_words > b.colliding_words;
            return a.score > b.score;
        });

        top_basins.clear();
        float sum_top = 0.0f;
        size_t keep = std::min<size_t>(5, hb.size());
        for (size_t i = 0; i < keep; ++i) {
            if (hb[i].total_mass <= 1e-6f) break;
            sum_top += hb[i].score;
            top_basins.push_back({hb[i].obj_idx, hb[i].colliding_words, hb[i].score, 0.0f});
        }
        for (auto& rb : top_basins) rb.pct = (sum_top > 1e-9f) ? (100.0f * rb.score / sum_top) : 0.0f;
    }

    void gpu_clear_fluid() {
        GpuFluidStats zf{};
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_fstats);
        p_glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GpuFluidStats), &zf);
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        bind_all_ssbos();
        p_glUseProgram(cs_clear_fluid);
        p_glUniform1ui(p_glGetUniformLocation(cs_clear_fluid, "uTotalVox"), kSpongeTotalVox);
        p_glUniform1ui(p_glGetUniformLocation(cs_clear_fluid, "uNumObjs"),  static_cast<uint32_t>(total_objects));
        p_glDispatchCompute((kSpongeTotalVox + 127u) / 128u, 1u, 1u);
        p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        p_glUseProgram(0);
        fstats = zf;
        top_basins.clear();
    }

    void gpu_reset_sponge_and_outer() {
        GpuStats zero{};
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_stats);
        p_glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GpuStats), &zero);
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        bind_all_ssbos();
        p_glUseProgram(cs_init_sponge);
        p_glUniform1ui(p_glGetUniformLocation(cs_init_sponge, "uGrid"), kSpongeGrid);
        p_glUniform1ui(p_glGetUniformLocation(cs_init_sponge, "uNumCats"), static_cast<uint32_t>(categories.size()));
        p_glDispatchCompute(kSpongeGrid / 8u, kSpongeGrid / 8u, kSpongeGrid / 8u);

        p_glUseProgram(cs_init_outer);
        p_glUniform1ui(p_glGetUniformLocation(cs_init_outer, "uTokenCap"), kOuterTokenCap);
        p_glUniform1ui(p_glGetUniformLocation(cs_init_outer, "uHashCap"),  kHashTableSize);
        p_glUniform1f(p_glGetUniformLocation(cs_init_outer,  "uOuterR"),   kOuterSphereR);
        uint32_t n_outer = std::max(kOuterTokenCap, kHashTableSize);
        p_glDispatchCompute((n_outer + 127u) / 128u, 1u, 1u);

        p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        p_glUseProgram(0);
        read_stats();
        active_qwords = 0u;
        query_tokens.clear();
        gpu_clear_fluid();
    }

    // Stage 1: Sequentially spawn & migrate outer-sphere tokens toward object centroids on GPU!
    void gpu_migrate_object(uint32_t obj_idx) {
        if (obj_idx >= total_objects) return;
        bind_all_ssbos();
        p_glUseProgram(cs_migrate_tokens);
        p_glUniform1ui(p_glGetUniformLocation(cs_migrate_tokens, "uObjIdx"),   obj_idx);
        p_glUniform1ui(p_glGetUniformLocation(cs_migrate_tokens, "uTokenCap"), kOuterTokenCap);
        p_glUniform1ui(p_glGetUniformLocation(cs_migrate_tokens, "uHashMask"), kHashTableSize - 1u);
        p_glUniform1ui(p_glGetUniformLocation(cs_migrate_tokens, "uMaxRays"),  kMaxActiveRays);
        p_glUniform1f(p_glGetUniformLocation(cs_migrate_tokens,  "uOuterR"),   kOuterSphereR);
        p_glDispatchCompute(1u, 1u, 1u);
        p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        p_glUseProgram(0);
        read_stats();
    }

    // Stage 2: Parallel GPU surface repulsion settle (< 2 ms for all 1,020 tokens!)
    void gpu_repulse_outer_tokens(int iters = 16) {
        bind_all_ssbos();
        p_glUseProgram(cs_repulse_tokens);
        p_glUniform1f(p_glGetUniformLocation(cs_repulse_tokens, "uOuterR"), kOuterSphereR);
        uint32_t groups = (kOuterTokenCap + 127u) / 128u;
        for (int it = 0; it < iters; ++it) {
            p_glDispatchCompute(groups, 1u, 1u);
            p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        }
        p_glUseProgram(0);
    }

    // Stage 3: Emit locked direct rays from settled ports & bore R_bar-weighted tunnels on GPU!
    void gpu_carve_object(uint32_t obj_idx, float base_tunnel_rad = 0.023f) {
        if (obj_idx >= total_objects) return;
        bind_all_ssbos();

        p_glUseProgram(cs_emit_carve);
        p_glUniform1ui(p_glGetUniformLocation(cs_emit_carve, "uObjIdx"),   obj_idx);
        p_glUniform1ui(p_glGetUniformLocation(cs_emit_carve, "uTokenCap"), kOuterTokenCap);
        p_glUniform1ui(p_glGetUniformLocation(cs_emit_carve, "uHashMask"), kHashTableSize - 1u);
        p_glUniform1ui(p_glGetUniformLocation(cs_emit_carve, "uMaxRays"),  kMaxActiveRays);
        p_glDispatchCompute(1u, 1u, 1u);
        p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        p_glUseProgram(cs_carve_sponge);
        p_glUniform1ui(p_glGetUniformLocation(cs_carve_sponge, "uGrid"),          kSpongeGrid);
        p_glUniform1ui(p_glGetUniformLocation(cs_carve_sponge, "uObjIdx"),        obj_idx);
        p_glUniform1f(p_glGetUniformLocation(cs_carve_sponge,  "uBaseTunnelRad"), base_tunnel_rad);
        p_glDispatchCompute(kSpongeGrid / 8u, kSpongeGrid / 8u, kSpongeGrid / 8u);
        p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

        p_glUseProgram(0);
        read_stats();
    }

    // Start Option A Pure 3D GPU Fluid Query!
    void gpu_start_fluid_query(const std::string& q_text) {
        gpu_clear_fluid();
        query_tokens.clear();
        std::vector<GpuQueryWord> qw(kMaxQueryWords);

        // Parse unique query tokens (up to 6 words)
        size_t i = 0, n = q_text.size();
        while (i < n && query_tokens.size() < kMaxQueryWords) {
            while (i < n && !std::isalnum(static_cast<unsigned char>(q_text[i]))) ++i;
            if (i >= n) break;
            size_t s = i;
            while (i < n && (std::isalnum(static_cast<unsigned char>(q_text[i])) ||
                             (q_text[i] == '\'' && i + 1 < n && std::isalpha(static_cast<unsigned char>(q_text[i + 1]))))) ++i;
            std::string w = q_text.substr(s, i - s);
            for (char& ch : w) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (std::find(query_tokens.begin(), query_tokens.end(), w) == query_tokens.end()) {
                uint64_t h = fnv1a_64(w);
                size_t k = query_tokens.size();
                qw[k].hash_lo = static_cast<uint32_t>(h & 0xFFFFFFFFULL);
                qw[k].hash_hi = static_cast<uint32_t>(h >> 32);
                query_tokens.push_back(w);
            }
        }
        active_qwords = static_cast<uint32_t>(query_tokens.size());
        if (active_qwords == 0u) return;

        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_qwords);
        p_glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, qw.size() * sizeof(GpuQueryWord), qw.data());
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        bind_all_ssbos();
        p_glUseProgram(cs_resolve_query);
        p_glUniform1ui(p_glGetUniformLocation(cs_resolve_query, "uNumQWords"), active_qwords);
        p_glUniform1ui(p_glGetUniformLocation(cs_resolve_query, "uHashMask"),  kHashTableSize - 1u);
        p_glUniform1ui(p_glGetUniformLocation(cs_resolve_query, "uTotalObjs"), static_cast<uint32_t>(total_objects));
        p_glDispatchCompute(1u, 1u, 1u);
        p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

        // Initial fluid burst injection at every found outer-sphere port
        p_glUseProgram(cs_inject_fluid);
        p_glUniform1ui(p_glGetUniformLocation(cs_inject_fluid, "uGrid"),        kSpongeGrid);
        p_glUniform1ui(p_glGetUniformLocation(cs_inject_fluid, "uNumQWords"),   active_qwords);
        p_glUniform1f(p_glGetUniformLocation(cs_inject_fluid,  "uInjectScale"), 1.0f);
        p_glDispatchCompute(kSpongeGrid / 8u, kSpongeGrid / 8u, kSpongeGrid / 8u);
        p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        p_glUseProgram(0);

        h_qwords.resize(kMaxQueryWords);
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_qwords);
        p_glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, h_qwords.size() * sizeof(GpuQueryWord), h_qwords.data());
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        read_fluid_stats_and_basins();
    }

    // Advance Option A Pure 3D Voxel Fluid Diffusion + Momentum by 1 GPU step!
    void gpu_step_fluid(bool keep_pouring) {
        if (active_qwords == 0u || fstats.found_words == 0u) return;

        // Zero per-step active/collision voxel counters while keeping found_words/qrays/steps
        uint32_t z2[2] = {0u, 0u};
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_fstats);
        p_glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(z2), z2);
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        bind_all_ssbos();

        // Continuous gentle trickle pouring during early steps so fluid streams visibly flow!
        if (keep_pouring) {
            p_glUseProgram(cs_inject_fluid);
            p_glUniform1ui(p_glGetUniformLocation(cs_inject_fluid, "uGrid"),        kSpongeGrid);
            p_glUniform1ui(p_glGetUniformLocation(cs_inject_fluid, "uNumQWords"),   active_qwords);
            p_glUniform1f(p_glGetUniformLocation(cs_inject_fluid,  "uInjectScale"), 0.28f);
            p_glDispatchCompute(kSpongeGrid / 8u, kSpongeGrid / 8u, kSpongeGrid / 8u);
            p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        }

        // Pass 1: exact outgoing conductance sums (mass conservation)
        p_glUseProgram(cs_fluid_outsum);
        p_glUniform1ui(p_glGetUniformLocation(cs_fluid_outsum, "uGrid"),      kSpongeGrid);
        p_glUniform1ui(p_glGetUniformLocation(cs_fluid_outsum, "uNumQWords"), active_qwords);
        p_glDispatchCompute(kSpongeGrid / 8u, kSpongeGrid / 8u, kSpongeGrid / 8u);
        p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // Pass 2: 18-neighbor conserved gather + momentum advection (fluid_a -> fluid_b)
        p_glUseProgram(cs_fluid_step);
        p_glUniform1ui(p_glGetUniformLocation(cs_fluid_step, "uGrid"),      kSpongeGrid);
        p_glUniform1ui(p_glGetUniformLocation(cs_fluid_step, "uNumQWords"), active_qwords);
        p_glDispatchCompute(kSpongeGrid / 8u, kSpongeGrid / 8u, kSpongeGrid / 8u);
        p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // Swap ping-pong buffers so ssbo_fluid_a is always the newest fluid state
        std::swap(ssbo_fluid_a, ssbo_fluid_b);
        bind_all_ssbos();

        // Pass 3: Collect arriving fluid into all 365 individual 3D object basins!
        p_glUseProgram(cs_collect_basins);
        p_glUniform1ui(p_glGetUniformLocation(cs_collect_basins, "uGrid"),      kSpongeGrid);
        p_glUniform1ui(p_glGetUniformLocation(cs_collect_basins, "uNumObjs"),   static_cast<uint32_t>(total_objects));
        p_glUniform1ui(p_glGetUniformLocation(cs_collect_basins, "uNumQWords"), active_qwords);
        p_glDispatchCompute((static_cast<uint32_t>(total_objects) + 63u) / 64u, 1u, 1u);
        p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

        p_glUseProgram(0);
        uint32_t next_step = fstats.fluid_steps + 1u;
        read_fluid_stats_and_basins();
        fstats.fluid_steps = next_step;
    }

    bool load_binary_and_pin_to_vram(const std::string& bin_path) {
        using clk = std::chrono::steady_clock;
        auto t0 = clk::now();
        categories.clear(); objects.clear(); obj_appearances.clear(); text_blob.clear();
        total_objects = total_obj_pts = total_app_tokens = 0;

        FILE* fp = std::fopen(bin_path.c_str(), "rb");
        if (!fp) { std::cerr << "[ERROR] Cannot open: " << bin_path << "\n"; return false; }
        UniverseBinHeader hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
            std::memcmp(hdr.magic, kUniverseMagic, 4) != 0 ||
            hdr.version != kUniverseVersion) { std::fclose(fp); return false; }

        std::vector<UniverseCatRec> crecs(hdr.num_categories);
        objects.resize(hdr.num_objects);
        text_blob.resize(hdr.text_blob_bytes);
        std::vector<PackedPoint> packed(hdr.num_points);

        bool ok = (std::fread(crecs.data(), sizeof(UniverseCatRec), crecs.size(), fp) == crecs.size())
               && (std::fread(objects.data(), sizeof(UniverseObjRec), objects.size(), fp) == objects.size())
               && (hdr.text_blob_bytes == 0 || std::fread(text_blob.data(), 1, text_blob.size(), fp) == text_blob.size())
               && (std::fread(packed.data(), sizeof(PackedPoint), packed.size(), fp) == packed.size());
        std::fclose(fp);
        if (!ok) return false;

        total_objects = hdr.num_objects;
        total_obj_pts = hdr.num_points;

        std::vector<GpuPos>   stage_pos(hdr.num_points);
        std::vector<GpuRGBA8> stage_lit(hdr.num_points), stage_cat(hdr.num_points), stage_nrm(hdr.num_points);
        const float inv_q15 = 1.0f / 32767.0f, inv_sn8 = 1.0f / 127.0f;
        const float lx = 0.52f, ly = 0.72f, lz = 0.46f;

        categories.resize(hdr.num_categories);
        std::vector<GpuCatData> gpu_cats(hdr.num_categories);
        for (uint32_t ci = 0; ci < hdr.num_categories; ++ci) {
            const auto& cr = crecs[ci];
            auto& cm = categories[ci];
            cm.name = cr.name; cm.center = {cr.cx, cr.cy, cr.cz}; cm.radius = cr.radius;
            cm.cr = cr.cr; cm.cg = cr.cg; cm.cb = cr.cb; cm.obj_count = cr.obj_count;
            gpu_cats[ci] = {cr.cx, cr.cy, cr.cz, cr.radius, cr.cr, cr.cg, cr.cb, 0.0f};

            std::vector<Vec3> cat_pts_rel;
            cat_pts_rel.reserve(cr.pt_count / 128 + 16);
            float avg_obj_r = (cr.obj_count > 0) ? objects[cr.obj_offset].radius : 0.04f;
            for (uint64_t pi = cr.pt_offset; pi < cr.pt_offset + cr.pt_count; ++pi) {
                const auto& p = packed[pi];
                float x = p.qx * inv_q15, y = p.qy * inv_q15, z = p.qz * inv_q15;
                stage_pos[pi] = {x, y, z};
                float nx = p.nx * inv_sn8, ny = p.ny * inv_sn8, nz = p.nz * inv_sn8;
                float shade = 0.56f + 0.54f * std::max(0.0f, nx * lx + ny * ly + nz * lz);
                float rr = p.r / 255.0f, gg = p.g / 255.0f, bb = p.b / 255.0f;
                stage_lit[pi] = {to_u8(rr * shade), to_u8(gg * shade), to_u8(bb * shade), 255};
                float lum = 0.35f + 0.65f * (0.299f * rr + 0.587f * gg + 0.114f * bb);
                stage_cat[pi] = {to_u8(cm.cr * lum * 1.15f), to_u8(cm.cg * lum * 1.15f), to_u8(cm.cb * lum * 1.15f), 255};
                stage_nrm[pi] = {to_u8(0.5f + 0.5f * nx), to_u8(0.5f + 0.5f * ny), to_u8(0.5f + 0.5f * nz), 255};
                if ((pi & 127u) == 0u) cat_pts_rel.push_back({x - cm.center.x, y - cm.center.y, z - cm.center.z});
            }

            cm.manifold_verts.resize(ico.unit_dirs.size());
            cm.manifold_norms.resize(ico.unit_dirs.size());
            std::vector<float> rads(ico.unit_dirs.size(), cm.radius * 0.72f);
            for (size_t vi = 0; vi < ico.unit_dirs.size(); ++vi) {
                Vec3 dir = ico.unit_dirs[vi];
                float max_proj = cm.radius * 0.58f;
                for (const auto& rp : cat_pts_rel) {
                    float pr = dot3(rp, dir);
                    if (pr > 0.0f) {
                        float rlen = len3(rp), align = pr / std::max(1e-5f, rlen);
                        if (align > 0.68f) max_proj = std::max(max_proj, rlen * (0.55f + 0.45f * align));
                    }
                }
                rads[vi] = std::min(cm.radius * 0.99f, max_proj + std::max(0.012f, avg_obj_r * 0.35f));
            }
            std::vector<std::vector<int>> adj(ico.unit_dirs.size());
            for (const auto& tr : ico.tris) {
                adj[tr[0]].push_back(tr[1]); adj[tr[0]].push_back(tr[2]);
                adj[tr[1]].push_back(tr[0]); adj[tr[1]].push_back(tr[2]);
                adj[tr[2]].push_back(tr[0]); adj[tr[2]].push_back(tr[1]);
            }
            for (int pass = 0; pass < 2; ++pass) {
                auto nr = rads;
                for (size_t vi = 0; vi < rads.size(); ++vi) {
                    float sum = rads[vi] * 2.0f;
                    for (int nb : adj[vi]) sum += rads[nb];
                    nr[vi] = std::max(rads[vi] * 0.96f, sum / (2.0f + adj[vi].size()));
                }
                rads = std::move(nr);
            }
            for (size_t vi = 0; vi < ico.unit_dirs.size(); ++vi) {
                cm.manifold_verts[vi] = cm.center + ico.unit_dirs[vi] * rads[vi];
                cm.manifold_norms[vi] = ico.unit_dirs[vi];
            }
        }
        packed.clear(); packed.shrink_to_fit();

        std::vector<GpuObjData>  gpu_objs(hdr.num_objects);
        std::vector<GpuAppToken> gpu_toks;
        gpu_toks.reserve(20000);
        obj_appearances.resize(hdr.num_objects);
        for (uint32_t oi = 0; oi < hdr.num_objects; ++oi) {
            const auto& ob = objects[oi];
            std::string app;
            if (ob.appearance_len > 0 && ob.appearance_off + ob.appearance_len <= text_blob.size())
                app = text_blob.substr(ob.appearance_off, ob.appearance_len);
            obj_appearances[oi] = app;
            uint32_t tok_off = static_cast<uint32_t>(gpu_toks.size());
            size_t i = 0, n = app.size();
            while (i < n) {
                unsigned char c = static_cast<unsigned char>(app[i]);
                if (std::isspace(c)) { ++i; continue; }
                if (std::isalnum(c)) {
                    size_t s = i;
                    while (i < n && (std::isalnum(static_cast<unsigned char>(app[i])) ||
                                     (app[i] == '\'' && i + 1 < n && std::isalpha(static_cast<unsigned char>(app[i + 1]))))) ++i;
                    std::string w = app.substr(s, i - s);
                    for (char& ch : w) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                    uint64_t h = fnv1a_64(w);
                    gpu_toks.push_back({static_cast<uint32_t>(h & 0xFFFFFFFFULL), static_cast<uint32_t>(h >> 32), 0u, 0u});
                } else {
                    std::string sym(1, app[i++]);
                    uint64_t h = fnv1a_64(sym);
                    gpu_toks.push_back({static_cast<uint32_t>(h & 0xFFFFFFFFULL), static_cast<uint32_t>(h >> 32), 1u, 0u});
                }
            }
            gpu_objs[oi] = {ob.cx, ob.cy, ob.cz, ob.radius, ob.cat_idx, tok_off,
                            static_cast<uint32_t>(gpu_toks.size()) - tok_off, 0u};
        }
        total_app_tokens = gpu_toks.size();

        auto upload_buf = [&](GLenum target, GLuint& handle, const void* data, size_t bytes, GLenum usage) {
            p_glGenBuffers(1, &handle);
            p_glBindBuffer(target, handle);
            p_glBufferData(target, static_cast<GLsizeiptr>(bytes), data, usage);
            vram_bytes_total += bytes;
        };

        upload_buf(GL_ARRAY_BUFFER, vbo_obj_pos,     stage_pos.data(), stage_pos.size() * sizeof(GpuPos),   GL_STATIC_DRAW);
        upload_buf(GL_ARRAY_BUFFER, vbo_obj_col_lit, stage_lit.data(), stage_lit.size() * sizeof(GpuRGBA8), GL_STATIC_DRAW);
        upload_buf(GL_ARRAY_BUFFER, vbo_obj_col_cat, stage_cat.data(), stage_cat.size() * sizeof(GpuRGBA8), GL_STATIC_DRAW);
        upload_buf(GL_ARRAY_BUFFER, vbo_obj_col_nrm, stage_nrm.data(), stage_nrm.size() * sizeof(GpuRGBA8), GL_STATIC_DRAW);
        p_glBindBuffer(GL_ARRAY_BUFFER, 0);
        stage_pos.clear(); stage_lit.clear(); stage_cat.clear(); stage_nrm.clear();

        upload_buf(GL_SHADER_STORAGE_BUFFER, ssbo_cats,         gpu_cats.data(), gpu_cats.size() * sizeof(GpuCatData), GL_STATIC_DRAW);
        upload_buf(GL_SHADER_STORAGE_BUFFER, ssbo_sponge,       nullptr,         static_cast<size_t>(kSpongeTotalVox) * sizeof(GpuSpongeVoxel), GL_DYNAMIC_DRAW);
        upload_buf(GL_SHADER_STORAGE_BUFFER, ssbo_htable,       nullptr,         static_cast<size_t>(kHashTableSize) * sizeof(GpuHashSlot), GL_DYNAMIC_DRAW);
        upload_buf(GL_SHADER_STORAGE_BUFFER, ssbo_outer,        nullptr,         static_cast<size_t>(kOuterTokenCap) * sizeof(GpuOuterToken), GL_DYNAMIC_DRAW);
        upload_buf(GL_SHADER_STORAGE_BUFFER, ssbo_rays,         nullptr,         static_cast<size_t>(kMaxActiveRays) * sizeof(GpuCarveRay), GL_DYNAMIC_DRAW);
        upload_buf(GL_SHADER_STORAGE_BUFFER, ssbo_stats,        nullptr,         sizeof(GpuStats), GL_DYNAMIC_DRAW);
        upload_buf(GL_SHADER_STORAGE_BUFFER, ssbo_objs,         gpu_objs.data(), gpu_objs.size() * sizeof(GpuObjData), GL_STATIC_DRAW);
        upload_buf(GL_SHADER_STORAGE_BUFFER, ssbo_app_toks,     gpu_toks.data(), gpu_toks.size() * sizeof(GpuAppToken), GL_STATIC_DRAW);
        upload_buf(GL_SHADER_STORAGE_BUFFER, ssbo_fluid_a,      nullptr,         static_cast<size_t>(kSpongeTotalVox) * sizeof(GpuFluidCell), GL_DYNAMIC_DRAW);
        upload_buf(GL_SHADER_STORAGE_BUFFER, ssbo_fluid_b,      nullptr,         static_cast<size_t>(kSpongeTotalVox) * sizeof(GpuFluidCell), GL_DYNAMIC_DRAW);
        upload_buf(GL_SHADER_STORAGE_BUFFER, ssbo_fluid_outsum, nullptr,         static_cast<size_t>(kSpongeTotalVox) * kMaxQueryWords * sizeof(float), GL_DYNAMIC_DRAW);
        upload_buf(GL_SHADER_STORAGE_BUFFER, ssbo_basins,       nullptr,         hdr.num_objects * sizeof(GpuObjectBasin), GL_DYNAMIC_DRAW);
        upload_buf(GL_SHADER_STORAGE_BUFFER, ssbo_qwords,       nullptr,         kMaxQueryWords * sizeof(GpuQueryWord), GL_DYNAMIC_DRAW);
        upload_buf(GL_SHADER_STORAGE_BUFFER, ssbo_fstats,       nullptr,         sizeof(GpuFluidStats), GL_DYNAMIC_DRAW);
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        gpu_reset_sponge_and_outer();

        double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        std::printf("[GPU-VRAM] Loaded '%s' -> %zu objs (%zu pts) | %u solid sponge voxels | Total VRAM: %.1f MB in %.0f ms\n",
            bin_path.c_str(), total_objects, total_obj_pts, stats.solid_voxels, vram_bytes_total / (1024.0 * 1024.0), ms);
        std::cout << std::flush;
        return total_objects > 0;
    }
};

static void draw_wire_sphere(float R, float cr, float cg, float cb, float alpha_eq, float alpha_other) {
    glLineWidth(1.0f);
    const int segs = 72; const float pi = 3.14159265f;
    for (int k = -2; k <= 2; ++k) {
        float lat = (k * 30.0f) * pi / 180.0f;
        float cy = R * std::sin(lat), rad = R * std::cos(lat);
        glColor4f(cr, cg, cb, (k == 0) ? alpha_eq : alpha_other);
        glBegin(GL_LINE_LOOP);
        for (int i = 0; i < segs; ++i) { float a = (2.0f * pi * i) / segs; glVertex3f(rad * std::cos(a), cy, rad * std::sin(a)); }
        glEnd();
    }
    for (int m = 0; m < 6; ++m) {
        float lon = (m * 30.0f) * pi / 180.0f;
        float ca = std::cos(lon), sa = std::sin(lon);
        glColor4f(cr, cg, cb, (m == 0 || m == 3) ? alpha_eq * 0.72f : alpha_other);
        glBegin(GL_LINE_LOOP);
        for (int i = 0; i < segs; ++i) { float a = (2.0f * pi * i) / segs; float cx = R * std::cos(a), cy = R * std::sin(a); glVertex3f(cx * ca, cy, cx * sa); }
        glEnd();
    }
}

static void save_ppm(const std::string& out_path, int w, int h) {
    std::vector<uint8_t> buf(static_cast<size_t>(w) * h * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, buf.data());
    FILE* fp = std::fopen(out_path.c_str(), "wb");
    if (!fp) return;
    std::fprintf(fp, "P6\n%d %d\n255\n", w, h);
    for (int y = h - 1; y >= 0; --y)
        std::fwrite(&buf[static_cast<size_t>(y) * w * 3], 1, static_cast<size_t>(w) * 3, fp);
    std::fclose(fp);
}

static std::vector<std::string> wrap_text(const std::string& s, size_t max_chars, size_t max_lines) {
    std::vector<std::string> lines;
    size_t i = 0;
    while (i < s.size() && lines.size() < max_lines) {
        while (i < s.size() && s[i] == ' ') ++i;
        if (i >= s.size()) break;
        if (s.size() - i <= max_chars) { lines.push_back(s.substr(i)); break; }
        size_t cut = i + max_chars;
        size_t sp = s.rfind(' ', cut);
        if (sp != std::string::npos && sp > i + max_chars / 3) cut = sp;
        lines.push_back(s.substr(i, cut - i));
        i = cut;
    }
    if (i < s.size() && !lines.empty()) {
        if (lines.back().size() > 3) lines.back().resize(lines.back().size() - 3);
        lines.back() += "...";
    }
    return lines;
}

int main(int argc, char** argv) {
    std::string bin_path = "data/gllm_universe_v1.bin";
    int sponge_mode = 0;
    std::string screenshot_path;
    std::string cli_query;
    int carve_steps_before_shot = 0;
    int fluid_steps_before_shot = 56;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--bin" || a == "--data") && i + 1 < argc) bin_path = argv[++i];
        else if (a == "--sponge-mode" && i + 1 < argc) sponge_mode = std::clamp(std::atoi(argv[++i]), 0, 3);
        else if (a == "--screenshot" && i + 1 < argc) screenshot_path = argv[++i];
        else if (a == "--carve-steps" && i + 1 < argc) carve_steps_before_shot = std::max(0, std::atoi(argv[++i]));
        else if (a == "--query" && i + 1 < argc) cli_query = argv[++i];
        else if (a == "--fluid-steps" && i + 1 < argc) fluid_steps_before_shot = std::max(1, std::atoi(argv[++i]));
    }

    if (SDL_Init(SDL_INIT_VIDEO) != 0) return 1;
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 1);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, 4);

    int win_w = 1520, win_h = 940;
    SDL_Window* win = SDL_CreateWindow(
        "GLLM 100% GPU Hollowed Sponge + Option A Pure 3D Fluid Dynamics",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, win_w, win_h,
        SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE);
    if (!win) return 1;
    SDL_GLContext ctx = SDL_GL_CreateContext(win);
    SDL_GL_SetSwapInterval(1);

    if (!init_gl_procs()) return 1;
    std::cout << "[GPU] OpenGL Renderer: " << reinterpret_cast<const char*>(glGetString(GL_RENDERER))
              << " | GL Version: " << reinterpret_cast<const char*>(glGetString(GL_VERSION)) << "\n" << std::flush;

    GpuUniverse univ;
    if (!univ.init_shaders()) return 1;
    if (!univ.load_binary_and_pin_to_vram(bin_path)) return 1;

    enum class CarveState { IDLE, MIGRATING, PAUSED_MIG, BORING, PAUSED_BORE, DONE };
    CarveState carve_state = CarveState::IDLE;
    uint32_t next_obj_idx = 0u;
    uint32_t cur_obj_idx  = 0xFFFFFFFFu;
    int      frames_per_obj = 3, carve_frame_acc = 0;

    // Interactive Option A Fluid Query State
    std::string query_input = cli_query.empty() ? "red apple" : cli_query;
    bool typing_query   = false;
    bool fluid_running  = false;
    int  fluid_steps_left = 0;
    int  selected_basin = 0;
    constexpr int kTotalFluidSteps = 72;

    int  manifold_mode = 0, color_mode = 0;
    bool show_shell = true, show_outer = true, show_rays = true, auto_rotate = true;
    int  focus_cat = -1;
    Vec3 cam_target{0, 0, 0}, dst_target{0, 0, 0};
    float cam_dist = 3.25f, dst_dist = 3.25f;
    float yaw = -24.0f, pitch = 16.0f;

    auto set_focus = [&](int idx) {
        if (idx < 0 || idx >= static_cast<int>(univ.categories.size())) {
            focus_cat = -1; dst_target = {0, 0, 0}; dst_dist = 3.25f;
        } else {
            focus_cat = idx; dst_target = univ.categories[idx].center;
            dst_dist = std::max(0.45f, univ.categories[idx].radius * 3.1f);
        }
    };

    auto finish_migration_and_settle = [&]() {
        if (carve_state == CarveState::IDLE || carve_state == CarveState::MIGRATING || carve_state == CarveState::PAUSED_MIG) {
            while (next_obj_idx < univ.total_objects) {
                cur_obj_idx = next_obj_idx;
                univ.gpu_migrate_object(cur_obj_idx);
                ++next_obj_idx;
            }
            univ.gpu_repulse_outer_tokens(16);
            next_obj_idx = 0u;
            carve_state = CarveState::BORING;
        }
    };

    auto finish_carving_all = [&]() {
        finish_migration_and_settle();
        if (carve_state != CarveState::DONE) {
            while (next_obj_idx < univ.total_objects) {
                cur_obj_idx = next_obj_idx;
                univ.gpu_carve_object(cur_obj_idx);
                ++next_obj_idx;
            }
            carve_state = CarveState::DONE;
        }
    };

    auto fly_to_basin = [&](int bi) {
        if (bi < 0 || bi >= static_cast<int>(univ.top_basins.size())) return;
        selected_basin = bi;
        const auto& ob = univ.objects[univ.top_basins[bi].obj_idx];
        focus_cat  = static_cast<int>(ob.cat_idx);
        dst_target = {ob.cx, ob.cy, ob.cz};
        dst_dist   = std::max(0.15f, ob.radius * 3.3f);
    };

    auto launch_fluid_query = [&](const std::string& q) {
        if (q.empty()) return;
        if (carve_state != CarveState::DONE) finish_carving_all();
        cur_obj_idx = 0xFFFFFFFFu;
        selected_basin = 0;
        univ.gpu_start_fluid_query(q);
        fluid_running = true;
        fluid_steps_left = kTotalFluidSteps;
    };

    // Offline CLI carve / query verification
    if (carve_steps_before_shot > 0) {
        finish_migration_and_settle();
        int steps = std::min<int>(carve_steps_before_shot, static_cast<int>(univ.total_objects));
        for (int s = 0; s < steps; ++s) {
            cur_obj_idx = static_cast<uint32_t>(s);
            univ.gpu_carve_object(cur_obj_idx);
            next_obj_idx = cur_obj_idx + 1u;
        }
        carve_state = (next_obj_idx >= univ.total_objects) ? CarveState::DONE : CarveState::PAUSED_BORE;
    }
    if (!cli_query.empty()) {
        if (carve_state != CarveState::DONE) finish_carving_all();
        std::printf("[2-STAGE GPU] Migrated %u outer tokens + Direct R_bar-weighted Boring -> Hollowed: %u / %u (%.1f%%) | Rays: %u\n",
            univ.stats.allocated_tokens, univ.stats.hollowed_voxels, univ.stats.solid_voxels,
            100.0 * univ.stats.hollowed_voxels / std::max(1u, univ.stats.solid_voxels),
            univ.stats.total_rays_emitted);
        cur_obj_idx = 0xFFFFFFFFu;
        univ.gpu_start_fluid_query(cli_query);
        auto tq0 = std::chrono::steady_clock::now();
        for (int st = 0; st < fluid_steps_before_shot; ++st) {
            univ.gpu_step_fluid(st < 28);
        }
        double qms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq0).count();
        std::printf("[OPTION-A GPU FLUID] Query='%s' | FoundWords=%u/%u | Steps=%d (%.1f ms) | ActiveVox=%u | Collisions(2+)=%u\n",
            cli_query.c_str(), univ.fstats.found_words, univ.active_qwords, fluid_steps_before_shot, qms,
            univ.fstats.active_fluid_vox, univ.fstats.collision_vox);
        for (size_t bi = 0; bi < univ.top_basins.size(); ++bi) {
            const auto& rb = univ.top_basins[bi];
            const auto& ob = univ.objects[rb.obj_idx];
            std::printf("   #%zu %-18s (%s) | Words=%u/%u | Share=%.1f%% | %.90s\n",
                bi + 1, ob.obj_id, univ.categories[ob.cat_idx].name.c_str(),
                rb.colliding_words, univ.fstats.found_words, rb.pct,
                univ.obj_appearances[rb.obj_idx].c_str());
        }
        std::cout << std::flush;
    }

    struct Rect { float x, y, w, h; };
    auto hit = [](const Rect& r, int mx, int my) {
        return mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h;
    };
    Rect btn_start{22.0f, 118.0f, 168.0f, 32.0f};
    Rect btn_reset{200.0f, 118.0f, 168.0f, 32.0f};

    auto trigger_start_toggle = [&]() {
        fluid_running = false;
        if (carve_state == CarveState::IDLE) { next_obj_idx = 0u; carve_state = CarveState::MIGRATING; }
        else if (carve_state == CarveState::MIGRATING) carve_state = CarveState::PAUSED_MIG;
        else if (carve_state == CarveState::PAUSED_MIG) carve_state = CarveState::MIGRATING;
        else if (carve_state == CarveState::BORING) carve_state = CarveState::PAUSED_BORE;
        else if (carve_state == CarveState::PAUSED_BORE) carve_state = CarveState::BORING;
        else if (carve_state == CarveState::DONE) {
            univ.gpu_reset_sponge_and_outer();
            next_obj_idx = 0u; cur_obj_idx = 0xFFFFFFFFu; carve_state = CarveState::MIGRATING;
        }
    };
    auto trigger_reset = [&]() {
        univ.gpu_reset_sponge_and_outer();
        next_obj_idx = 0u; cur_obj_idx = 0xFFFFFFFFu; carve_state = CarveState::IDLE;
        fluid_running = false; fluid_steps_left = 0;
    };

    bool dragging = false;
    int last_mx = 0, last_my = 0, hover_mx = -1, hover_my = -1;

    SDL_StartTextInput();

    bool running = true;
    int frame = 0;
    while (running) {
        // Right-panel fluid query UI rects (recomputed for window width)
        float rx = static_cast<float>(win_w) - 392.0f;
        Rect q_box{rx + 12.0f, 52.0f, 356.0f, 30.0f};
        Rect btn_pour{rx + 12.0f, 90.0f, 174.0f, 30.0f};
        Rect btn_fly{rx + 194.0f, 90.0f, 174.0f, 30.0f};
        Rect pre1{rx + 12.0f, 128.0f, 114.0f, 24.0f};
        Rect pre2{rx + 133.0f, 128.0f, 114.0f, 24.0f};
        Rect pre3{rx + 254.0f, 128.0f, 114.0f, 24.0f};

        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_QUIT) running = false;
            else if (ev.type == SDL_WINDOWEVENT && ev.window.event == SDL_WINDOWEVENT_RESIZED) {
                win_w = ev.window.data1; win_h = ev.window.data2;
            } else if (ev.type == SDL_MOUSEBUTTONDOWN && ev.button.button == SDL_BUTTON_LEFT) {
                int mx = ev.button.x, my = ev.button.y;
                if (hit(q_box, mx, my)) { typing_query = true; }
                else {
                    typing_query = false;
                    if (hit(btn_start, mx, my)) trigger_start_toggle();
                    else if (hit(btn_reset, mx, my)) trigger_reset();
                    else if (hit(btn_pour, mx, my)) launch_fluid_query(query_input);
                    else if (hit(btn_fly, mx, my)) {
                        set_focus(-1); yaw = -24.0f; pitch = 16.0f;
                    }
                    else if (hit(pre1, mx, my)) { query_input = "red apple"; launch_fluid_query(query_input); }
                    else if (hit(pre2, mx, my)) { query_input = "bite apple"; launch_fluid_query(query_input); }
                    else if (hit(pre3, mx, my)) { query_input = "pepsi cup"; launch_fluid_query(query_input); }
                    else {
                        bool clicked_row = false;
                        // Clickable Top-5 Colliding 3D Object Basins -> smooth zoom right into that exact object!
                        for (size_t bi = 0; bi < univ.top_basins.size(); ++bi) {
                            Rect br{rx + 12.0f, 228.0f + static_cast<float>(bi) * 31.0f, 356.0f, 26.0f};
                            if (hit(br, mx, my)) { fly_to_basin(static_cast<int>(bi)); clicked_row = true; break; }
                        }
                        // Also allow clicking any of the 19 category rows on the left panel to fly to that manifold!
                        if (!clicked_row) {
                            for (size_t ci = 0; ci < univ.categories.size(); ++ci) {
                                Rect cr{18.0f, 222.0f + static_cast<float>(ci) * 17.5f, 354.0f, 16.5f};
                                if (hit(cr, mx, my)) { set_focus(static_cast<int>(ci)); clicked_row = true; break; }
                            }
                        }
                        if (!clicked_row) { dragging = true; last_mx = mx; last_my = my; }
                    }
                }
            } else if (ev.type == SDL_MOUSEBUTTONUP && ev.button.button == SDL_BUTTON_LEFT) {
                dragging = false;
            } else if (ev.type == SDL_MOUSEMOTION) {
                hover_mx = ev.motion.x; hover_my = ev.motion.y;
                if (dragging) {
                    yaw   += (ev.motion.x - last_mx) * 0.45f;
                    pitch += (ev.motion.y - last_my) * 0.45f;
                    pitch = std::clamp(pitch, -85.0f, 85.0f);
                    last_mx = ev.motion.x; last_my = ev.motion.y;
                }
            } else if (ev.type == SDL_MOUSEWHEEL) {
                dst_dist = std::clamp(dst_dist * (ev.wheel.y > 0 ? 0.88f : 1.14f), 0.14f, 6.2f);
            } else if (ev.type == SDL_TEXTINPUT && typing_query) {
                for (const char* p = ev.text.text; *p; ++p) {
                    if (std::isprint(static_cast<unsigned char>(*p)) && query_input.size() < 42)
                        query_input.push_back(*p);
                }
            } else if (ev.type == SDL_KEYDOWN) {
                SDL_Keycode k = ev.key.keysym.sym;
                if (typing_query) {
                    if (k == SDLK_ESCAPE) typing_query = false;
                    else if (k == SDLK_BACKSPACE && !query_input.empty()) query_input.pop_back();
                    else if (k == SDLK_RETURN) { typing_query = false; launch_fluid_query(query_input); }
                } else {
                    if (k == SDLK_ESCAPE || k == SDLK_q) running = false;
                    else if (k == SDLK_SLASH) { typing_query = true; query_input.clear(); }
                    else if (k == SDLK_RETURN) trigger_start_toggle();
                    else if (k == SDLK_x) trigger_reset();
                    else if (k == SDLK_p) launch_fluid_query(query_input);
                    else if (k == SDLK_f && !univ.top_basins.empty()) {
                        fly_to_basin(std::clamp(selected_basin, 0, static_cast<int>(univ.top_basins.size()) - 1));
                    }
                    else if (k >= SDLK_1 && k <= SDLK_5 && !univ.top_basins.empty()) {
                        int bi = static_cast<int>(k - SDLK_1);
                        if (bi < static_cast<int>(univ.top_basins.size())) fly_to_basin(bi);
                    }
                    else if (k == SDLK_s) {
                        if (carve_state == CarveState::IDLE || carve_state == CarveState::MIGRATING || carve_state == CarveState::PAUSED_MIG) {
                            carve_state = CarveState::PAUSED_MIG;
                            if (next_obj_idx < univ.total_objects) {
                                cur_obj_idx = next_obj_idx; univ.gpu_migrate_object(cur_obj_idx); ++next_obj_idx;
                                if (next_obj_idx >= univ.total_objects) {
                                    univ.gpu_repulse_outer_tokens(16);
                                    next_obj_idx = 0u; carve_state = CarveState::PAUSED_BORE;
                                }
                            }
                        } else if (carve_state == CarveState::BORING || carve_state == CarveState::PAUSED_BORE) {
                            carve_state = CarveState::PAUSED_BORE;
                            if (next_obj_idx < univ.total_objects) {
                                cur_obj_idx = next_obj_idx; univ.gpu_carve_object(cur_obj_idx); ++next_obj_idx;
                                if (next_obj_idx >= univ.total_objects) carve_state = CarveState::DONE;
                            }
                        }
                    }
                    else if (k == SDLK_LEFTBRACKET)  frames_per_obj = std::min(30, frames_per_obj + 1);
                    else if (k == SDLK_RIGHTBRACKET) frames_per_obj = std::max(1, frames_per_obj - 1);
                    else if (k == SDLK_b) sponge_mode = (sponge_mode + 1) % 4;
                    else if (k == SDLK_m) manifold_mode = (manifold_mode + 1) % 3;
                    else if (k == SDLK_c) color_mode = (color_mode + 1) % 3;
                    else if (k == SDLK_o) show_outer = !show_outer;
                    else if (k == SDLK_t) show_rays = !show_rays;
                    else if (k == SDLK_l) show_shell = !show_shell;
                    else if (k == SDLK_SPACE) auto_rotate = !auto_rotate;
                    else if (k == SDLK_r || k == SDLK_0) { set_focus(-1); yaw = -24.0f; pitch = 16.0f; }
                    else if (k == SDLK_RIGHT) set_focus((focus_cat + 1) % static_cast<int>(univ.categories.size()));
                    else if (k == SDLK_LEFT) {
                        int n = static_cast<int>(univ.categories.size());
                        set_focus((focus_cat <= 0) ? (n - 1) : (focus_cat - 1));
                    }
                }
            }
        }

        // Advance Stage 1 (Live Outer Migration) -> Stage 2 (Parallel GPU Settle) -> Stage 3 (Direct Boring)!
        if (carve_state == CarveState::MIGRATING) {
            // Stream 4 objects/frame during migration so all 365 objects visibly settle in ~1.5s!
            for (int step = 0; step < 4 && next_obj_idx < univ.total_objects; ++step) {
                cur_obj_idx = next_obj_idx;
                univ.gpu_migrate_object(cur_obj_idx);
                ++next_obj_idx;
            }
            if (next_obj_idx >= univ.total_objects) {
                univ.gpu_repulse_outer_tokens(16);
                next_obj_idx = 0u;
                carve_state = CarveState::BORING;
            }
        } else if (carve_state == CarveState::BORING) {
            ++carve_frame_acc;
            if (carve_frame_acc >= frames_per_obj) {
                carve_frame_acc = 0;
                if (next_obj_idx < univ.total_objects) {
                    cur_obj_idx = next_obj_idx;
                    univ.gpu_carve_object(cur_obj_idx);
                    ++next_obj_idx;
                    if (next_obj_idx >= univ.total_objects) carve_state = CarveState::DONE;
                }
            }
        }
        if (fluid_running && fluid_steps_left > 0) {
            bool keep_pour = (fluid_steps_left > kTotalFluidSteps - 28);
            univ.gpu_step_fluid(keep_pour);
            --fluid_steps_left;
            if (fluid_steps_left <= 0) fluid_running = false;
        }

        cam_target = cam_target + (dst_target - cam_target) * 0.12f;
        cam_dist  += (dst_dist - cam_dist) * 0.12f;
        if (auto_rotate && !dragging) yaw += 0.22f;

        glViewport(0, 0, win_w, win_h);
        glClearColor(0.018f, 0.024f, 0.040f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glEnable(GL_DEPTH_TEST);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glEnable(GL_PROGRAM_POINT_SIZE);
        glEnable(GL_POINT_SPRITE);
        glEnable(GL_POINT_SMOOTH);

        glMatrixMode(GL_PROJECTION); glLoadIdentity();
        double aspect = static_cast<double>(win_w) / std::max(1, win_h);
        double top = 0.02 * std::tan(42.0 * 3.1415926535 / 360.0), right = top * aspect;
        glFrustum(-right, right, -top, top, 0.02, 50.0);

        glMatrixMode(GL_MODELVIEW); glLoadIdentity();
        glTranslatef(0.0f, 0.0f, -cam_dist);
        glRotatef(pitch, 1.0f, 0.0f, 0.0f);
        glRotatef(yaw,   0.0f, 1.0f, 0.0f);
        glTranslatef(-cam_target.x, -cam_target.y, -cam_target.z);

        float proj_m[16], mv_m[16], mvp[16];
        glGetFloatv(GL_PROJECTION_MATRIX, proj_m);
        glGetFloatv(GL_MODELVIEW_MATRIX,  mv_m);
        mat4_mul(proj_m, mv_m, mvp);

        if (show_shell) {
            draw_wire_sphere(1.0f, 0.18f, 0.54f, 0.78f, 0.26f, 0.08f);
            if (show_outer) draw_wire_sphere(kOuterSphereR, 0.24f, 0.80f, 0.92f, 0.18f, 0.05f);
        }

        // 1. ALL 5.98M Full-Res Object Points from GPU VRAM VBOs
        GLuint col_vbo = (color_mode == 0) ? univ.vbo_obj_col_lit
                       : (color_mode == 1) ? univ.vbo_obj_col_cat : univ.vbo_obj_col_nrm;
        float obj_pt = std::clamp(1.65f * (3.25f / std::max(0.30f, cam_dist)), 1.4f, 4.0f);
        glPointSize(obj_pt);
        glEnableClientState(GL_VERTEX_ARRAY);
        glEnableClientState(GL_COLOR_ARRAY);
        p_glBindBuffer(GL_ARRAY_BUFFER, univ.vbo_obj_pos);
        glVertexPointer(3, GL_FLOAT, 0, nullptr);
        p_glBindBuffer(GL_ARRAY_BUFFER, col_vbo);
        glColorPointer(4, GL_UNSIGNED_BYTE, 0, nullptr);
        glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(univ.total_obj_pts));
        p_glBindBuffer(GL_ARRAY_BUFFER, 0);
        glDisableClientState(GL_COLOR_ARRAY);
        glDisableClientState(GL_VERTEX_ARRAY);

        univ.bind_all_ssbos();
        p_glBindVertexArray(univ.empty_vao);

        bool has_fluid = (univ.active_qwords > 0u && univ.fstats.active_fluid_vox > 0u);
        float sp_pt = std::clamp(3.8f * (3.25f / std::max(0.45f, cam_dist)), 2.4f, 7.0f);

        // 2. Live GPU 96^3 Hollowed Sponge
        if (sponge_mode < 3) {
            glDepthMask((sponge_mode == 0 && !has_fluid) ? GL_TRUE : GL_FALSE);
            p_glUseProgram(univ.prog_sponge);
            p_glUniformMatrix4fv(p_glGetUniformLocation(univ.prog_sponge, "uMVP"), 1, GL_FALSE, mvp);
            p_glUniform1i(p_glGetUniformLocation(univ.prog_sponge, "uSpongeMode"), sponge_mode);
            p_glUniform1f(p_glGetUniformLocation(univ.prog_sponge, "uBasePtSize"), sp_pt);
            p_glUniform1ui(p_glGetUniformLocation(univ.prog_sponge, "uCurObj"), cur_obj_idx);
            p_glUniform1f(p_glGetUniformLocation(univ.prog_sponge, "uDimFactor"), has_fluid ? 0.42f : 1.0f);
            glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(kSpongeTotalVox));
            p_glUseProgram(0);
            glDepthMask(GL_TRUE);
        }

        // 3. Live GPU Option A 3D Fluid Wave & Collision Plumes!
        if (has_fluid) {
            glDepthMask(GL_FALSE);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE); // luminous additive fluid & pink/gold collision plumes!
            p_glUseProgram(univ.prog_fluid);
            p_glUniformMatrix4fv(p_glGetUniformLocation(univ.prog_fluid, "uMVP"), 1, GL_FALSE, mvp);
            p_glUniform1ui(p_glGetUniformLocation(univ.prog_fluid, "uNumQWords"), univ.active_qwords);
            p_glUniform1f(p_glGetUniformLocation(univ.prog_fluid, "uBasePtSize"), sp_pt * 1.05f);
            glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(kSpongeTotalVox));
            p_glUseProgram(0);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glDepthMask(GL_TRUE);
        }

        // 4. Dynamic Outer Token Sphere (R = 1.24)
        if (show_outer) {
            glDepthMask(GL_FALSE);
            p_glUseProgram(univ.prog_outer);
            p_glUniformMatrix4fv(p_glGetUniformLocation(univ.prog_outer, "uMVP"), 1, GL_FALSE, mvp);
            p_glUniform1ui(p_glGetUniformLocation(univ.prog_outer, "uCurObj"), cur_obj_idx);
            p_glUniform1ui(p_glGetUniformLocation(univ.prog_outer, "uNumQWords"), univ.active_qwords);
            p_glUniform1f(p_glGetUniformLocation(univ.prog_outer, "uScale"), std::clamp(3.25f / std::max(0.60f, cam_dist), 0.75f, 1.85f));
            glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(kOuterTokenCap));
            p_glUseProgram(0);
            glDepthMask(GL_TRUE);
        }

        // 5. Active Carving Rays OR Active Query Injection Beams
        uint32_t draw_rays = has_fluid ? univ.fstats.query_rays
                           : ((cur_obj_idx < univ.total_objects) ? univ.stats.active_rays : 0u);
        if (show_rays && draw_rays > 0u) {
            glDepthMask(GL_FALSE);
            glLineWidth(has_fluid ? 2.6f : 1.5f);
            p_glUseProgram(univ.prog_rays);
            p_glUniformMatrix4fv(p_glGetUniformLocation(univ.prog_rays, "uMVP"), 1, GL_FALSE, mvp);
            glDrawArrays(GL_LINES, 0, static_cast<GLsizei>(draw_rays * 2u));
            p_glUseProgram(0);
            glDepthMask(GL_TRUE);
        }
        p_glBindVertexArray(0);

        // Highlight SELECTED Top-5 Object Basin in 3D with a bright golden beacon + wireframe selection sphere!
        if (!univ.top_basins.empty()) {
            int sbi = std::clamp(selected_basin, 0, static_cast<int>(univ.top_basins.size()) - 1);
            const auto& ob = univ.objects[univ.top_basins[sbi].obj_idx];
            glPointSize(16.0f);
            glColor4f(1.0f, 0.92f, 0.28f, 0.98f);
            glBegin(GL_POINTS); glVertex3f(ob.cx, ob.cy, ob.cz); glEnd();
            // Draw crisp glowing golden halo rings around the exact selected 3D object!
            glLineWidth(2.0f);
            glColor4f(1.0f, 0.88f, 0.25f, 0.92f);
            const float hr = ob.radius * 1.15f;
            const int segs = 40;
            const float pi2 = 6.2831853f;
            glBegin(GL_LINE_LOOP);
            for (int i = 0; i < segs; ++i) { float a = pi2 * i / segs; glVertex3f(ob.cx + hr * std::cos(a), ob.cy, ob.cz + hr * std::sin(a)); }
            glEnd();
            glBegin(GL_LINE_LOOP);
            for (int i = 0; i < segs; ++i) { float a = pi2 * i / segs; glVertex3f(ob.cx + hr * std::cos(a), ob.cy + hr * std::sin(a), ob.cz); }
            glEnd();
            glBegin(GL_LINE_LOOP);
            for (int i = 0; i < segs; ++i) { float a = pi2 * i / segs; glVertex3f(ob.cx, ob.cy + hr * std::cos(a), ob.cz + hr * std::sin(a)); }
            glEnd();
        } else if (cur_obj_idx < univ.total_objects) {
            const auto& ob = univ.objects[cur_obj_idx];
            glPointSize(14.0f);
            glColor4f(1.0f, 0.95f, 0.45f, 0.95f);
            glBegin(GL_POINTS); glVertex3f(ob.cx, ob.cy, ob.cz); glEnd();
        }

        // 6. Translucent Geodesic Manifolds
        if (manifold_mode < 2) {
            glDepthMask(GL_FALSE);
            if (manifold_mode == 0) {
                glBegin(GL_TRIANGLES);
                for (size_t ci = 0; ci < univ.categories.size(); ++ci) {
                    const auto& cm = univ.categories[ci];
                    float ab = (focus_cat == static_cast<int>(ci)) ? 0.08f : 0.085f;
                    for (const auto& tr : univ.ico.tris) {
                        for (int k = 0; k < 3; ++k) {
                            const Vec3& v = cm.manifold_verts[tr[k]], n = cm.manifold_norms[tr[k]];
                            float rim = 0.55f + 0.45f * std::abs(n.y);
                            glColor4f(cm.cr * rim, cm.cg * rim, cm.cb * rim, ab);
                            glVertex3f(v.x, v.y, v.z);
                        }
                    }
                }
                glEnd();
            }
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
            glLineWidth(1.0f);
            glBegin(GL_TRIANGLES);
            for (size_t ci = 0; ci < univ.categories.size(); ++ci) {
                const auto& cm = univ.categories[ci];
                float wa = (focus_cat == static_cast<int>(ci)) ? 0.52f : 0.25f;
                glColor4f(cm.cr, cm.cg, cm.cb, wa);
                for (const auto& tr : univ.ico.tris) {
                    glVertex3f(cm.manifold_verts[tr[0]].x, cm.manifold_verts[tr[0]].y, cm.manifold_verts[tr[0]].z);
                    glVertex3f(cm.manifold_verts[tr[1]].x, cm.manifold_verts[tr[1]].y, cm.manifold_verts[tr[1]].z);
                    glVertex3f(cm.manifold_verts[tr[2]].x, cm.manifold_verts[tr[2]].y, cm.manifold_verts[tr[2]].z);
                }
            }
            glEnd();
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
            glDepthMask(GL_TRUE);
        }

        // 7. 2D HUD: Left Carving Panel + Right Option A Fluid Query Panel + Bottom Ticker
        glDisable(GL_DEPTH_TEST);
        glMatrixMode(GL_PROJECTION); glLoadIdentity(); glOrtho(0, win_w, win_h, 0, -1, 1);
        glMatrixMode(GL_MODELVIEW);  glLoadIdentity();

        // --- LEFT PANEL: GPU SPONGE CARVING ---
        const int n_cats = static_cast<int>(univ.categories.size());
        const float lpanel_h = 220.0f + n_cats * 17.5f + 26.0f;
        draw_rect_2d(12.0f, 12.0f, 376.0f, lpanel_h, 0.020f, 0.036f, 0.064f, 0.88f);
        draw_rect_border_2d(12.0f, 12.0f, 376.0f, lpanel_h, 0.20f, 0.52f, 0.72f, 0.55f);

        draw_text_2d(22.0f, 22.0f, 1.82f, "100% GPU HOLLOWING SPONGE", 0.98f, 0.84f, 0.44f);
        char l1[128], l2[128], l3[128], l3b[128];
        std::snprintf(l1, sizeof(l1), "%zu OBJS | %.2fM PTS | %.1f MB VRAM",
                      univ.total_objects, univ.total_obj_pts / 1e6, univ.vram_bytes_total / (1024.0 * 1024.0));
        std::snprintf(l2, sizeof(l2), "OUTER TOKENS: %u / %u (GPU ALLOC)", univ.stats.allocated_tokens, kOuterTokenCap);
        float hpct = 100.0f * static_cast<float>(univ.stats.hollowed_voxels) / std::max(1u, univ.stats.solid_voxels);
        std::snprintf(l3, sizeof(l3), "HOLLOWED AIR: %u / %u (%.1f%%)", univ.stats.hollowed_voxels, univ.stats.solid_voxels, hpct);
        std::snprintf(l3b, sizeof(l3b), "WIDE ARTERIES (8+ WORDS): %u VOX", univ.stats.wide_artery_vox);
        draw_text_2d(22.0f, 44.0f, 1.36f, l1, 0.68f, 0.88f, 0.98f);
        draw_text_2d(22.0f, 62.0f, 1.36f, l2, 0.32f, 0.96f, 0.98f);
        draw_text_2d(22.0f, 80.0f, 1.36f, l3, 0.52f, 0.98f, 0.68f);
        draw_text_2d(22.0f, 98.0f, 1.36f, l3b, 1.00f, 0.58f, 0.82f);

        bool h_start = hit(btn_start, hover_mx, hover_my);
        bool is_active = (carve_state == CarveState::MIGRATING || carve_state == CarveState::BORING);
        const char* slbl = (carve_state == CarveState::IDLE)        ? "  START PIPELINE"
                         : (carve_state == CarveState::MIGRATING)   ? " PAUSE MIGRATE"
                         : (carve_state == CarveState::BORING)      ? "  PAUSE BORING"
                         : (carve_state == CarveState::PAUSED_MIG || carve_state == CarveState::PAUSED_BORE) ? " RESUME STAGE"
                                                                    : " RESTART ALL";
        float sr = is_active ? 0.88f : 0.14f;
        float sg = is_active ? 0.56f : 0.72f;
        float sb = is_active ? 0.14f : 0.36f;
        draw_rect_2d(btn_start.x, btn_start.y, btn_start.w, btn_start.h,
                     sr * (h_start ? 1.18f : 0.92f), sg * (h_start ? 1.18f : 0.92f), sb * (h_start ? 1.18f : 0.92f), 0.95f);
        draw_rect_border_2d(btn_start.x, btn_start.y, btn_start.w, btn_start.h, 0.88f, 0.98f, 0.94f, 0.85f);
        draw_text_2d(btn_start.x + 8.0f, btn_start.y + 10.0f, 1.55f, slbl, 1.0f, 1.0f, 1.0f);

        bool h_reset = hit(btn_reset, hover_mx, hover_my);
        draw_rect_2d(btn_reset.x, btn_reset.y, btn_reset.w, btn_reset.h,
                     h_reset ? 0.42f : 0.24f, h_reset ? 0.24f : 0.16f, h_reset ? 0.30f : 0.22f, 0.95f);
        draw_rect_border_2d(btn_reset.x, btn_reset.y, btn_reset.w, btn_reset.h, 0.88f, 0.58f, 0.62f, 0.80f);
        draw_text_2d(btn_reset.x + 14.0f, btn_reset.y + 10.0f, 1.55f, "RESET SOLID", 0.98f, 0.88f, 0.90f);

        float frac = (carve_state == CarveState::DONE) ? 1.0f
                   : (static_cast<float>(next_obj_idx) / std::max<size_t>(1u, univ.total_objects));
        draw_rect_2d(22.0f, 160.0f, 346.0f, 12.0f, 0.08f, 0.14f, 0.22f, 0.95f);
        draw_rect_2d(22.0f, 160.0f, 346.0f * frac, 12.0f,
                     (carve_state == CarveState::MIGRATING || carve_state == CarveState::PAUSED_MIG) ? 0.98f : 0.24f,
                     (carve_state == CarveState::MIGRATING || carve_state == CarveState::PAUSED_MIG) ? 0.78f : 0.88f,
                     (carve_state == CarveState::MIGRATING || carve_state == CarveState::PAUSED_MIG) ? 0.22f : 0.96f, 0.95f);
        draw_rect_border_2d(22.0f, 160.0f, 346.0f, 12.0f, 0.35f, 0.65f, 0.82f, 0.65f);

        const char* st_tag = (carve_state == CarveState::IDLE) ? "IDLE"
                           : (carve_state == CarveState::MIGRATING || carve_state == CarveState::PAUSED_MIG) ? "S1:MIGRATE"
                           : (carve_state == CarveState::BORING    || carve_state == CarveState::PAUSED_BORE) ? "S3:BORING"
                                                                   : "READY";
        char l4[128], l5[128];
        std::snprintf(l4, sizeof(l4), "%s: %u/%zu | RAYS: %u", st_tag, next_obj_idx, univ.total_objects, univ.stats.total_rays_emitted);
        const char* sm_short = (sponge_mode == 0) ? "HOLLOWED CUTAWAY" : (sponge_mode == 1) ? "HOLLOWED FULL 360"
                             : (sponge_mode == 2) ? "FLUID ARTERIES X-RAY" : "OFF";
        std::snprintf(l5, sizeof(l5), "VIEW (B): %s", sm_short);
        draw_text_2d(22.0f, 180.0f, 1.34f, l4, 0.85f, 0.92f, 0.98f);
        draw_text_2d(22.0f, 198.0f, 1.34f, l5, 0.96f, 0.82f, 0.50f);

        float ly = 224.0f;
        for (int ci = 0; ci < n_cats; ++ci) {
            const auto& cm = univ.categories[ci];
            draw_rect_2d(22.0f, ly + 1.0f, 11.0f, 11.0f, cm.cr, cm.cg, cm.cb, 0.96f);
            char cline[128];
            std::snprintf(cline, sizeof(cline), "%2d. %-14s (%u)%s", ci + 1, cm.name.c_str(), cm.obj_count, (focus_cat == ci) ? " <" : "");
            draw_text_2d(40.0f, ly + 1.0f, 1.42f, cline, (focus_cat == ci) ? 1.0f : 0.84f, (focus_cat == ci) ? 1.0f : 0.88f, (focus_cat == ci) ? 1.0f : 0.94f);
            ly += 17.5f;
        }
        draw_text_2d(22.0f, ly + 5.0f, 1.24f, "B:VIEW O:OUTER T:RAYS /:QUERY P:POUR", 0.54f, 0.70f, 0.84f);

        // --- RIGHT PANEL: OPTION A PURE 3D FLUID DYNAMICS QUERY ---
        float rpanel_h = 468.0f;
        draw_rect_2d(rx, 12.0f, 380.0f, rpanel_h, 0.024f, 0.032f, 0.064f, 0.90f);
        draw_rect_border_2d(rx, 12.0f, 380.0f, rpanel_h, 0.88f, 0.34f, 0.74f, 0.65f);
        draw_text_2d(rx + 12.0f, 22.0f, 1.72f, "OPTION A: 3D FLUID QUERY", 1.00f, 0.52f, 0.84f);

        // Query Input Box
        draw_rect_2d(q_box.x, q_box.y, q_box.w, q_box.h, typing_query ? 0.08f : 0.04f, typing_query ? 0.14f : 0.08f, 0.18f, 0.96f);
        draw_rect_border_2d(q_box.x, q_box.y, q_box.w, q_box.h, typing_query ? 1.0f : 0.35f, typing_query ? 0.85f : 0.72f, typing_query ? 0.35f : 0.92f, 0.90f);
        std::string qdisp = "Q: " + query_input + ((typing_query && ((frame / 20) % 2 == 0)) ? "_" : "");
        draw_text_2d(q_box.x + 8.0f, q_box.y + 9.0f, 1.55f, qdisp, 1.0f, 0.98f, 0.92f);

        // [ POUR FLUID ] and [ FLY TO #1 ] Buttons
        bool hp = hit(btn_pour, hover_mx, hover_my);
        draw_rect_2d(btn_pour.x, btn_pour.y, btn_pour.w, btn_pour.h, hp ? 0.90f : 0.72f, hp ? 0.22f : 0.14f, hp ? 0.62f : 0.48f, 0.96f);
        draw_rect_border_2d(btn_pour.x, btn_pour.y, btn_pour.w, btn_pour.h, 1.0f, 0.78f, 0.92f, 0.85f);
        draw_text_2d(btn_pour.x + 18.0f, btn_pour.y + 9.0f, 1.52f, "POUR FLUID (P)", 1.0f, 1.0f, 1.0f);

        bool hf = hit(btn_fly, hover_mx, hover_my);
        draw_rect_2d(btn_fly.x, btn_fly.y, btn_fly.w, btn_fly.h, hf ? 0.22f : 0.12f, hf ? 0.56f : 0.38f, hf ? 0.76f : 0.58f, 0.96f);
        draw_rect_border_2d(btn_fly.x, btn_fly.y, btn_fly.w, btn_fly.h, 0.68f, 0.92f, 1.0f, 0.85f);
        draw_text_2d(btn_fly.x + 14.0f, btn_fly.y + 9.0f, 1.52f, "ZOOM OUT (0)", 1.0f, 1.0f, 1.0f);

        // Quick 1-Click Preset Queries
        auto draw_pre = [&](const Rect& r, const char* lbl) {
            bool hv = hit(r, hover_mx, hover_my);
            draw_rect_2d(r.x, r.y, r.w, r.h, hv ? 0.22f : 0.10f, hv ? 0.34f : 0.18f, hv ? 0.46f : 0.28f, 0.95f);
            draw_rect_border_2d(r.x, r.y, r.w, r.h, 0.38f, 0.72f, 0.86f, 0.65f);
            draw_text_2d(r.x + 10.0f, r.y + 7.0f, 1.32f, lbl, 0.88f, 0.96f, 1.0f);
        };
        draw_pre(pre1, "RED APPLE");
        draw_pre(pre2, "BITE APPLE");
        draw_pre(pre3, "PEPSI CUP");

        // Live Option A Fluid Telemetry
        char fl1[128], fl2[128];
        std::snprintf(fl1, sizeof(fl1), "WORDS IN SPHERE: %u/%u | STEP: %u", univ.fstats.found_words, univ.active_qwords, univ.fstats.fluid_steps);
        std::snprintf(fl2, sizeof(fl2), "FLUID VOX: %u | COLLISIONS(2+): %u", univ.fstats.active_fluid_vox, univ.fstats.collision_vox);
        draw_text_2d(rx + 12.0f, 164.0f, 1.32f, fl1, 0.68f, 0.94f, 1.0f);
        draw_text_2d(rx + 12.0f, 182.0f, 1.32f, fl2, 1.00f, 0.74f, 0.42f);

        // Clickable Top-5 Winning 3D Object Basins
        draw_text_2d(rx + 12.0f, 206.0f, 1.36f, "TOP-5 BASINS (CLICK OR 1-5 TO ZOOM):", 0.98f, 0.88f, 0.52f);
        float by_b = 228.0f;
        if (univ.top_basins.empty()) {
            draw_text_2d(rx + 12.0f, by_b + 8.0f, 1.34f, "CLICK [ POUR FLUID ] OR A PRESET", 0.58f, 0.72f, 0.84f);
            draw_text_2d(rx + 12.0f, by_b + 28.0f, 1.34f, "TO WATCH PURE 3D FLUID DIFFUSE &", 0.58f, 0.72f, 0.84f);
            draw_text_2d(rx + 12.0f, by_b + 48.0f, 1.34f, "COLLIDE THROUGH HOLLOW PATHWAYS.", 0.58f, 0.72f, 0.84f);
        } else {
            int sbi = std::clamp(selected_basin, 0, static_cast<int>(univ.top_basins.size()) - 1);
            for (size_t bi = 0; bi < univ.top_basins.size(); ++bi) {
                const auto& rb = univ.top_basins[bi];
                const auto& ob = univ.objects[rb.obj_idx];
                const auto& cm = univ.categories[ob.cat_idx];
                Rect br{rx + 12.0f, by_b, 356.0f, 26.0f};
                bool is_sel = (static_cast<int>(bi) == sbi);
                bool is_hov = hit(br, hover_mx, hover_my);
                draw_rect_2d(br.x, br.y, br.w, br.h,
                             is_hov ? 0.14f : (is_sel ? 0.12f : 0.06f),
                             is_hov ? 0.22f : (is_sel ? 0.18f : 0.10f),
                             is_hov ? 0.34f : (is_sel ? 0.28f : 0.18f), 0.94f);
                draw_rect_2d(br.x, br.y, br.w * (rb.pct / 100.0f), br.h,
                             is_sel ? 0.90f : cm.cr * 0.58f, is_sel ? 0.30f : cm.cg * 0.58f, is_sel ? 0.66f : cm.cb * 0.58f,
                             is_sel ? 0.65f : 0.50f);
                if (is_sel || is_hov) {
                    draw_rect_border_2d(br.x, br.y, br.w, br.h,
                                        is_sel ? 1.0f : 0.55f, is_sel ? 0.88f : 0.86f, is_sel ? 0.30f : 1.0f, 0.95f);
                }
                char bline[128];
                std::snprintf(bline, sizeof(bline), "%s#%zu %-14s %u/%uW %4.1f%%",
                              is_sel ? ">" : " ", bi + 1, ob.obj_id, rb.colliding_words, univ.fstats.found_words, rb.pct);
                draw_text_2d(rx + 16.0f, by_b + 7.0f, 1.38f, bline, is_sel ? 1.0f : 0.88f, is_sel ? 0.96f : 0.90f, is_sel ? 0.56f : 0.94f);
                by_b += 31.0f;
            }
            // Selected Top-5 Object Verbatim Description inside Right Panel
            const auto& sel_ob = univ.objects[univ.top_basins[sbi].obj_idx];
            char sl[96];
            std::snprintf(sl, sizeof(sl), "SELECTED #%d: %s", sbi + 1, sel_ob.obj_id);
            draw_text_2d(rx + 12.0f, 390.0f, 1.36f, sl, 1.0f, 0.90f, 0.42f);
            auto wlines = wrap_text(univ.obj_appearances[univ.top_basins[sbi].obj_idx], 44, 3);
            for (size_t wi = 0; wi < wlines.size(); ++wi) {
                draw_text_2d(rx + 12.0f, 410.0f + wi * 18.0f, 1.28f, wlines[wi], 0.84f, 0.94f, 0.98f);
            }
        }

        // --- BOTTOM TICKER ---
        float bx = 402.0f, bw = std::max(380.0f, static_cast<float>(win_w) - 414.0f);
        float bh = 88.0f, by = static_cast<float>(win_h) - bh - 12.0f;
        draw_rect_2d(bx, by, bw, bh, 0.020f, 0.036f, 0.064f, 0.88f);
        draw_rect_border_2d(bx, by, bw, bh, 0.24f, 0.76f, 0.88f, 0.60f);
        if (cur_obj_idx < univ.total_objects) {
            const auto& ob = univ.objects[cur_obj_idx];
            const auto& cm = univ.categories[ob.cat_idx];
            char hdr_line[200];
            std::snprintf(hdr_line, sizeof(hdr_line), "CARVING [%u/%zu] %s (%s) | ACTIVE RAYS: %u",
                          cur_obj_idx + 1u, univ.total_objects, ob.obj_id, cm.name.c_str(), univ.stats.active_rays);
            draw_text_2d(bx + 12.0f, by + 10.0f, 1.46f, hdr_line, 0.98f, 0.86f, 0.42f);
            size_t max_ch = static_cast<size_t>(std::max(36.0f, (bw - 24.0f) / (6.0f * 1.34f)));
            auto wlines = wrap_text("APPEARANCE: " + univ.obj_appearances[cur_obj_idx], max_ch, 3);
            for (size_t li = 0; li < wlines.size(); ++li)
                draw_text_2d(bx + 12.0f, by + 31.0f + li * 17.5f, 1.34f, wlines[li], 0.82f, 0.94f, 0.98f);
        } else if (!univ.top_basins.empty()) {
            int sbi = std::clamp(selected_basin, 0, static_cast<int>(univ.top_basins.size()) - 1);
            const auto& ob = univ.objects[univ.top_basins[sbi].obj_idx];
            char hdr_line[220];
            std::snprintf(hdr_line, sizeof(hdr_line), "OPTION A BASIN #%d: %s (%s) | %u/%u WORDS COLLIDED | PURE 3D DIFFUSION",
                          sbi + 1, ob.obj_id, univ.categories[ob.cat_idx].name.c_str(),
                          univ.top_basins[sbi].colliding_words, univ.fstats.found_words);
            draw_text_2d(bx + 12.0f, by + 10.0f, 1.42f, hdr_line, 1.0f, 0.56f, 0.86f);
            size_t max_ch = static_cast<size_t>(std::max(36.0f, (bw - 24.0f) / (6.0f * 1.34f)));
            auto wlines = wrap_text("APPEARANCE: " + univ.obj_appearances[univ.top_basins[sbi].obj_idx], max_ch, 3);
            for (size_t li = 0; li < wlines.size(); ++li)
                draw_text_2d(bx + 12.0f, by + 31.0f + li * 17.5f, 1.34f, wlines[li], 0.86f, 0.96f, 1.0f);
        } else {
            draw_text_2d(bx + 12.0f, by + 14.0f, 1.48f, "100% GPU SOLID SPONGE + OPTION A PURE 3D FLUID READY", 0.98f, 0.84f, 0.44f);
            draw_text_2d(bx + 12.0f, by + 38.0f, 1.36f, "1) CLICK [ START CARVING ] TO HOLLOW PATHWAYS FROM ALL 365 APPEARANCES", 0.74f, 0.92f, 0.98f);
            draw_text_2d(bx + 12.0f, by + 58.0f, 1.36f, "2) TYPE IN Q: (E.G. 'RED APPLE' / 'BITE APPLE') & CLICK [ POUR FLUID ]!", 1.00f, 0.68f, 0.88f);
        }

        ++frame;
        if (!screenshot_path.empty() && frame >= 6) {
            glFinish();
            save_ppm(screenshot_path, win_w, win_h);
            SDL_GL_SwapWindow(win);
            break;
        }
        SDL_GL_SwapWindow(win);
    }

    SDL_StopTextInput();
    univ.release_all();
    SDL_GL_DeleteContext(ctx);
    SDL_DestroyWindow(win);
    SDL_Quit();
    return 0;
}
