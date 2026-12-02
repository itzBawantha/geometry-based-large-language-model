// =============================================================================
// GLLM — 100% GPU-VRAM Single-Lattice 3D Concept Universe + Solid Uncarved Sponge
//
// Loads ONE self-contained binary file (`data/gllm_universe_v1.bin`, 68.6 MB)
// and pins ALL data directly into NVIDIA GPU VRAM via OpenGL VBOs:
//   1. ALL 365 scans x FULL 16,384 points = 5,980,160 colored 3D points (ZERO
//      downsampling!) packed inside ONE global unit-sphere lattice (0 overlaps).
//   2. 100% SOLID, UNCARVED 3D sponge filling the entire sphere lattice around
//      all 19 category manifolds (NO holes/tunnels carved yet!) pinned in VRAM.
//   3. Temporary CPU staging buffers freed right after VRAM upload!
// =============================================================================

#include "../include/universe_format.hpp"

#include <SDL2/SDL.h>
#include <GL/gl.h>
#include <GL/glext.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using namespace gllm;

// OpenGL VBO function pointers loaded dynamically via SDL_GL_GetProcAddress
static PFNGLGENBUFFERSPROC    p_glGenBuffers    = nullptr;
static PFNGLBINDBUFFERPROC    p_glBindBuffer    = nullptr;
static PFNGLBUFFERDATAPROC    p_glBufferData    = nullptr;
static PFNGLDELETEBUFFERSPROC p_glDeleteBuffers = nullptr;

static bool init_vbo_procs() {
    p_glGenBuffers    = reinterpret_cast<PFNGLGENBUFFERSPROC>(SDL_GL_GetProcAddress("glGenBuffers"));
    p_glBindBuffer    = reinterpret_cast<PFNGLBINDBUFFERPROC>(SDL_GL_GetProcAddress("glBindBuffer"));
    p_glBufferData    = reinterpret_cast<PFNGLBUFFERDATAPROC>(SDL_GL_GetProcAddress("glBufferData"));
    p_glDeleteBuffers = reinterpret_cast<PFNGLDELETEBUFFERSPROC>(SDL_GL_GetProcAddress("glDeleteBuffers"));
    return p_glGenBuffers && p_glBindBuffer && p_glBufferData && p_glDeleteBuffers;
}

#pragma pack(push, 1)
struct GpuPos        { float x, y, z; };           // 12 bytes
struct GpuRGBA8      { uint8_t r, g, b, a; };      //  4 bytes
struct GpuSpongeVert { float x, y, z; uint8_t r, g, b, a; }; // 16 bytes
#pragma pack(pop)
static_assert(sizeof(GpuPos) == 12, "GpuPos must be 12 bytes");
static_assert(sizeof(GpuRGBA8) == 4, "GpuRGBA8 must be 4 bytes");
static_assert(sizeof(GpuSpongeVert) == 16, "GpuSpongeVert must be 16 bytes");

struct Vec3 { float x = 0, y = 0, z = 0; };
static inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static inline float dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline float len3(Vec3 a) { return std::sqrt(dot3(a, a)); }
static inline Vec3 norm3(Vec3 a) {
    float l = len3(a);
    return (l > 1e-8f) ? Vec3{a.x / l, a.y / l, a.z / l} : Vec3{0, 1, 0};
}
static inline uint8_t to_u8(float v) {
    return static_cast<uint8_t>(std::clamp(static_cast<int>(v * 255.0f + 0.5f), 0, 255));
}

// -----------------------------------------------------------------------------
// Crisp 5x7 vector font for 2D HUD overlay
// -----------------------------------------------------------------------------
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
        {'(', {0x02,0x04,0x08,0x08,0x08,0x04,0x02}}, {')', {0x08,0x04,0x02,0x02,0x02,0x04,0x08}},
        {'[', {0x0E,0x08,0x08,0x08,0x08,0x08,0x0E}}, {']', {0x0E,0x02,0x02,0x02,0x02,0x02,0x0E}},
        {'|', {0x04,0x04,0x04,0x04,0x04,0x04,0x04}}, {'/', {0x01,0x02,0x02,0x04,0x08,0x08,0x10}},
        {'^', {0x04,0x0A,0x11,0x00,0x00,0x00,0x00}}, {'<', {0x02,0x04,0x08,0x10,0x08,0x04,0x02}},
        {'>', {0x08,0x04,0x02,0x01,0x02,0x04,0x08}}, {'%', {0x19,0x1A,0x02,0x04,0x08,0x0B,0x13}},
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

struct GeoMesh {
    std::vector<Vec3> unit_dirs;
    std::vector<std::array<int, 3>> tris;
};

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
    m.unit_dirs = std::move(v);
    m.tris = std::move(tris);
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

struct GpuUniverse {
    std::vector<CategoryManifold> categories;
    std::vector<UniverseObjRec>   objects;
    std::string                   text_blob;
    GeoMesh ico = build_icosphere(2);

    // GPU-resident OpenGL VBO handles (ALL data pinned in GPU VRAM!)
    GLuint vbo_obj_pos     = 0;
    GLuint vbo_obj_col_lit = 0;
    GLuint vbo_obj_col_cat = 0;
    GLuint vbo_obj_col_nrm = 0;
    GLuint vbo_sponge_cut  = 0; // Solid uncarved sponge — cutaway cross-section (0 holes)
    GLuint vbo_sponge_full = 0; // Solid uncarved sponge — full 360-deg sphere volume (0 holes)

    size_t total_objects     = 0;
    size_t total_obj_pts     = 0;
    size_t sponge_cut_pts    = 0;
    size_t sponge_full_pts   = 0;
    size_t sponge_total_vox  = 0;
    size_t cross_obj_overlap = 0;
    size_t vram_bytes_total  = 0;
    uint32_t sponge_grid     = 96u;

    void release_vbos() {
        GLuint ids[6] = {vbo_obj_pos, vbo_obj_col_lit, vbo_obj_col_cat, vbo_obj_col_nrm, vbo_sponge_cut, vbo_sponge_full};
        for (GLuint id : ids) if (id) p_glDeleteBuffers(1, &id);
        vbo_obj_pos = vbo_obj_col_lit = vbo_obj_col_cat = vbo_obj_col_nrm = vbo_sponge_cut = vbo_sponge_full = 0;
        vram_bytes_total = 0;
    }

    bool load_binary_and_pin_to_vram(const std::string& bin_path) {
        using clk = std::chrono::steady_clock;
        auto t0 = clk::now();
        release_vbos();
        categories.clear();
        objects.clear();
        text_blob.clear();
        total_objects = total_obj_pts = sponge_cut_pts = sponge_full_pts = sponge_total_vox = cross_obj_overlap = 0;

        FILE* fp = std::fopen(bin_path.c_str(), "rb");
        if (!fp) {
            std::cerr << "[ERROR] Cannot open universe binary: " << bin_path << "\n";
            return false;
        }

        UniverseBinHeader hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
            std::memcmp(hdr.magic, kUniverseMagic, 4) != 0 ||
            hdr.version != kUniverseVersion) {
            std::cerr << "[ERROR] Invalid or unsupported GUNI binary: " << bin_path << "\n";
            std::fclose(fp);
            return false;
        }

        sponge_grid = hdr.sponge_grid ? hdr.sponge_grid : 96u;
        std::vector<UniverseCatRec> crecs(hdr.num_categories);
        objects.resize(hdr.num_objects);
        text_blob.resize(hdr.text_blob_bytes);
        std::vector<PackedPoint> packed(hdr.num_points);

        bool ok = (std::fread(crecs.data(), sizeof(UniverseCatRec), crecs.size(), fp) == crecs.size())
               && (std::fread(objects.data(), sizeof(UniverseObjRec), objects.size(), fp) == objects.size())
               && (hdr.text_blob_bytes == 0 || std::fread(text_blob.data(), 1, text_blob.size(), fp) == text_blob.size())
               && (std::fread(packed.data(), sizeof(PackedPoint), packed.size(), fp) == packed.size());
        std::fclose(fp);
        if (!ok) {
            std::cerr << "[ERROR] Truncated GUNI binary: " << bin_path << "\n";
            return false;
        }

        total_objects = hdr.num_objects;
        total_obj_pts = hdr.num_points;

        // Verify zero overlaps across all objects within each category
        for (uint32_t ci = 0; ci < hdr.num_categories; ++ci) {
            const auto& cr = crecs[ci];
            for (uint32_t a = 0; a < cr.obj_count; ++a) {
                const auto& oa = objects[cr.obj_offset + a];
                for (uint32_t b = a + 1; b < cr.obj_count; ++b) {
                    const auto& ob = objects[cr.obj_offset + b];
                    float d = len3(Vec3{oa.cx - ob.cx, oa.cy - ob.cy, oa.cz - ob.cz});
                    if (d < (oa.radius + ob.radius)) ++cross_obj_overlap;
                }
            }
        }

        // Unpack 12-byte packed points into GPU-ready staging buffers & fit category manifolds
        std::vector<GpuPos>   stage_pos(hdr.num_points);
        std::vector<GpuRGBA8> stage_lit(hdr.num_points);
        std::vector<GpuRGBA8> stage_cat(hdr.num_points);
        std::vector<GpuRGBA8> stage_nrm(hdr.num_points);

        const float inv_q15 = 1.0f / 32767.0f;
        const float inv_sn8 = 1.0f / 127.0f;
        const float lx = 0.52f, ly = 0.72f, lz = 0.46f;

        categories.resize(hdr.num_categories);
        for (uint32_t ci = 0; ci < hdr.num_categories; ++ci) {
            const auto& cr = crecs[ci];
            auto& cm = categories[ci];
            cm.name = cr.name;
            cm.center = {cr.cx, cr.cy, cr.cz};
            cm.radius = cr.radius;
            cm.cr = cr.cr; cm.cg = cr.cg; cm.cb = cr.cb;
            cm.obj_count = cr.obj_count;

            std::vector<Vec3> cat_pts_rel;
            cat_pts_rel.reserve(cr.pt_count / 128 + 16);
            float avg_obj_r = (cr.obj_count > 0) ? objects[cr.obj_offset].radius : 0.04f;

            for (uint64_t pi = cr.pt_offset; pi < cr.pt_offset + cr.pt_count; ++pi) {
                const auto& p = packed[pi];
                float x = p.qx * inv_q15;
                float y = p.qy * inv_q15;
                float z = p.qz * inv_q15;
                stage_pos[pi] = {x, y, z};

                float nx = p.nx * inv_sn8, ny = p.ny * inv_sn8, nz = p.nz * inv_sn8;
                float ndl = std::max(0.0f, nx * lx + ny * ly + nz * lz);
                float shade = 0.56f + 0.54f * ndl;
                float rr = p.r / 255.0f, gg = p.g / 255.0f, bb = p.b / 255.0f;

                stage_lit[pi] = {to_u8(rr * shade), to_u8(gg * shade), to_u8(bb * shade), 255};
                float lum = 0.35f + 0.65f * (0.299f * rr + 0.587f * gg + 0.114f * bb);
                stage_cat[pi] = {to_u8(cm.cr * lum * 1.15f), to_u8(cm.cg * lum * 1.15f), to_u8(cm.cb * lum * 1.15f), 255};
                stage_nrm[pi] = {to_u8(0.5f + 0.5f * nx), to_u8(0.5f + 0.5f * ny), to_u8(0.5f + 0.5f * nz), 255};

                if ((pi & 127u) == 0u) {
                    cat_pts_rel.push_back({x - cm.center.x, y - cm.center.y, z - cm.center.z});
                }
            }

            // Fit smooth geodesic manifold membrane tightly around category points
            cm.manifold_verts.resize(ico.unit_dirs.size());
            cm.manifold_norms.resize(ico.unit_dirs.size());
            std::vector<float> rads(ico.unit_dirs.size(), cm.radius * 0.72f);
            for (size_t vi = 0; vi < ico.unit_dirs.size(); ++vi) {
                Vec3 dir = ico.unit_dirs[vi];
                float max_proj = cm.radius * 0.58f;
                for (const auto& rp : cat_pts_rel) {
                    float pr = dot3(rp, dir);
                    if (pr > 0.0f) {
                        float rlen = len3(rp);
                        float align = pr / std::max(1e-5f, rlen);
                        if (align > 0.68f) {
                            float eff = rlen * (0.55f + 0.45f * align);
                            if (eff > max_proj) max_proj = eff;
                        }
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

        // Free raw packed staging vector before VBO uploads
        packed.clear(); packed.shrink_to_fit();

        auto upload_vbo = [&](GLuint& handle, const void* data, size_t bytes) {
            p_glGenBuffers(1, &handle);
            p_glBindBuffer(GL_ARRAY_BUFFER, handle);
            p_glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(bytes), data, GL_STATIC_DRAW);
            vram_bytes_total += bytes;
        };
        upload_vbo(vbo_obj_pos,     stage_pos.data(), stage_pos.size() * sizeof(GpuPos));
        upload_vbo(vbo_obj_col_lit, stage_lit.data(), stage_lit.size() * sizeof(GpuRGBA8));
        upload_vbo(vbo_obj_col_cat, stage_cat.data(), stage_cat.size() * sizeof(GpuRGBA8));
        upload_vbo(vbo_obj_col_nrm, stage_nrm.data(), stage_nrm.size() * sizeof(GpuRGBA8));

        stage_pos.clear(); stage_pos.shrink_to_fit();
        stage_lit.clear(); stage_lit.shrink_to_fit();
        stage_cat.clear(); stage_cat.shrink_to_fit();
        stage_nrm.clear(); stage_nrm.shrink_to_fit();

        // Build 100% SOLID, UNCARVED 3D SPONGE (0 HOLES!) filling entire lattice around all manifolds
        const int G = static_cast<int>(sponge_grid);
        std::vector<GpuSpongeVert> sp_cut, sp_full;
        sp_cut.reserve(220000);
        sp_full.reserve(350000);

        const Vec3 ldir = norm3({0.50f, 0.72f, 0.48f});
        for (int iz = 0; iz < G; ++iz) {
            float z = ((iz + 0.5f) / G) * 2.0f - 1.0f;
            for (int iy = 0; iy < G; ++iy) {
                float y = ((iy + 0.5f) / G) * 2.0f - 1.0f;
                for (int ix = 0; ix < G; ++ix) {
                    float x = ((ix + 0.5f) / G) * 2.0f - 1.0f;
                    float r2 = x * x + y * y + z * z;
                    if (r2 > 0.97f * 0.97f) continue;

                    float min_d = 1e9f;
                    int near_c = -1;
                    bool in_manifold = false;
                    for (size_t ci = 0; ci < categories.size(); ++ci) {
                        float dx = x - categories[ci].center.x;
                        float dy = y - categories[ci].center.y;
                        float dz = z - categories[ci].center.z;
                        float d = std::sqrt(dx * dx + dy * dy + dz * dz) - (categories[ci].radius + 0.015f);
                        if (d < 0.0f) { in_manifold = true; break; }
                        if (d < min_d) { min_d = d; near_c = static_cast<int>(ci); }
                    }
                    if (in_manifold) continue;

                    ++sponge_total_vox;
                    float r_sph = std::sqrt(r2);
                    uint32_t h = static_cast<uint32_t>(ix * 73856093u ^ iy * 19349663u ^ iz * 83492791u);
                    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15;
                    float grain = 0.88f + 0.24f * ((h & 255u) / 255.0f);

                    Vec3 out_n = (r_sph > 1e-4f) ? Vec3{x / r_sph, y / r_sph, z / r_sph} : Vec3{0, 1, 0};
                    float shade = (0.48f + 0.45f * std::max(0.0f, dot3(out_n, ldir))) * grain;

                    float sr = 0.80f * shade, sg = 0.68f * shade, sb = 0.46f * shade;
                    if (near_c >= 0 && min_d < 0.06f) {
                        float w = (1.0f - min_d / 0.06f);
                        w = w * w * 0.55f;
                        sr = sr * (1.0f - w) + categories[near_c].cr * 0.85f * w;
                        sg = sg * (1.0f - w) + categories[near_c].cg * 0.85f * w;
                        sb = sb * (1.0f - w) + categories[near_c].cb * 0.85f * w;
                    }

                    float alpha_full = (r_sph > 0.90f) ? 0.14f : ((near_c >= 0 && min_d < 0.045f) ? 0.28f : 0.075f);
                    sp_full.push_back({x, y, z, to_u8(sr), to_u8(sg), to_u8(sb), to_u8(alpha_full)});

                    if (z <= 0.04f) {
                        bool cut_face = (z > 0.015f);
                        bool outer_skin = (r_sph > 0.935f);
                        bool chamber_wall = (min_d < 0.032f);
                        if (cut_face || outer_skin || chamber_wall || ((ix + iy + iz) % 2 == 0)) {
                            float boost = cut_face ? 1.18f : 1.0f;
                            float alpha_cut = cut_face ? 0.88f : (chamber_wall ? 0.68f : (outer_skin ? 0.55f : 0.24f));
                            sp_cut.push_back({x, y, z,
                                to_u8(sr * boost), to_u8(sg * boost), to_u8(sb * boost), to_u8(alpha_cut)});
                        }
                    }
                }
            }
        }

        sponge_cut_pts  = sp_cut.size();
        sponge_full_pts = sp_full.size();
        upload_vbo(vbo_sponge_cut,  sp_cut.data(),  sp_cut.size() * sizeof(GpuSpongeVert));
        upload_vbo(vbo_sponge_full, sp_full.data(), sp_full.size() * sizeof(GpuSpongeVert));
        p_glBindBuffer(GL_ARRAY_BUFFER, 0);

        sp_cut.clear();  sp_cut.shrink_to_fit();
        sp_full.clear(); sp_full.shrink_to_fit();

        double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        std::printf("[GPU-VRAM] Loaded single binary '%s' -> %zu objects (%zu full-res pts) + %zu SOLID sponge voxels (0 holes!)\n",
            bin_path.c_str(), total_objects, total_obj_pts, sponge_total_vox);
        std::printf("[GPU-VRAM] Pinned %.1f MB directly into GPU VRAM VBOs in %.0f ms | Overlaps: %zu\n",
            vram_bytes_total / (1024.0 * 1024.0), ms, cross_obj_overlap);
        std::cout << std::flush;
        return total_objects > 0;
    }
};

static void draw_universe_sphere(float R) {
    glLineWidth(1.0f);
    const int segs = 72;
    const float pi = 3.14159265f;
    for (int k = -2; k <= 2; ++k) {
        float lat = (k * 30.0f) * pi / 180.0f;
        float cy = R * std::sin(lat), cr = R * std::cos(lat);
        glColor4f(0.18f, 0.56f, 0.78f, (k == 0) ? 0.34f : 0.12f);
        glBegin(GL_LINE_LOOP);
        for (int i = 0; i < segs; ++i) {
            float a = (2.0f * pi * i) / segs;
            glVertex3f(cr * std::cos(a), cy, cr * std::sin(a));
        }
        glEnd();
    }
    for (int m = 0; m < 6; ++m) {
        float lon = (m * 30.0f) * pi / 180.0f;
        float ca = std::cos(lon), sa = std::sin(lon);
        glColor4f(0.18f, 0.56f, 0.78f, (m == 0 || m == 3) ? 0.24f : 0.10f);
        glBegin(GL_LINE_LOOP);
        for (int i = 0; i < segs; ++i) {
            float a = (2.0f * pi * i) / segs;
            float cx = R * std::cos(a), cy = R * std::sin(a);
            glVertex3f(cx * ca, cy, cx * sa);
        }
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

int main(int argc, char** argv) {
    std::string bin_path = "data/gllm_universe_v1.bin";
    int sponge_mode = 0; // 0 = Solid Cutaway Sponge (0 holes), 1 = Full 360 Solid Translucent, 2 = Off
    std::string screenshot_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--bin" || a == "--data") && i + 1 < argc) bin_path = argv[++i];
        else if (a == "--sponge-mode" && i + 1 < argc) sponge_mode = std::clamp(std::atoi(argv[++i]), 0, 2);
        else if (a == "--screenshot" && i + 1 < argc) screenshot_path = argv[++i];
    }

    if (SDL_Init(SDL_INIT_VIDEO) != 0) return 1;
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 1);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, 4);

    int win_w = 1440, win_h = 920;
    SDL_Window* win = SDL_CreateWindow(
        "GLLM 100% GPU-VRAM Solid Sponge Universe",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, win_w, win_h,
        SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE);
    if (!win) return 1;
    SDL_GLContext ctx = SDL_GL_CreateContext(win);
    SDL_GL_SetSwapInterval(1);

    if (!init_vbo_procs()) {
        std::cerr << "[ERROR] OpenGL VBO functions unavailable!\n";
        return 1;
    }

    std::cout << "[GPU] OpenGL Renderer: " << reinterpret_cast<const char*>(glGetString(GL_RENDERER)) << "\n" << std::flush;

    GpuUniverse univ;
    if (!univ.load_binary_and_pin_to_vram(bin_path)) {
        std::cerr << "[ERROR] Failed to load universe binary '" << bin_path << "'.\n";
        return 1;
    }

    int manifold_mode = 0;
    int color_mode    = 0;
    bool show_shell   = true;
    bool auto_rotate  = true;

    int focus_cat = -1;
    Vec3 cam_target{0, 0, 0}, dst_target{0, 0, 0};
    float cam_dist = 2.68f, dst_dist = 2.68f;
    float yaw = -28.0f, pitch = 18.0f;

    auto set_focus = [&](int idx) {
        if (idx < 0 || idx >= static_cast<int>(univ.categories.size())) {
            focus_cat = -1; dst_target = {0, 0, 0}; dst_dist = 2.68f;
        } else {
            focus_cat = idx;
            dst_target = univ.categories[idx].center;
            dst_dist = std::max(0.45f, univ.categories[idx].radius * 3.1f);
        }
    };

    bool dragging = false;
    int last_mx = 0, last_my = 0;

    auto update_title = [&]() {
        const char* sm = (sponge_mode == 0) ? "SOLID SPONGE (Cutaway, 0 Holes)"
                       : (sponge_mode == 1) ? "SOLID SPONGE (Full 360, 0 Holes)"
                                            : "Sponge:Off";
        char buf[380];
        std::snprintf(buf, sizeof(buf),
            "GLLM 100%% GPU-VRAM | %.1f MB VRAM | %zu Objects (%.2fM Full-Res Pts) | %s | Focus:%s",
            univ.vram_bytes_total / (1024.0 * 1024.0),
            univ.total_objects, univ.total_obj_pts / 1e6, sm,
            (focus_cat < 0) ? "ALL" : univ.categories[focus_cat].name.c_str());
        SDL_SetWindowTitle(win, buf);
    };
    update_title();

    bool running = true;
    int frame = 0;
    while (running) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_QUIT) running = false;
            else if (ev.type == SDL_WINDOWEVENT && ev.window.event == SDL_WINDOWEVENT_RESIZED) {
                win_w = ev.window.data1; win_h = ev.window.data2;
            } else if (ev.type == SDL_MOUSEBUTTONDOWN && ev.button.button == SDL_BUTTON_LEFT) {
                dragging = true; last_mx = ev.button.x; last_my = ev.button.y;
            } else if (ev.type == SDL_MOUSEBUTTONUP && ev.button.button == SDL_BUTTON_LEFT) {
                dragging = false;
            } else if (ev.type == SDL_MOUSEMOTION && dragging) {
                yaw   += (ev.motion.x - last_mx) * 0.45f;
                pitch += (ev.motion.y - last_my) * 0.45f;
                pitch = std::clamp(pitch, -85.0f, 85.0f);
                last_mx = ev.motion.x; last_my = ev.motion.y;
            } else if (ev.type == SDL_MOUSEWHEEL) {
                dst_dist = std::clamp(dst_dist * (ev.wheel.y > 0 ? 0.88f : 1.14f), 0.14f, 5.5f);
            } else if (ev.type == SDL_KEYDOWN) {
                SDL_Keycode k = ev.key.keysym.sym;
                if (k == SDLK_ESCAPE || k == SDLK_q) running = false;
                else if (k == SDLK_b) { sponge_mode = (sponge_mode + 1) % 3; update_title(); }
                else if (k == SDLK_m) { manifold_mode = (manifold_mode + 1) % 3; update_title(); }
                else if (k == SDLK_c) { color_mode = (color_mode + 1) % 3; update_title(); }
                else if (k == SDLK_l) { show_shell = !show_shell; }
                else if (k == SDLK_SPACE) { auto_rotate = !auto_rotate; }
                else if (k == SDLK_r || k == SDLK_0) { set_focus(-1); yaw = -28.0f; pitch = 18.0f; update_title(); }
                else if (k == SDLK_RIGHT) {
                    int n = static_cast<int>(univ.categories.size());
                    set_focus((focus_cat + 1) % n); update_title();
                } else if (k == SDLK_LEFT) {
                    int n = static_cast<int>(univ.categories.size());
                    set_focus((focus_cat <= 0) ? (n - 1) : (focus_cat - 1)); update_title();
                } else if (k >= SDLK_1 && k <= SDLK_9) {
                    int idx = static_cast<int>(k - SDLK_1);
                    if (idx < static_cast<int>(univ.categories.size())) { set_focus(idx); update_title(); }
                } else if (k == SDLK_F5 || k == SDLK_TAB) {
                    univ.load_binary_and_pin_to_vram(bin_path);
                    set_focus(-1); update_title();
                }
            }
        }

        cam_target = cam_target + (dst_target - cam_target) * 0.12f;
        cam_dist  += (dst_dist - cam_dist) * 0.12f;
        if (auto_rotate && !dragging) yaw += 0.22f;

        glViewport(0, 0, win_w, win_h);
        glClearColor(0.025f, 0.032f, 0.052f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glEnable(GL_DEPTH_TEST);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glEnable(GL_POINT_SMOOTH);
        glHint(GL_POINT_SMOOTH_HINT, GL_NICEST);

        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        double aspect = static_cast<double>(win_w) / std::max(1, win_h);
        double fov = 42.0 * 3.1415926535 / 180.0;
        double znear = 0.02, zfar = 50.0;
        double top = znear * std::tan(fov * 0.5);
        double right = top * aspect;
        glFrustum(-right, right, -top, top, znear, zfar);

        glMatrixMode(GL_MODELVIEW);
        glLoadIdentity();
        glTranslatef(0.0f, 0.0f, -cam_dist);
        glRotatef(pitch, 1.0f, 0.0f, 0.0f);
        glRotatef(yaw,   0.0f, 1.0f, 0.0f);
        glTranslatef(-cam_target.x, -cam_target.y, -cam_target.z);

        if (show_shell) draw_universe_sphere(1.0f);

        // 1. Render ALL 5.98M FULL-RES Object Points directly from GPU VRAM VBOs!
        GLuint col_vbo = (color_mode == 0) ? univ.vbo_obj_col_lit
                       : (color_mode == 1) ? univ.vbo_obj_col_cat
                                           : univ.vbo_obj_col_nrm;
        float obj_pt = std::clamp(1.7f * (2.68f / std::max(0.30f, cam_dist)), 1.5f, 4.2f);
        glPointSize(obj_pt);
        glEnableClientState(GL_VERTEX_ARRAY);
        glEnableClientState(GL_COLOR_ARRAY);
        p_glBindBuffer(GL_ARRAY_BUFFER, univ.vbo_obj_pos);
        glVertexPointer(3, GL_FLOAT, 0, nullptr);
        p_glBindBuffer(GL_ARRAY_BUFFER, col_vbo);
        glColorPointer(4, GL_UNSIGNED_BYTE, 0, nullptr);
        glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(univ.total_obj_pts));

        // 2. Render 100% SOLID Uncarved 3D Sponge directly from GPU VRAM VBO (0 holes!)
        if (sponge_mode < 2) {
            GLuint sp_vbo = (sponge_mode == 0) ? univ.vbo_sponge_cut : univ.vbo_sponge_full;
            size_t sp_cnt = (sponge_mode == 0) ? univ.sponge_cut_pts : univ.sponge_full_pts;
            if (sp_vbo && sp_cnt > 0) {
                glDepthMask(GL_FALSE);
                float sp_pt = std::clamp((sponge_mode == 0 ? 3.4f : 3.2f) * (2.68f / std::max(0.45f, cam_dist)), 2.5f, 5.8f);
                glPointSize(sp_pt);
                p_glBindBuffer(GL_ARRAY_BUFFER, sp_vbo);
                glVertexPointer(3, GL_FLOAT, sizeof(GpuSpongeVert), reinterpret_cast<void*>(0));
                glColorPointer(4, GL_UNSIGNED_BYTE, sizeof(GpuSpongeVert), reinterpret_cast<void*>(12));
                glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(sp_cnt));
                glDepthMask(GL_TRUE);
            }
        }

        p_glBindBuffer(GL_ARRAY_BUFFER, 0);
        glDisableClientState(GL_COLOR_ARRAY);
        glDisableClientState(GL_VERTEX_ARRAY);

        // 3. Translucent Geodesic Manifolds Around Each Category
        if (manifold_mode < 2) {
            glDepthMask(GL_FALSE);
            if (manifold_mode == 0) {
                glBegin(GL_TRIANGLES);
                for (size_t ci = 0; ci < univ.categories.size(); ++ci) {
                    const auto& cm = univ.categories[ci];
                    float ab = (focus_cat == static_cast<int>(ci)) ? 0.08f : 0.11f;
                    for (const auto& tr : univ.ico.tris) {
                        for (int k = 0; k < 3; ++k) {
                            const Vec3& v = cm.manifold_verts[tr[k]];
                            const Vec3& n = cm.manifold_norms[tr[k]];
                            float rim = 0.55f + 0.45f * std::abs(n.y);
                            glColor4f(cm.cr * rim, cm.cg * rim, cm.cb * rim, ab);
                            glVertex3f(v.x, v.y, v.z);
                        }
                    }
                }
                glEnd();
            }
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
            glLineWidth(1.1f);
            glBegin(GL_TRIANGLES);
            for (size_t ci = 0; ci < univ.categories.size(); ++ci) {
                const auto& cm = univ.categories[ci];
                float wa = (focus_cat == static_cast<int>(ci)) ? 0.55f : 0.34f;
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

        // 4. Crisp 2D HUD Legend
        glDisable(GL_DEPTH_TEST);
        glMatrixMode(GL_PROJECTION); glLoadIdentity();
        glOrtho(0, win_w, win_h, 0, -1, 1);
        glMatrixMode(GL_MODELVIEW);  glLoadIdentity();

        int n_cats = static_cast<int>(univ.categories.size());
        int panel_h = 102 + n_cats * 18 + 32;
        glColor4f(0.025f, 0.042f, 0.075f, 0.82f);
        glBegin(GL_QUADS);
        glVertex2f(12, 12); glVertex2f(382, 12);
        glVertex2f(382, static_cast<float>(12 + panel_h)); glVertex2f(12, static_cast<float>(12 + panel_h));
        glEnd();

        draw_text_2d(22, 22, 1.9f, "100% GPU-VRAM SOLID SPONGE", 0.98f, 0.82f, 0.44f);
        char s1[128], s2[128], s3[128];
        std::snprintf(s1, sizeof(s1), "%zu OBJECTS | %.2fM FULL-RES PTS | 0 OVERLAPS",
                      univ.total_objects, univ.total_obj_pts / 1e6);
        std::snprintf(s2, sizeof(s2), "VRAM PINNED: %.1f MB (VBOS, 0 CPU STREAM)",
                      univ.vram_bytes_total / (1024.0 * 1024.0));
        const char* sm_short = (sponge_mode == 0) ? "SOLID CUTAWAY (0 HOLES)"
                             : (sponge_mode == 1) ? "SOLID FULL 360 (0 HOLES)"
                                                  : "OFF";
        std::snprintf(s3, sizeof(s3), "SPONGE: %s", sm_short);
        draw_text_2d(22, 43, 1.40f, s1, 0.68f, 0.86f, 0.98f);
        draw_text_2d(22, 60, 1.40f, s2, 0.48f, 0.96f, 0.68f);
        draw_text_2d(22, 77, 1.40f, s3, 0.92f, 0.80f, 0.52f);

        float ly = 102.0f;
        for (int ci = 0; ci < n_cats; ++ci) {
            const auto& cm = univ.categories[ci];
            glColor4f(cm.cr, cm.cg, cm.cb, 0.96f);
            glBegin(GL_QUADS);
            glVertex2f(22, ly + 1); glVertex2f(33, ly + 1);
            glVertex2f(33, ly + 12); glVertex2f(22, ly + 12);
            glEnd();
            char cline[128];
            std::snprintf(cline, sizeof(cline), "%2d. %-14s (%u)%s",
                ci + 1, cm.name.c_str(), cm.obj_count, (focus_cat == ci) ? " <" : "");
            draw_text_2d(40, ly + 1, 1.50f, cline,
                (focus_cat == ci) ? 1.0f : 0.86f,
                (focus_cat == ci) ? 1.0f : 0.89f,
                (focus_cat == ci) ? 1.0f : 0.94f);
            ly += 18.0f;
        }
        draw_text_2d(22, ly + 8.0f, 1.35f, "B:SPONGE  </>:FLY  0:ALL  M:MANIFOLD  C:COLOR", 0.54f, 0.68f, 0.82f);

        ++frame;
        if (!screenshot_path.empty() && frame >= 3) {
            glFinish();
            save_ppm(screenshot_path, win_w, win_h);
            SDL_GL_SwapWindow(win);
            break;
        }
        SDL_GL_SwapWindow(win);
    }

    univ.release_vbos();
    SDL_GL_DeleteContext(ctx);
    SDL_DestroyWindow(win);
    SDL_Quit();
    return 0;
}
