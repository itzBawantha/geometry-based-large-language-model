#pragma once

// =============================================================================
// GLLM Unified 3D Concept Universe Binary Format (`GUNI` v1)
//
// Packs ALL pre-positioned, non-overlapping 3D colored point clouds, category
// manifold metadata, and human English descriptions into ONE compact sequential
// binary file (< 75 MB for 365 full-res 16,384-pt scans = 5.98M points!).
//
// Vertex storage: 12 bytes/point:
//   - int16_t qx, qy, qz : normalized unit-sphere coordinates in [-32767, +32767]
//                          (65,535^3 sub-voxel precision across the universe sphere!)
//   - int8_t  nx, ny, nz : unit surface normal in [-127, +127]
//   - uint8_t r, g, b    : exact 8-bit RGB surface color
// =============================================================================

#include <cstdint>

namespace gllm {

static constexpr char     kUniverseMagic[4] = {'G', 'U', 'N', 'I'};
static constexpr uint32_t kUniverseVersion  = 1u;

#pragma pack(push, 1)
struct UniverseBinHeader {
    char     magic[4];           // "GUNI"
    uint32_t version;            // 1
    uint32_t num_categories;     // e.g. 19
    uint32_t num_objects;        // e.g. 365
    uint64_t num_points;         // e.g. 5,980,160
    uint32_t sponge_grid;        // e.g. 96 (solid uncarved sponge resolution)
    uint32_t flags;              // reserved (0)
    uint64_t text_blob_bytes;    // UTF-8 annotation string table size
};

struct UniverseCatRec {
    char     name[32];           // null-terminated category name (e.g. "apple")
    float    cx, cy, cz;         // manifold center inside unit sphere
    float    radius;             // non-overlapping manifold radius
    float    cr, cg, cb;         // manifold display color
    uint32_t obj_offset;         // first object index in UniverseObjRec[]
    uint32_t obj_count;          // number of scans in this category
    uint64_t pt_offset;          // first point index in PackedPoint[]
    uint64_t pt_count;           // total points across all scans in this category
};

struct UniverseObjRec {
    char     obj_id[32];         // e.g. "apple_001"
    uint32_t cat_idx;            // index into UniverseCatRec[]
    float    cx, cy, cz;         // object center inside its category manifold
    float    radius;             // object bounding-sphere radius (non-overlapping)
    uint64_t pt_offset;          // first point index in PackedPoint[]
    uint32_t pt_count;           // points in this scan (e.g. 16384)
    uint32_t summary_off;        // byte offset in text_blob
    uint32_t summary_len;        // byte length
    uint32_t appearance_off;     // byte offset in text_blob
    uint32_t appearance_len;     // byte length
    uint32_t material_off;       // byte offset in text_blob
    uint32_t material_len;       // byte length
};

struct PackedPoint {
    int16_t qx, qy, qz;          // 6 bytes: world pos * 32767.0f
    int8_t  nx, ny, nz;          // 3 bytes: unit normal * 127.0f
    uint8_t r, g, b;             // 3 bytes: exact RGB color
};
#pragma pack(pop)

static_assert(sizeof(UniverseBinHeader) == 40, "UniverseBinHeader size mismatch");
static_assert(sizeof(UniverseCatRec)    == 84, "UniverseCatRec size mismatch");
static_assert(sizeof(UniverseObjRec)    == 88, "UniverseObjRec size mismatch");
static_assert(sizeof(PackedPoint)       == 12, "PackedPoint must be 12 bytes");

} // namespace gllm
