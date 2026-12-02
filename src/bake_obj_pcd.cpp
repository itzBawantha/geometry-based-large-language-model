// =============================================================================
// bake_obj_pcd — Ultra-fast C++17 Textured OBJ -> Binary Colored 3D PLY Baker
//
// Reads a textured OmniObject3D scan (`Scan.obj` + `Scan.mtl` + `Scan.jpg`),
// samples N area-weighted 3D surface points with interpolated normals & bilinear
// RGB texture colors, centers & normalizes into the unit sphere (preserving
// raw metric center & radius in PLY comments), and writes a compact 27 B/pt
// binary little-endian PLY (`x y z nx ny nz red green blue`).
// =============================================================================

#include <cstddef>
#include <cstdio>
#include <jpeglib.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

struct Vec3 { float x, y, z; };
struct Vec2 { float u, v; };
struct RGB  { uint8_t r, g, b; };

struct Texture {
    int w = 0, h = 0;
    std::vector<RGB> px;

    bool load_jpeg(const std::string& path) {
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;
        jpeg_decompress_struct cinfo{};
        jpeg_error_mgr jerr{};
        cinfo.err = jpeg_std_error(&jerr);
        jpeg_create_decompress(&cinfo);
        jpeg_stdio_src(&cinfo, fp);
        if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
            jpeg_destroy_decompress(&cinfo);
            std::fclose(fp);
            return false;
        }
        cinfo.out_color_space = JCS_RGB;
        jpeg_start_decompress(&cinfo);
        w = static_cast<int>(cinfo.output_width);
        h = static_cast<int>(cinfo.output_height);
        px.resize(static_cast<size_t>(w) * h);
        std::vector<JSAMPLE> row(static_cast<size_t>(w) * 3);
        while (cinfo.output_scanline < cinfo.output_height) {
            JSAMPROW ptr = row.data();
            int y = static_cast<int>(cinfo.output_scanline);
            jpeg_read_scanlines(&cinfo, &ptr, 1);
            RGB* dst = &px[static_cast<size_t>(y) * w];
            for (int x = 0; x < w; ++x) {
                dst[x] = {row[x * 3 + 0], row[x * 3 + 1], row[x * 3 + 2]};
            }
        }
        jpeg_finish_decompress(&cinfo);
        jpeg_destroy_decompress(&cinfo);
        std::fclose(fp);
        return w > 0 && h > 0;
    }

    RGB sample(float u, float v) const {
        if (w <= 0 || h <= 0) return {180, 180, 180};
        // OBJ texture coordinates: u in [0,1] left->right, v in [0,1] bottom->top
        u = u - std::floor(u);
        v = v - std::floor(v);
        float fx = u * (w - 1);
        float fy = (1.0f - v) * (h - 1);
        int x0 = std::clamp(static_cast<int>(fx), 0, w - 1);
        int y0 = std::clamp(static_cast<int>(fy), 0, h - 1);
        int x1 = std::min(w - 1, x0 + 1);
        int y1 = std::min(h - 1, y0 + 1);
        float tx = fx - x0, ty = fy - y0;
        const RGB& c00 = px[static_cast<size_t>(y0) * w + x0];
        const RGB& c10 = px[static_cast<size_t>(y0) * w + x1];
        const RGB& c01 = px[static_cast<size_t>(y1) * w + x0];
        const RGB& c11 = px[static_cast<size_t>(y1) * w + x1];
        auto b = [&](uint8_t a, uint8_t c, uint8_t d, uint8_t e) -> uint8_t {
            float val = (a * (1 - tx) + c * tx) * (1 - ty) + (d * (1 - tx) + e * tx) * ty;
            return static_cast<uint8_t>(std::clamp(static_cast<int>(val + 0.5f), 0, 255));
        };
        return {b(c00.r, c10.r, c01.r, c11.r),
                b(c00.g, c10.g, c01.g, c11.g),
                b(c00.b, c10.b, c01.b, c11.b)};
    }
};

struct Tri {
    int v[3];
    int vt[3];
    int vn[3];
    int mat_id;
};

#pragma pack(push, 1)
struct PlyVertex {
    float x, y, z;
    float nx, ny, nz;
    uint8_t r, g, b;
};
#pragma pack(pop)
static_assert(sizeof(PlyVertex) == 27, "PlyVertex must be 27 bytes");

static std::string dirname_of(const std::string& p) {
    size_t pos = p.find_last_of("/\\");
    return (pos == std::string::npos) ? "." : p.substr(0, pos);
}

static void parse_mtl(const std::string& mtl_path,
                      std::unordered_map<std::string, int>& mat_to_tex,
                      std::vector<Texture>& textures) {
    std::ifstream ifs(mtl_path);
    if (!ifs) return;
    std::string dir = dirname_of(mtl_path);
    std::string line, cur_mat;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t s = line.find_first_not_of(" \t");
        if (s == std::string::npos || line[s] == '#') continue;
        std::istringstream iss(line.substr(s));
        std::string key;
        iss >> key;
        if (key == "newmtl") {
            iss >> cur_mat;
        } else if (key == "map_Kd" && !cur_mat.empty()) {
            std::string tex_name;
            std::getline(iss, tex_name);
            size_t ts = tex_name.find_first_not_of(" \t");
            if (ts != std::string::npos) {
                tex_name = tex_name.substr(ts);
                // Strip optional options if any; take last token if space-separated? Handle spaces in filename cleanly.
                std::string full = dir + "/" + tex_name;
                Texture tex;
                if (tex.load_jpeg(full)) {
                    int idx = static_cast<int>(textures.size());
                    textures.push_back(std::move(tex));
                    mat_to_tex[cur_mat] = idx;
                }
            }
        }
    }
}

static inline int resolve_idx(int idx, int n) {
    if (idx > 0) return idx - 1;
    if (idx < 0) return n + idx;
    return -1;
}

static inline void parse_face_token(const char* tok, int nv, int nvt, int nvn, int& vi, int& vti, int& vni) {
    vi = vti = vni = -1;
    const char* s1 = std::strchr(tok, '/');
    if (!s1) {
        vi = resolve_idx(std::atoi(tok), nv);
        return;
    }
    vi = resolve_idx(std::atoi(tok), nv);
    const char* s2 = std::strchr(s1 + 1, '/');
    if (!s2) {
        if (s1[1] != '\0') vti = resolve_idx(std::atoi(s1 + 1), nvt);
    } else {
        if (s2 > s1 + 1) vti = resolve_idx(std::atoi(s1 + 1), nvt);
        if (s2[1] != '\0') vni = resolve_idx(std::atoi(s2 + 1), nvn);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: bake_obj_pcd <Scan.obj> <out.ply> [num_points=16384]\n";
        return 1;
    }
    std::string obj_path = argv[1];
    std::string out_path = argv[2];
    int num_pts = (argc >= 4) ? std::max(64, std::atoi(argv[3])) : 16384;

    FILE* fp = std::fopen(obj_path.c_str(), "rb");
    if (!fp) {
        std::cerr << "[ERROR] Cannot open OBJ: " << obj_path << "\n";
        return 1;
    }

    std::string dir = dirname_of(obj_path);
    std::vector<Vec3> verts;  verts.reserve(100000);
    std::vector<Vec2> uvs;    uvs.reserve(100000);
    std::vector<Vec3> norms;  norms.reserve(100000);
    std::vector<Tri>  tris;   tris.reserve(180000);

    std::unordered_map<std::string, int> mat_to_tex;
    std::vector<Texture> textures;
    int cur_mat_id = -1;

    char line_buf[2048];
    while (std::fgets(line_buf, sizeof(line_buf), fp)) {
        char* p = line_buf;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '\0' || *p == '#' || *p == '\n' || *p == '\r') continue;

        if (p[0] == 'v' && p[1] == ' ') {
            float x, y, z;
            if (std::sscanf(p + 2, "%f %f %f", &x, &y, &z) == 3) verts.push_back({x, y, z});
        } else if (p[0] == 'v' && p[1] == 't' && p[2] == ' ') {
            float u, v;
            if (std::sscanf(p + 3, "%f %f", &u, &v) == 2) uvs.push_back({u, v});
        } else if (p[0] == 'v' && p[1] == 'n' && p[2] == ' ') {
            float x, y, z;
            if (std::sscanf(p + 3, "%f %f %f", &x, &y, &z) == 3) norms.push_back({x, y, z});
        } else if (p[0] == 'f' && p[1] == ' ') {
            int nv = static_cast<int>(verts.size());
            int nvt = static_cast<int>(uvs.size());
            int nvn = static_cast<int>(norms.size());
            int fv[16], fvt[16], fvn[16];
            int k = 0;
            char* cur = p + 2;
            while (*cur && k < 16) {
                while (*cur == ' ' || *cur == '\t') ++cur;
                if (*cur == '\0' || *cur == '\n' || *cur == '\r') break;
                char* start = cur;
                while (*cur && *cur != ' ' && *cur != '\t' && *cur != '\n' && *cur != '\r') ++cur;
                char saved = *cur; *cur = '\0';
                parse_face_token(start, nv, nvt, nvn, fv[k], fvt[k], fvn[k]);
                *cur = saved;
                if (fv[k] >= 0 && fv[k] < nv) ++k;
            }
            for (int t = 1; t + 1 < k; ++t) {
                tris.push_back({{fv[0], fv[t], fv[t + 1]},
                                {fvt[0], fvt[t], fvt[t + 1]},
                                {fvn[0], fvn[t], fvn[t + 1]},
                                cur_mat_id});
            }
        } else if (std::strncmp(p, "mtllib ", 7) == 0) {
            std::string mname(p + 7);
            while (!mname.empty() && (mname.back() == '\n' || mname.back() == '\r' || mname.back() == ' ')) mname.pop_back();
            parse_mtl(dir + "/" + mname, mat_to_tex, textures);
        } else if (std::strncmp(p, "usemtl ", 7) == 0) {
            std::string mname(p + 7);
            while (!mname.empty() && (mname.back() == '\n' || mname.back() == '\r' || mname.back() == ' ')) mname.pop_back();
            auto it = mat_to_tex.find(mname);
            cur_mat_id = (it != mat_to_tex.end()) ? it->second : (textures.empty() ? -1 : 0);
        }
    }
    std::fclose(fp);

    // Fallback: if MTL didn't load a texture, try Scan.jpg directly in the same folder
    if (textures.empty()) {
        Texture fallback;
        if (fallback.load_jpeg(dir + "/Scan.jpg")) {
            textures.push_back(std::move(fallback));
        }
    }

    if (tris.empty() || verts.empty()) {
        std::cerr << "[ERROR] Empty mesh: " << obj_path << "\n";
        return 1;
    }

    // Build triangle area CDF for uniform area-weighted surface sampling
    std::vector<double> cdf(tris.size());
    double total_area = 0.0;
    for (size_t i = 0; i < tris.size(); ++i) {
        const Vec3& a = verts[tris[i].v[0]];
        const Vec3& b = verts[tris[i].v[1]];
        const Vec3& c = verts[tris[i].v[2]];
        double e1x = b.x - a.x, e1y = b.y - a.y, e1z = b.z - a.z;
        double e2x = c.x - a.x, e2y = c.y - a.y, e2z = c.z - a.z;
        double cx = e1y * e2z - e1z * e2y;
        double cy = e1z * e2x - e1x * e2z;
        double cz = e1x * e2y - e1y * e2x;
        double area = 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
        total_area += area;
        cdf[i] = total_area;
    }
    if (total_area <= 0.0) {
        std::cerr << "[ERROR] Zero surface area: " << obj_path << "\n";
        return 1;
    }

    // Sample N deterministic points across surface area
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<PlyVertex> out_pts(num_pts);

    double cx_sum = 0.0, cy_sum = 0.0, cz_sum = 0.0;
    for (int i = 0; i < num_pts; ++i) {
        // Stratified area sampling across CDF for even spatial coverage
        double target = ((i + uni(rng)) / num_pts) * total_area;
        size_t ti = static_cast<size_t>(std::lower_bound(cdf.begin(), cdf.end(), target) - cdf.begin());
        if (ti >= tris.size()) ti = tris.size() - 1;
        const Tri& tr = tris[ti];

        double r1 = std::sqrt(uni(rng));
        double r2 = uni(rng);
        float w0 = static_cast<float>(1.0 - r1);
        float w1 = static_cast<float>(r1 * (1.0 - r2));
        float w2 = static_cast<float>(r1 * r2);

        const Vec3& p0 = verts[tr.v[0]];
        const Vec3& p1 = verts[tr.v[1]];
        const Vec3& p2 = verts[tr.v[2]];
        float px = w0 * p0.x + w1 * p1.x + w2 * p2.x;
        float py = w0 * p0.y + w1 * p1.y + w2 * p2.y;
        float pz = w0 * p0.z + w1 * p1.z + w2 * p2.z;

        // Normal: interpolate vertex normals if present, else geometric face normal
        float nx, ny, nz;
        if (tr.vn[0] >= 0 && tr.vn[1] >= 0 && tr.vn[2] >= 0) {
            const Vec3& n0 = norms[tr.vn[0]];
            const Vec3& n1 = norms[tr.vn[1]];
            const Vec3& n2 = norms[tr.vn[2]];
            nx = w0 * n0.x + w1 * n1.x + w2 * n2.x;
            ny = w0 * n0.y + w1 * n1.y + w2 * n2.y;
            nz = w0 * n0.z + w1 * n1.z + w2 * n2.z;
        } else {
            float e1x = p1.x - p0.x, e1y = p1.y - p0.y, e1z = p1.z - p0.z;
            float e2x = p2.x - p0.x, e2y = p2.y - p0.y, e2z = p2.z - p0.z;
            nx = e1y * e2z - e1z * e2y;
            ny = e1z * e2x - e1x * e2z;
            nz = e1x * e2y - e1y * e2x;
        }
        float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nlen > 1e-8f) { nx /= nlen; ny /= nlen; nz /= nlen; }
        else { nx = 0.0f; ny = 1.0f; nz = 0.0f; }

        // Color from UV texture
        RGB col{180, 180, 180};
        int tid = (tr.mat_id >= 0 && tr.mat_id < static_cast<int>(textures.size()))
                      ? tr.mat_id
                      : (textures.empty() ? -1 : 0);
        if (tid >= 0 && tr.vt[0] >= 0 && tr.vt[1] >= 0 && tr.vt[2] >= 0) {
            const Vec2& t0 = uvs[tr.vt[0]];
            const Vec2& t1 = uvs[tr.vt[1]];
            const Vec2& t2 = uvs[tr.vt[2]];
            float tu = w0 * t0.u + w1 * t1.u + w2 * t2.u;
            float tv = w0 * t0.v + w1 * t1.v + w2 * t2.v;
            col = textures[tid].sample(tu, tv);
        }

        out_pts[i] = {px, py, pz, nx, ny, nz, col.r, col.g, col.b};
        cx_sum += px; cy_sum += py; cz_sum += pz;
    }

    // Center & normalize into unit sphere (saving exact raw metric centroid & radius in PLY header)
    float cx = static_cast<float>(cx_sum / num_pts);
    float cy = static_cast<float>(cy_sum / num_pts);
    float cz = static_cast<float>(cz_sum / num_pts);
    float max_r = 1e-6f;
    for (auto& pt : out_pts) {
        pt.x -= cx; pt.y -= cy; pt.z -= cz;
        float r = std::sqrt(pt.x * pt.x + pt.y * pt.y + pt.z * pt.z);
        if (r > max_r) max_r = r;
    }
    float inv_r = 1.0f / max_r;
    for (auto& pt : out_pts) {
        pt.x *= inv_r; pt.y *= inv_r; pt.z *= inv_r;
    }

    // Write compact binary little-endian PLY
    FILE* ofp = std::fopen(out_path.c_str(), "wb");
    if (!ofp) {
        std::cerr << "[ERROR] Cannot write PLY: " << out_path << "\n";
        return 1;
    }
    std::fprintf(ofp,
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment source %s\n"
        "comment raw_center %.6f %.6f %.6f\n"
        "comment raw_radius %.6f\n"
        "element vertex %d\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n",
        obj_path.c_str(), cx, cy, cz, max_r, num_pts);
    std::fwrite(out_pts.data(), sizeof(PlyVertex), out_pts.size(), ofp);
    std::fclose(ofp);
    return 0;
}
