// =============================================================================
// GLLM — Spherical 3D Lattice Visualizer for Sparse Gradient-Weighted Point Clouds
//
// Supports Single-Sphere and 2x2 Quad-Sphere live comparison (`M` key or `--quad`):
//   - Border flood-fill preserves interior highlights & white objects (e.g. plate)
//   - Multi-scale luminance gradients + high-pass relief recover surface ridges
//   - Gradient-weighted sampling concentrates lattice points on edges/embossings
//   - Measures exact CPU decode + lattice build timing and compression ratio
// =============================================================================

#include <SDL2/SDL.h>
#include <GL/gl.h>
#include <jpeglib.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <queue>
#include <string>
#include <vector>

struct RGB {
    uint8_t r, g, b;
};

struct Image {
    int w = 0, h = 0;
    std::vector<RGB> px;
};

static bool load_jpeg(const std::string& path, Image& out) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        std::cerr << "[ERROR] Cannot open JPEG: " << path << "\n";
        return false;
    }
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
    out.w = static_cast<int>(cinfo.output_width);
    out.h = static_cast<int>(cinfo.output_height);
    out.px.resize(static_cast<size_t>(out.w) * out.h);
    std::vector<JSAMPLE> row(static_cast<size_t>(out.w) * 3);
    while (cinfo.output_scanline < cinfo.output_height) {
        JSAMPROW ptr = row.data();
        int y = static_cast<int>(cinfo.output_scanline);
        jpeg_read_scanlines(&cinfo, &ptr, 1);
        RGB* dst = &out.px[static_cast<size_t>(y) * out.w];
        for (int x = 0; x < out.w; ++x) {
            dst[x] = {row[x * 3 + 0], row[x * 3 + 1], row[x * 3 + 2]};
        }
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    std::fclose(fp);
    return true;
}

static inline float luma(const RGB& c) {
    return (0.299f * c.r + 0.587f * c.g + 0.114f * c.b) / 255.0f;
}

static inline bool is_bg_white(const RGB& c) {
    return c.r >= 243 && c.g >= 243 && c.b >= 243;
}

static void find_fg_bbox(const Image& img, int& x0, int& y0, int& x1, int& y1) {
    const int cw = 256, ch = 256;
    std::vector<uint8_t> bg(cw * ch, 0);
    std::queue<int> q;
    auto sample = [&](int cx, int cy) -> RGB {
        int sx = std::min(img.w - 1, (cx * img.w) / cw);
        int sy = std::min(img.h - 1, (cy * img.h) / ch);
        return img.px[static_cast<size_t>(sy) * img.w + sx];
    };
    auto push_if = [&](int cx, int cy) {
        int idx = cy * cw + cx;
        if (!bg[idx] && is_bg_white(sample(cx, cy))) {
            bg[idx] = 1;
            q.push(idx);
        }
    };
    for (int x = 0; x < cw; ++x) { push_if(x, 0); push_if(x, ch - 1); }
    for (int y = 0; y < ch; ++y) { push_if(0, y); push_if(cw - 1, y); }
    const int dx[4] = {1, -1, 0, 0}, dy[4] = {0, 0, 1, -1};
    while (!q.empty()) {
        int idx = q.front(); q.pop();
        int cx = idx % cw, cy = idx / cw;
        for (int k = 0; k < 4; ++k) {
            int nx = cx + dx[k], ny = cy + dy[k];
            if (nx >= 0 && nx < cw && ny >= 0 && ny < ch) push_if(nx, ny);
        }
    }
    int bx0 = cw, by0 = ch, bx1 = 0, by1 = 0;
    for (int y = 0; y < ch; ++y) {
        for (int x = 0; x < cw; ++x) {
            if (!bg[y * cw + x]) {
                bx0 = std::min(bx0, x); by0 = std::min(by0, y);
                bx1 = std::max(bx1, x); by1 = std::max(by1, y);
            }
        }
    }
    if (bx0 >= bx1 || by0 >= by1) {
        x0 = 0; y0 = 0; x1 = img.w - 1; y1 = img.h - 1;
        return;
    }
    int fx0 = (bx0 * img.w) / cw, fy0 = (by0 * img.h) / ch;
    int fx1 = ((bx1 + 1) * img.w) / cw, fy1 = ((by1 + 1) * img.h) / ch;
    int bw = fx1 - fx0, bh = fy1 - fy0;
    int side = static_cast<int>(std::max(bw, bh) * 1.08f);
    int cx = (fx0 + fx1) / 2, cy = (fy0 + fy1) / 2;
    x0 = cx - side / 2; y0 = cy - side / 2;
    x1 = x0 + side;     y1 = y0 + side;
}

static RGB sample_bilinear(const Image& img, float fx, float fy) {
    if (fx < 0 || fy < 0 || fx >= img.w - 1 || fy >= img.h - 1) return {255, 255, 255};
    int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
    float tx = fx - ix, ty = fy - iy;
    auto at = [&](int x, int y) -> const RGB& { return img.px[static_cast<size_t>(y) * img.w + x]; };
    const RGB& c00 = at(ix, iy);
    const RGB& c10 = at(ix + 1, iy);
    const RGB& c01 = at(ix, iy + 1);
    const RGB& c11 = at(ix + 1, iy + 1);
    auto interp = [&](uint8_t a, uint8_t b, uint8_t c, uint8_t d) -> uint8_t {
        float v = (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
        return static_cast<uint8_t>(std::clamp(static_cast<int>(v + 0.5f), 0, 255));
    };
    return {interp(c00.r, c10.r, c01.r, c11.r),
            interp(c00.g, c10.g, c01.g, c11.g),
            interp(c00.b, c10.b, c01.b, c11.b)};
}

struct LatticePoint {
    int16_t ix, iy, iz_relief, iz_pure, iz_flat;
    float x, y;
    float z_relief, z_pure, z_flat;
    float r, g, b;
    float nr, ng, nb;
    float hr, hg, hb;
    float gx, gy, gmag;
    float importance;
    uint8_t is_edge_anchor;
    uint32_t hash_rank;
};

enum SampleMode { MODE_SPARSE_GRAD = 0, MODE_DENSE = 1, MODE_UNIFORM_SPARSE = 2 };
enum ColorMode  { COLOR_RGB = 0, COLOR_GRAD_NORMAL = 1, COLOR_HEATMAP = 2 };
enum DepthMode  { DEPTH_RELIEF_DOME = 0, DEPTH_PURE_RELIEF = 1, DEPTH_FLAT = 2 };

struct SceneData {
    static constexpr int GRID  = 200;
    static constexpr int LAT_R = 96; // 193^3 integer lattice inside unit sphere

    std::string label;
    std::string path;
    int orig_w = 0, orig_h = 0;
    double decode_ms = 0.0;
    double build_ms  = 0.0;
    std::vector<LatticePoint> pts;

    int count_kept(float thresh) const {
        int c = 0;
        for (const auto& p : pts) {
            if (p.importance >= thresh || p.is_edge_anchor) ++c;
        }
        return c;
    }

    bool build_from_image(const std::string& name, const std::string& filepath) {
        using clk = std::chrono::steady_clock;
        auto t0 = clk::now();
        Image img;
        if (!load_jpeg(filepath, img)) return false;
        auto t1 = clk::now();
        orig_w = img.w; orig_h = img.h;
        label = name;
        path  = filepath;

        int bx0, by0, bx1, by1;
        find_fg_bbox(img, bx0, by0, bx1, by1);
        const float span = static_cast<float>(std::max(1, bx1 - bx0));

        std::vector<RGB> grid(GRID * GRID);
        std::vector<float> lum(GRID * GRID, 1.0f);
        for (int y = 0; y < GRID; ++y) {
            float sy = by0 + (y + 0.5f) * span / GRID;
            for (int x = 0; x < GRID; ++x) {
                float sx = bx0 + (x + 0.5f) * span / GRID;
                RGB c = sample_bilinear(img, sx, sy);
                grid[y * GRID + x] = c;
                lum[y * GRID + x] = luma(c);
            }
        }

        std::vector<uint8_t> is_bg(GRID * GRID, 0);
        std::queue<int> q;
        auto push_bg = [&](int x, int y) {
            int i = y * GRID + x;
            if (!is_bg[i] && is_bg_white(grid[i])) { is_bg[i] = 1; q.push(i); }
        };
        for (int x = 0; x < GRID; ++x) { push_bg(x, 0); push_bg(x, GRID - 1); }
        for (int y = 0; y < GRID; ++y) { push_bg(0, y); push_bg(GRID - 1, y); }
        const int dx4[4] = {1, -1, 0, 0}, dy4[4] = {0, 0, 1, -1};
        while (!q.empty()) {
            int i = q.front(); q.pop();
            int x = i % GRID, y = i / GRID;
            for (int k = 0; k < 4; ++k) {
                int nx = x + dx4[k], ny = y + dy4[k];
                if (nx >= 0 && nx < GRID && ny >= 0 && ny < GRID) push_bg(nx, ny);
            }
        }

        std::vector<int> dist(GRID * GRID, -1);
        std::queue<int> dq;
        for (int i = 0; i < GRID * GRID; ++i) {
            if (is_bg[i]) { dist[i] = 0; dq.push(i); }
        }
        int max_dist = 1;
        while (!dq.empty()) {
            int i = dq.front(); dq.pop();
            int x = i % GRID, y = i / GRID;
            int nd = dist[i] + 1;
            for (int k = 0; k < 4; ++k) {
                int nx = x + dx4[k], ny = y + dy4[k];
                if (nx >= 0 && nx < GRID && ny >= 0 && ny < GRID) {
                    int ni = ny * GRID + nx;
                    if (dist[ni] < 0) {
                        dist[ni] = nd;
                        max_dist = std::max(max_dist, nd);
                        dq.push(ni);
                    }
                }
            }
        }

        auto masked_blur = [&](int rad) {
            std::vector<float> tmp(GRID * GRID, 0.0f), out(GRID * GRID, 0.0f);
            for (int y = 0; y < GRID; ++y) {
                for (int x = 0; x < GRID; ++x) {
                    if (is_bg[y * GRID + x]) continue;
                    float s = 0.0f; int c = 0;
                    for (int k = -rad; k <= rad; ++k) {
                        int nx = std::clamp(x + k, 0, GRID - 1);
                        if (!is_bg[y * GRID + nx]) { s += lum[y * GRID + nx]; ++c; }
                    }
                    tmp[y * GRID + x] = c ? s / c : lum[y * GRID + x];
                }
            }
            for (int y = 0; y < GRID; ++y) {
                for (int x = 0; x < GRID; ++x) {
                    if (is_bg[y * GRID + x]) continue;
                    float s = 0.0f; int c = 0;
                    for (int k = -rad; k <= rad; ++k) {
                        int ny = std::clamp(y + k, 0, GRID - 1);
                        if (!is_bg[ny * GRID + x]) { s += tmp[ny * GRID + x]; ++c; }
                    }
                    out[y * GRID + x] = c ? s / c : tmp[y * GRID + x];
                }
            }
            return out;
        };
        std::vector<float> blur_fine = masked_blur(4);
        std::vector<float> blur_med  = masked_blur(12);

        std::vector<float> gx_arr(GRID * GRID, 0.0f);
        std::vector<float> gy_arr(GRID * GRID, 0.0f);
        std::vector<float> gm_arr(GRID * GRID, 0.0f);
        std::vector<float> rel_arr(GRID * GRID, 0.0f);
        std::vector<float> fg_gvals;
        fg_gvals.reserve(GRID * GRID);

        auto lum_safe = [&](int x, int y, float fallback) -> float {
            x = std::clamp(x, 0, GRID - 1);
            y = std::clamp(y, 0, GRID - 1);
            return is_bg[y * GRID + x] ? fallback : lum[y * GRID + x];
        };

        for (int y = 1; y < GRID - 1; ++y) {
            for (int x = 1; x < GRID - 1; ++x) {
                int i = y * GRID + x;
                if (is_bg[i]) continue;
                float c0 = lum[i];
                float tl = lum_safe(x - 1, y - 1, c0), tc = lum_safe(x, y - 1, c0), tr = lum_safe(x + 1, y - 1, c0);
                float ml = lum_safe(x - 1, y,     c0),                               mr = lum_safe(x + 1, y,     c0);
                float bl = lum_safe(x - 1, y + 1, c0), bc = lum_safe(x, y + 1, c0), br = lum_safe(x + 1, y + 1, c0);
                float gx = (tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl);
                float gy = (bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr);
                float gm = std::hypot(gx, gy);
                gx_arr[i] = gx; gy_arr[i] = gy; gm_arr[i] = gm;
                rel_arr[i] = (lum[i] - blur_fine[i]) * 0.65f + (lum[i] - blur_med[i]) * 0.35f;
                fg_gvals.push_back(gm);
            }
        }
        if (fg_gvals.empty()) return false;
        std::sort(fg_gvals.begin(), fg_gvals.end());
        float g_p97 = std::max(1e-4f, fg_gvals[static_cast<size_t>(fg_gvals.size() * 0.97)]);

        pts.clear();
        pts.reserve(fg_gvals.size());

        auto heatmap = [](float t, float& r, float& g, float& b) {
            t = std::clamp(t, 0.0f, 1.0f);
            if (t < 0.33f) {
                float u = t / 0.33f;
                r = 0.08f + 0.02f * u; g = 0.12f + 0.58f * u; b = 0.35f + 0.60f * u;
            } else if (t < 0.68f) {
                float u = (t - 0.33f) / 0.35f;
                r = 0.10f + 0.88f * u; g = 0.70f + 0.18f * u; b = 0.95f * (1.0f - u) + 0.12f * u;
            } else {
                float u = (t - 0.68f) / 0.32f;
                r = 0.98f + 0.02f * u; g = 0.88f + 0.12f * u; b = 0.12f + 0.85f * u;
            }
        };

        const float scale_xy = 0.84f;
        for (int y = 1; y < GRID - 1; ++y) {
            for (int x = 1; x < GRID - 1; ++x) {
                int i = y * GRID + x;
                if (is_bg[i]) continue;

                float nx = ((x + 0.5f) / GRID * 2.0f - 1.0f) * scale_xy;
                float ny = (1.0f - (y + 0.5f) / GRID * 2.0f) * scale_xy;
                float d_norm = std::sqrt(std::clamp(static_cast<float>(dist[i]) / max_dist, 0.0f, 1.0f));
                float gn = std::clamp(gm_arr[i] / g_p97, 0.0f, 1.5f);
                float rel = std::clamp(rel_arr[i] * 3.8f, -0.45f, 0.45f);

                float z_rel_raw  = 0.24f * d_norm + 0.22f * rel + 0.07f * std::min(gn, 1.0f) - 0.12f;
                float z_pure_raw = 0.32f * rel + 0.18f * std::min(gn, 1.0f) - 0.05f;
                float z_flat_raw = 0.0f;

                auto snap = [&](float fx, float fy, float fz, int16_t& ox, int16_t& oy, int16_t& oz) {
                    int lx = static_cast<int>(std::round(fx * LAT_R));
                    int ly = static_cast<int>(std::round(fy * LAT_R));
                    int lz = static_cast<int>(std::round(fz * LAT_R));
                    float r2 = static_cast<float>(lx * lx + ly * ly + lz * lz);
                    float maxr2 = static_cast<float>(LAT_R * LAT_R);
                    if (r2 > maxr2) {
                        float s = std::sqrt(maxr2 / r2) * 0.99f;
                        lx = static_cast<int>(std::round(lx * s));
                        ly = static_cast<int>(std::round(ly * s));
                        lz = static_cast<int>(std::round(lz * s));
                    }
                    ox = static_cast<int16_t>(lx);
                    oy = static_cast<int16_t>(ly);
                    oz = static_cast<int16_t>(lz);
                };

                LatticePoint lp{};
                int16_t tx, ty;
                snap(nx, ny, z_rel_raw,  lp.ix, lp.iy, lp.iz_relief);
                snap(nx, ny, z_pure_raw, tx, ty, lp.iz_pure);
                snap(nx, ny, z_flat_raw, tx, ty, lp.iz_flat);

                lp.x        = lp.ix        / static_cast<float>(LAT_R);
                lp.y        = lp.iy        / static_cast<float>(LAT_R);
                lp.z_relief = lp.iz_relief / static_cast<float>(LAT_R);
                lp.z_pure   = lp.iz_pure   / static_cast<float>(LAT_R);
                lp.z_flat   = lp.iz_flat   / static_cast<float>(LAT_R);

                const RGB& c = grid[i];
                lp.r = c.r / 255.0f; lp.g = c.g / 255.0f; lp.b = c.b / 255.0f;

                float gscale = 1.0f / std::max(0.08f, g_p97);
                float sxn = std::clamp(-gx_arr[i] * gscale, -1.0f, 1.0f);
                float syn = std::clamp( gy_arr[i] * gscale, -1.0f, 1.0f);
                float szn = std::sqrt(std::max(0.05f, 1.0f - 0.5f * (sxn * sxn + syn * syn)));
                float nlen = std::sqrt(sxn * sxn + syn * syn + szn * szn);
                lp.nr = 0.5f + 0.5f * (sxn / nlen);
                lp.ng = 0.5f + 0.5f * (syn / nlen);
                lp.nb = 0.5f + 0.5f * (szn / nlen);

                lp.gx = sxn / nlen; lp.gy = syn / nlen;
                lp.gmag = std::clamp(gn, 0.0f, 1.0f);
                heatmap(lp.gmag, lp.hr, lp.hg, lp.hb);

                bool boundary = (dist[i] <= 2);
                lp.importance = boundary
                    ? 1.0f
                    : std::clamp(0.72f * lp.gmag + 0.28f * std::min(1.0f, std::abs(rel) * 2.5f), 0.0f, 1.0f);
                lp.is_edge_anchor = ((x % 5 == 0) && (y % 5 == 0)) ? 1 : 0;

                uint32_t h = static_cast<uint32_t>(x * 73856093u ^ y * 19349663u);
                h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15;
                lp.hash_rank = h;

                pts.push_back(lp);
            }
        }
        auto t2 = clk::now();
        decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        build_ms  = std::chrono::duration<double, std::milli>(t2 - t1).count();
        return !pts.empty();
    }
};

struct Vec3 { float x, y, z; };
static std::vector<Vec3> build_ref_lattice(int steps_per_axis) {
    std::vector<Vec3> out;
    int half = steps_per_axis / 2;
    for (int iz = -half; iz <= half; ++iz)
        for (int iy = -half; iy <= half; ++iy)
            for (int ix = -half; ix <= half; ++ix) {
                float x = ix / static_cast<float>(half);
                float y = iy / static_cast<float>(half);
                float z = iz / static_cast<float>(half);
                if (x * x + y * y + z * z <= 0.96f * 0.96f) out.push_back({x, y, z});
            }
    return out;
}

static void draw_sphere_wireframe(float R) {
    glLineWidth(1.0f);
    const int segs = 64;
    const float pi = 3.14159265f;
    for (int k = -2; k <= 2; ++k) {
        float lat = (k * 30.0f) * pi / 180.0f;
        float cy = R * std::sin(lat), cr = R * std::cos(lat);
        glColor4f(0.18f, 0.55f, 0.72f, (k == 0) ? 0.42f : 0.17f);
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
        glColor4f(0.18f, 0.55f, 0.72f, (m == 0 || m == 3) ? 0.34f : 0.14f);
        glBegin(GL_LINE_LOOP);
        for (int i = 0; i < segs; ++i) {
            float a = (2.0f * pi * i) / segs;
            float cx = R * std::cos(a), cy = R * std::sin(a);
            glVertex3f(cx * ca, cy, cx * sa);
        }
        glEnd();
    }
    glBegin(GL_LINES);
    glColor4f(0.85f, 0.25f, 0.25f, 0.32f); glVertex3f(-R, 0, 0); glVertex3f(R, 0, 0);
    glColor4f(0.25f, 0.85f, 0.35f, 0.32f); glVertex3f(0, -R, 0); glVertex3f(0, R, 0);
    glColor4f(0.30f, 0.55f, 0.95f, 0.32f); glVertex3f(0, 0, -R); glVertex3f(0, 0, R);
    glEnd();
}

static void render_scene_viewport(
    const SceneData& scene, const std::vector<Vec3>& ref_lattice,
    int vx, int vy, int vw, int vh,
    float yaw, float pitch, float cam_dist,
    SampleMode sample_mode, ColorMode color_mode, DepthMode depth_mode,
    float grad_thresh, bool show_lattice, bool show_vectors, float pt_scale)
{
    glViewport(vx, vy, vw, vh);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    double aspect = static_cast<double>(vw) / std::max(1, vh);
    double fov = 42.0 * 3.1415926535 / 180.0;
    double znear = 0.05, zfar = 50.0;
    double top = znear * std::tan(fov * 0.5);
    double right = top * aspect;
    glFrustum(-right, right, -top, top, znear, zfar);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glTranslatef(0.0f, 0.0f, -cam_dist);
    glRotatef(pitch, 1.0f, 0.0f, 0.0f);
    glRotatef(yaw,   0.0f, 1.0f, 0.0f);

    draw_sphere_wireframe(1.0f);

    if (show_lattice) {
        glPointSize(2.2f * pt_scale);
        glColor4f(0.35f, 0.70f, 0.90f, 0.24f);
        glBegin(GL_POINTS);
        for (const auto& v : ref_lattice) glVertex3f(v.x, v.y, v.z);
        glEnd();
    }

    int total = static_cast<int>(scene.pts.size());
    int kept  = scene.count_kept(grad_thresh);
    uint32_t uni_cutoff = total ? static_cast<uint32_t>((static_cast<double>(kept) / total) * 4294967295.0) : 0u;

    auto z_of = [&](const LatticePoint& p) -> float {
        if (depth_mode == DEPTH_RELIEF_DOME) return p.z_relief;
        if (depth_mode == DEPTH_PURE_RELIEF) return p.z_pure;
        return p.z_flat;
    };
    auto set_color = [&](const LatticePoint& p, float alpha) {
        if (color_mode == COLOR_RGB) {
            float lift = (sample_mode == MODE_SPARSE_GRAD) ? (0.07f * p.gmag) : 0.0f;
            glColor4f(std::min(1.0f, p.r + lift), std::min(1.0f, p.g + lift), std::min(1.0f, p.b + lift), alpha);
        } else if (color_mode == COLOR_GRAD_NORMAL) {
            glColor4f(p.nr, p.ng, p.nb, alpha);
        } else {
            glColor4f(p.hr, p.hg, p.hb, alpha);
        }
    };

    glPointSize((sample_mode == MODE_DENSE ? 3.0f : 2.5f) * pt_scale);
    glBegin(GL_POINTS);
    for (const auto& p : scene.pts) {
        bool draw = false;
        if (sample_mode == MODE_DENSE) draw = (p.importance < grad_thresh);
        else if (sample_mode == MODE_SPARSE_GRAD) draw = (p.importance < grad_thresh && p.is_edge_anchor);
        else draw = (p.hash_rank <= uni_cutoff && p.importance < grad_thresh);
        if (!draw) continue;
        set_color(p, sample_mode == MODE_SPARSE_GRAD ? 0.65f : 0.92f);
        glVertex3f(p.x, p.y, z_of(p));
    }
    glEnd();

    glPointSize((sample_mode == MODE_DENSE ? 3.4f : 4.0f) * pt_scale);
    glBegin(GL_POINTS);
    for (const auto& p : scene.pts) {
        bool draw = false;
        if (sample_mode == MODE_DENSE) draw = (p.importance >= grad_thresh);
        else if (sample_mode == MODE_SPARSE_GRAD) draw = (p.importance >= grad_thresh);
        else draw = (p.hash_rank <= uni_cutoff && p.importance >= grad_thresh);
        if (!draw) continue;
        set_color(p, 0.98f);
        glVertex3f(p.x, p.y, z_of(p));
    }
    glEnd();

    if (show_vectors) {
        glLineWidth(1.1f);
        glBegin(GL_LINES);
        int stride = 0;
        for (const auto& p : scene.pts) {
            if (p.importance < std::max(grad_thresh, 0.32f)) continue;
            if ((++stride % 2) != 0) continue;
            float z = z_of(p);
            float len = 0.045f * (0.4f + 0.6f * p.gmag);
            glColor4f(0.25f, 0.95f, 0.95f, 0.78f);
            glVertex3f(p.x, p.y, z);
            glColor4f(1.0f, 0.85f, 0.25f, 0.90f);
            glVertex3f(p.x + p.gx * len, p.y + p.gy * len, z + 0.025f);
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
    for (int y = h - 1; y >= 0; --y) {
        std::fwrite(&buf[static_cast<size_t>(y) * w * 3], 1, static_cast<size_t>(w) * 3, fp);
    }
    std::fclose(fp);
}

int main(int argc, char** argv) {
    const std::string boss = "/run/media/liveuser/GLLM_DATA/gllm_datasets/extracted/boss";
    struct Preset { std::string name; std::string path; };
    std::vector<Preset> presets = {
        {"coffeecuplid01a", boss + "/BOSS_Non-Normative_JPG/coffeecuplid01a.jpg"},
        {"apple02a",        boss + "/BOSS_Non-Normative_JPG/apple02a.jpg"},
        {"cat",             boss + "/BOSS_Normative_v2_2014_JPG/cat.jpg"},
        {"bicycle",         boss + "/BOSS_Normative_v2_2014_JPG/bicycle.jpg"},
        {"car",             boss + "/BOSS_Normative_v2_2014_JPG/car.jpg"},
        {"butterfly",       boss + "/BOSS_Normative_v2_2014_JPG/butterfly.jpg"},
        {"plate01b",        boss + "/BOSS_Normative_v1_2010_JPG/plate01b.jpg"},
    };

    bool quad_mode = false;
    std::string screenshot_path;
    int start_idx = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--quad") quad_mode = true;
        else if (a == "--screenshot" && i + 1 < argc) screenshot_path = argv[++i];
        else if (a == "--index" && i + 1 < argc) start_idx = std::clamp(std::atoi(argv[++i]), 0, (int)presets.size() - 1);
    }

    // Preload all 7 diverse BOSS scenes & print exact timing + compression stats
    std::vector<SceneData> scenes(presets.size());
    float grad_thresh = 0.24f;
    std::cout << "\n=== BOSS -> Spherical 3D Lattice Benchmark (CPU, Single-Thread) ===\n";
    for (size_t i = 0; i < presets.size(); ++i) {
        if (!scenes[i].build_from_image(presets[i].name, presets[i].path)) return 1;
        int orig_px = scenes[i].orig_w * scenes[i].orig_h;
        int fg_pts  = static_cast<int>(scenes[i].pts.size());
        int sp_pts  = scenes[i].count_kept(grad_thresh);
        double pct_orig = 100.0 * sp_pts / std::max(1, orig_px);
        double ratio    = static_cast<double>(orig_px) / std::max(1, sp_pts);
        std::printf("  [%zu] %-16s | orig=%dx%d (4.00M px) -> fg=%5d -> sparse=%5d pts (%.2f%% of orig, %.0fx smaller) | decode=%.1fms build=%.1fms\n",
            i + 1, presets[i].name.c_str(), scenes[i].orig_w, scenes[i].orig_h,
            fg_pts, sp_pts, pct_orig, ratio, scenes[i].decode_ms, scenes[i].build_ms);
    }
    std::cout << std::flush;

    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        std::cerr << "SDL_Init failed: " << SDL_GetError() << "\n";
        return 1;
    }
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 1);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, 4);

    int win_w = 1400, win_h = 900;
    SDL_Window* win = SDL_CreateWindow(
        "GLLM Spherical 3D Lattice",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, win_w, win_h,
        SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE);
    if (!win) {
        std::cerr << "SDL_CreateWindow failed: " << SDL_GetError() << "\n";
        return 1;
    }
    SDL_GLContext ctx = SDL_GL_CreateContext(win);
    SDL_GL_SetSwapInterval(1);

    auto ref_lattice = build_ref_lattice(14);
    // Quad showcase: Top-Left=apple02a, Top-Right=cat, Bottom-Left=bicycle, Bottom-Right=car
    int quad_ids[4] = {1, 2, 3, 4};
    int cur_preset = start_idx;

    SampleMode sample_mode = MODE_SPARSE_GRAD;
    ColorMode  color_mode  = COLOR_RGB;
    DepthMode  depth_mode  = DEPTH_RELIEF_DOME;
    bool show_lattice = true;
    bool show_vectors = false;
    bool auto_rotate  = false;

    float yaw = -26.0f, pitch = 16.0f, cam_dist = 2.65f;
    bool dragging = false;
    int last_mx = 0, last_my = 0;

    auto update_title = [&]() {
        const char* sm_str = (sample_mode == MODE_SPARSE_GRAD) ? "SPARSE GRADIENT"
                           : (sample_mode == MODE_DENSE)       ? "DENSE (100%)"
                                                               : "UNIFORM SPARSE";
        const char* cm_str = (color_mode == COLOR_RGB)         ? "True RGB"
                           : (color_mode == COLOR_GRAD_NORMAL) ? "Surface Normals"
                                                               : "Gradient Heatmap";
        const char* dm_str = (depth_mode == DEPTH_RELIEF_DOME) ? "3D Relief+Dome"
                           : (depth_mode == DEPTH_PURE_RELIEF) ? "Pure Relief"
                                                               : "Flat Slice";
        char buf[360];
        if (quad_mode) {
            std::snprintf(buf, sizeof(buf),
                "GLLM Quad Sphere Lattice | TL:apple02a  TR:cat  BL:bicycle  BR:car | %s | Color:%s | Depth:%s | Thresh=%.2f (Press 1-7 single / M quad)",
                sm_str, cm_str, dm_str, grad_thresh);
        } else {
            const auto& s = scenes[cur_preset];
            int total = static_cast<int>(s.pts.size());
            int kept  = s.count_kept(grad_thresh);
            int shown = (sample_mode == MODE_DENSE) ? total : kept;
            std::snprintf(buf, sizeof(buf),
                "GLLM Sphere Lattice | [%d] %s | %s: %d/%d FG pts (%.2f%% of 4M px) | Color:%s | Depth:%s | Thresh=%.2f (M=Quad)",
                cur_preset + 1, s.label.c_str(), sm_str, shown, total, 100.0 * shown / 4000000.0, cm_str, dm_str, grad_thresh);
        }
        SDL_SetWindowTitle(win, buf);
    };

    std::cout << "\n=== Controls ===\n"
              << "  Drag / Scroll : Orbit 3D sphere(s) / Zoom\n"
              << "  M             : Toggle 2x2 Quad View (apple02a, cat, bicycle, car) vs Single View\n"
              << "  1-7           : Focus single object (1:coffeecuplid, 2:apple, 3:cat, 4:bicycle, 5:car, 6:butterfly, 7:plate)\n"
              << "  V / C / Z / G : Sample Mode / Color Mode / Depth Mode / Gradient Whiskers\n"
              << "  [ / ] / L     : Sparsity threshold / Toggle reference lattice\n\n" << std::flush;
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
                cam_dist = std::clamp(cam_dist - ev.wheel.y * 0.18f, 1.35f, 5.5f);
            } else if (ev.type == SDL_KEYDOWN) {
                SDL_Keycode k = ev.key.keysym.sym;
                if (k == SDLK_ESCAPE || k == SDLK_q) running = false;
                else if (k == SDLK_m) { quad_mode = !quad_mode; update_title(); }
                else if (k == SDLK_v) { sample_mode = static_cast<SampleMode>((sample_mode + 1) % 3); update_title(); }
                else if (k == SDLK_c) { color_mode  = static_cast<ColorMode>((color_mode + 1) % 3);   update_title(); }
                else if (k == SDLK_z) { depth_mode  = static_cast<DepthMode>((depth_mode + 1) % 3);   update_title(); }
                else if (k == SDLK_g) { show_vectors = !show_vectors; }
                else if (k == SDLK_l) { show_lattice = !show_lattice; }
                else if (k == SDLK_SPACE) { auto_rotate = !auto_rotate; }
                else if (k == SDLK_r) { yaw = -26.0f; pitch = 16.0f; cam_dist = 2.65f; }
                else if (k == SDLK_LEFTBRACKET)  { grad_thresh = std::max(0.04f, grad_thresh - 0.04f); update_title(); }
                else if (k == SDLK_RIGHTBRACKET) { grad_thresh = std::min(0.85f, grad_thresh + 0.04f); update_title(); }
                else if (k >= SDLK_1 && k <= SDLK_7) {
                    cur_preset = static_cast<int>(k - SDLK_1);
                    quad_mode = false;
                    update_title();
                }
            }
        }

        if (auto_rotate && !dragging) yaw += 0.35f;

        glViewport(0, 0, win_w, win_h);
        glClearColor(0.035f, 0.045f, 0.070f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glEnable(GL_DEPTH_TEST);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glEnable(GL_POINT_SMOOTH);
        glHint(GL_POINT_SMOOTH_HINT, GL_NICEST);

        if (quad_mode) {
            int hw = win_w / 2, hh = win_h / 2;
            // OpenGL origin is bottom-left: TL=(0,hh), TR=(hw,hh), BL=(0,0), BR=(hw,0)
            render_scene_viewport(scenes[quad_ids[0]], ref_lattice, 0,  hh, hw, win_h - hh, yaw, pitch, cam_dist, sample_mode, color_mode, depth_mode, grad_thresh, show_lattice, show_vectors, 0.78f);
            render_scene_viewport(scenes[quad_ids[1]], ref_lattice, hw, hh, win_w - hw, win_h - hh, yaw, pitch, cam_dist, sample_mode, color_mode, depth_mode, grad_thresh, show_lattice, show_vectors, 0.78f);
            render_scene_viewport(scenes[quad_ids[2]], ref_lattice, 0,  0,  hw, hh, yaw, pitch, cam_dist, sample_mode, color_mode, depth_mode, grad_thresh, show_lattice, show_vectors, 0.78f);
            render_scene_viewport(scenes[quad_ids[3]], ref_lattice, hw, 0,  win_w - hw, hh, yaw, pitch, cam_dist, sample_mode, color_mode, depth_mode, grad_thresh, show_lattice, show_vectors, 0.78f);

            // Clean divider crosshair between the 4 quadrants
            glViewport(0, 0, win_w, win_h);
            glDisable(GL_DEPTH_TEST);
            glMatrixMode(GL_PROJECTION); glLoadIdentity();
            glMatrixMode(GL_MODELVIEW);  glLoadIdentity();
            glLineWidth(1.5f);
            glColor4f(0.22f, 0.45f, 0.62f, 0.45f);
            glBegin(GL_LINES);
            glVertex2f(-1.0f, 0.0f); glVertex2f(1.0f, 0.0f);
            glVertex2f(0.0f, -1.0f); glVertex2f(0.0f, 1.0f);
            glEnd();
            glEnable(GL_DEPTH_TEST);
        } else {
            render_scene_viewport(scenes[cur_preset], ref_lattice, 0, 0, win_w, win_h, yaw, pitch, cam_dist, sample_mode, color_mode, depth_mode, grad_thresh, show_lattice, show_vectors, 1.0f);
        }

        ++frame;
        if (!screenshot_path.empty() && frame >= 3) {
            glFinish();
            save_ppm(screenshot_path, win_w, win_h);
            SDL_GL_SwapWindow(win);
            break;
        }
        SDL_GL_SwapWindow(win);
    }

    SDL_GL_DeleteContext(ctx);
    SDL_DestroyWindow(win);
    SDL_Quit();
    return 0;
}
