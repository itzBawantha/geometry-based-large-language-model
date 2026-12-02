// =============================================================================
// GLLM — True 3D Colored Point Cloud Spherical Lattice Visualizer
//
// Loads baked OmniObject3D binary PLY files (x, y, z, nx, ny, nz, R, G, B)
// alongside their English human annotations and renders them inside a 3D unit
// sphere with discrete integer lattice quantization, normal shading, and live
// category/object browsing as the stream-baker produces new categories.
// =============================================================================

#include <SDL2/SDL.h>
#include <GL/gl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

#pragma pack(push, 1)
struct PlyVertex {
    float x, y, z;
    float nx, ny, nz;
    uint8_t r, g, b;
};
#pragma pack(pop)
static_assert(sizeof(PlyVertex) == 27, "PlyVertex must be 27 bytes");

struct CloudPoint {
    float x, y, z;       // Continuous unit-sphere coords
    float lx, ly, lz;    // Quantized integer sphere-lattice coords
    float nx, ny, nz;    // Unit surface normal
    float r, g, b;       // True RGB [0,1]
    uint8_t unique_lat;  // 1 if unique occupied voxel in 193^3 lattice
};

struct CloudScene {
    static constexpr int LAT_R = 96; // 193^3 discrete integer sphere lattice

    std::string category;
    std::string obj_id;
    std::string summary;
    std::string path;
    float raw_radius = 0.0f;
    int unique_lattice_pts = 0;
    std::vector<CloudPoint> pts;

    bool load_ply(const std::string& cat, const std::string& id,
                  const std::string& ply_path, const std::string& ann_root) {
        FILE* fp = std::fopen(ply_path.c_str(), "rb");
        if (!fp) return false;

        int n_verts = 0;
        raw_radius = 0.0f;
        char line[512];
        bool ok_hdr = false;
        while (std::fgets(line, sizeof(line), fp)) {
            if (std::strncmp(line, "element vertex ", 15) == 0) {
                n_verts = std::atoi(line + 15);
            } else if (std::strncmp(line, "comment raw_radius ", 19) == 0) {
                raw_radius = static_cast<float>(std::atof(line + 19));
            } else if (std::strncmp(line, "end_header", 10) == 0) {
                ok_hdr = true;
                break;
            }
        }
        if (!ok_hdr || n_verts <= 0) {
            std::fclose(fp);
            return false;
        }

        std::vector<PlyVertex> raw(n_verts);
        size_t got = std::fread(raw.data(), sizeof(PlyVertex), raw.size(), fp);
        std::fclose(fp);
        if (got != raw.size()) return false;

        category = cat;
        obj_id   = id;
        path     = ply_path;

        // Read English Summary annotation if present
        summary.clear();
        std::string ann_path = ann_root + "/" + cat + "/" + id + ".txt";
        std::ifstream afs(ann_path);
        if (afs) {
            std::string al;
            while (std::getline(afs, al)) {
                if (!al.empty() && al.back() == '\r') al.pop_back();
                if (al.rfind("Summary:", 0) == 0) { summary = al.substr(8); break; }
                if (al.rfind("Overall:", 0) == 0) { summary = al.substr(8); break; }
            }
            size_t s = summary.find_first_not_of(" \t");
            if (s != std::string::npos) summary = summary.substr(s);
        }

        pts.clear();
        pts.reserve(raw.size());
        std::unordered_set<uint64_t> seen_voxels;
        seen_voxels.reserve(raw.size() * 2);

        const float scale = 0.86f; // Comfortable margin inside R=1.0 wireframe sphere
        unique_lattice_pts = 0;
        for (const auto& v : raw) {
            CloudPoint cp{};
            // OmniObject3D scans are Z-up -> map to OpenGL Y-up: (x, z, -y)
            cp.x  =  v.x * scale;
            cp.y  =  v.z * scale;
            cp.z  = -v.y * scale;
            cp.nx =  v.nx;
            cp.ny =  v.nz;
            cp.nz = -v.ny;
            cp.r  = v.r / 255.0f;
            cp.g  = v.g / 255.0f;
            cp.b  = v.b / 255.0f;

            int ix = static_cast<int>(std::round(cp.x * LAT_R));
            int iy = static_cast<int>(std::round(cp.y * LAT_R));
            int iz = static_cast<int>(std::round(cp.z * LAT_R));
            cp.lx = ix / static_cast<float>(LAT_R);
            cp.ly = iy / static_cast<float>(LAT_R);
            cp.lz = iz / static_cast<float>(LAT_R);

            uint64_t key = (static_cast<uint64_t>(ix + 512) << 20)
                         | (static_cast<uint64_t>(iy + 512) << 10)
                         |  static_cast<uint64_t>(iz + 512);
            if (seen_voxels.insert(key).second) {
                cp.unique_lat = 1;
                ++unique_lattice_pts;
            }
            pts.push_back(cp);
        }
        return !pts.empty();
    }
};

struct CatalogEntry {
    std::string category;
    std::string obj_id;
    std::string ply_path;
};

static std::vector<CatalogEntry> scan_completed_plys(const std::string& root) {
    std::vector<CatalogEntry> out;
    if (!fs::exists(root)) return out;
    std::vector<std::string> cats;
    for (const auto& entry : fs::directory_iterator(root)) {
        if (entry.is_directory()) cats.push_back(entry.path().filename().string());
    }
    std::sort(cats.begin(), cats.end());
    for (const auto& cat : cats) {
        std::vector<std::string> files;
        for (const auto& f : fs::directory_iterator(fs::path(root) / cat)) {
            if (f.is_regular_file() && f.path().extension() == ".ply" && f.file_size() > 1000) {
                files.push_back(f.path().string());
            }
        }
        std::sort(files.begin(), files.end());
        for (const auto& fp : files) {
            out.push_back({cat, fs::path(fp).stem().string(), fp});
        }
    }
    return out;
}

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
        glColor4f(0.18f, 0.58f, 0.76f, (k == 0) ? 0.42f : 0.16f);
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
        glColor4f(0.18f, 0.58f, 0.76f, (m == 0 || m == 3) ? 0.34f : 0.14f);
        glBegin(GL_LINE_LOOP);
        for (int i = 0; i < segs; ++i) {
            float a = (2.0f * pi * i) / segs;
            float cx = R * std::cos(a), cy = R * std::sin(a);
            glVertex3f(cx * ca, cy, cx * sa);
        }
        glEnd();
    }
    glBegin(GL_LINES);
    glColor4f(0.85f, 0.25f, 0.25f, 0.30f); glVertex3f(-R, 0, 0); glVertex3f(R, 0, 0);
    glColor4f(0.25f, 0.85f, 0.35f, 0.30f); glVertex3f(0, -R, 0); glVertex3f(0, R, 0);
    glColor4f(0.30f, 0.55f, 0.95f, 0.30f); glVertex3f(0, 0, -R); glVertex3f(0, 0, R);
    glEnd();
}

enum ColorMode { COLOR_LIT_RGB = 0, COLOR_RAW_RGB = 1, COLOR_NORMALS = 2 };

static void render_cloud_viewport(
    const CloudScene& scene, const std::vector<Vec3>& ref_lattice,
    int vx, int vy, int vw, int vh,
    float yaw, float pitch, float cam_dist,
    ColorMode color_mode, bool snap_lattice, bool show_lattice, bool show_normals, float pt_scale)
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
        glPointSize(2.3f * pt_scale);
        glColor4f(0.35f, 0.70f, 0.90f, 0.24f);
        glBegin(GL_POINTS);
        for (const auto& v : ref_lattice) glVertex3f(v.x, v.y, v.z);
        glEnd();
    }

    // Soft studio key + fill light for normal-shaded RGB mode
    const float lx = 0.52f, ly = 0.72f, lz = 0.46f;

    glPointSize(3.6f * pt_scale);
    glBegin(GL_POINTS);
    for (const auto& p : scene.pts) {
        if (snap_lattice && !p.unique_lat) continue;
        if (color_mode == COLOR_LIT_RGB) {
            float ndl = std::max(0.0f, p.nx * lx + p.ny * ly + p.nz * lz);
            float shade = 0.55f + 0.55f * ndl;
            glColor4f(std::min(1.0f, p.r * shade),
                      std::min(1.0f, p.g * shade),
                      std::min(1.0f, p.b * shade), 1.0f);
        } else if (color_mode == COLOR_RAW_RGB) {
            glColor4f(p.r, p.g, p.b, 1.0f);
        } else {
            glColor4f(0.5f + 0.5f * p.nx, 0.5f + 0.5f * p.ny, 0.5f + 0.5f * p.nz, 1.0f);
        }
        if (snap_lattice) glVertex3f(p.lx, p.ly, p.lz);
        else              glVertex3f(p.x,  p.y,  p.z);
    }
    glEnd();

    if (show_normals) {
        glLineWidth(1.0f);
        glBegin(GL_LINES);
        for (size_t i = 0; i < scene.pts.size(); i += 16) {
            const auto& p = scene.pts[i];
            float px = snap_lattice ? p.lx : p.x;
            float py = snap_lattice ? p.ly : p.y;
            float pz = snap_lattice ? p.lz : p.z;
            glColor4f(0.25f, 0.95f, 0.95f, 0.65f);
            glVertex3f(px, py, pz);
            glColor4f(1.0f, 0.85f, 0.25f, 0.85f);
            glVertex3f(px + p.nx * 0.055f, py + p.ny * 0.055f, pz + p.nz * 0.055f);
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
    const std::string ply_root = "/run/media/liveuser/GLLM_DATA/gllm_datasets/extracted/omniobject3d/colored_ply_16384";
    const std::string ann_root = "/run/media/liveuser/GLLM_DATA/gllm_datasets/extracted/omniobject3d/annotations";

    bool quad_mode = false;
    std::string start_cat = "apple";
    std::string screenshot_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--quad") quad_mode = true;
        else if (a == "--cat" && i + 1 < argc) start_cat = argv[++i];
        else if (a == "--screenshot" && i + 1 < argc) screenshot_path = argv[++i];
    }

    auto catalog = scan_completed_plys(ply_root);
    if (catalog.empty()) {
        std::cerr << "[ERROR] No baked colored PLY files found in " << ply_root << "\n";
        return 1;
    }

    int cur_idx = 0;
    for (size_t i = 0; i < catalog.size(); ++i) {
        if (catalog[i].category == start_cat) { cur_idx = static_cast<int>(i); break; }
    }

    CloudScene single_scene;
    single_scene.load_ply(catalog[cur_idx].category, catalog[cur_idx].obj_id, catalog[cur_idx].ply_path, ann_root);

    // Build 4-category quad showcase from the first 4 distinct completed categories
    std::vector<CloudScene> quad_scenes;
    auto rebuild_quad = [&]() {
        quad_scenes.clear();
        std::unordered_set<std::string> used;
        for (const auto& e : catalog) {
            if (used.insert(e.category).second) {
                CloudScene s;
                if (s.load_ply(e.category, e.obj_id, e.ply_path, ann_root)) {
                    quad_scenes.push_back(std::move(s));
                    if (quad_scenes.size() == 4) break;
                }
            }
        }
    };
    rebuild_quad();

    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        std::cerr << "SDL_Init failed: " << SDL_GetError() << "\n";
        return 1;
    }
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 1);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, 4);

    int win_w = 1340, win_h = 880;
    SDL_Window* win = SDL_CreateWindow(
        "GLLM True 3D Colored Point Cloud Sphere Lattice",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, win_w, win_h,
        SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE);
    if (!win) {
        std::cerr << "SDL_CreateWindow failed: " << SDL_GetError() << "\n";
        return 1;
    }
    SDL_GLContext ctx = SDL_GL_CreateContext(win);
    SDL_GL_SetSwapInterval(1);

    auto ref_lattice = build_ref_lattice(14);
    ColorMode color_mode = COLOR_LIT_RGB;
    bool snap_lattice = true;
    bool show_lattice = true;
    bool show_normals = false;
    bool auto_rotate  = true;

    float yaw = -32.0f, pitch = 20.0f, cam_dist = 2.65f;
    bool dragging = false;
    int last_mx = 0, last_my = 0;

    auto update_title = [&]() {
        const char* cm = (color_mode == COLOR_LIT_RGB) ? "Shaded RGB"
                       : (color_mode == COLOR_RAW_RGB) ? "Raw RGB"
                                                       : "3D Normals";
        char buf[512];
        if (quad_mode && !quad_scenes.empty()) {
            std::string names;
            for (size_t i = 0; i < quad_scenes.size(); ++i) {
                if (i) names += " | ";
                names += quad_scenes[i].obj_id;
            }
            std::snprintf(buf, sizeof(buf),
                "GLLM 3D Colored PLY Quad | %s | %s | %s (M=Single, F5=Rescan)",
                names.c_str(), snap_lattice ? "193^3 Lattice" : "Continuous 3D", cm);
        } else {
            std::snprintf(buf, sizeof(buf),
                "GLLM 3D Colored PLY | %s (%s) \"%s\" | %d/%zu pts (%s) | %s | [%d/%zu]",
                single_scene.obj_id.c_str(), single_scene.category.c_str(),
                single_scene.summary.empty() ? "no summary" : single_scene.summary.c_str(),
                snap_lattice ? single_scene.unique_lattice_pts : (int)single_scene.pts.size(),
                single_scene.pts.size(),
                snap_lattice ? "193^3 Lattice" : "Continuous 3D",
                cm, cur_idx + 1, catalog.size());
        }
        SDL_SetWindowTitle(win, buf);
        std::cout << "[3D-VIZ] " << buf << "\n" << std::flush;
    };

    std::cout << "\n=== GLLM 3D Colored PLY Lattice Controls ===\n"
              << "  Mouse Drag / Scroll : Orbit 360 deg / Zoom\n"
              << "  Left / Right        : Previous / Next baked 3D object\n"
              << "  Up / Down           : Jump to Previous / Next category\n"
              << "  M                   : Toggle Single-Object vs 2x2 Quad-Category View\n"
              << "  C                   : Cycle Color (Shaded RGB / Raw RGB / 3D Surface Normals)\n"
              << "  S                   : Toggle Snapped 193^3 Sphere Lattice vs Continuous 3D\n"
              << "  G                   : Toggle 3D surface-normal vectors\n"
              << "  L / Space / R / F5  : Toggle ref lattice / Auto-rotate / Reset / Rescan new categories\n\n"
              << std::flush;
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
                else if (k == SDLK_c) { color_mode = static_cast<ColorMode>((color_mode + 1) % 3); update_title(); }
                else if (k == SDLK_s) { snap_lattice = !snap_lattice; update_title(); }
                else if (k == SDLK_g) { show_normals = !show_normals; }
                else if (k == SDLK_l) { show_lattice = !show_lattice; }
                else if (k == SDLK_SPACE) { auto_rotate = !auto_rotate; }
                else if (k == SDLK_r) { yaw = -32.0f; pitch = 20.0f; cam_dist = 2.65f; }
                else if (k == SDLK_F5 || k == SDLK_TAB) {
                    catalog = scan_completed_plys(ply_root);
                    rebuild_quad();
                    if (cur_idx >= (int)catalog.size()) cur_idx = 0;
                    single_scene.load_ply(catalog[cur_idx].category, catalog[cur_idx].obj_id, catalog[cur_idx].ply_path, ann_root);
                    update_title();
                } else if (k == SDLK_RIGHT) {
                    quad_mode = false;
                    cur_idx = (cur_idx + 1) % static_cast<int>(catalog.size());
                    single_scene.load_ply(catalog[cur_idx].category, catalog[cur_idx].obj_id, catalog[cur_idx].ply_path, ann_root);
                    update_title();
                } else if (k == SDLK_LEFT) {
                    quad_mode = false;
                    cur_idx = (cur_idx - 1 + static_cast<int>(catalog.size())) % static_cast<int>(catalog.size());
                    single_scene.load_ply(catalog[cur_idx].category, catalog[cur_idx].obj_id, catalog[cur_idx].ply_path, ann_root);
                    update_title();
                } else if (k == SDLK_DOWN || k == SDLK_UP) {
                    quad_mode = false;
                    std::string cur_cat = catalog[cur_idx].category;
                    int dir = (k == SDLK_DOWN) ? 1 : -1;
                    int n = static_cast<int>(catalog.size());
                    for (int step = 1; step <= n; ++step) {
                        int ni = (cur_idx + dir * step + n) % n;
                        if (catalog[ni].category != cur_cat) {
                            cur_idx = ni;
                            single_scene.load_ply(catalog[cur_idx].category, catalog[cur_idx].obj_id, catalog[cur_idx].ply_path, ann_root);
                            update_title();
                            break;
                        }
                    }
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

        if (quad_mode && !quad_scenes.empty()) {
            int hw = win_w / 2, hh = win_h / 2;
            int coords[4][4] = {
                {0,  hh, hw, win_h - hh},
                {hw, hh, win_w - hw, win_h - hh},
                {0,  0,  hw, hh},
                {hw, 0,  win_w - hw, hh},
            };
            for (size_t i = 0; i < quad_scenes.size() && i < 4; ++i) {
                render_cloud_viewport(quad_scenes[i], ref_lattice,
                    coords[i][0], coords[i][1], coords[i][2], coords[i][3],
                    yaw, pitch, cam_dist, color_mode, snap_lattice, show_lattice, show_normals, 0.82f);
            }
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
            render_cloud_viewport(single_scene, ref_lattice,
                0, 0, win_w, win_h,
                yaw, pitch, cam_dist, color_mode, snap_lattice, show_lattice, show_normals, 1.0f);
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
