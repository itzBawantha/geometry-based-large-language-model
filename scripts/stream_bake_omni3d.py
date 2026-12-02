#!/usr/bin/env python3
"""
Stream-bake OmniObject3D textured raw_scans into compact binary colored PLY
point clouds (x, y, z, nx, ny, nz, r, g, b), deleting each multi-GB raw archive
immediately after baking so disk usage stays tiny (~2.5 GB total for all ~6k scans).
"""

import argparse
import concurrent.futures
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAKER_BIN = os.path.join(REPO_ROOT, "bin", "bake_obj_pcd")
DATA_ROOT = os.environ.get("GLLM_OMNI3D_ROOT", "/run/media/liveuser/GLLM_DATA/gllm_datasets")
DRIVE_INDEX = os.path.join(REPO_ROOT, "data", "omniobject3d_drive_index.json")
if not os.path.isfile(DRIVE_INDEX):
    DRIVE_INDEX = os.path.join(DATA_ROOT, "raw", "omniobject3d", "drive_index.json")
TMP_ROOT = os.path.join(DATA_ROOT, "raw", "omniobject3d", "_tmp")
ANN_ROOT = os.path.join(DATA_ROOT, "extracted", "omniobject3d", "annotations")
OUT_ROOT = os.path.join(DATA_ROOT, "extracted", "omniobject3d", "colored_ply_16384")


def parse_annotation(txt_path):
    info = {}
    if not os.path.isfile(txt_path):
        return info
    with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if ":" in line:
                k, v = line.split(":", 1)
                k = k.strip().lower()
                if k in ("summary", "overall", "appearance", "material", "style", "function"):
                    if k == "overall":
                        k = "summary"
                    info[k] = v.strip()
    return info


def bake_one(args):
    obj_path, ply_path, num_pts = args
    os.makedirs(os.path.dirname(ply_path), exist_ok=True)
    res = subprocess.run(
        [BAKER_BIN, obj_path, ply_path, str(num_pts)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return (obj_path, ply_path, res.returncode, res.stderr.strip())


def is_valid_gzip(path):
    try:
        if not os.path.isfile(path) or os.path.getsize(path) < 1024:
            return False
        with open(path, "rb") as f:
            return f.read(2) == b"\x1f\x8b"
    except OSError:
        return False


def direct_curl_download(fid, dest):
    url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
    # Probe total byte length & verify application/octet-stream (not an HTML error page)
    hdr = subprocess.check_output(
        ["curl", "-sSIL", "--http2", "-r", "0-0", url],
        text=True,
        timeout=20,
    )
    total = 0
    ctype = ""
    for line in hdr.splitlines():
        ll = line.lower()
        if ll.startswith("content-range:"):
            total = int(line.split("/")[-1].strip())
        elif ll.startswith("content-type:"):
            ctype = line.split(":", 1)[1].strip().lower()

    if "text/html" in ctype:
        raise RuntimeError(f"Drive returned HTML instead of archive ({ctype})")

    # Direct single HTTP/2 stream (saturates ~11.3 MB/s cleanly with zero range-split throttling)
    subprocess.check_call(
        ["curl", "-fsSL", "--http2", "--retry", "2", "--retry-delay", "3", url, "-o", dest]
    )
    if not is_valid_gzip(dest):
        with open(dest, "rb") as f:
            head = f.read(512).decode("utf-8", "replace")
        if "Quota exceeded" in head or "Too many users" in head:
            raise RuntimeError("QUOTA_EXCEEDED: Google Drive per-file download quota exceeded")
        raise RuntimeError("Downloaded file failed gzip header check")
    if total > 0 and os.path.getsize(dest) != total:
        raise RuntimeError(f"Incomplete download: got {os.path.getsize(dest)} of {total} bytes")
    return True


def download_with_retry(fid, dest, max_tries=2):
    for attempt in range(1, max_tries + 1):
        try:
            if direct_curl_download(fid, dest):
                return True
        except Exception as e:
            msg = str(e)
            summary = " | ".join(line.strip() for line in msg.splitlines() if line.strip())[:180]
            print(f"  [WARN] Download attempt {attempt}/{max_tries} failed: {summary}", flush=True)
            if "QUOTA_EXCEEDED" in msg:
                # Per-file Drive quota cap — skip immediately without wasting time!
                if os.path.exists(dest):
                    try: os.remove(dest)
                    except OSError: pass
                return False
        if os.path.exists(dest):
            try:
                os.remove(dest)
            except OSError:
                pass
        if attempt < max_tries:
            wait = 10 * attempt
            print(f"  [WAIT] Retrying in {wait}s...", flush=True)
            time.sleep(wait)
    return False


def rebuild_catalog(out_root, ann_root):
    catalog_path = os.path.join(out_root, "catalog.jsonl")
    tmp_path = catalog_path + ".tmp"
    count = 0
    with open(tmp_path, "w", encoding="utf-8") as out:
        for cat in sorted(os.listdir(out_root)):
            cdir = os.path.join(out_root, cat)
            if not os.path.isdir(cdir):
                continue
            for fn in sorted(os.listdir(cdir)):
                if not fn.endswith(".ply"):
                    continue
                obj_id = fn[:-4]
                ply_path = os.path.join(cdir, fn)
                ann_path = os.path.join(ann_root, cat, f"{obj_id}.txt")
                ann = parse_annotation(ann_path)
                rec = {
                    "id": obj_id,
                    "category": cat,
                    "letter": cat[0].upper(),
                    "ply_path": ply_path,
                    "size_bytes": os.path.getsize(ply_path),
                    "annotation_path": ann_path if os.path.isfile(ann_path) else None,
                    **ann,
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1
    os.replace(tmp_path, catalog_path)
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", default="", help="Comma-separated list of categories (default: all 216)")
    ap.add_argument("--points", type=int, default=16384)
    ap.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) // 2))
    ap.add_argument("--out-dir", default=OUT_ROOT)
    args = ap.parse_args()

    if not os.path.isfile(BAKER_BIN):
        print(f"[ERROR] Baker binary missing: {BAKER_BIN}", file=sys.stderr)
        sys.exit(1)

    with open(DRIVE_INDEX) as f:
        idx = json.load(f)

    raw_scans = {}
    for x in idx:
        if x["path"].startswith("raw_scans/") and x["path"].endswith(".tar.gz"):
            cat = os.path.basename(x["path"])[:-7]
            raw_scans[cat] = x["id"]

    if args.categories:
        target_cats = [c.strip() for c in args.categories.split(",") if c.strip() in raw_scans]
    else:
        # Process iconic everyday A-Z categories first so a rich starter set is ready quickly,
        # then stream-bake all remaining categories alphabetically.
        priority = [
            "apple", "banana", "cup", "dinosaur", "egg", "fan", "gloves", "hammer",
            "insole", "kettle", "laptop", "mango", "nipple", "orange", "pan",
            "remote_control", "shoe", "table", "umbrella", "vase", "watch", "yam", "zongzi",
            "chair", "book", "bottle", "bowl", "cake", "clock", "donut", "guitar",
            "hamburger", "keyboard", "lemon", "monitor", "peach", "pineapple", "teapot", "teddy_bear", "watermelon",
        ]
        seen = set()
        target_cats = []
        for c in priority:
            if c in raw_scans and c not in seen:
                target_cats.append(c); seen.add(c)
        for c in sorted(raw_scans.keys()):
            if c not in seen:
                target_cats.append(c); seen.add(c)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(TMP_ROOT, exist_ok=True)
    done_file = os.path.join(args.out_dir, "completed_categories.txt")
    done_set = set()
    if os.path.isfile(done_file):
        with open(done_file) as f:
            done_set = {line.strip() for line in f if line.strip()}

    print(f"[STREAM-BAKE] Target categories: {len(target_cats)} | Already done: {len(done_set)} | Workers: {args.workers}", flush=True)

    for pass_num in (1,):
        remaining = [c for c in target_cats if c not in done_set]
        if not remaining:
            break

        for ci, cat in enumerate(remaining, 1):
            t0 = time.time()
            fid = raw_scans[cat]
            tar_path = os.path.join(TMP_ROOT, f"{cat}.tar.gz")
            ext_dir = os.path.join(TMP_ROOT, cat)
            cat_out = os.path.join(args.out_dir, cat)

            print(f"\n[Pass {pass_num} | {ci}/{len(remaining)}] Category '{cat}' — downloading...", flush=True)
            if not os.path.isfile(tar_path):
                if not download_with_retry(fid, tar_path):
                    print(f"  [FAIL] Skipping '{cat}' for now (will retry on next pass).", flush=True)
                    time.sleep(10)
                    continue

            tar_mb = os.path.getsize(tar_path) / (1024 * 1024)
            print(f"  Downloaded {tar_mb:.1f} MB in {time.time()-t0:.1f}s — extracting...", flush=True)

            if os.path.exists(ext_dir):
                shutil.rmtree(ext_dir)
            os.makedirs(ext_dir, exist_ok=True)
            try:
                with tarfile.open(tar_path, "r:gz") as tf:
                    tf.extractall(ext_dir)
            except Exception as e:
                print(f"  [ERROR] Extract failed for '{cat}': {e}", flush=True)
                shutil.rmtree(ext_dir, ignore_errors=True)
                os.remove(tar_path)
                continue

            obj_files = sorted(glob.glob(os.path.join(ext_dir, "**", "Scan.obj"), recursive=True))
            if not obj_files:
                obj_files = sorted(glob.glob(os.path.join(ext_dir, "**", "*.obj"), recursive=True))

            os.makedirs(cat_out, exist_ok=True)
            jobs = []
            for obj_path in obj_files:
                pdir = os.path.dirname(obj_path)
                obj_id = os.path.basename(os.path.dirname(pdir)) if os.path.basename(pdir).lower() == "scan" else os.path.basename(pdir)
                ply_path = os.path.join(cat_out, f"{obj_id}.ply")
                jobs.append((obj_path, ply_path, args.points))

            t_bake = time.time()
            ok = 0
            fail = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                for obj_p, ply_p, rc, err in ex.map(bake_one, jobs):
                    if rc == 0 and os.path.isfile(ply_p) and os.path.getsize(ply_p) > 1000:
                        ok += 1
                    else:
                        fail += 1
                        print(f"    [WARN] Bake failed for {obj_p}: {err}", flush=True)

            out_mb = sum(os.path.getsize(os.path.join(cat_out, fn)) for fn in os.listdir(cat_out) if fn.endswith(".ply")) / (1024 * 1024)
            print(f"  Baked {ok}/{len(jobs)} scans ({fail} failed) in {time.time()-t_bake:.1f}s -> {out_mb:.1f} MB (was {tar_mb:.1f} MB raw!)", flush=True)

            shutil.rmtree(ext_dir, ignore_errors=True)
            try:
                os.remove(tar_path)
            except OSError:
                pass

            if ok > 0 and fail == 0:
                done_set.add(cat)
                with open(done_file, "a") as f:
                    f.write(cat + "\n")
            total_cat = rebuild_catalog(args.out_dir, ANN_ROOT)
            print(f"  Cleaned tmp. Total cataloged colored scans: {total_cat} ({len(done_set)} total categories done)", flush=True)
            # Polite pause so we never trip Google Drive's per-IP short-window burst throttle
            time.sleep(2)

    print("\n[STREAM-BAKE] Run finished!", flush=True)


if __name__ == "__main__":
    main()
