"""
Reproducible Cold Time-to-Simulation Benchmark Harness.

Measures true cold start wall-clock time from raw dashcam video -> simulation-ready files (Phase 1)
and optionally -> verified CARLA simulation + OpenSCENARIO export (Phase 2), with per-stage breakdowns.

Usage:
  python scripts/benchmark_cold_time.py --tag before
  python scripts/benchmark_cold_time.py --tag after --compare results/benchmark_before.json
"""
import argparse
import glob
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE_RE = re.compile(r"stage timings \(s\):\s*(.+)")
SERVER_RE = re.compile(r"starting local llama-server|server ready", re.I)


def _carla_reachable(host="127.0.0.1", port=2000, timeout=1.5):
    s = socket.socket()
    s.settimeout(timeout)
    try:
        s.connect((host, int(port)))
        s.close()
        return True
    except Exception:
        return False


def _stop_llama_server():
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/IM", "llama-server.exe"],
                capture_output=True, text=True, timeout=10,
            )
        else:
            subprocess.run(["pkill", "-f", "llama-server"], capture_output=True, text=True, timeout=10)
    except Exception:
        pass


def _parse_stages(log_text):
    stages = {}
    for m in STAGE_RE.finditer(log_text):
        for part in m.group(1).split(","):
            if "=" in part:
                k, v = part.strip().split("=", 1)
                try:
                    stages[k.strip()] = float(v.strip())
                except ValueError:
                    pass
    return stages


def _inspect_out(out_dir):
    info = {
        "vehicles_placed": 0,
        "replay_count": 0,
        "tracked_total": 0,
        "road_type": None,
        "lanes": None,
        "biome": None,
        "has_elevation": False,
        "has_depth": False,
        "carla_status": None,
        "carla_iterations": None,
    }
    sp = glob.glob(os.path.join(out_dir, "*_spec.json"))
    if sp:
        spec = json.load(open(sp[0], encoding="utf-8"))
        road = spec.get("road") or {}
        info["road_type"] = road.get("type")
        info["lanes"] = road.get("lanes_per_direction")
        info["biome"] = road.get("biome")
        info["has_elevation"] = bool(road.get("elevation_profile"))
        info["replay_count"] = len(spec.get("replay") or [])
    mp = glob.glob(os.path.join(out_dir, "*_motion.json"))
    if mp:
        plan = json.load(open(mp[0], encoding="utf-8"))
        info["vehicles_placed"] = sum(
            1 for a in (plan.get("agents") or {}).values() if (a or {}).get("mode") != "skip"
        )
    dt = os.path.join(out_dir, "dashcam_tracks.json")
    if os.path.exists(dt):
        man = json.load(open(dt, encoding="utf-8"))
        info["tracked_total"] = int((man.get("summary") or {}).get("total_tracks", 0))
    sm = os.path.join(out_dir, "scene_measure.json")
    if os.path.exists(sm):
        smed = json.load(open(sm, encoding="utf-8"))
        info["has_depth"] = bool(smed.get("depth_used"))
    rp = glob.glob(os.path.join(out_dir, "*_ready.json"))
    if rp:
        rdy = json.load(open(rp[0], encoding="utf-8"))
        info["carla_status"] = rdy.get("status")
        info["carla_iterations"] = rdy.get("iterations")
    return info


def run_one(video, out_dir, run_carla=False, extra_args=()):
    _stop_llama_server()
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)

    # Phase 1: cold video -> simulation-ready files (--no-sim)
    cmd_p1 = [sys.executable, "-m", "agents.local_pipeline", video, "--out", out_dir, "--no-sim"] + list(extra_args)
    t0 = time.perf_counter()
    p1 = subprocess.run(cmd_p1, cwd=ROOT, capture_output=True, text=True)
    t_p1 = time.perf_counter() - t0
    log_p1 = (p1.stdout or "") + "\n" + (p1.stderr or "")
    stages = _parse_stages(log_p1)

    t_p2 = None
    p2_rc = None
    if run_carla and p1.returncode == 0 and _carla_reachable():
        cmd_p2 = [sys.executable, "-m", "agents.local_pipeline", "--out", out_dir, "--sim-only"]
        t2_0 = time.perf_counter()
        p2 = subprocess.run(cmd_p2, cwd=ROOT, capture_output=True, text=True)
        t_p2 = time.perf_counter() - t2_0
        p2_rc = p2.returncode

    info = _inspect_out(out_dir)
    return {
        "video": video,
        "out_dir": out_dir,
        "phase1_rc": p1.returncode,
        "phase1_cold_s": round(t_p1, 2),
        "phase2_rc": p2_rc,
        "phase2_carla_s": round(t_p2, 2) if t_p2 is not None else None,
        "total_cold_s": round(t_p1 + (t_p2 or 0.0), 2),
        "stages_s": stages,
        "scene": info,
        "log_tail": log_p1[-800:] if p1.returncode != 0 else "",
    }


def format_markdown(cur, prev=None):
    lines = ["| Video | Phase 1 Cold (s) | CARLA Phase 2 (s) | Total (s) | Tracked | Placed | Biome / Elev / Depth |",
             "| --- | :---: | :---: | :---: | :---: | :---: | --- |"]
    prev_by_vid = {r["video"]: r for r in (prev or {}).get("videos", [])}
    for r in cur["videos"]:
        sc = r["scene"]
        p1_str = f"{r['phase1_cold_s']:.1f}s"
        if r["video"] in prev_by_vid:
            d1 = r["phase1_cold_s"] - prev_by_vid[r["video"]]["phase1_cold_s"]
            p1_str += f" ({d1:+.1f}s)"
        p2_str = f"{r['phase2_carla_s']:.1f}s ({sc['carla_status']})" if r["phase2_carla_s"] is not None else "n/a"
        tot_str = f"{r['total_cold_s']:.1f}s"
        flags = ", ".join([
            str(sc.get("biome") or "default"),
            "elev" if sc.get("has_elevation") else "flat",
            "depth" if sc.get("has_depth") else "pinhole",
        ])
        lines.append(
            f"| `{os.path.basename(r['video'])}` | {p1_str} | {p2_str} | {tot_str} | "
            f"{sc['tracked_total']} | {sc['vehicles_placed']} | {flags} |"
        )
    tot_p1 = sum(r["phase1_cold_s"] for r in cur["videos"])
    tot_all = sum(r["total_cold_s"] for r in cur["videos"])
    lines.append(f"\n**Combined Phase 1 cold time**: `{tot_p1:.1f}s` | **Combined Total**: `{tot_all:.1f}s`")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="benchmark tag, e.g. 'before' or 'after'")
    ap.add_argument("--videos", nargs="+", default=["data/1.mp4", "data/2.mp4", "data/3.mp4"])
    ap.add_argument("--with-carla", action="store_true", help="also measure Phase 2 CARLA sim if CARLA is open")
    ap.add_argument("--compare", default=None, help="optional previous benchmark JSON to compare against")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    a = ap.parse_args()

    out_json = os.path.join(ROOT, "results", f"benchmark_{a.tag}.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    rows = []
    for idx, vid in enumerate(a.videos, 1):
        out_dir = os.path.join(ROOT, "results", f"bench_{a.tag}_{idx}")
        print(f"[bench:{a.tag}] running cold benchmark on {vid} -> {out_dir} ...", flush=True)
        row = run_one(vid, out_dir, run_carla=a.with_carla, extra_args=a.extra)
        rows.append(row)
        print(f"[bench:{a.tag}] {vid}: phase1={row['phase1_cold_s']}s rc={row['phase1_rc']} "
              f"placed={row['scene']['vehicles_placed']} stages={row['stages_s']}", flush=True)
        if row["phase1_rc"] != 0:
            print("  ERROR TAIL:", row["log_tail"], flush=True)

    payload = {
        "tag": a.tag,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "carla_attempted": bool(a.with_carla),
        "videos": rows,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    prev = json.load(open(a.compare, encoding="utf-8")) if (a.compare and os.path.exists(a.compare)) else None
    print("\n" + format_markdown(payload, prev), flush=True)
    print(f"\nSaved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
