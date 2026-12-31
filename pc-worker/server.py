#!/usr/bin/env python3
"""
EasyScanner PC CUDA Worker HTTP Service.

Endpoints:
  GET  /                         - Live browser status dashboard
  GET  /health                   - GPU / CUDA / core library / weights health JSON
  GET  /jobs                     - Recent & active jobs JSON
  POST /jobs                     - Stream uncompressed .tar scan bundle (X-Session-Id, X-Job-Mode)
  GET  /jobs/{id}/status         - Live progress (0..100%), stage, metrics, downloadable artifacts
  GET  /jobs/{id}/download/{fn}  - Stream finished .ply / .splat / report with Content-Length
  POST /jobs/{id}/cancel         - Cancel queued or running job
"""

from __future__ import annotations

import argparse
import html
import json
import os
import queue
import re
import shutil
import socket
import tarfile
import threading
import time
import traceback
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import unquote, urlparse

from calibrate_plane import solve_guided_plane_cuda
from models import CudaOfflineBaModels, resolve_weights_dir
from pipeline import (
    NativeCore,
    ensure_job_mesh_cache,
    reclean_cloud_live,
    remesh_job_live,
    run_reconstruction_job,
    solve_prescan_ba_cuda,
)
from splat_trainer import HAS_GSPLAT

WORKER_VERSION = "1.3.0"
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


class JobRecord:
    def __init__(self, job_id: str, session_id: str, mode: str, job_dir: Path):
        self.job_id = job_id
        self.session_id = session_id
        self.mode = mode
        self.job_dir = job_dir
        self.input_dir = job_dir / "input"
        self.output_dir = job_dir / "output"
        self.state = "queued"  # queued | running | done | failed | cancelled
        self.stage = "queued"
        self.progress_pct = 0
        self.detail = "Queued on PC GPU worker"
        self.created_at = time.time()
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.artifacts: List[Dict] = []
        self.metrics: Dict = {}
        self.error: Optional[str] = None
        self.cancel_flag = threading.Event()
        self.gpu_device = ""

    def to_dict(self) -> Dict:
        now = time.time()
        if self.started_at is not None:
            elapsed = (self.finished_at or now) - self.started_at
        else:
            elapsed = 0.0
        return {
            "job_id": self.job_id,
            "session_id": self.session_id,
            "mode": self.mode,
            "state": self.state,
            "stage": self.stage,
            "progress_pct": self.progress_pct,
            "detail": self.detail,
            "gpu_device": self.gpu_device,
            "created_at": self.created_at,
            "elapsed_s": round(max(0.0, elapsed), 2),
            "artifacts": self.artifacts,
            "metrics": self.metrics,
            "error": self.error,
        }

    def persist(self):
        try:
            self.job_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.job_dir / "state.json.tmp"
            tmp.write_text(json.dumps(self.to_dict(), indent=2))
            os.replace(tmp, self.job_dir / "state.json")
        except Exception:
            pass

    @classmethod
    def load_from_dir(cls, job_dir: Path) -> Optional["JobRecord"]:
        sf = job_dir / "state.json"
        if not sf.is_file():
            return None
        try:
            d = json.loads(sf.read_text())
            rec = cls(
                job_id=d["job_id"],
                session_id=d.get("session_id", d["job_id"]),
                mode=d.get("mode", "laser_only"),
                job_dir=job_dir,
            )
            rec.state = d.get("state", "failed")
            if rec.state in ("queued", "running"):
                rec.state = "failed"
                rec.error = "Worker restarted while job was in progress"
                rec.detail = rec.error
            rec.stage = d.get("stage", rec.state)
            rec.progress_pct = int(d.get("progress_pct", 0))
            rec.detail = d.get("detail", "")
            rec.gpu_device = d.get("gpu_device", "")
            rec.created_at = float(d.get("created_at", sf.stat().st_mtime))
            rec.artifacts = d.get("artifacts", [])
            rec.metrics = d.get("metrics", {})
            rec.error = d.get("error")
            return rec
        except Exception:
            return None


class WorkerEngine:
    def __init__(self, work_dir: Path, core_so: Path, weights_dir: Path, device: Optional[str] = None):
        self.work_dir = Path(work_dir)
        self.jobs_dir = self.work_dir / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.core_so = Path(core_so)
        self.weights_dir = Path(weights_dir)
        self.models = CudaOfflineBaModels(self.weights_dir, device=device)
        self.core: Optional[NativeCore] = None
        self.core_error: Optional[str] = None
        try:
            self.core = NativeCore(self.core_so)
        except Exception as e:
            self.core_error = str(e)

        self.lock = threading.Lock()
        self.gpu_lock = threading.Lock()
        self.remesh_lock = threading.Lock()
        self.remesh_seq: Dict[str, int] = {}
        self.jobs: Dict[str, JobRecord] = {}
        self.job_queue: queue.Queue[str] = queue.Queue()
        self._load_existing_jobs()

        self.worker_thread = threading.Thread(target=self._worker_loop, name="pc-gpu-worker", daemon=True)
        self.worker_thread.start()

    def _load_existing_jobs(self):
        for child in sorted(self.jobs_dir.iterdir()):
            if child.is_dir():
                rec = JobRecord.load_from_dir(child)
                if rec is not None:
                    self.jobs[rec.job_id] = rec

    def health(self) -> Dict:
        with self.lock:
            active = sum(1 for j in self.jobs.values() if j.state in ("queued", "running"))
            total = len(self.jobs)
        caps = [
            "raco_ranker",
            "lightglue_adaptive_early_exit",
            "zbuf_brown_conrady_colorize",
            "scan_box_aabb",
            "rs_td_plane_calib",
        ]
        if self.core is not None:
            if getattr(self.core, "has_global_ba_v2", False):
                caps.append("global_ba_v2")
            if getattr(self.core, "has_prescan_ba", False):
                caps.append("prescan_ba")
            if getattr(self.core, "has_export_clean_v2", False):
                caps.append("export_clean_v2")
            if getattr(self.core, "has_poisson_mesh", False):
                caps.append("poisson_mesh")
                caps.append("object_isolation")
                caps.append("live_mesh_studio")
                caps.append("live_cloud_studio")
        caps.append("session_manager")
        caps.append("reprocess_job")
        if HAS_GSPLAT:
            caps.append("gsplat_sh2_rgbed_dssim")
        return {
            "ok": self.core is not None and self.models.weights_exist(),
            "version": WORKER_VERSION,
            "hostname": socket.gethostname(),
            "device": self.models.device_label,
            "gpu": self.models.gpu_name,
            "cuda": self.models.device.type == "cuda",
            "vram_gb": self.models.vram_gb,
            "gsplat": HAS_GSPLAT,
            "core_ready": self.core is not None,
            "core_error": self.core_error,
            "weights_ready": self.models.weights_exist(),
            "weights_dir": str(self.weights_dir),
            "capabilities": caps,
            "active_jobs": active,
            "total_jobs": total,
        }

    def enqueue_job(self, session_id: str, mode: str, job_dir: Path) -> JobRecord:
        job_id = job_dir.name
        rec = JobRecord(job_id=job_id, session_id=session_id, mode=mode, job_dir=job_dir)
        rec.gpu_device = self.models.device_label
        rec.persist()
        with self.lock:
            self.jobs[job_id] = rec
        self.job_queue.put(job_id)
        return rec

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        with self.lock:
            return self.jobs.get(job_id)

    def list_jobs(self, limit: int = 30) -> List[Dict]:
        with self.lock:
            items = sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)[:limit]
            return [j.to_dict() for j in items]

    def cancel_job(self, job_id: str) -> bool:
        with self.lock:
            rec = self.jobs.get(job_id)
            if rec is None:
                return False
            rec.cancel_flag.set()
            if rec.state == "queued":
                rec.state = "cancelled"
                rec.stage = "cancelled"
                rec.detail = "Cancelled before start"
                rec.finished_at = time.time()
                rec.persist()
            return True

    def storage_summary(self) -> Dict:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        du = shutil.disk_usage(self.work_dir)
        cal_dir = self.work_dir / "calibrations"
        cal_count = 0
        cal_bytes = 0
        if cal_dir.is_dir():
            for child in cal_dir.iterdir():
                cal_count += 1
                cal_bytes += _dir_size_bytes(child)

        with self.lock:
            recs = sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)
            known_ids = {r.job_id for r in recs}

        job_items: List[Dict] = []
        jobs_bytes = 0
        for r in recs:
            in_b = _dir_size_bytes(r.input_dir)
            cache_dir = r.job_dir / "mesh_cache"
            cache_b = _dir_size_bytes(cache_dir)
            out_b = _dir_size_bytes(r.output_dir)
            tot_b = _dir_size_bytes(r.job_dir)
            jobs_bytes += tot_b
            has_cache = (cache_dir / "meta.json").is_file() and (
                (cache_dir / "full_xyz.f32").is_file() or (cache_dir / "object_xyz.f32").is_file()
            )
            has_input_frames = (r.input_dir / "frames.csv").is_file()
            has_raw_backup = (r.input_dir / "frames_raw.csv").is_file()
            has_laser = (r.input_dir / "laser").is_dir()
            # Reprocessing in-place requires clean unpolished raw poses (`frames_raw.csv`, or
            # an unrun job where `ba_deltas_6dof.bin` has never been generated yet).
            can_reprocess = has_laser and (
                has_raw_backup or (has_input_frames and not (r.input_dir / "ba_deltas_6dof.bin").is_file())
            )
            job_items.append({
                "job_id": r.job_id,
                "session_id": r.session_id,
                "mode": r.mode,
                "state": r.state,
                "progress_pct": r.progress_pct,
                "created_at": r.created_at,
                "finished_at": r.finished_at,
                "detail": r.detail,
                "total_bytes": tot_b,
                "input_bytes": in_b,
                "cache_bytes": cache_b,
                "output_bytes": out_b,
                "can_live_mesh": has_cache or has_input_frames,
                "can_reprocess": can_reprocess,
                "artifacts_count": len(r.artifacts),
            })

        # Also surface any orphan folders inside work/jobs so no clutter can hide!
        if self.jobs_dir.is_dir():
            for child in sorted(self.jobs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if child.is_dir() and child.name not in known_ids and SAFE_NAME_RE.match(child.name):
                    tot_b = _dir_size_bytes(child)
                    jobs_bytes += tot_b
                    job_items.append({
                        "job_id": child.name,
                        "session_id": child.name.rsplit("_", 1)[0],
                        "mode": "unknown",
                        "state": "orphan",
                        "created_at": child.stat().st_mtime,
                        "finished_at": None,
                        "detail": "Orphan job folder",
                        "total_bytes": tot_b,
                        "input_bytes": _dir_size_bytes(child / "input"),
                        "cache_bytes": _dir_size_bytes(child / "mesh_cache"),
                        "output_bytes": _dir_size_bytes(child / "output"),
                        "can_live_mesh": False,
                        "can_reprocess": False,
                        "artifacts_count": 0,
                    })

        return {
            "ok": True,
            "hostname": socket.gethostname(),
            "gpu": self.models.gpu_name,
            "disk_total_bytes": du.total,
            "disk_used_bytes": du.used,
            "disk_free_bytes": du.free,
            "jobs_bytes": jobs_bytes,
            "calibrations_bytes": cal_bytes,
            "calibrations_count": cal_count,
            "total_work_bytes": jobs_bytes + cal_bytes,
            "jobs": job_items,
        }

    def delete_job(self, job_id: str) -> Dict:
        if not SAFE_NAME_RE.match(job_id):
            raise ValueError("Invalid job_id")
        target_dir = (self.jobs_dir / job_id).resolve()
        if target_dir.parent != self.jobs_dir.resolve():
            raise ValueError("Invalid job path")
        with self.remesh_lock:
            with self.lock:
                rec = self.jobs.get(job_id)
                if rec is not None and rec.state in ("queued", "running"):
                    raise RuntimeError("Job is active; cancel it before deleting")
                self.jobs.pop(job_id, None)
                self.remesh_seq.pop(job_id, None)
            freed = _dir_size_bytes(target_dir) if target_dir.exists() else 0
            if target_dir.exists():
                shutil.rmtree(target_dir, ignore_errors=False)
        print(f"[pc-worker] DELETED job={job_id} freed={freed / (1024 * 1024):.1f}MB", flush=True)
        return {"ok": True, "job_id": job_id, "freed_bytes": freed}

    def trim_job_raw(self, job_id: str) -> Dict:
        if not SAFE_NAME_RE.match(job_id):
            raise ValueError("Invalid job_id")
        with self.remesh_lock:
            with self.lock:
                rec = self.jobs.get(job_id)
                if rec is None:
                    raise FileNotFoundError("Job not found")
                if rec.state in ("queued", "running"):
                    raise RuntimeError("Job is active; wait until finished before trimming")
            in_dir = rec.input_dir
            freed = _dir_size_bytes(in_dir) if in_dir.exists() else 0
            if in_dir.exists():
                shutil.rmtree(in_dir, ignore_errors=False)
            cache_dir = rec.job_dir / "mesh_cache"
            can_live = (cache_dir / "meta.json").is_file() and (
                (cache_dir / "full_xyz.f32").is_file() or (cache_dir / "object_xyz.f32").is_file()
            )
        print(f"[pc-worker] TRIMMED raw input job={job_id} freed={freed / (1024 * 1024):.1f}MB live_mesh={can_live}", flush=True)
        return {"ok": True, "job_id": job_id, "freed_bytes": freed, "can_live_mesh": can_live}

    def reprocess_job(self, job_id: str, mode_override: str = "") -> Dict:
        if not SAFE_NAME_RE.match(job_id):
            raise ValueError("Invalid job_id")
        with self.remesh_lock:
            with self.lock:
                rec = self.jobs.get(job_id)
                if rec is None:
                    raise FileNotFoundError("Job not found")
                if rec.state in ("queued", "running"):
                    raise RuntimeError("Job is already active")
            in_dir = rec.input_dir
            if not (in_dir / "laser").is_dir():
                raise RuntimeError("Raw input laser sweeps were trimmed; re-upload from phone Sessions tab instead")
            raw_frames = in_dir / "frames_raw.csv"
            frames_csv = in_dir / "frames.csv"
            if raw_frames.is_file():
                shutil.copy2(raw_frames, frames_csv)
            elif frames_csv.is_file() and not (in_dir / "ba_deltas_6dof.bin").is_file():
                shutil.copy2(frames_csv, raw_frames)
            else:
                raise RuntimeError("Original unpolished frames_raw.csv missing for this older job; use 'Reprocess on PC' from the phone Sessions tab")

            raw_splat = in_dir / "splat_session_raw.json"
            splat_json = in_dir / "splat_session.json"
            if raw_splat.is_file():
                shutil.copy2(raw_splat, splat_json)

            # Remove stale generated intermediates & caches so reconstruction starts 100% clean.
            for stale_name in (
                "ba_deltas_6dof.bin",
                "p2pl_deltas_6dof.bin",
                "ba_object_points.ply",
                "frame_quality_cam.npz",
            ):
                (in_dir / stale_name).unlink(missing_ok=True)
            cache_dir = rec.job_dir / "mesh_cache"
            if cache_dir.exists():
                shutil.rmtree(cache_dir, ignore_errors=True)
            if rec.output_dir.exists():
                shutil.rmtree(rec.output_dir, ignore_errors=True)
            rec.output_dir.mkdir(parents=True, exist_ok=True)

            with self.lock:
                rec.cancel_flag.clear()
                if mode_override.strip():
                    rec.mode = mode_override.strip()
                rec.state = "queued"
                rec.stage = "queued"
                rec.progress_pct = 0
                rec.detail = "Queued for full PC GPU reprocessing"
                rec.error = None
                rec.artifacts = []
                rec.metrics = {}
                rec.created_at = time.time()
                rec.started_at = None
                rec.finished_at = None
                rec.persist()
                self.remesh_seq.pop(job_id, None)
            self.job_queue.put(job_id)
        print(f"[pc-worker] REPROCESS QUEUED job={job_id} session={rec.session_id} mode={rec.mode}", flush=True)
        return rec.to_dict()

    def purge_calibrations(self) -> Dict:
        cal_dir = self.work_dir / "calibrations"
        freed = 0
        removed = 0
        if cal_dir.is_dir():
            for child in list(cal_dir.iterdir()):
                freed += _dir_size_bytes(child)
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
                removed += 1
        print(f"[pc-worker] PURGED {removed} calibration bundles freed={freed / (1024 * 1024):.1f}MB", flush=True)
        return {"ok": True, "removed_count": removed, "freed_bytes": freed}

    def purge_completed_jobs(self) -> Dict:
        with self.lock:
            done_ids = [jid for jid, r in self.jobs.items() if r.state not in ("queued", "running")]
        # Also include orphan folders.
        if self.jobs_dir.is_dir():
            with self.lock:
                active_ids = {jid for jid, r in self.jobs.items() if r.state in ("queued", "running")}
            for child in self.jobs_dir.iterdir():
                if child.is_dir() and child.name not in active_ids and child.name not in done_ids and SAFE_NAME_RE.match(child.name):
                    done_ids.append(child.name)
        freed = 0
        removed = 0
        for jid in done_ids:
            try:
                res = self.delete_job(jid)
                freed += int(res.get("freed_bytes", 0))
                removed += 1
            except Exception:
                pass
        return {"ok": True, "removed_count": removed, "freed_bytes": freed}

    def _worker_loop(self):
        while True:
            job_id = self.job_queue.get()
            rec = self.get_job(job_id)
            if rec is None or rec.cancel_flag.is_set():
                continue
            if self.core is None:
                with self.lock:
                    rec.state = "failed"
                    rec.stage = "error"
                    rec.error = f"Native core not built: {self.core_error}"
                    rec.detail = rec.error
                    rec.finished_at = time.time()
                    rec.persist()
                continue

            with self.lock:
                rec.state = "running"
                rec.stage = "starting"
                rec.progress_pct = 5
                rec.started_at = time.time()
                rec.detail = f"Starting reconstruction on {self.models.device_label}..."
                rec.persist()

            def on_progress(stage: str, pct: int, detail: str):
                with self.lock:
                    rec.stage = stage
                    rec.progress_pct = pct
                    rec.detail = detail
                    rec.persist()

            try:
                with self.gpu_lock:
                    res = run_reconstruction_job(
                        session_dir=rec.input_dir,
                        output_dir=rec.output_dir,
                        core=self.core,
                        models=self.models,
                        requested_mode=rec.mode,
                        progress_cb=on_progress,
                        cancel_check=rec.cancel_flag.is_set,
                    )
                with self.lock:
                    rec.state = "done"
                    rec.stage = "done"
                    rec.progress_pct = 100
                    rec.metrics = res["metrics"]
                    rec.mode = res["metrics"].get("mode", rec.mode)
                    rec.artifacts = res["artifacts"]
                    rec.finished_at = time.time()
                    rec.persist()
                print(
                    f"[pc-worker] DONE job={rec.job_id} session={rec.session_id} mode={rec.mode} "
                    f"elapsed={rec.metrics.get('elapsed_s')}s artifacts={[a['name'] for a in rec.artifacts]}",
                    flush=True,
                )
            except Exception as e:
                tb = traceback.format_exc()
                print(f"[pc-worker] FAILED job={rec.job_id}: {e}\n{tb}", flush=True)
                with self.lock:
                    rec.state = "cancelled" if rec.cancel_flag.is_set() else "failed"
                    rec.stage = rec.state
                    rec.error = str(e)
                    rec.detail = f"Failed: {e}"
                    rec.finished_at = time.time()
                    rec.persist()


def _safe_extract_tar(tar_path: Path, dst_dir: Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_real = dst_dir.resolve()
    count = 0
    with tarfile.open(tar_path, mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile() and not member.isdir():
                continue
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                continue
            target = (dst_dir / rel).resolve()
            if not str(target).startswith(str(dst_real) + os.sep) and target != dst_real:
                continue
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, open(target, "wb") as out:
                    while True:
                        chunk = src.read(256 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                count += 1
    return count


def make_handler(engine: WorkerEngine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args):
            print(f"[http] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: Dict):
            raw = json.dumps(obj, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, code: int, body: str):
            raw = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _read_body_to_file(self, dst_path: Path) -> int:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            total = 0
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            with open(dst_path, "wb") as out:
                if "chunked" in te:
                    while True:
                        line = self.rfile.readline()
                        if not line:
                            break
                        size_str = line.split(b";", 1)[0].strip()
                        if not size_str:
                            continue
                        chunk_size = int(size_str, 16)
                        if chunk_size == 0:
                            # Consume trailing CRLF / optional trailers.
                            while True:
                                tr = self.rfile.readline()
                                if not tr or tr in (b"\r\n", b"\n"):
                                    break
                            break
                        rem = chunk_size
                        while rem > 0:
                            buf = self.rfile.read(min(256 * 1024, rem))
                            if not buf:
                                raise IOError("Unexpected EOF inside chunked upload")
                            out.write(buf)
                            rem -= len(buf)
                            total += len(buf)
                        self.rfile.read(2)  # trailing \r\n
                else:
                    cl = int(self.headers.get("Content-Length") or "0")
                    rem = cl
                    while rem > 0:
                        buf = self.rfile.read(min(256 * 1024, rem))
                        if not buf:
                            raise IOError("Unexpected EOF during upload")
                        out.write(buf)
                        rem -= len(buf)
                        total += len(buf)
            return total

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"

            if path == "/":
                self._serve_dashboard()
                return
            if path == "/health":
                self._send_json(HTTPStatus.OK, engine.health())
                return
            if path == "/calibrate_plane":
                if engine.core is None:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"Native core unavailable: {engine.core_error}"})
                    return
                calib_id = f"calib_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
                calib_dir = engine.work_dir / "calibrations" / calib_id
                tar_path = calib_dir / "calib.tar"
                try:
                    nbytes = self._read_body_to_file(tar_path)
                    if nbytes < 256:
                        raise ValueError(f"Calibration bundle too small ({nbytes} bytes)")
                    _safe_extract_tar(tar_path, calib_dir / "input")
                    tar_path.unlink(missing_ok=True)
                    with engine.gpu_lock:
                        result = solve_guided_plane_cuda(calib_dir / "input", engine.core, engine.models)
                    print(
                        f"[pc-worker] CALIB_PLANE OK id={calib_id} B={-result['plane']['d_mm']:.1f}mm "
                        f"desk={result['plane']['desk_mad_mm']}mm in {result['elapsed_s']}s on {result['gpu']}",
                        flush=True,
                    )
                    self._send_json(HTTPStatus.OK, result)
                except Exception as e:
                    tar_path.unlink(missing_ok=True)
                    print(f"[pc-worker] CALIB_PLANE FAILED: {e}\n{traceback.format_exc()}", flush=True)
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(e)})
                return

            if path == "/jobs":
                self._send_json(HTTPStatus.OK, {"jobs": engine.list_jobs()})
                return
            if path == "/storage":
                self._send_json(HTTPStatus.OK, engine.storage_summary())
                return

            parts = [unquote(p) for p in path.split("/") if p]
            if len(parts) == 3 and parts[0] == "jobs" and parts[1] == "by_session":
                sid = parts[2]
                with engine.lock:
                    cands = [j for j in engine.jobs.values() if j.session_id == sid and j.state == "done"]
                cands.sort(key=lambda j: j.created_at, reverse=True)
                if not cands:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "No completed job for session"})
                else:
                    self._send_json(HTTPStatus.OK, {"ok": True, **cands[0].to_dict()})
                return

            if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "status":
                rec = engine.get_job(parts[1])
                if rec is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Job not found"})
                else:
                    self._send_json(HTTPStatus.OK, rec.to_dict())
                return

            if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "mesh_info":
                rec = engine.get_job(parts[1])
                if rec is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Job not found"})
                    return
                if engine.core is None:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": "Native core unavailable"})
                    return
                try:
                    with engine.remesh_lock:
                        info = ensure_job_mesh_cache(rec.job_dir, engine.core)
                    self._send_json(HTTPStatus.OK, {
                        "ok": True,
                        "job_id": rec.job_id,
                        "session_id": rec.session_id,
                        **info,
                    })
                except Exception as e:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(e)})
                return

            if len(parts) == 4 and parts[0] == "jobs" and parts[2] == "download":
                rec = engine.get_job(parts[1])
                fname = parts[3]
                if rec is None or not SAFE_NAME_RE.match(fname):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Artifact not found"})
                    return
                fpath = rec.output_dir / fname
                if not fpath.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found"})
                    return
                size = fpath.stat().st_size
                self.send_response(HTTPStatus.OK)
                ctype = "application/json" if fname.endswith(".json") else "application/octet-stream"
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(size))
                self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                self.send_header("Connection", "close")
                self.end_headers()
                with open(fpath, "rb") as f:
                    while True:
                        chunk = f.read(256 * 1024)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown route"})

        def do_DELETE(self):
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            parts = [unquote(p) for p in path.split("/") if p]
            if len(parts) == 2 and parts[0] == "jobs":
                try:
                    res = engine.delete_job(parts[1])
                    self._send_json(HTTPStatus.OK, res)
                except RuntimeError as e:
                    self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": str(e)})
                except Exception as e:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(e)})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Unknown route"})

        def do_POST(self):
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            parts = [unquote(p) for p in path.split("/") if p]

            if path == "/prescan_ba":
                if engine.core is None or not getattr(engine.core, "has_prescan_ba", False):
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"ok": False, "error": f"Pre-Scan BA unavailable: {engine.core_error or 'core missing pc_run_prescan_ba'}"},
                    )
                    return
                if not engine.gpu_lock.acquire(blocking=False):
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"ok": False, "error": "PC GPU worker busy with another job"},
                    )
                    return
                ps_id = f"ps_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
                ps_dir = engine.work_dir / "prescan_ba" / ps_id
                snap_path = ps_dir / "ba_snapshot.bin"
                try:
                    nbytes = self._read_body_to_file(snap_path)
                    if nbytes < 256:
                        raise ValueError(f"Pre-Scan snapshot too small ({nbytes} bytes)")
                    max_kp = int(self.headers.get("X-Max-Kp") or "1024")
                    max_kp = max(512, min(1536, max_kp))
                    result = solve_prescan_ba_cuda(snap_path, engine.core, engine.models, max_kp=max_kp)
                    print(
                        f"[pc-worker] PRESCAN_BA OK id={ps_id} kfs={result['locked_kfs']} "
                        f"live_pts={result['locked_points']} blob={result['blob_bytes']}B "
                        f"in {result['elapsed_s']}s on {result['gpu']}",
                        flush=True,
                    )
                    self._send_json(HTTPStatus.OK, result)
                except Exception as e:
                    print(f"[pc-worker] PRESCAN_BA FAILED: {e}\n{traceback.format_exc()}", flush=True)
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(e)})
                finally:
                    engine.gpu_lock.release()
                    shutil.rmtree(ps_dir, ignore_errors=True)
                return

            if path == "/calibrate_plane":
                if engine.core is None:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"Native core unavailable: {engine.core_error}"})
                    return
                calib_id = f"calib_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
                calib_dir = engine.work_dir / "calibrations" / calib_id
                tar_path = calib_dir / "calib.tar"
                try:
                    nbytes = self._read_body_to_file(tar_path)
                    if nbytes < 256:
                        raise ValueError(f"Calibration bundle too small ({nbytes} bytes)")
                    _safe_extract_tar(tar_path, calib_dir / "input")
                    tar_path.unlink(missing_ok=True)
                    with engine.gpu_lock:
                        result = solve_guided_plane_cuda(calib_dir / "input", engine.core, engine.models)
                    print(
                        f"[pc-worker] CALIB_PLANE OK id={calib_id} B={-result['plane']['d_mm']:.1f}mm "
                        f"desk={result['plane']['desk_mad_mm']}mm in {result['elapsed_s']}s on {result['gpu']}",
                        flush=True,
                    )
                    self._send_json(HTTPStatus.OK, result)
                except Exception as e:
                    tar_path.unlink(missing_ok=True)
                    print(f"[pc-worker] CALIB_PLANE FAILED: {e}\n{traceback.format_exc()}", flush=True)
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(e)})
                return

            if path == "/jobs":
                raw_sid = (self.headers.get("X-Session-Id") or "").strip()
                sid = re.sub(r"[^A-Za-z0-9._-]", "_", raw_sid)[:80] or time.strftime("scan-%Y%m%d-%H%M%S")
                mode = (self.headers.get("X-Job-Mode") or "laser_only").strip().lower()
                job_id = f"{sid}_{uuid.uuid4().hex[:6]}"
                job_dir = engine.jobs_dir / job_id
                tar_path = job_dir / "upload.tar"
                try:
                    t0 = time.time()
                    nbytes = self._read_body_to_file(tar_path)
                    if nbytes < 512:
                        raise ValueError(f"Upload too small ({nbytes} bytes)")
                    nfiles = _safe_extract_tar(tar_path, job_dir / "input")
                    tar_path.unlink(missing_ok=True)
                    print(
                        f"[pc-worker] RECEIVED job={job_id} session={sid} mode={mode} "
                        f"bytes={nbytes / (1024 * 1024):.1f}MB files={nfiles} in {time.time() - t0:.1f}s",
                        flush=True,
                    )
                    rec = engine.enqueue_job(session_id=sid, mode=mode, job_dir=job_dir)
                    self._send_json(HTTPStatus.ACCEPTED, rec.to_dict())
                except Exception as e:
                    tar_path.unlink(missing_ok=True)
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
                return

            if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "remesh":
                job_id = parts[1]
                rec = engine.get_job(job_id)
                if rec is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Job not found"})
                    return
                if engine.core is None:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": "Native core unavailable"})
                    return
                try:
                    clen = int(self.headers.get("Content-Length") or "0")
                    raw_body = self.rfile.read(min(clen, 65536)) if clen > 0 else b"{}"
                    params = json.loads(raw_body.decode("utf-8", errors="ignore") or "{}")
                    if not isinstance(params, dict):
                        params = {}
                except Exception as e:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid JSON: {e}"})
                    return

                with engine.lock:
                    my_seq = engine.remesh_seq.get(job_id, 0) + 1
                    engine.remesh_seq[job_id] = my_seq

                try:
                    with engine.remesh_lock:
                        with engine.lock:
                            latest_seq = engine.remesh_seq.get(job_id, 0)
                        if my_seq < latest_seq and not params.get("save_as"):
                            self._send_json(HTTPStatus.CONFLICT, {"ok": False, "superseded": True})
                            return
                        t_r0 = time.time()
                        ply_path, meta = remesh_job_live(rec.job_dir, engine.core, params)
                        with engine.lock:
                            latest_seq = engine.remesh_seq.get(job_id, 0)
                        if my_seq < latest_seq and not params.get("save_as"):
                            self._send_json(HTTPStatus.CONFLICT, {"ok": False, "superseded": True})
                            return
                        ply_bytes = ply_path.read_bytes()
                        if meta.get("saved_artifact"):
                            with engine.lock:
                                art_name = str(meta["saved_artifact"])
                                rec.artifacts = [a for a in rec.artifacts if a.get("name") != art_name]
                                rec.artifacts.append({
                                    "name": art_name,
                                    "kind": "mesh_ply",
                                    "size_bytes": len(ply_bytes),
                                })
                                rec.persist()
                    elapsed_ms = (time.time() - t_r0) * 1000.0
                    print(
                        f"[pc-worker] REMESH job={job_id} src={meta.get('source')} ak={1 if meta.get('anti_knot') else 0} "
                        f"mls={meta.get('mls_passes', 0)}@{meta.get('mls_radius_mm', 2.5)}mm vox={meta.get('voxel_fuse_mm', 0.0)}mm "
                        f"d={meta.get('depth')} spn={params.get('samples_per_node')} taubin={meta.get('taubin_iters')} "
                        f"hit={meta.get('cache_hit')} -> {meta.get('triangles', 0):,} tris "
                        f"({len(ply_bytes)/1e6:.2f}MB) in {elapsed_ms:.0f}ms",
                        flush=True,
                    )
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(ply_bytes)))
                    self.send_header("X-Mesh-Vertices", str(int(meta.get("vertices", 0))))
                    self.send_header("X-Mesh-Triangles", str(int(meta.get("triangles", 0))))
                    self.send_header("X-Mesh-Fused-Points", str(int(meta.get("fused_points", 0))))
                    self.send_header("X-Mesh-Depth", str(int(meta.get("depth", 0))))
                    self.send_header("X-Mesh-Solve-Ms", f"{elapsed_ms:.0f}")
                    self.send_header("X-Mesh-Taubin-Ms", f"{float(meta.get('taubin_ms', 0.0)):.0f}")
                    self.send_header("X-Mesh-Clean-Ms", f"{float(meta.get('clean_ms', 0.0)):.0f}")
                    self.send_header("X-Mesh-Anti-Knot", "1" if meta.get("anti_knot") else "0")
                    self.send_header("X-Mesh-Sss-Mm", f"{float(meta.get('sss_comp_mm', 0.0)):.3f}")
                    self.send_header("X-Mesh-Mls-Radius", f"{float(meta.get('mls_radius_mm', 2.5)):.2f}")
                    self.send_header("X-Mesh-Cell-Mm", f"{float(meta.get('cell_mm', 0.0)):.3f}")
                    self.send_header("X-Mesh-Cache-Hit", "1" if meta.get("cache_hit") else "0")
                    self.send_header("X-Mesh-Source", str(meta.get("source", "full")))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(ply_bytes)
                except Exception as e:
                    print(f"[pc-worker] REMESH FAILED job={job_id}: {e}\n{traceback.format_exc()}", flush=True)
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(e)})
                return

            if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "reclean_cloud":
                job_id = parts[1]
                rec = engine.get_job(job_id)
                if rec is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Job not found"})
                    return
                try:
                    clen = int(self.headers.get("Content-Length") or "0")
                    raw_body = self.rfile.read(min(clen, 65536)) if clen > 0 else b"{}"
                    params = json.loads(raw_body.decode("utf-8", errors="ignore") or "{}")
                    if not isinstance(params, dict):
                        params = {}
                except Exception as e:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid JSON: {e}"})
                    return

                with engine.lock:
                    my_seq = engine.remesh_seq.get(job_id, 0) + 1
                    engine.remesh_seq[job_id] = my_seq

                try:
                    with engine.remesh_lock:
                        with engine.lock:
                            latest_seq = engine.remesh_seq.get(job_id, 0)
                        if my_seq < latest_seq and not params.get("save_as"):
                            self._send_json(HTTPStatus.CONFLICT, {"ok": False, "superseded": True})
                            return
                        t_c0 = time.time()
                        ply_path, meta = reclean_cloud_live(rec.job_dir, engine.core, params)
                        with engine.lock:
                            latest_seq = engine.remesh_seq.get(job_id, 0)
                        if my_seq < latest_seq and not params.get("save_as"):
                            self._send_json(HTTPStatus.CONFLICT, {"ok": False, "superseded": True})
                            return
                        ply_bytes = ply_path.read_bytes()
                        if meta.get("saved_artifact"):
                            with engine.lock:
                                art_name = str(meta["saved_artifact"])
                                rec.artifacts = [a for a in rec.artifacts if a.get("name") != art_name]
                                rec.artifacts.append({
                                    "name": art_name,
                                    "kind": "object_clean_ply" if meta.get("source") == "object" else "ply",
                                    "size_bytes": len(ply_bytes),
                                })
                                rec.persist()
                    elapsed_ms = (time.time() - t_c0) * 1000.0
                    print(
                        f"[pc-worker] RECLEAN_CLOUD job={job_id} src={meta.get('source')} stride={meta.get('preview_stride', 1)} "
                        f"mls={meta.get('mls_passes', 0)}@{meta.get('mls_radius_mm', 2.2)}mm snr={meta.get('quad_flat_snr', 0):.1f} "
                        f"cull={meta.get('floater_cull_mm', 0):.2f}mm sss={meta.get('sss_comp_mm', 0):.2f}mm "
                        f"bhit={meta.get('base_cache_hit')} hit={meta.get('cache_hit')} -> {meta.get('output_points', 0):,} pts "
                        f"({len(ply_bytes)/1e6:.2f}MB) in {elapsed_ms:.0f}ms",
                        flush=True,
                    )
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(ply_bytes)))
                    self.send_header("X-Cloud-Points", str(int(meta.get("output_points", 0))))
                    self.send_header("X-Cloud-Input-Points", str(int(meta.get("input_points", 0))))
                    self.send_header("X-Cloud-Floaters-Dropped", str(int(meta.get("floaters_dropped", 0))))
                    self.send_header("X-Cloud-Solve-Ms", f"{elapsed_ms:.0f}")
                    self.send_header("X-Cloud-Clean-Ms", f"{float(meta.get('clean_ms', 0.0)):.0f}")
                    self.send_header("X-Cloud-Anti-Knot", "1" if meta.get("anti_knot") else "0")
                    self.send_header("X-Cloud-Sss-Mm", f"{float(meta.get('sss_comp_mm', 0.0)):.3f}")
                    self.send_header("X-Cloud-Mls-Radius", f"{float(meta.get('mls_radius_mm', 2.2)):.2f}")
                    self.send_header("X-Cloud-Flat-Snr", f"{float(meta.get('quad_flat_snr', 1.6)):.2f}")
                    self.send_header("X-Cloud-Floater-Mm", f"{float(meta.get('floater_cull_mm', 0.0)):.2f}")
                    self.send_header("X-Cloud-Preview-Stride", str(int(meta.get("preview_stride", 1))))
                    self.send_header("X-Cloud-Base-Hit", "1" if meta.get("base_cache_hit") else "0")
                    self.send_header("X-Cloud-Cache-Hit", "1" if meta.get("cache_hit") else "0")
                    self.send_header("X-Cloud-Source", str(meta.get("source", "full")))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(ply_bytes)
                except Exception as e:
                    print(f"[pc-worker] RECLEAN_CLOUD FAILED job={job_id}: {e}\n{traceback.format_exc()}", flush=True)
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(e)})
                return

            if path == "/storage/purge_calibrations":
                self._send_json(HTTPStatus.OK, engine.purge_calibrations())
                return

            if path == "/storage/purge_completed_jobs":
                self._send_json(HTTPStatus.OK, engine.purge_completed_jobs())
                return

            if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "delete":
                try:
                    self._send_json(HTTPStatus.OK, engine.delete_job(parts[1]))
                except RuntimeError as e:
                    self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": str(e)})
                except Exception as e:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(e)})
                return

            if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "trim_raw":
                try:
                    self._send_json(HTTPStatus.OK, engine.trim_job_raw(parts[1]))
                except FileNotFoundError as e:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(e)})
                except RuntimeError as e:
                    self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": str(e)})
                except Exception as e:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(e)})
                return

            if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "reprocess":
                try:
                    clen = int(self.headers.get("Content-Length") or "0")
                    body = self.rfile.read(min(clen, 16384)) if clen > 0 else b"{}"
                    req_j = json.loads(body.decode("utf-8", errors="ignore") or "{}")
                    mode_ov = str(req_j.get("mode") or "") if isinstance(req_j, dict) else ""
                    res_dict = engine.reprocess_job(parts[1], mode_override=mode_ov)
                    self._send_json(HTTPStatus.ACCEPTED, res_dict)
                except FileNotFoundError as e:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(e)})
                except RuntimeError as e:
                    self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": str(e)})
                except Exception as e:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(e)})
                return

            if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "cancel":
                ok = engine.cancel_job(parts[1])
                if not ok:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Job not found"})
                else:
                    self._send_json(HTTPStatus.OK, {"ok": True, "job_id": parts[1]})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown route"})

        def _serve_dashboard(self):
            h = engine.health()
            st = engine.storage_summary()
            jobs_by_id = {j["job_id"]: j for j in engine.list_jobs(limit=50)}
            rows = []
            for sj in st["jobs"]:
                jid = sj["job_id"]
                jfull = jobs_by_id.get(jid) or {}
                links = " ".join(
                    f'<a href="/jobs/{html.escape(jid)}/download/{html.escape(a["name"])}">'
                    f'{html.escape(a["name"])} ({a["size_bytes"] / (1024 * 1024):.1f} MB)</a>'
                    for a in jfull.get("artifacts", [])
                )
                tot_mb = sj["total_bytes"] / (1024 * 1024)
                in_mb = sj["input_bytes"] / (1024 * 1024)
                active = sj["state"] in ("queued", "running")
                reproc_btn = (
                    f'<button class="btn" onclick="act(\'/jobs/{html.escape(jid)}/reprocess\', \'Reprocess {html.escape(sj["session_id"])} with latest PC pipeline?\')">Reprocess</button>'
                    if (not active and sj.get("can_reprocess")) else ""
                )
                trim_btn = (
                    f'<button class="btn" onclick="act(\'/jobs/{html.escape(jid)}/trim_raw\', \'Trim {in_mb:.0f} MB raw input?\')">Trim Raw</button>'
                    if (not active and sj["input_bytes"] > 1024 * 1024) else ""
                )
                del_btn = (
                    f'<button class="btn danger" onclick="act(\'/jobs/{html.escape(jid)}/delete\', \'Delete job {html.escape(sj["session_id"])} ({tot_mb:.0f} MB)?\')">Delete</button>'
                    if not active else ""
                )
                rows.append(
                    f"<tr><td>{html.escape(sj['session_id'])}</td><td>{html.escape(sj['mode'])}</td>"
                    f"<td><b>{html.escape(sj['state'])}</b></td>"
                    f"<td>{tot_mb:.1f} MB<br><span class='sub'>raw {in_mb:.0f}M · cache {sj['cache_bytes']/(1024*1024):.0f}M</span></td>"
                    f"<td>{links or '-'}</td><td>{reproc_btn} {trim_btn} {del_btn}</td></tr>"
                )
            free_gb = st["disk_free_bytes"] / (1024 ** 3)
            jobs_gb = st["jobs_bytes"] / (1024 ** 3)
            cal_gb = st["calibrations_bytes"] / (1024 ** 3)
            purge_cal_btn = (
                f'<button class="btn danger" onclick="act(\'/storage/purge_calibrations\', '
                f'\'Delete all {st["calibrations_count"]} calibration bundles ({cal_gb:.2f} GB)?\')">'
                f'Purge Calibrations</button>'
                if st["calibrations_count"] > 0 else ""
            )
            purge_jobs_btn = (
                f'<button class="btn danger" onclick="act(\'/storage/purge_completed_jobs\', '
                f'\'Delete ALL completed scan jobs on PC ({jobs_gb:.2f} GB)?\')">'
                f'Delete All Completed</button>'
                if len(st["jobs"]) > 0 else ""
            )
            body = f"""<!doctype html>
<html><head><meta charset="utf-8">
<title>EasyScanner PC Worker</title>
<style>
body{{background:#0b0d12;color:#e2e8f0;font-family:system-ui,sans-serif;padding:24px;max-width:1180px;margin:auto}}
h1{{margin:0 0 8px}} .pill{{display:inline-block;padding:4px 10px;border-radius:999px;background:#1e293b;margin:4px 8px 4px 0;font-size:13px}}
.ok{{background:#064e3b;color:#6ee7b7}} .bad{{background:#7f1d1d;color:#fca5a5}}
.btn{{background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:8px;padding:5px 10px;cursor:pointer;font-size:12px;margin-right:4px}}
.btn:hover{{background:#334155}} .danger{{border-color:#7f1d1d;color:#fda4af}} .danger:hover{{background:#7f1d1d;color:#fff}}
.sub{{font-size:11px;color:#94a3b8}}
table{{width:100%;border-collapse:collapse;margin-top:18px;font-size:14px}}
th,td{{border-bottom:1px solid #1e293b;padding:10px 8px;text-align:left;vertical-align:top}}
a{{color:#38bdf8;margin-right:10px;display:inline-block}}
</style>
<script>
async function act(url, msg) {{
  if (msg && !confirm(msg)) return;
  const r = await fetch(url, {{method: 'POST'}});
  const j = await r.json().catch(() => ({{}}));
  if (!r.ok) alert(j.error || ('HTTP ' + r.status));
  location.reload();
}}
</script></head><body>
<h1>EasyScanner PC CUDA Worker — Session Manager</h1>
<div>
  <span class="pill {'ok' if h['ok'] else 'bad'}">{'READY' if h['ok'] else 'NOT READY'}</span>
  <span class="pill">{html.escape(str(h['device']))} ({h['vram_gb']} GB)</span>
  <span class="pill">Disk Free: {free_gb:.1f} GB</span>
  <span class="pill">Jobs: {jobs_gb:.2f} GB ({len(st['jobs'])})</span>
  <span class="pill">Calibrations: {cal_gb:.2f} GB ({st['calibrations_count']})</span>
  <button class="btn" onclick="location.reload()">Refresh</button>
  {purge_cal_btn}
  {purge_jobs_btn}
</div>
<table><thead><tr><th>Session</th><th>Mode</th><th>State</th><th>Size</th><th>Downloads</th><th>Actions</th></tr></thead>
<tbody>{''.join(rows) or '<tr><td colspan="6">No scans on PC.</td></tr>'}</tbody></table>
</body></html>"""
            self._send_html(HTTPStatus.OK, body)

    return Handler


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="EasyScanner PC CUDA Reconstruction Worker")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8785)
    ap.add_argument("--work-dir", default=str(here / "work"))
    ap.add_argument("--core-so", default=str(here / "libpc_worker_core.so"))
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--device", default=None, help="Force 'cuda' or 'cpu' (default: auto)")
    args = ap.parse_args()

    weights_dir = resolve_weights_dir(args.weights_dir)
    engine = WorkerEngine(
        work_dir=Path(args.work_dir),
        core_so=Path(args.core_so),
        weights_dir=weights_dir,
        device=args.device,
    )
    h = engine.health()
    print(
        f"[pc-worker] EasyScanner PC Worker v{WORKER_VERSION} listening on http://{args.host}:{args.port} "
        f"| device={h['device']} | gsplat={h['gsplat']} | core={h['core_ready']} | weights={h['weights_ready']}",
        flush=True,
    )
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    srv.daemon_threads = True
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[pc-worker] Shutting down...", flush=True)
        srv.server_close()


if __name__ == "__main__":
    main()
