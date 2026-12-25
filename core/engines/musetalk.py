"""
core/engines/musetalk.py — MuseTalk 1.5 engine (client side), D-018.

MuseTalk needs its own Python environment (torch 2.0.1, mmcv/mmpose), so it runs in
a persistent worker process (tools/musetalk_worker.py) started once and kept alive.
This adapter only sends JSON commands to it; models stay loaded between sentences.

Configuration (config.py / env): MUSETALK_DIR, MUSETALK_PYTHON, MUSETALK_CACHE_DIR,
IDLE_VIDEO_PATH.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
from typing import Optional

import config
from core.avatar_engine import LipsyncResult, VRAMSampler, detect_base_kind, probe_video, register

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
WORKER = os.path.join(PROJECT_ROOT, "tools", "musetalk_worker.py")


def _to_wav16k(path: str) -> tuple[str, bool]:
    if path.lower().endswith(".wav"):
        return path, False
    fd, out = tempfile.mkstemp(suffix=".wav", prefix="mt_")
    os.close(fd)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ar", "16000", "-ac", "1", out], check=True)
    return out, True


@register("musetalk")
class MuseTalkEngine:
    name = "musetalk"

    def __init__(self, batch_size: int = 16, max_frames: int = 250):
        self.batch_size = batch_size
        self.max_frames = max_frames   # first 10 s of the idle video; worker mirrors it (ping-pong)
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._prepared: Optional[str] = None
        self.load_time_s = float("nan")
        self.log_path = os.getenv("MUSETALK_LOG", "/tmp/musetalk_worker.log")

    def is_available(self) -> bool:
        d = config.MUSETALK_DIR
        return (os.path.isfile(config.MUSETALK_PYTHON) and os.path.isfile(WORKER)
                and os.path.isfile(os.path.join(d, "models", "musetalkV15", "unet.pth")))

    # ── worker process ────────────────────────────────────────────────────
    def _start(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        env = os.environ.copy()
        env["PYTHONPATH"] = config.MUSETALK_DIR
        env["PYTHONUNBUFFERED"] = "1"
        # The parent (Colab/Jupyter) sets MPLBACKEND=module://matplotlib_inline...,
        # which matplotlib rejects in a standalone subprocess. Force a headless backend.
        env.pop("MPLBACKEND", None)
        env["MPLBACKEND"] = "Agg"
        log = open(self.log_path, "ab")
        self._proc = subprocess.Popen(
            [config.MUSETALK_PYTHON, "-u", WORKER], cwd=config.MUSETALK_DIR, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        hello = self._read()
        if not hello.get("ready"):
            raise RuntimeError(f"MuseTalk worker did not start: {hello}")

    def _read(self) -> dict:
        while True:
            line = self._proc.stdout.readline()
            if line == "":
                raise RuntimeError(f"MuseTalk worker exited (see {self.log_path})")
            if line.startswith("@@JSON "):
                return json.loads(line[7:])
            # library prints go to our log only
            with open(self.log_path, "a") as f:
                f.write(line)

    def _call(self, **msg) -> dict:
        with self._lock:
            self._start()
            self._proc.stdin.write(json.dumps(msg) + "\n")
            self._proc.stdin.flush()
            out = self._read()
        if not out.get("ok", False):
            raise RuntimeError(f"MuseTalk worker error: {out.get('error')}\n{out.get('trace', '')}")
        return out

    def load(self) -> float:
        out = self._call(cmd="load")
        if not out.get("cached"):
            self.load_time_s = out["load_time_s"]
        return out["load_time_s"]

    def prepare(self, base_path: str) -> float:
        base_path = os.path.abspath(base_path)
        if self._prepared == base_path:
            return 0.0
        self.load()
        out = self._call(cmd="prepare", base=base_path, max_frames=self.max_frames,
                         cache_dir=config.MUSETALK_CACHE_DIR)
        self._prepared = base_path
        print(f"[musetalk] prepared {out.get('n_frames')} frames ({out.get('from_cache')}) "
              f"in {out['prepare_time_s']:.1f}s")
        return out["prepare_time_s"]

    def reset_cursor(self):
        self._reset = True

    def generate(self, audio_path: str, base_path: Optional[str] = None, out_path: Optional[str] = None,
                 is_warmup: bool = False) -> LipsyncResult:
        t_load = 0.0
        if self._proc is None or self._proc.poll() is not None:
            t_load = self.load()
        prep_t = self.prepare(base_path or config.IDLE_VIDEO_PATH)
        if out_path is None:
            fd, out_path = tempfile.mkstemp(suffix=".mp4", prefix="musetalk_")
            os.close(fd)
        wav, tmp = _to_wav16k(os.path.abspath(audio_path))
        reset = getattr(self, "_reset", False)
        self._reset = False
        with VRAMSampler() as vram:
            t0 = time.perf_counter()
            out = self._call(cmd="generate", audio=wav, out=os.path.abspath(out_path),
                             batch_size=self.batch_size, reset_cursor=reset)
            elapsed = time.perf_counter() - t0
        if tmp:
            os.unlink(wav)
        if not os.path.isfile(out_path) or os.path.getsize(out_path) == 0:
            raise RuntimeError("MuseTalk produced an empty video")
        dur, fps = probe_video(out_path)
        extra = {k: out.get(k) for k in ("audio_feat_s", "unet_vae_s", "blend_write_s", "first_frame_s",
                                          "n_frames", "torch_peak_alloc_mb", "total_s")}
        extra["batch_size"] = self.batch_size
        return LipsyncResult(
            video_path=out_path, time_s=elapsed, video_duration_s=dur, fps=fps,
            peak_vram_mb=vram.peak_delta_mb, load_time_s=t_load or self.load_time_s,
            prepare_time_s=prep_t, encode_time_s=out.get("encode_wait_s", 0.0), engine=self.name,
            base_kind=detect_base_kind(self._prepared), is_warmup=is_warmup, extra=extra)

    def close(self):
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._call(cmd="quit")
            except Exception:
                pass
            self._proc.kill()
        self._proc = None
        self._prepared = None
