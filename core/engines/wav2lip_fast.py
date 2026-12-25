"""
core/engines/wav2lip_fast.py — persistent, in-process Wav2Lip (D-018).

Differences from core/engines/wav2lip.py (the subprocess baseline):
- the model is loaded ONCE (load_time_s is measured separately);
- face detection on the base (idle) video runs ONCE in prepare() and is cached;
- frames are piped straight into ffmpeg (h264 + yuv420p + aac + faststart),
  so there is no intermediate AVI and no second re-encode;
- a frame cursor continues the idle motion from one sentence to the next.

Same Wav2Lip GAN checkpoint and the same 96x96 face crop as the baseline, so
quality is identical; only the engineering around the model changes.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import subprocess
import sys
import tempfile
import time
from typing import Optional

import numpy as np

import config
from core.avatar_engine import LipsyncResult, VRAMSampler, detect_base_kind, probe_video, register

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
WAV2LIP_PATH = os.path.join(PROJECT_ROOT, "Wav2Lip")
CHECKPOINT_PATH = os.path.join(WAV2LIP_PATH, "checkpoints", "wav2lip_gan.pth")
CACHE_DIR = os.getenv("W2L_CACHE_DIR", "/tmp/wav2lip_fast_cache")

IMG_SIZE = 96
MEL_STEP = 16
FPS = 25.0


def _to_wav16k(path: str) -> tuple[str, bool]:
    """Return a 16 kHz mono WAV path (converted copy if needed) and whether it is temporary."""
    if path.lower().endswith(".wav"):
        return path, False
    fd, out = tempfile.mkstemp(suffix=".wav", prefix="w2lf_")
    os.close(fd)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ar", "16000", "-ac", "1", out], check=True)
    return out, True


@register("wav2lip_fast")
class Wav2LipFastEngine:
    name = "wav2lip_fast"

    def __init__(self, batch_size: int = 32, pads=(0, 10, 0, 0), resize_factor: int = 1, smooth_T: int = 5):
        self.batch_size = batch_size
        self.pads = pads
        self.resize_factor = resize_factor
        self.smooth_T = smooth_T
        self._model = None
        self._audio = None
        self._torch = None
        self._device = "cpu"
        self.load_time_s = float("nan")
        self._base = None          # source path of the prepared base
        self._frames = None        # list of BGR frames
        self._coords = None        # list of (y1, y2, x1, x2)
        self._faces96 = None       # np.uint8 [N, 96, 96, 3]
        self._cursor = 0

    # ── availability ──────────────────────────────────────────────────────
    def is_available(self) -> bool:
        return os.path.isfile(os.path.join(WAV2LIP_PATH, "inference.py")) and os.path.isfile(CHECKPOINT_PATH)

    # ── imports from the Wav2Lip repo (generic module names: audio, models) ─
    def _import_w2l(self):
        if WAV2LIP_PATH not in sys.path:
            sys.path.insert(0, WAV2LIP_PATH)
        saved = {}
        for name in ("audio", "hparams", "models", "face_detection"):
            mod = sys.modules.get(name)
            if mod is not None and not str(getattr(mod, "__file__", "") or "").startswith(WAV2LIP_PATH):
                saved[name] = sys.modules.pop(name)
        try:
            audio = importlib.import_module("audio")
            models = importlib.import_module("models")
            face_detection = importlib.import_module("face_detection")
        finally:
            sys.modules.update(saved)
        return audio, models, face_detection

    def load(self) -> float:
        if self._model is not None:
            return 0.0
        import torch
        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        t0 = time.perf_counter()
        audio, models, _ = self._import_w2l()
        self._audio = audio
        ckpt = torch.load(CHECKPOINT_PATH, map_location=self._device, weights_only=False)
        state = {k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}
        model = models.Wav2Lip()
        model.load_state_dict(state)
        self._model = model.to(self._device).eval()
        if self._device == "cuda":
            torch.cuda.synchronize()
        self.load_time_s = time.perf_counter() - t0
        print(f"[wav2lip_fast] model loaded on {self._device} in {self.load_time_s:.2f}s")
        return self.load_time_s

    # ── one-off base preparation: read frames + detect faces (cached) ────
    def prepare(self, base_path: str) -> float:
        base_path = os.path.abspath(base_path)
        if self._base == base_path and self._frames is not None:
            return 0.0
        import cv2
        t0 = time.perf_counter()
        if detect_base_kind(base_path) == "image":
            frames = [cv2.imread(base_path)]
        else:
            cap = cv2.VideoCapture(base_path)
            frames = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(fr)
            cap.release()
        if not frames:
            raise RuntimeError(f"Could not read frames from {base_path}")
        if self.resize_factor > 1:
            frames = [cv2.resize(f, (f.shape[1] // self.resize_factor, f.shape[0] // self.resize_factor)) for f in frames]
        # yuv420p needs even width/height
        h, w = frames[0].shape[:2]
        frames = [f[: h - h % 2, : w - w % 2] for f in frames]

        st = os.stat(base_path)
        key = hashlib.sha1(f"{base_path}|{st.st_size}|{st.st_mtime}|{self.resize_factor}|{self.pads}".encode()).hexdigest()[:16]
        os.makedirs(CACHE_DIR, exist_ok=True)
        cache = os.path.join(CACHE_DIR, f"boxes_{key}.npy")
        if os.path.isfile(cache):
            boxes = np.load(cache)
        else:
            _, _, face_detection = self._import_w2l()
            import torch
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            det = face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False, device=dev)
            preds = []
            # Smaller batch when the source video is large (OOM on L4 for 1200x1200).
            bs = 1 if frames[0].shape[0] * frames[0].shape[1] > 500_000 else 16
            for i in range(0, len(frames), bs):
                preds.extend(det.get_detections_for_batch(np.array(frames[i:i + bs])))
            del det
            py1, py2, px1, px2 = self.pads
            rows = []
            last = None
            for rect, img in zip(preds, frames):
                if rect is None:
                    if last is None:
                        raise RuntimeError("Face not detected in the base video")
                    rows.append(last)
                    continue
                y1 = max(0, rect[1] - py1); y2 = min(img.shape[0], rect[3] + py2)
                x1 = max(0, rect[0] - px1); x2 = min(img.shape[1], rect[2] + px2)
                last = [x1, y1, x2, y2]
                rows.append(last)
            boxes = np.array(rows, dtype=np.float64)
            T = self.smooth_T
            for i in range(len(boxes)):
                win = boxes[len(boxes) - T:] if i + T > len(boxes) else boxes[i:i + T]
                boxes[i] = np.mean(win, axis=0)
            boxes = boxes.astype(np.int64)
            np.save(cache, boxes)
        coords, faces = [], []
        for img, (x1, y1, x2, y2) in zip(frames, boxes):
            coords.append((int(y1), int(y2), int(x1), int(x2)))
            faces.append(cv2.resize(img[y1:y2, x1:x2], (IMG_SIZE, IMG_SIZE)))
        self._frames, self._coords = frames, coords
        self._faces96 = np.asarray(faces, dtype=np.uint8)
        self._base = base_path
        self._cursor = 0
        dt = time.perf_counter() - t0
        print(f"[wav2lip_fast] prepared {len(frames)} frames ({w}x{h}) in {dt:.1f}s")
        return dt

    def reset_cursor(self):
        self._cursor = 0

    # ── per-sentence inference ───────────────────────────────────────────
    def generate(self, audio_path: str, base_path: Optional[str] = None, out_path: Optional[str] = None,
                 is_warmup: bool = False) -> LipsyncResult:
        import cv2
        if not self.is_available():
            raise FileNotFoundError("Wav2Lip not installed (missing inference.py or checkpoint).")
        load_t = self.load()
        prep_t = self.prepare(base_path or config.IDLE_VIDEO_PATH)
        torch = self._torch
        if out_path is None:
            fd, out_path = tempfile.mkstemp(suffix=".mp4", prefix="w2lf_")
            os.close(fd)
        wav_path, tmp = _to_wav16k(os.path.abspath(audio_path))

        with VRAMSampler() as vram:
            t0 = time.perf_counter()
            wav = self._audio.load_wav(wav_path, 16000)
            mel = self._audio.melspectrogram(wav)
            if np.isnan(mel).any():
                wav = wav + 1e-6 * np.random.randn(len(wav))
                mel = self._audio.melspectrogram(wav)
            chunks, i, mult = [], 0, 80.0 / FPS
            while True:
                s = int(i * mult)
                if s + MEL_STEP > mel.shape[1]:
                    chunks.append(mel[:, mel.shape[1] - MEL_STEP:])
                    break
                chunks.append(mel[:, s:s + MEL_STEP])
                i += 1
            n = len(chunks)
            h, w = self._frames[0].shape[:2]
            ff = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error",
                 "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                 "-i", wav_path,
                 "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
                 "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", out_path],
                stdin=subprocess.PIPE)
            first_frame_s = None
            N = len(self._frames)
            start = self._cursor
            with torch.no_grad():
                for b in range(0, n, self.batch_size):
                    idx = [(start + k) % N for k in range(b, min(n, b + self.batch_size))]
                    faces = self._faces96[idx]
                    masked = faces.copy()
                    masked[:, IMG_SIZE // 2:] = 0
                    img = np.concatenate((masked, faces), axis=3).astype(np.float32) / 255.0
                    mels = np.asarray(chunks[b:b + len(idx)], dtype=np.float32)[..., None]
                    img_t = torch.from_numpy(img.transpose(0, 3, 1, 2)).to(self._device)
                    mel_t = torch.from_numpy(mels.transpose(0, 3, 1, 2)).to(self._device)
                    pred = self._model(mel_t, img_t).cpu().numpy().transpose(0, 2, 3, 1) * 255.0
                    for p, fi in zip(pred, idx):
                        y1, y2, x1, x2 = self._coords[fi]
                        frame = self._frames[fi].copy()
                        frame[y1:y2, x1:x2] = cv2.resize(p.astype(np.uint8), (x2 - x1, y2 - y1))
                        ff.stdin.write(frame.tobytes())
                    if first_frame_s is None:
                        first_frame_s = time.perf_counter() - t0
            t_frames = time.perf_counter() - t0
            ff.stdin.close()
            ff.wait()
            total = time.perf_counter() - t0
        self._cursor = (start + n) % len(self._frames)
        if tmp:
            os.unlink(wav_path)
        if ff.returncode != 0 or not os.path.isfile(out_path) or os.path.getsize(out_path) == 0:
            raise RuntimeError("wav2lip_fast: ffmpeg failed to write the output video")
        dur, fps = probe_video(out_path)
        return LipsyncResult(
            video_path=out_path, time_s=total, video_duration_s=dur or n / FPS, fps=fps or FPS,
            peak_vram_mb=vram.peak_delta_mb, load_time_s=load_t if load_t else self.load_time_s,
            prepare_time_s=prep_t, encode_time_s=total - t_frames, engine=self.name,
            base_kind=detect_base_kind(self._base), is_warmup=is_warmup,
            extra={"n_frames": n, "first_frame_s": first_frame_s, "batch_size": self.batch_size},
        )
