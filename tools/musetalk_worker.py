"""
tools/musetalk_worker.py — persistent MuseTalk 1.5 worker (D-018).

Runs INSIDE the MuseTalk environment (its own venv, Python 3.10, torch 2.0.1,
mmpose 1.1.0), with the MuseTalk repository as working directory. The main app
talks to it through core/engines/musetalk.py with one JSON object per line on
stdin; replies are single lines on stdout prefixed with "@@JSON ".

Commands
  {"cmd": "load"}
  {"cmd": "prepare", "base": "<video>", "max_frames": 250, "cache_dir": "<dir>"}
  {"cmd": "generate", "audio": "<wav>", "out": "<mp4>", "batch_size": 16}
  {"cmd": "quit"}

The avatar preparation follows scripts/realtime_inference.py (Avatar.prepare_material):
face box from DWPose landmarks + S3FD, VAE latents of the 256x256 crop, face-parsing
blend masks. It is done once per base video and cached on disk. Per sentence only the
Whisper-tiny audio encoder, the UNet (single step) and the VAE decoder run.
"""
import json
import os
import pickle
import subprocess
import sys
import time
import traceback

import cv2
import numpy as np
import torch

sys.path.insert(0, os.getcwd())

FPS = 25
EXTRA_MARGIN = 10           # v1.5 default
PARSING_MODE = "jaw"        # v1.5 default
PAD_L, PAD_R = 2, 2         # audio padding (frames)

S = {}                      # global state


def reply(**kw):
    sys.stdout.write("@@JSON " + json.dumps(kw) + "\n")
    sys.stdout.flush()


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cmd_load(_):
    if "unet" in S:
        return {"load_time_s": 0.0, "cached": True}
    t0 = time.perf_counter()
    from transformers import WhisperModel
    from musetalk.utils.utils import load_all_model
    from musetalk.utils.audio_processor import AudioProcessor
    from musetalk.utils.face_parsing import FaceParsing
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae, unet, pe = load_all_model(
        unet_model_path="./models/musetalkV15/unet.pth",
        vae_type="sd-vae",
        unet_config="./models/musetalkV15/musetalk.json",
        device=device,
    )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pe = pe.to(dtype).to(device)
    vae.vae = vae.vae.to(dtype).to(device)
    unet.model = unet.model.to(dtype).to(device)
    ap = AudioProcessor(feature_extractor_path="./models/whisper")
    whisper = WhisperModel.from_pretrained("./models/whisper").to(device=device, dtype=dtype).eval()
    whisper.requires_grad_(False)
    fp = FaceParsing(left_cheek_width=90, right_cheek_width=90)
    S.update(vae=vae, unet=unet, pe=pe, ap=ap, whisper=whisper, fp=fp, device=device, dtype=dtype,
             timesteps=torch.tensor([0], device=device))
    sync()
    return {"load_time_s": time.perf_counter() - t0, "cached": False, "device": str(device)}


def _read_frames(path, max_frames):
    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames


def cmd_prepare(m):
    base = os.path.abspath(m["base"])
    max_frames = int(m.get("max_frames", 250))
    cache_dir = m.get("cache_dir", "/content/musetalk_cache")
    if S.get("base") == (base, max_frames):
        return {"prepare_time_s": 0.0, "from_cache": "memory", "n_frames": len(S["frames"])}
    if "unet" not in S:
        cmd_load({})
    t0 = time.perf_counter()
    st = os.stat(base)
    key = f"{os.path.splitext(os.path.basename(base))[0]}_{st.st_size}_{max_frames}"
    cdir = os.path.join(cache_dir, key)
    frames = _read_frames(base, max_frames)
    h, w = frames[0].shape[:2]
    frames = [f[: h - h % 2, : w - w % 2] for f in frames]
    paths = {k: os.path.join(cdir, k) for k in ("coords.pkl", "mask_coords.pkl", "latents.pt", "masks.pkl")}
    if all(os.path.isfile(p) for p in paths.values()):
        coords = pickle.load(open(paths["coords.pkl"], "rb"))
        mask_coords = pickle.load(open(paths["mask_coords.pkl"], "rb"))
        latents = torch.load(paths["latents.pt"])
        masks = pickle.load(open(paths["masks.pkl"], "rb"))
        source = "disk"
    else:
        os.makedirs(os.path.join(cdir, "imgs"), exist_ok=True)
        img_list = []
        for i, f in enumerate(frames):
            p = os.path.join(cdir, "imgs", f"{i:08d}.png")
            cv2.imwrite(p, f)
            img_list.append(p)
        # importing preprocessing loads DWPose + S3FD (only needed here)
        from musetalk.utils.preprocessing import get_landmark_and_bbox
        from musetalk.utils.blending import get_image_prepare_material
        coord_list, _ = get_landmark_and_bbox(img_list, 0)
        placeholder = (0.0, 0.0, 0.0, 0.0)
        last = None
        coords1, lat1 = [], []
        for bbox, frame in zip(coord_list, frames):
            if bbox == placeholder:
                if last is None:
                    raise RuntimeError("no face in first frame of the base video")
                bbox = last
            x1, y1, x2, y2 = [int(v) for v in bbox]
            y2 = min(y2 + EXTRA_MARGIN, frame.shape[0])
            last = (x1, y1, x2, y2 - EXTRA_MARGIN)
            coords1.append([x1, y1, x2, y2])
            crop = cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
            lat1.append(S["vae"].get_latents_for_unet(crop))
        # ping-pong cycle, as in realtime_inference.py
        coords = coords1 + coords1[::-1]
        latents = lat1 + lat1[::-1]
        cyc_frames = frames + frames[::-1]
        masks, mask_coords = [], []
        for fr, (x1, y1, x2, y2) in zip(cyc_frames, coords):
            mask, crop_box = get_image_prepare_material(fr, [x1, y1, x2, y2], fp=S["fp"], mode=PARSING_MODE)
            masks.append(mask)
            mask_coords.append(crop_box)
        pickle.dump(coords, open(paths["coords.pkl"], "wb"))
        pickle.dump(mask_coords, open(paths["mask_coords.pkl"], "wb"))
        torch.save(latents, paths["latents.pt"])
        pickle.dump(masks, open(paths["masks.pkl"], "wb"))   # masks differ in size per frame
        for p in img_list:
            os.unlink(p)
        source = "computed"
    S.update(base=(base, max_frames), frames=frames + frames[::-1], coords=coords,
             latents=latents, masks=masks, mask_coords=mask_coords, cursor=0)
    sync()
    return {"prepare_time_s": time.perf_counter() - t0, "from_cache": source,
            "n_frames": len(S["frames"]), "width": frames[0].shape[1], "height": frames[0].shape[0]}


@torch.no_grad()
def cmd_generate(m):
    from musetalk.utils.blending import get_image_blending
    audio, out = m["audio"], m["out"]
    bs = int(m.get("batch_size", 16))
    if m.get("reset_cursor"):
        S["cursor"] = 0
    dev, dt = S["device"], S["dtype"]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    feats, length = S["ap"].get_audio_feature(audio, weight_dtype=dt)
    chunks = S["ap"].get_whisper_chunk(feats, dev, dt, S["whisper"], length, fps=FPS,
                                       audio_padding_length_left=PAD_L, audio_padding_length_right=PAD_R)
    sync()
    t_audio = time.perf_counter() - t0
    n = len(chunks)
    N = len(S["frames"])
    h, w = S["frames"][0].shape[:2]
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
         "-i", audio,
         "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", out],
        stdin=subprocess.PIPE)
    start = S["cursor"]
    t_net = t_blend = 0.0
    first = None
    try:
        _loop(chunks, n, N, bs, start, dev, ff, t0, get_image_blending, stats := {"t_net": 0.0, "t_blend": 0.0, "first": None})
    except Exception:
        ff.kill()
        raise
    t_net, t_blend, first = stats["t_net"], stats["t_blend"], stats["first"]
    t_frames = time.perf_counter() - t0
    ff.stdin.close()
    ff.wait()
    total = time.perf_counter() - t0
    S["cursor"] = (start + n) % N
    peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
    return {"ok": ff.returncode == 0, "total_s": total, "audio_feat_s": t_audio, "unet_vae_s": t_net,
            "blend_write_s": t_blend, "encode_wait_s": total - t_frames, "first_frame_s": first,
            "n_frames": n, "torch_peak_alloc_mb": peak}


@torch.no_grad()
def _loop(chunks, n, N, bs, start, dev, ff, t0, get_image_blending, stats):
    for b in range(0, n, bs):
        idx = [(start + k) % N for k in range(b, min(n, b + bs))]
        t1 = time.perf_counter()
        wb = chunks[b:b + len(idx)].to(dev)
        lb = torch.cat([S["latents"][i] for i in idx], dim=0).to(device=dev, dtype=S["unet"].model.dtype)
        audio_feat = S["pe"](wb)
        pred = S["unet"].model(lb, S["timesteps"], encoder_hidden_states=audio_feat).sample
        pred = pred.to(device=dev, dtype=S["vae"].vae.dtype)
        recon = S["vae"].decode_latents(pred)
        sync()
        t2 = time.perf_counter()
        stats["t_net"] += t2 - t1
        for res, fi in zip(recon, idx):
            x1, y1, x2, y2 = S["coords"][fi]
            frame = S["frames"][fi].copy()
            try:
                res = cv2.resize(res.astype(np.uint8), (x2 - x1, y2 - y1))
                frame = get_image_blending(frame, res, [x1, y1, x2, y2], S["masks"][fi], S["mask_coords"][fi])
            except Exception:
                pass
            ff.stdin.write(np.ascontiguousarray(frame).tobytes())
        stats["t_blend"] += time.perf_counter() - t2
        if stats["first"] is None:
            stats["first"] = time.perf_counter() - t0


HANDLERS = {"load": cmd_load, "prepare": cmd_prepare, "generate": cmd_generate}


def main():
    reply(ready=True, pid=os.getpid())
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            m = json.loads(line)
            if m.get("cmd") == "quit":
                reply(ok=True, bye=True)
                break
            out = HANDLERS[m["cmd"]](m)
            out.setdefault("ok", True)
            reply(**out)
        except Exception as e:
            reply(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-3000:])


if __name__ == "__main__":
    main()
