"""
experiments/lse.py — lip-sync quality metrics LSE-D and LSE-C (D-018).

Re-implements the SyncNet evaluation used by Wav2Lip (Prajwal et al., 2020,
evaluation/scores_LSE): S3FD face track -> 224x224 mouth-centred crop (crop scale 0.4)
-> SyncNet (syncnet_v2.model, Chung & Zisserman 2016) -> distance between audio and
video embeddings over offsets of +-15 frames.
  LSE-D = minimum mean distance (lower is better)
  LSE-C = median distance - minimum distance (higher is better)
The scene-detection step of the original pipeline is skipped: every clip is one shot
of one speaker.

Needs the repository https://github.com/joonson/syncnet_python with
data/syncnet_v2.model and detectors/s3fd/weights/sfd_face.pth (see the notebook).

Usage:
  python experiments/lse.py --syncnet_dir /content/syncnet_python \
      --videos results/avatar/*.mp4 --out results/lse.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import torch
from scipy import signal
from scipy.io import wavfile


def load_syncnet(syncnet_dir: str, device: str):
    sys.path.insert(0, syncnet_dir)
    cwd = os.getcwd()
    os.chdir(syncnet_dir)           # S3FD loads its weights from a relative path
    try:
        from SyncNetModel import S
        from detectors import S3FD
        det = S3FD(device=device)
    finally:
        os.chdir(cwd)
    net = S(num_layers_in_fc_layers=1024).to(device).eval()
    state = torch.load(os.path.join(syncnet_dir, "data", "syncnet_v2.model"), map_location=device)
    own = net.state_dict()
    for k, v in state.items():
        own[k].copy_(v)
    return net, det


def read_video(path: str):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    return frames, fps


def face_track(det, frames, scale=0.25):
    boxes, last = [], None
    for fr in frames:
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        b = det.detect_faces(rgb, conf_th=0.9, scales=[scale])
        if len(b):
            i = int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])))
            last = b[i, :4]
        if last is None:
            boxes.append(None)
        else:
            boxes.append(last.copy())
    first = next((x for x in boxes if x is not None), None)
    if first is None:
        raise RuntimeError("no face found")
    return np.array([x if x is not None else first for x in boxes])


def crop_track(frames, boxes, cs=0.4):
    s = np.maximum(boxes[:, 3] - boxes[:, 1], boxes[:, 2] - boxes[:, 0]) / 2
    y = (boxes[:, 1] + boxes[:, 3]) / 2
    x = (boxes[:, 0] + boxes[:, 2]) / 2
    k = min(13, len(frames) // 2 * 2 - 1) if len(frames) > 2 else 1
    if k >= 3:
        s, y, x = (signal.medfilt(v, kernel_size=k) for v in (s, y, x))
    out = []
    for fr, bs, my, mx in zip(frames, s, y, x):
        bsi = int(bs * (1 + 2 * cs))
        pad = np.pad(fr, ((bsi, bsi), (bsi, bsi), (0, 0)), "constant", constant_values=(110, 110))
        my, mx = my + bsi, mx + bsi
        face = pad[int(my - bs):int(my + bs * (1 + 2 * cs)), int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]
        out.append(cv2.resize(face, (224, 224)))
    return out


def audio_mfcc(video: str):
    import python_speech_features
    fd, wav = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-ac", "1", "-vn",
                    "-acodec", "pcm_s16le", "-ar", "16000", wav], check=True)
    sr, audio = wavfile.read(wav)
    os.unlink(wav)
    mfcc = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(audio, sr))])
    return mfcc, len(audio)


@torch.no_grad()
def lse(net, crops, mfcc, n_audio, device, vshift=15, batch=20):
    im = np.stack(crops, axis=3)[None].transpose(0, 3, 4, 1, 2)       # 1,C,T,H,W
    imtv = torch.from_numpy(im.astype(np.float32))
    cct = torch.from_numpy(mfcc[None, None].astype(np.float32))
    min_len = min(len(crops), math.floor(n_audio / 640))
    last = min_len - 5
    if last <= vshift:
        raise RuntimeError("clip too short for SyncNet")
    imf, ccf = [], []
    for i in range(0, last, batch):
        r = range(i, min(last, i + batch))
        imf.append(net.forward_lip(torch.cat([imtv[:, :, v:v + 5] for v in r], 0).to(device)).cpu())
        ccf.append(net.forward_aud(torch.cat([cct[:, :, :, v * 4:v * 4 + 20] for v in r], 0).to(device)).cpu())
    imf, ccf = torch.cat(imf), torch.cat(ccf)
    win = vshift * 2 + 1
    ccp = torch.nn.functional.pad(ccf, (0, 0, vshift, vshift))
    dists = [torch.nn.functional.pairwise_distance(imf[[i], :].repeat(win, 1), ccp[i:i + win, :])
             for i in range(len(imf))]
    mdist = torch.mean(torch.stack(dists, 1), 1)
    minval, minidx = torch.min(mdist, 0)
    return {"lse_d": float(minval), "lse_c": float(torch.median(mdist) - minval),
            "av_offset": int(vshift - minidx)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--syncnet_dir", required=True)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, det = load_syncnet(a.syncnet_dir, device)
    vids = sorted({v for p in a.videos for v in glob.glob(p)})
    rows = []
    for v in vids:
        try:
            frames, fps = read_video(v)
            if abs(fps - 25) > 0.5:
                raise RuntimeError(f"fps={fps}, expected 25")
            crops = crop_track(frames, face_track(det, frames))
            mfcc, n_audio = audio_mfcc(v)
            r = lse(net, crops, mfcc, n_audio, device)
            r.update(video=os.path.basename(v), path=v, n_frames=len(frames), error="")
        except Exception as e:
            r = dict(video=os.path.basename(v), path=v, lse_d=float("nan"), lse_c=float("nan"),
                     av_offset=None, n_frames=None, error=str(e)[:200])
        print(f"{r['video']:40s} LSE-D={r['lse_d']:.3f} LSE-C={r['lse_c']:.3f} off={r['av_offset']} {r['error']}")
        rows.append(r)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "lse_d", "lse_c", "av_offset", "n_frames", "error", "path"])
        w.writeheader()
        w.writerows(rows)
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
