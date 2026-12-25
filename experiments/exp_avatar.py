"""
Experiment A1 — avatar engines (D-018).

Clips: five reference answers of different length, spoken with the tutor voice
(Edge-TTS en-GB-SoniaNeural, -5%), as single WAV files.
Base: the frozen SadTalker idle video (IDLE_VIDEO_PATH, 896x1200, 25 fps).
Engines:
  wav2lip       — baseline subprocess (model + face detection on every call)
  wav2lip_fast  — persistent in-process Wav2Lip (model loaded once, faces cached)
  musetalk      — persistent MuseTalk 1.5 worker (models loaded once, avatar prepared once)
  none          — control: idle video + audio, no lip movement (lower bound for LSE)
Each engine: one warm-up, then --runs runs over the five clips. Ollama must be stopped (D-011).
Per call: processing time, real-time factor (time / audio duration), time to first frame,
peak GPU memory (nvidia-smi delta), plus one-off model load and avatar preparation times.
Videos of run 0 are kept for the lip-sync metrics (experiments/lse.py) and for viewing.

Outputs (results/final/avatar/): avatar_raw.csv, avatar_setup.csv, videos/, avatar_summary.csv
"""
from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import time

from common import CsvLog, audio_duration, load_questions, out_dir, save_env, to_wav16k

CLIP_QIDS = ["Q02", "Q05", "Q13", "Q22", "Q26"]   # 22 → 56 words (≈ 8–20 s of speech)


async def _edge(text, mp3):
    import edge_tts
    import config
    await edge_tts.Communicate(text, config.TTS_VOICE, rate=config.TTS_RATE).save(mp3)


def build_clips(d):
    qs = {q["id"]: q for q in load_questions()}
    clips = []
    for qid in CLIP_QIDS:
        wav = d / f"{qid}.wav"
        if not wav.is_file():
            mp3 = d / f"{qid}.mp3"
            asyncio.run(_edge(qs[qid]["reference_answer"], str(mp3)))
            to_wav16k(str(mp3), str(wav))
        clips.append((qid, str(wav), audio_duration(str(wav))))
    return clips


def control_video(base, wav, out):
    """Idle video + audio, without lip-sync (same length as the audio)."""
    t0 = time.perf_counter()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-stream_loop", "-1", "-i", base, "-i", wav,
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-r", "25", "-c:a", "aac", "-shortest", "-movflags", "+faststart", out], check=True)
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", default=["none", "wav2lip", "wav2lip_fast", "musetalk"])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--base", default=None)
    a = ap.parse_args()
    import config
    from core import avatar_engine
    base = os.path.abspath(a.base or config.IDLE_VIDEO_PATH)
    assert os.path.isfile(base), f"idle video not found: {base}"
    save_env("avatar")
    od = out_dir("avatar")
    vd = out_dir("avatar/videos")
    clips = build_clips(out_dir("avatar/clips"))
    print("clips:", [(c[0], round(c[2], 2)) for c in clips])
    log = CsvLog(od / "avatar_raw.csv", ["engine", "clip", "run"])
    setup = CsvLog(od / "avatar_setup.csv", ["engine", "session"])
    session = time.strftime("%Y%m%d_%H%M%S")
    for name in a.engines:
        if name == "none":
            for run in range(a.runs):
                for qid, wav, dur in clips:
                    if log.has(engine=name, clip=qid, run=run):
                        continue
                    out = str(vd / f"none__{qid}.mp4") if run == 0 else f"/tmp/none_{qid}.mp4"
                    dt = control_video(base, wav, out)
                    log.add(dict(engine=name, clip=qid, run=run, audio_s=round(dur, 3), time_s=round(dt, 3),
                                 rtf=round(dt / dur, 3), first_frame_s="", peak_vram_mb=0,
                                 video=out if run == 0 else ""))
            continue
        eng = avatar_engine.get(name)
        if name == "wav2lip":
            eng.resize_factor = 1          # same full-resolution output as wav2lip_fast / musetalk
        if not eng.is_available():
            print(f"[{name}] not available on this host — skipped")
            continue
        t0 = time.perf_counter()
        load_s = eng.load() if hasattr(eng, "load") else float("nan")
        prep_s = eng.prepare(base)
        warm = eng.generate(clips[0][1], base_path=base, out_path="/tmp/warm.mp4", is_warmup=True)
        from core.avatar_engine import VRAMSampler
        setup.add(dict(engine=name, session=session, load_s=round(load_s, 2) if load_s == load_s else "",
                       prepare_s=round(prep_s, 2), warmup_s=round(warm.time_s, 2),
                       setup_total_s=round(time.perf_counter() - t0, 2),
                       gpu_used_after_setup_mb=VRAMSampler._query_mb()))
        for run in range(a.runs):
            for qid, wav, dur in clips:
                if log.has(engine=name, clip=qid, run=run):
                    continue
                if hasattr(eng, "reset_cursor"):
                    eng.reset_cursor()
                out = str(vd / f"{name}__{qid}.mp4") if run == 0 else f"/tmp/{name}_{qid}.mp4"
                r = eng.generate(wav, base_path=base, out_path=out)
                ex = r.extra or {}
                log.add(dict(engine=name, clip=qid, run=run, audio_s=round(dur, 3), time_s=round(r.time_s, 3),
                             rtf=round(r.time_s / dur, 3), first_frame_s=ex.get("first_frame_s", ""),
                             peak_vram_mb=round(r.peak_vram_mb, 0), encode_s=round(r.encode_time_s, 3),
                             video_s=round(r.video_duration_s, 3), video=out if run == 0 else "",
                             unet_vae_s=ex.get("unet_vae_s", ""), blend_write_s=ex.get("blend_write_s", ""),
                             torch_peak_alloc_mb=ex.get("torch_peak_alloc_mb", "")))
                print(f"{name} {qid} run{run}: {r.time_s:.2f}s for {dur:.2f}s audio (RTF {r.time_s / dur:.2f})")
        if hasattr(eng, "close"):
            eng.close()
    summarise(od)


def summarise(od):
    import pandas as pd
    df = pd.read_csv(od / "avatar_raw.csv")
    g = df.groupby("engine")
    s = pd.DataFrame({"runs": g.size(), "time_mean_s": g["time_s"].mean(), "time_sd_s": g["time_s"].std(),
                      "rtf_mean": g["rtf"].mean(), "rtf_max": g["rtf"].max(),
                      "first_frame_mean_s": pd.to_numeric(df["first_frame_s"], errors="coerce").groupby(df.engine).mean(),
                      "peak_vram_mb": g["peak_vram_mb"].max()})
    if (od / "avatar_setup.csv").is_file():
        st = pd.read_csv(od / "avatar_setup.csv").groupby("engine").last()
        s = s.join(st[["load_s", "prepare_s"]])
    if (od / "lse.csv").is_file():
        l = pd.read_csv(od / "lse.csv")
        l["engine"] = l.video.str.split("__").str[0]
        gl = l.groupby("engine")
        s = s.join(pd.DataFrame({"LSE_D": gl.lse_d.mean(), "LSE_C": gl.lse_c.mean(),
                                 "av_offset_mean": gl.av_offset.mean()}))
    order = [e for e in ["none", "wav2lip", "wav2lip_fast", "musetalk", "sadtalker"] if e in s.index]
    s = s.loc[order].round(3)
    s.to_csv(od / "avatar_summary.csv")
    print(s.to_string())


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--summary-only":
        summarise(out_dir("avatar"))
    else:
        main()
