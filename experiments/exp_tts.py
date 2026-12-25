"""
Experiment T1 — text-to-speech: Edge-TTS vs Chatterbox (D-018).

Texts: the reference answers of the 30 physics questions, split into sentences exactly as
the app does (each sentence is synthesised separately, as in the live pipeline).
Engines:
  edge                — Microsoft Edge neural voice en-GB-SoniaNeural, rate -5% (the app default)
  chatterbox          — Chatterbox (Resemble AI), voice cloned from a 12-s Sonia reference clip
  chatterbox-turbo    — Chatterbox-Turbo, same reference clip
Chatterbox runs in its own environment through tools/chatterbox_worker.py.
Metrics per sentence: synthesis time, audio duration, RTF; Edge also time to first byte.
Quality per sentence: DNSMOS P.835 (SIG, BAK, OVRL) and P.808 MOS (speechmos package),
and intelligibility = WER of Whisper large-v3 on the synthetic audio.

Outputs (results/final/tts/): tts_raw.csv, tts_summary.csv, wav files.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import time

from common import CsvLog, audio_duration, load_questions, mean, out_dir, save_env, split_sentences, to_wav16k, wer

VOICE = os.getenv("TTS_VOICE", "en-GB-SoniaNeural")
RATE = os.getenv("TTS_RATE", "-5%")
REF_TEXT = ("Physics describes how matter and energy behave. In this lesson we will look at forces, "
            "motion and energy, and we will use simple examples from everyday life to understand them.")


async def _edge(text, mp3):
    import edge_tts
    t0 = time.perf_counter()
    ttfb = None
    with open(mp3, "wb") as f:
        async for ch in edge_tts.Communicate(text, VOICE, rate=RATE).stream():
            if ch["type"] == "audio":
                if ttfb is None:
                    ttfb = time.perf_counter() - t0
                f.write(ch["data"])
    return time.perf_counter() - t0, ttfb


def jobs_list(wav_dir):
    jobs = []
    for q in load_questions(in_scope_only=True):
        for k, s in enumerate(split_sentences(q["reference_answer"])):
            jid = f"{q['id']}_s{k + 1}"
            jobs.append({"id": jid, "qid": q["id"], "text": s})
    return jobs


def run_edge(jobs, d, log, runs):
    asyncio.run(_edge("Warm-up sentence.", str(d / "warm.mp3")))
    for run in range(runs):
        for j in jobs:
            if log.has(engine="edge", id=j["id"], run=run):
                continue
            mp3 = d / f"edge__{j['id']}.mp3"
            dt, ttfb = asyncio.run(_edge(j["text"], str(mp3)))
            wav = to_wav16k(str(mp3), str(d / f"edge__{j['id']}.wav"))
            dur = audio_duration(wav)
            log.add(dict(engine="edge", id=j["id"], qid=j["qid"], run=run, text=j["text"],
                         time_s=round(dt, 4), ttfb_s=round(ttfb or dt, 4), audio_s=round(dur, 3),
                         rtf=round(dt / dur, 4), wav=wav))


def run_chatterbox(variant, jobs, d, log, python, ref_wav):
    eng = "chatterbox" if variant == "standard" else "chatterbox-turbo"
    todo = [dict(j, wav=str(d / f"{eng}__{j['id']}.wav")) for j in jobs if not log.has(engine=eng, id=j["id"], run=0)]
    if not todo:
        return
    jf, rf = d / f"{eng}_jobs.json", d / f"{eng}_result.json"
    json.dump(todo, open(jf, "w"))
    worker = os.path.join(os.path.dirname(__file__), "..", "tools", "chatterbox_worker.py")
    cmd = [python, worker, "--variant", variant, "--prompt", ref_wav, "--jobs", str(jf), "--out", str(rf)]
    print(" ".join(cmd))
    p = subprocess.run(cmd)
    if p.returncode != 0:
        raise RuntimeError(f"{eng} worker failed")
    r = json.load(open(rf))
    meta = {"load_s": round(r["load_s"], 2), "peak_vram_mb": round(r["peak_alloc_mb"], 1)}
    text = {j["id"]: j for j in todo}
    for x in r["results"]:
        wav16 = to_wav16k(x["wav"], x["wav"].replace(".wav", "_16k.wav"))
        log.add(dict(engine=eng, id=x["id"], qid=text[x["id"]]["qid"], run=0, text=text[x["id"]]["text"],
                     time_s=round(x["time_s"], 4), ttfb_s=round(x["time_s"], 4), audio_s=round(x["audio_s"], 3),
                     rtf=round(x["time_s"] / x["audio_s"], 4), wav=wav16, **meta))


def quality(od):
    """DNSMOS + Whisper-large-v3 intelligibility for every synthesised sentence."""
    import numpy as np
    import pandas as pd
    import soundfile as sf
    try:
        from speechmos import dnsmos
    except Exception as e:                      # keep going without DNSMOS
        print(f"[quality] speechmos unavailable ({e}); DNSMOS columns will be empty")
        dnsmos = None
    from faster_whisper import WhisperModel
    import torch
    df = pd.read_csv(od / "tts_raw.csv")
    qf = od / "tts_quality.csv"
    done = set(pd.read_csv(qf)["wav"]) if qf.is_file() else set()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    asr = WhisperModel("large-v3", device=dev, compute_type="float16" if dev == "cuda" else "int8")
    rows = []
    for _, r in df[df.run == 0].iterrows():
        if r.wav in done:
            continue
        x, sr = sf.read(r.wav)
        if x.ndim > 1:
            x = x.mean(1)
        x = np.clip(x, -1, 1).astype(np.float32)
        nan = float("nan")
        m = dnsmos.run(x, sr=sr) if dnsmos is not None else {"ovrl_mos": nan, "sig_mos": nan, "bak_mos": nan, "p808_mos": nan}
        hyp = " ".join(s.text for s in asr.transcribe(r.wav, language="en", beam_size=5)[0]).strip()
        rows.append(dict(wav=r.wav, engine=r.engine, id=r.id, ovrl=m["ovrl_mos"], sig=m["sig_mos"],
                         bak=m["bak_mos"], p808=m["p808_mos"], asr_hyp=hyp, wer=wer(r.text, hyp)))
    if rows:
        new = pd.DataFrame(rows)
        new.to_csv(qf, mode="a", header=not qf.is_file(), index=False)


def summarise(od):
    import pandas as pd
    raw = pd.read_csv(od / "tts_raw.csv")
    q = pd.read_csv(od / "tts_quality.csv") if (od / "tts_quality.csv").is_file() else None
    g = raw.groupby("engine")
    s = pd.DataFrame({"sentences": g["id"].nunique(), "time_mean_s": g["time_s"].mean(),
                      "time_median_s": g["time_s"].median(), "ttfb_mean_s": g["ttfb_s"].mean(),
                      "audio_mean_s": g["audio_s"].mean(), "rtf_mean": g["rtf"].mean()})
    for c in ("load_s", "peak_vram_mb"):
        if c in raw:
            s[c] = g[c].max()
    if q is not None:
        gq = q.groupby("engine")
        for c in ("ovrl", "sig", "bak", "p808"):
            s[f"dnsmos_{c}"] = gq[c].mean()
        s["wer_%"] = gq["wer"].mean() * 100
    s = s.round(3)
    s.to_csv(od / "tts_summary.csv")
    print(s.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", default=["edge", "chatterbox", "chatterbox-turbo"])
    ap.add_argument("--chatterbox_python", default="/content/envs/chatterbox/bin/python")
    ap.add_argument("--edge_runs", type=int, default=3)
    ap.add_argument("--skip_quality", action="store_true")
    a = ap.parse_args()
    save_env("tts")
    od = out_dir("tts")
    d = out_dir("tts/audio")
    jobs = jobs_list(d)
    print(f"{len(jobs)} sentences from {len(load_questions(True))} reference answers")
    log = CsvLog(od / "tts_raw.csv", ["engine", "id", "run"])
    ref_mp3 = d / "sonia_reference.mp3"
    ref_wav = d / "sonia_reference.wav"
    if not ref_wav.is_file():
        asyncio.run(_edge(REF_TEXT, str(ref_mp3)))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(ref_mp3), "-ar", "24000", "-ac", "1",
                        str(ref_wav)], check=True)
    if "edge" in a.engines:
        run_edge(jobs, d, log, a.edge_runs)
    for eng, var in (("chatterbox", "standard"), ("chatterbox-turbo", "turbo")):
        if eng in a.engines:
            try:
                run_chatterbox(var, jobs, d, log, a.chatterbox_python, str(ref_wav))
            except Exception as e:
                print(f"[{eng}] skipped: {e}")
    if not a.skip_quality:
        quality(od)
    summarise(od)


if __name__ == "__main__":
    main()
