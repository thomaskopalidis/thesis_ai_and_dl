"""
Experiment S1 — speech recognition (D-018).

Re-measures the STT stage, whose earlier measurement was invalid.
Audio: every evaluation question (33) spoken by several neural voices (edge-tts), plus,
if present, recordings of a real speaker in <results>/stt/human/<QID>.wav (optional).
Models: faster-whisper sizes on the GPU (float16), same decoding settings as core/stt.py
(language=en, beam_size=1, VAD filter). One warm-up per model.

Outputs (results/final/stt/): stt_raw.csv, stt_summary.csv
"""
from __future__ import annotations

import argparse
import asyncio
import os
import time

from common import CsvLog, audio_duration, load_questions, mean, out_dir, save_env, to_wav16k, wer

VOICES = ["en-US-GuyNeural", "en-GB-RyanNeural", "en-IN-NeerjaNeural"]
MODELS = ["tiny", "base", "small", "medium", "large-v3"]


async def _tts(text, voice, mp3):
    import edge_tts
    await edge_tts.Communicate(text, voice).save(mp3)


def build_audio(questions, voices, d):
    clips = []
    for v in voices:
        for q in questions:
            wav = d / f"{v}__{q['id']}.wav"
            if not wav.is_file():
                mp3 = str(wav).replace(".wav", ".mp3")
                asyncio.run(_tts(q["question"], v, mp3))
                to_wav16k(mp3, str(wav))
                os.unlink(mp3)
            clips.append((v, q, str(wav)))
    human = d.parent / "human"
    if human.is_dir():
        for q in questions:
            for ext in (".wav", ".m4a", ".mp3", ".webm"):
                p = human / f"{q['id']}{ext}"
                if p.is_file():
                    wav = d / f"human__{q['id']}.wav"
                    if not wav.is_file():
                        to_wav16k(str(p), str(wav))
                    clips.append(("human", q, str(wav)))
                    break
    return clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--voices", nargs="+", default=VOICES)
    ap.add_argument("--runs", type=int, default=1)
    a = ap.parse_args()
    save_env("stt")
    od = out_dir("stt")
    ad = out_dir("stt/audio")
    qs = load_questions()
    clips = build_audio(qs, a.voices, ad)
    print(f"{len(clips)} clips")
    log = CsvLog(od / "stt_raw.csv", ["model", "voice", "qid", "run"])
    from faster_whisper import WhisperModel
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for m in a.models:
        t0 = time.perf_counter()
        model = WhisperModel(m, device=dev, compute_type="float16" if dev == "cuda" else "int8")
        load_s = time.perf_counter() - t0
        list(model.transcribe(clips[0][2], language="en", beam_size=1, vad_filter=True)[0])   # warm-up
        for run in range(a.runs):
            for voice, q, wav in clips:
                if log.has(model=m, voice=voice, qid=q["id"], run=run):
                    continue
                t1 = time.perf_counter()
                segs, _ = model.transcribe(wav, language="en", beam_size=1, vad_filter=True)
                hyp = " ".join(s.text for s in segs).strip()
                dt = time.perf_counter() - t1
                dur = audio_duration(wav)
                log.add(dict(model=m, voice=voice, qid=q["id"], run=run, ref=q["question"], hyp=hyp,
                             wer=round(wer(q["question"], hyp), 4), time_s=round(dt, 4),
                             audio_s=round(dur, 3), rtf=round(dt / dur, 4), load_s=round(load_s, 2),
                             device=dev))
        print(f"✓ {m}")
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
    summarise(od)


def summarise(od):
    import pandas as pd
    df = pd.read_csv(od / "stt_raw.csv")
    g = df.groupby("model")
    s = pd.DataFrame({
        "WER_%": g["wer"].mean() * 100,
        "WER_synthetic_%": df[df.voice != "human"].groupby("model")["wer"].mean() * 100,
        "WER_human_%": df[df.voice == "human"].groupby("model")["wer"].mean() * 100,
        "time_mean_s": g["time_s"].mean(), "time_median_s": g["time_s"].median(),
        "rtf_mean": g["rtf"].mean(), "load_s": g["load_s"].first(), "n": g.size()})
    order = [m for m in MODELS if m in s.index] + [m for m in s.index if m not in MODELS]
    s = s.loc[order].round(3)
    s.to_csv(od / "stt_summary.csv")
    print(s.to_string())
    pv = df.pivot_table(index="model", columns="voice", values="wer", aggfunc="mean") * 100
    pv.round(2).to_csv(od / "stt_wer_by_voice.csv")


if __name__ == "__main__":
    main()
