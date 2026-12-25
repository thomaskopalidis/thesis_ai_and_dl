"""
Experiment E1 — end-to-end latency of the complete tutor (D-018).

Reproduces the live pipeline of app.py outside the browser: spoken question (WAV) →
faster-whisper → RAG → streamed LLM tokens → the same sentence rule as app.py →
TTS per sentence → lip-sync per sentence (sequential, as in app.py).
Measured from the end of the student's question. The headline metric is the RESPONSE
LATENCY = time until the tutor starts speaking (first_media_s), as agreed with the supervisor
(4/12/2026): the total time depends on how long the answer is, the start of the answer does not.
  stt_s, rag_s, ttft_s (first LLM token), first_audio_s (first sentence spoken audio ready),
  first_video_s (first sentence video ready), total_s,
  answer_s (duration of the spoken answer), stall_s (total silence inside the answer when
  the next sentence is not ready before the previous one finishes playing).
Configurations: LLM × avatar engine (none = voice only).

Outputs (results/final/e2e/): e2e_raw.csv, e2e_sentences.csv, e2e_summary.csv
"""
from __future__ import annotations

import argparse
import asyncio
import os
import tempfile
import time

from common import CsvLog, audio_duration, load_questions, out_dir, save_env, to_wav16k

QIDS = ["Q01", "Q03", "Q05", "Q08", "Q11", "Q13", "Q17", "Q20", "Q24", "Q27"]


async def _edge(text, mp3):
    import edge_tts
    import config
    await edge_tts.Communicate(text, config.TTS_VOICE, rate=config.TTS_RATE).save(mp3)


def question_audio(q, d):
    wav = d / f"q_{q['id']}.wav"
    if not wav.is_file():
        mp3 = d / f"q_{q['id']}.mp3"
        import edge_tts
        asyncio.run(edge_tts.Communicate(q["question"], "en-US-GuyNeural").save(str(mp3)))
        to_wav16k(str(mp3), str(wav))
    return str(wav)


def run_one(q, wav, model, engine, whisper, base, sent_log, cfg):
    from core import llm, rag
    from core.avatar_engine import get
    t0 = time.perf_counter()
    segs, _ = whisper.transcribe(wav, language="en", beam_size=1, vad_filter=True)
    text = " ".join(s.text for s in segs).strip()
    t_stt = time.perf_counter() - t0
    ctx = rag.retrieve(text)
    t_rag = time.perf_counter() - t0 - t_stt
    eng = get(engine) if engine != "none" else None
    if eng is not None and hasattr(eng, "reset_cursor"):
        eng.reset_cursor()
    ttft = None
    events = []          # (ready_time, duration) per sentence, relative to t0
    cur = ""
    n = 0

    def speak(sentence, idx):
        mp3 = tempfile.mktemp(suffix=".mp3")
        asyncio.run(_edge(sentence, mp3))
        t_audio = time.perf_counter() - t0
        dur = audio_duration(mp3)
        t_video = None
        first_frame = None
        if eng is not None:
            t_v0 = time.perf_counter() - t0
            r = eng.generate(mp3, base_path=base, out_path=tempfile.mktemp(suffix=".mp4"))
            t_video = time.perf_counter() - t0
            dur = r.video_duration_s or dur
            ff = (r.extra or {}).get("first_frame_s")
            first_frame = t_v0 + ff if isinstance(ff, (int, float)) else None
        ready = t_video if t_video is not None else t_audio
        events.append((ready, dur))
        sent_log.add(dict(cfg, qid=q["id"], idx=idx, chars=len(sentence), audio_ready_s=round(t_audio, 3),
                          video_ready_s=round(t_video, 3) if t_video else "", media_s=round(dur, 3)))
        os.unlink(mp3)
        if idx == 1:
            first_frame_box["t"] = first_frame
        return t_audio, t_video

    first_audio = first_video = None
    first_frame_box = {"t": None}
    for tok in llm.stream_llm_response(text, context=ctx, model=model):
        if ttft is None:
            ttft = time.perf_counter() - t0
        cur += tok
        hard = tok in (".", "!", "?", "\n")
        soft = tok in (",", ";", ":") and len(cur) > 100
        if hard or soft or len(cur) > 200:
            if cur.strip():
                n += 1
                ta, tv = speak(cur.strip(), n)
                first_audio = first_audio or ta
                first_video = first_video or tv
            cur = ""
    if cur.strip():
        n += 1
        ta, tv = speak(cur.strip(), n)
        first_audio = first_audio or ta
        first_video = first_video or tv
    total = time.perf_counter() - t0
    # playback schedule: sentence k starts when it is ready and the previous one has finished
    play_end, stall, answer = 0.0, 0.0, 0.0
    for k, (ready, dur) in enumerate(events):
        start = ready if k == 0 else max(ready, play_end)
        if k > 0:
            stall += max(0.0, ready - play_end)
        play_end = start + dur
        answer += dur
    return dict(transcript=text, stt_s=round(t_stt, 3), rag_s=round(t_rag, 3), ttft_s=round(ttft or 0, 3),
                first_audio_s=round(first_audio or 0, 3), first_video_s=round(first_video, 3) if first_video else "",
                first_media_s=round(events[0][0], 3) if events else "",
                first_frame_stream_s=round(first_frame_box["t"], 3) if first_frame_box["t"] else "",
                total_s=round(total, 3),
                sentences=n, answer_s=round(answer, 3), stall_s=round(stall, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen2.5:3b", "cloud:google:gemini-3.5-flash"])
    ap.add_argument("--engines", nargs="+", default=["none", "wav2lip_fast", "musetalk"])
    ap.add_argument("--whisper", default="base")
    ap.add_argument("--runs", type=int, default=1)
    a = ap.parse_args()
    import config
    from faster_whisper import WhisperModel
    import torch
    save_env("e2e")
    od = out_dir("e2e")
    qd = out_dir("e2e/questions")
    qs = [q for q in load_questions() if q["id"] in QIDS]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    whisper = WhisperModel(a.whisper, device=dev, compute_type="float16" if dev == "cuda" else "int8")
    base = os.path.abspath(config.IDLE_VIDEO_PATH)
    log = CsvLog(od / "e2e_raw.csv", ["model", "engine", "qid", "run"])
    slog = CsvLog(od / "e2e_sentences.csv", ["model", "engine", "qid", "run", "idx"])
    from core import llm
    from core.avatar_engine import get
    for engine in a.engines:
        if engine != "none":
            e = get(engine)
            if not e.is_available():
                print(f"[{engine}] not available — skipped")
                continue
            if hasattr(e, "load"):
                e.load()
            e.prepare(base)
            e.generate(question_audio(qs[0], qd), base_path=base, out_path="/tmp/warm_e2e.mp4", is_warmup=True)
        for model in a.models:
            "".join(llm.stream_llm_response("Hi", model=model))          # warm-up
            for run in range(a.runs):
                for q in qs:
                    if log.has(model=model, engine=engine, qid=q["id"], run=run):
                        continue
                    cfg = dict(model=model, engine=engine, run=run)
                    r = run_one(q, question_audio(q, qd), model, engine, whisper, base, slog, cfg)
                    log.add(dict(cfg, qid=q["id"], whisper=a.whisper, **r))
                    print(f"{model} {engine} {q['id']}: first media {r['first_media_s']}s, total {r['total_s']}s, "
                          f"stall {r['stall_s']}s")
    summarise(od)


def summarise(od):
    import pandas as pd
    df = pd.read_csv(od / "e2e_raw.csv")
    for c in ("first_video_s", "first_media_s", "first_frame_stream_s"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    g = df.groupby(["model", "engine"])
    s = g[["stt_s", "rag_s", "ttft_s", "first_audio_s", "first_video_s", "first_media_s", "first_frame_stream_s", "total_s",
           "answer_s", "stall_s", "sentences"]].mean()
    s["n"] = g.size()
    s["stall_free_pct"] = g["stall_s"].apply(lambda x: (x < 0.05).mean() * 100)
    s = s.round(3)
    s.to_csv(od / "e2e_summary.csv")
    print(s.to_string())


if __name__ == "__main__":
    main()
