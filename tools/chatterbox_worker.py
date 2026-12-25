"""
tools/chatterbox_worker.py — batch synthesis with Chatterbox (D-018).

Runs inside the Chatterbox environment (own venv: torch 2.6, transformers pinned by
chatterbox-tts), so it never disturbs the main Colab environment.
The model is loaded once; every sentence is timed separately (GPU synchronised).

  python tools/chatterbox_worker.py --variant standard|turbo --prompt ref.wav \
         --jobs jobs.json --out result.json
jobs.json: [{"id": "...", "text": "...", "wav": "/abs/out.wav"}, ...]
"""
import argparse
import json
import time

import torch
import torchaudio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="standard", choices=["standard", "turbo"])
    ap.add_argument("--prompt", default=None, help="reference clip (>5 s) for the voice")
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    t0 = time.perf_counter()
    if a.variant == "turbo":
        from chatterbox.tts_turbo import ChatterboxTurboTTS as M
    else:
        from chatterbox.tts import ChatterboxTTS as M
    model = M.from_pretrained(device=dev)
    if a.prompt:
        model.prepare_conditionals(a.prompt)
    sync()
    load_s = time.perf_counter() - t0
    model.generate("This is a short warm-up sentence.")
    sync()
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    res = []
    for j in json.load(open(a.jobs)):
        t1 = time.perf_counter()
        wav = model.generate(j["text"])
        sync()
        dt = time.perf_counter() - t1
        torchaudio.save(j["wav"], wav.cpu(), model.sr)
        res.append({"id": j["id"], "time_s": dt, "audio_s": wav.shape[-1] / model.sr, "wav": j["wav"]})
        print(f"{j['id']}: {dt:.2f}s for {res[-1]['audio_s']:.2f}s audio", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0.0
    json.dump({"variant": a.variant, "device": dev, "load_s": load_s, "peak_alloc_mb": peak,
               "torch": torch.__version__, "results": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
