"""Shared helpers for the final experiments (D-018)."""
from __future__ import annotations

import csv
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS = Path(os.getenv("FINAL_RESULTS_DIR", PROJECT_ROOT / "evaluation" / "results" / "final"))
QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "eval_questions.json"


def out_dir(name: str) -> Path:
    d = RESULTS / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_questions(in_scope_only: bool = False) -> list[dict]:
    qs = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"]
    return [q for q in qs if q["in_scope"]] if in_scope_only else qs


class CsvLog:
    """Append-only CSV with resume: rows whose key already exists are skipped."""

    def __init__(self, path: Path, key_fields: list[str]):
        self.path = Path(path)
        self.key_fields = key_fields
        self.done: set[tuple] = set()
        self.fields: list[str] | None = None
        if self.path.is_file():
            with open(self.path, newline="", encoding="utf-8") as f:
                r = csv.DictReader(f)
                self.fields = r.fieldnames
                for row in r:
                    self.done.add(tuple(str(row.get(k, "")) for k in key_fields))

    def has(self, **key) -> bool:
        return tuple(str(key[k]) for k in self.key_fields) in self.done

    def add(self, row: dict) -> None:
        new = not self.path.is_file()
        if self.fields is None:
            self.fields = list(row.keys())
        extra = [k for k in row if k not in self.fields]
        if extra and not new:
            # rewrite with the wider header
            with open(self.path, newline="", encoding="utf-8") as f:
                old = list(csv.DictReader(f))
            self.fields += extra
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self.fields)
                w.writeheader()
                w.writerows(old)
        elif extra:
            self.fields += extra
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.fields)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in self.fields})
        self.done.add(tuple(str(row.get(k, "")) for k in self.key_fields))


def audio_duration(path: str) -> float:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                              "-of", "default=nw=1:nk=1", path], capture_output=True, text=True, timeout=20)
        return float(out.stdout.strip())
    except Exception:
        return float("nan")


def to_wav16k(src: str, dst: str) -> str:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ar", "16000", "-ac", "1", dst], check=True)
    return dst


_NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
        "7": "seven", "8": "eight", "9": "nine", "10": "ten"}


def norm_text(s: str) -> str:
    """Normalisation used for every WER in the thesis: lower case, no punctuation,
    small integers spelled out, single spaces."""
    s = s.lower().replace("’", "'")
    s = re.sub(r"(\d),(\d)", r"\1\2", s)
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    s = " ".join(_NUM.get(w, w) for w in s.split())
    return s.strip()


def wer(ref: str, hyp: str) -> float:
    import jiwer
    r, h = norm_text(ref), norm_text(hyp)
    if not r:
        return float("nan")
    return jiwer.wer(r, h) if h else 1.0


def env_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        info["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True).strip()
    except Exception:
        info["gpu"] = "none"
    for m in ("torch", "faster_whisper", "edge_tts", "transformers", "numpy"):
        try:
            mod = __import__(m)
            info[m] = getattr(mod, "__version__", "?")
        except Exception:
            pass
    return info


def save_env(name: str) -> None:
    p = out_dir(name) / "environment.json"
    p.write_text(json.dumps(env_info(), indent=2), encoding="utf-8")


def split_sentences(text: str) -> list[str]:
    """Same sentence boundaries as app.py: end punctuation, or forced split of long runs."""
    out, cur = [], ""
    for tok in re.findall(r"\S+\s*", text):
        cur += tok
        t = tok.strip()
        if t.endswith((".", "!", "?")) or (t.endswith((",", ";", ":")) and len(cur) > 100) or len(cur) > 200:
            if cur.strip():
                out.append(cur.strip())
            cur = ""
    if cur.strip():
        out.append(cur.strip())
    return out


def mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else float("nan")
