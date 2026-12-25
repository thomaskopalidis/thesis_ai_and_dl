"""
core/sentences.py — incremental sentence splitter for streamed LLM output (D-019).

Works for any chunking of the stream: Ollama sends one token per chunk, cloud APIs
(Gemini, OpenRouter, Groq) send several words or the whole answer per chunk.
The previous rule (D-017) compared the whole token with ".", which never matches a
multi-word chunk, so a cloud answer was spoken only after it had been fully generated.

Boundaries (same policy as D-017):
  hard   . ! ? followed by whitespace, or a newline
  soft   , ; : followed by whitespace, once the sentence is longer than 100 characters
  forced at the last space before 200 characters
A full stop at the very end of the buffer waits for the next chunk, so "3.14" or "e.g."
followed by a digit/letter is never cut.
"""
from __future__ import annotations

SOFT_MIN = 100
FORCED_MAX = 200


class SentenceSplitter:
    def __init__(self, soft_min: int = SOFT_MIN, forced_max: int = FORCED_MAX):
        self.buf = ""
        self.soft_min = soft_min
        self.forced_max = forced_max

    def _boundary(self) -> int:
        b = self.buf
        for i, ch in enumerate(b):
            if ch == "\n" and b[:i].strip():
                return i
            nxt_space = i + 1 < len(b) and b[i + 1].isspace()
            if ch in ".!?" and nxt_space:
                return i
            if ch in ",;:" and nxt_space and i + 1 > self.soft_min:
                return i
        return -1

    def feed(self, chunk: str) -> list[str]:
        self.buf += chunk
        out = []
        while True:
            i = self._boundary()
            if i < 0:
                if len(self.buf) > self.forced_max:
                    cut = self.buf.rfind(" ", 0, self.forced_max)
                    i = cut if cut > 0 else self.forced_max
                else:
                    break
            s = self.buf[: i + 1].strip()
            self.buf = self.buf[i + 1:]
            if s:
                out.append(s)
        return out

    def flush(self) -> list[str]:
        s = self.buf.strip()
        self.buf = ""
        return [s] if s else []


def split_text(text: str) -> list[str]:
    sp = SentenceSplitter()
    return sp.feed(text) + sp.flush()
