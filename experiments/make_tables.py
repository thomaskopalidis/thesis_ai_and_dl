"""
Collect the summaries of all final experiments into thesis-ready tables and figures (D-018).

Writes results/final/THESIS_TABLES.md (one table per experiment, numbers rounded as in
the thesis) and results/final/figures/*.png (300 dpi).
"""
from __future__ import annotations

import pandas as pd

from common import RESULTS, out_dir


def md(df: pd.DataFrame, title: str, note: str = "") -> str:
    out = [f"### {title}", "", df.to_markdown(), ""]
    if note:
        out += [note, ""]
    return "\n".join(out)


def main():
    parts = ["# Final experiment tables", ""]
    figs = out_dir("figures")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = RESULTS / "stt" / "stt_summary.csv"
    if p.is_file():
        s = pd.read_csv(p, index_col=0)
        cols = [c for c in ["WER_synthetic_%", "WER_human_%", "time_mean_s", "rtf_mean", "load_s"] if c in s]
        parts.append(md(s[cols].round(3), "STT — faster-whisper on the T4",
                        "WER after lower-casing and removing punctuation; time per question (warm model)."))
    p = RESULTS / "tts" / "tts_summary.csv"
    if p.is_file():
        parts.append(md(pd.read_csv(p, index_col=0), "TTS — Edge-TTS vs Chatterbox",
                        "Per sentence; RTF = synthesis time / audio duration; DNSMOS 1–5; WER of Whisper large-v3."))
    p = RESULTS / "quality" / "quality_summary.csv"
    if p.is_file():
        q = pd.read_csv(p)
        parts.append(md(q.set_index(["model", "rag", "prompt"]), "Answer quality (LLM-as-judge)",
                        "Score 1–5 on the 30 physics questions; correct = score ≥ 4; OOS refused = out-of-scope questions declined."))
        cur = q[q.prompt == "current"]
        if not cur.empty:
            pv = cur.pivot_table(index="model", columns="rag", values="score_mean")
            ax = pv.sort_values(pv.columns[-1]).plot.barh(figsize=(7, 4), color=["#9fb7d9", "#2c5aa0"][:len(pv.columns)])
            ax.set_xlabel("Mean correctness score (1–5)")
            ax.set_ylabel("")
            ax.set_xlim(1, 5)
            ax.legend(title="RAG")
            plt.tight_layout()
            plt.savefig(figs / "quality_rag.png", dpi=300)
            plt.close()
    p = RESULTS / "quality" / "judge_agreement.csv"
    if p.is_file():
        parts.append(md(pd.read_csv(p, index_col=0), "Agreement between the two judges"))
    p = RESULTS / "avatar" / "avatar_summary.csv"
    if p.is_file():
        a = pd.read_csv(p, index_col=0)
        parts.append(md(a, "Avatar engines on the T4 (idle-video base, 896×1200, 25 fps)",
                        "RTF < 1 means faster than real time. LSE-D lower is better, LSE-C higher is better. "
                        "'none' = idle video with the audio and no lip movement (control)."))
        b = a.drop(index=[i for i in ["none"] if i in a.index])
        if not b.empty:
            ax = b["rtf_mean"].plot.bar(figsize=(5, 3.5), color="#2c5aa0")
            ax.axhline(1.0, ls="--", c="#b5791f")
            ax.set_ylabel("Real-time factor (lower is faster)")
            ax.set_xlabel("")
            ax.set_yscale("log")
            plt.xticks(rotation=0)
            plt.tight_layout()
            plt.savefig(figs / "avatar_rtf.png", dpi=300)
            plt.close()
    p = RESULTS / "e2e" / "e2e_summary.csv"
    if p.is_file():
        e = pd.read_csv(p)
        parts.append(md(e.set_index(["model", "engine"]), "End-to-end latency (from the end of the question)",
                        "Response latency = first_media_s: time from the end of the spoken question until the tutor "
                        "starts speaking (first sentence ready as audio, or as video when an avatar is used). "
                        "ttft_s = first LLM token. first_frame_stream_s = when the first video frame would be ready if "
                        "frames were streamed instead of whole sentence clips. total_s depends on answer length. "
                        "stall = waiting inside the answer between sentences."))
        cols = ["stt_s", "rag_s", "ttft_s", "first_media_s"]
        if all(c in e for c in cols):
            e2 = e.set_index(e.model.str.replace("cloud:google:", "") + " / " + e.engine)
            stack = pd.DataFrame({"STT": e2.stt_s, "RAG": e2.rag_s, "LLM first token": e2.ttft_s - e2.stt_s - e2.rag_s,
                                  "first sentence (TTS + avatar)": e2.first_media_s - e2.ttft_s})
            ax = stack.plot.barh(stacked=True, figsize=(8, 4), color=["#9fb7d9", "#6c8ebf", "#2c5aa0", "#d9a15a"])
            ax.set_xlabel("Response latency: seconds from the end of the question until the tutor starts speaking")
            plt.tight_layout()
            plt.savefig(figs / "e2e_latency.png", dpi=300)
            plt.close()
    out = RESULTS / "THESIS_TABLES.md"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    print(f"\nfigures: {sorted(x.name for x in figs.glob('*.png'))}")


if __name__ == "__main__":
    main()
