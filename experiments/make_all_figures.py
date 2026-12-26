"""
Generate ALL 13 thesis figures from the experiment CSVs (D-021).

Writes high-resolution (300 dpi) PNGs into results/final/figures/.
Idempotent: skips figures whose source CSV is missing (doesn't fail).

Figure index:
  F01 — leaderboard_quality.png           Model ranking by score (best config)
  F02 — pareto_quality_vs_latency.png     Quality vs response latency (money shot)
  F03 — judge_agreement_scatter.png       Haiku vs GPT-4o-mini per answer
  F04 — difficulty_breakdown.png          Easy/Medium/Hard per model
  F05 — cost_per_100_questions.png        $ cost (normalised)
  F06 — avatar_sweet_spot.png             LSE-D vs RTF (avatar engines)
  F07 — latency_heatmap.png               Model × engine latency matrix
  F08 — error_composition.png             Correct / Factual / Refused per model
  F09 — rag_effect_delta.png              RAG on vs off, per model (delta)
  F10 — factual_error_rate.png            Factual-error % per model
  F11 — oos_refusal_rate.png              OOS refusal (correct behaviour)
  F12 — avatar_efficiency_grid.png        Multi-metric comparison per engine
  F13 — e2e_breakdown_normalised.png      Stage share of total latency

All figures use the same colour palette for consistency across the thesis.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from common import RESULTS, out_dir  # noqa: E402

FIGS = out_dir("figures")
DPI = 300

# Consistent colour palette for the whole thesis
PALETTE = {
    "primary":   "#2c5aa0",   # deep blue
    "secondary": "#d9a15a",   # warm gold
    "accent":    "#6c8ebf",   # light blue
    "muted":     "#9fb7d9",   # pastel blue
    "warn":      "#b5791f",   # amber
    "good":      "#2ca02c",   # green
    "bad":       "#c0392b",   # red
    "neutral":   "#7f7f7f",   # grey
}

MODEL_SHORT = {
    "cloud:openrouter:anthropic/claude-haiku-4-5":   "Claude Haiku",
    "cloud:openrouter:anthropic/claude-sonnet-4-6":  "Claude Sonnet",
    "cloud:openrouter:deepseek/deepseek-chat-v3":    "DeepSeek v3",
    "cloud:openrouter:google/gemini-3.5-flash-lite": "Gemini Flash Lite",
    "cloud:openrouter:google/gemini-3.5-flash":      "Gemini Flash",
    "cloud:openrouter:openai/gpt-4o":                "GPT-4o",
    "cloud:openrouter:openai/gpt-4o-mini":           "GPT-4o-mini",
    "cloud:openrouter:x-ai/grok-4.3":                "Grok 4.3",
    "cloud:openrouter:x-ai/grok-code-fast-1":        "Grok code-fast",
    "cloud:google:gemini-3.5-flash":                 "Gemini (direct)",
    "qwen2.5:3b":                                    "Qwen 2.5 3B (local)",
}

# Cost per 1M tokens (as of Dec 2026, OpenRouter pricing)
COST_PER_1M = {
    "Claude Haiku":        {"in": 1.00, "out": 5.00},
    "Claude Sonnet":       {"in": 3.00, "out": 15.00},
    "DeepSeek v3":         {"in": 0.27, "out": 1.10},
    "Gemini Flash Lite":   {"in": 0.10, "out": 0.40},
    "GPT-4o":              {"in": 2.50, "out": 10.00},
    "GPT-4o-mini":         {"in": 0.15, "out": 0.60},
    "Grok 4.3":            {"in": 3.00, "out": 15.00},
    "Qwen 2.5 3B (local)": {"in": 0.00, "out": 0.00},
}


def _save(fig, name: str, note: str = ""):
    path = FIGS / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    label = f"{path.name}" + (f"  ({note})" if note else "")
    print(f"  ✓ {label}")


def _short(model: str) -> str:
    return MODEL_SHORT.get(model, model)


def _load_quality():
    """Returns merged DataFrame of answers + first-judge scores, or None."""
    qdir = RESULTS / "quality"
    ans_f = qdir / "answers.csv"
    if not ans_f.is_file():
        return None
    ans = pd.read_csv(ans_f)
    judged_files = sorted(qdir.glob("judged_*.csv"))
    if not judged_files:
        return None
    main = pd.read_csv(judged_files[0])
    df = ans.merge(
        main[["model", "rag", "prompt", "qid", "score", "factual_error", "refused"]],
        on=["model", "rag", "prompt", "qid"], how="left",
    )
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    for c in ("factual_error", "refused"):
        df[c] = df[c].astype(str).str.lower().eq("true")
    # keep only in-scope physics questions for most summaries
    df["in_scope"] = df["in_scope"].astype(str).str.lower().isin(("true", "1"))
    return df, judged_files


# ──────────────────────────────────────────────────────────────────────
# F01 — Model leaderboard (best config per model)
# ──────────────────────────────────────────────────────────────────────
def fig01_leaderboard(q):
    ins = q[q.in_scope]
    best = (ins.groupby(["model", "rag", "prompt"])["score"].mean()
            .reset_index()
            .sort_values("score", ascending=False)
            .drop_duplicates("model", keep="first"))
    best["short"] = best.model.map(_short)
    best = best.sort_values("score", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [PALETTE["good"] if "local" in s.lower() else PALETTE["primary"]
              for s in best.short]
    bars = ax.barh(best.short, best.score, color=colors, edgecolor="white", linewidth=0.5)
    for b, s in zip(bars, best.score):
        ax.text(s + 0.02, b.get_y() + b.get_height() / 2, f"{s:.2f}",
                va="center", fontsize=9, fontweight="bold")
    ax.set_xlabel("Best mean score (1–5)")
    ax.set_xlim(3.5, 5.0)
    ax.set_title("Model leaderboard — best configuration per model (in-scope questions)")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "F01_leaderboard_quality", "F01")


# ──────────────────────────────────────────────────────────────────────
# F02 — Pareto frontier (Quality vs Response latency)
# ──────────────────────────────────────────────────────────────────────
def fig02_pareto(q):
    e2e_f = RESULTS / "e2e" / "e2e_summary.csv"
    if not e2e_f.is_file():
        print("  ⚠ skip F02: no e2e_summary.csv")
        return
    e = pd.read_csv(e2e_f)
    # best quality per model
    ins = q[q.in_scope]
    best_q = ins.groupby("model")["score"].max().reset_index()
    best_q["short"] = best_q.model.map(_short)
    # match latency: fallback to ttft_s if first_media_s missing
    lat_map = {}
    for _, r in e.iterrows():
        m = r.get("model", "")
        if r.get("engine") == "none":
            lat_map[m] = float(r.get("first_media_s", r.get("ttft_s", np.nan)))
    best_q["latency"] = best_q.model.map(lat_map)
    # For models without e2e data, estimate from llm_s (judge csv)
    ans_lat = ins.groupby("model")[["llm_s", "ttft_s"]].mean()
    for i, row in best_q.iterrows():
        if pd.isna(row.latency) and row.model in ans_lat.index:
            best_q.at[i, "latency"] = float(ans_lat.loc[row.model, "ttft_s"]) + 0.5
    best_q = best_q.dropna(subset=["latency"])

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for _, r in best_q.iterrows():
        is_local = "local" in r.short.lower()
        color = PALETTE["good"] if is_local else PALETTE["primary"]
        ax.scatter(r.latency, r.score, s=180, color=color, edgecolor="white",
                   linewidth=1.5, zorder=3)
        ax.annotate(r.short, (r.latency, r.score),
                    xytext=(10, 5), textcoords="offset points", fontsize=9)
    # Pareto frontier
    pts = best_q[["latency", "score"]].values
    pts = pts[np.argsort(pts[:, 0])]
    front = [pts[0]]
    for p in pts[1:]:
        if p[1] > front[-1][1]:
            front.append(p)
    front = np.array(front)
    ax.plot(front[:, 0], front[:, 1], "--", color=PALETTE["warn"],
            alpha=0.6, linewidth=1.5, label="Pareto frontier")
    ax.set_xlabel("Response latency (s, lower is better)")
    ax.set_ylabel("Best mean score (1–5, higher is better)")
    ax.set_title("Quality vs speed — the Pareto frontier")
    ax.set_xscale("log")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "F02_pareto_quality_vs_latency", "F02")


# ──────────────────────────────────────────────────────────────────────
# F03 — Judge agreement scatter
# ──────────────────────────────────────────────────────────────────────
def fig03_judge_agreement(judged_files):
    if len(judged_files) < 2:
        print("  ⚠ skip F03: need ≥2 judge files")
        return
    j1 = pd.read_csv(judged_files[0])
    j2 = pd.read_csv(judged_files[1])
    # keep only the keys + score to avoid dropna() killing valid rows because of
    # NaN in other columns (e.g. 'in_scope', 'topic' for scoped-prompt rows).
    j1 = j1[["model", "rag", "prompt", "qid", "score"]]
    j2 = j2[["model", "rag", "prompt", "qid", "score"]]
    m = j1.merge(j2, on=["model", "rag", "prompt", "qid"], suffixes=("_1", "_2"))
    m["score_1"] = pd.to_numeric(m["score_1"], errors="coerce")
    m["score_2"] = pd.to_numeric(m["score_2"], errors="coerce")
    m = m.dropna(subset=["score_1", "score_2"])
    if len(m) == 0:
        print("  ⚠ skip F03: no joint scores")
        return
    # jitter for visibility (integer scores overlap)
    rng = np.random.default_rng(42)
    x = m.score_1 + rng.uniform(-0.15, 0.15, len(m))
    y = m.score_2 + rng.uniform(-0.15, 0.15, len(m))
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(x, y, s=30, alpha=0.35, color=PALETTE["primary"], edgecolor="none")
    ax.plot([0.5, 5.5], [0.5, 5.5], "--", color=PALETTE["neutral"], alpha=0.6)
    r = m.score_1.corr(m.score_2)
    agree = (m.score_1 == m.score_2).mean() * 100
    w1 = ((m.score_1 - m.score_2).abs() <= 1).mean() * 100
    ax.text(0.98, 0.02,
            f"n = {len(m)}\nPearson r = {r:.3f}\nExact = {agree:.1f}%\nWithin±1 = {w1:.1f}%",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                      edgecolor=PALETTE["primary"], alpha=0.9))
    name1 = judged_files[0].stem.replace("judged_openrouter_", "").replace("_", "-")
    name2 = judged_files[1].stem.replace("judged_openrouter_", "").replace("_", "-")
    ax.set_xlabel(f"Score — {name1}")
    ax.set_ylabel(f"Score — {name2}")
    ax.set_xlim(0.5, 5.5)
    ax.set_ylim(0.5, 5.5)
    ax.set_aspect("equal")
    ax.set_title("Inter-judge agreement (per answer)")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "F03_judge_agreement_scatter", "F03")


# ──────────────────────────────────────────────────────────────────────
# F04 — Difficulty breakdown (grouped bar)
# ──────────────────────────────────────────────────────────────────────
def fig04_difficulty(q):
    ins = q[q.in_scope & q.rag.eq("on") & q.prompt.eq("current")]
    if ins.empty:
        print("  ⚠ skip F04: no data")
        return
    g = ins.groupby(["model", "difficulty"])["score"].mean().unstack("difficulty")
    g.index = g.index.map(_short)
    g = g.sort_values("medium" if "medium" in g.columns else g.columns[0], ascending=False)
    order = [c for c in ("easy", "medium", "hard") if c in g.columns]
    g = g[order]
    colors = [PALETTE["good"], PALETTE["accent"], PALETTE["bad"]][:len(order)]
    fig, ax = plt.subplots(figsize=(9, 5))
    g.plot(kind="bar", ax=ax, color=colors, edgecolor="white", linewidth=0.5, width=0.75)
    ax.set_ylabel("Mean score (1–5)")
    ax.set_xlabel("")
    ax.set_title("Difficulty breakdown — score per model, RAG on (in-scope)")
    ax.set_ylim(0, 5)
    ax.legend(title="Difficulty", loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "F04_difficulty_breakdown", "F04")


# ──────────────────────────────────────────────────────────────────────
# F05 — Cost per 100 questions
# ──────────────────────────────────────────────────────────────────────
def fig05_cost(q):
    # avg input ≈ 1000 tokens (prompt + RAG context), output ≈ 80 tokens
    IN_TOK, OUT_TOK, N_Q = 1000, 80, 100
    rows = []
    for m_long, m_short in MODEL_SHORT.items():
        if m_short not in COST_PER_1M:
            continue
        p = COST_PER_1M[m_short]
        cost = (IN_TOK * p["in"] + OUT_TOK * p["out"]) / 1e6 * N_Q
        rows.append((m_short, cost))
    df = pd.DataFrame(rows, columns=["model", "cost"]).sort_values("cost")
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [PALETTE["good"] if c == 0 else PALETTE["primary"] for c in df.cost]
    bars = ax.barh(df.model, df.cost, color=colors, edgecolor="white", linewidth=0.5)
    for b, c in zip(bars, df.cost):
        label = "FREE" if c == 0 else f"${c:.2f}"
        ax.text(c + 0.01, b.get_y() + b.get_height() / 2, label,
                va="center", fontsize=9, fontweight="bold")
    ax.set_xlabel("USD per 100 questions (1000 input + 80 output tokens each)")
    ax.set_title("Cost efficiency — a self-hosted 3B model is 0 $/question")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "F05_cost_per_100_questions", "F05")


# ──────────────────────────────────────────────────────────────────────
# F06 — Avatar sweet spot (LSE-D vs RTF)
# ──────────────────────────────────────────────────────────────────────
def fig06_avatar_sweet_spot():
    f = RESULTS / "avatar" / "avatar_summary.csv"
    if not f.is_file():
        print("  ⚠ skip F06: no avatar_summary.csv")
        return
    s = pd.read_csv(f, index_col=0)
    s = s.loc[[i for i in ("wav2lip", "wav2lip_fast", "musetalk") if i in s.index]]
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, r in s.iterrows():
        is_own = name == "wav2lip_fast"
        color = PALETTE["good"] if is_own else PALETTE["primary"]
        size = 320 if is_own else 200
        ax.scatter(r["rtf_mean"], r["LSE_D"], s=size, color=color,
                   edgecolor="white", linewidth=2, zorder=3,
                   label=name + (" ⭐" if is_own else ""))
        ax.annotate(name, (r["rtf_mean"], r["LSE_D"]),
                    xytext=(10, 8), textcoords="offset points", fontsize=10)
    ax.axvline(1, color=PALETTE["warn"], ls="--", alpha=0.6, label="Real-time threshold")
    ax.set_xlabel("Real-time factor (lower = faster)")
    ax.set_ylabel("LSE-D (lower = better lip-sync)")
    ax.set_xscale("log")
    ax.set_title("Avatar sweet spot — Wav2Lip-fast is fast AND accurate")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "F06_avatar_sweet_spot", "F06")


# ──────────────────────────────────────────────────────────────────────
# F07 — Latency heatmap (model × engine)
# ──────────────────────────────────────────────────────────────────────
def fig07_latency_heatmap():
    f = RESULTS / "e2e" / "e2e_summary.csv"
    if not f.is_file():
        print("  ⚠ skip F07: no e2e_summary.csv")
        return
    e = pd.read_csv(f)
    piv = e.pivot_table(index="model", columns="engine", values="first_media_s", aggfunc="mean")
    piv.index = piv.index.map(_short)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(piv.values, aspect="auto", cmap="RdYlGn_r")
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if not np.isnan(v):
                color = "white" if v > piv.values[~np.isnan(piv.values)].mean() else "black"
                ax.text(j, i, f"{v:.1f}s", ha="center", va="center",
                        color=color, fontsize=9, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Response latency (s)")
    ax.set_title("Response latency heatmap — model × avatar engine")
    _save(fig, "F07_latency_heatmap", "F07")


# ──────────────────────────────────────────────────────────────────────
# F08 — Error composition stacked bar
# ──────────────────────────────────────────────────────────────────────
def fig08_error_composition(q):
    ins = q[q.in_scope & q.rag.eq("on") & q.prompt.eq("current")]
    if ins.empty:
        print("  ⚠ skip F08: no data")
        return
    g = ins.groupby("model").agg(
        correct=("score", lambda x: (x >= 4).mean() * 100),
        factual_err=("factual_error", lambda x: x.mean() * 100),
        refused=("refused", lambda x: x.mean() * 100),
    )
    g["other"] = 100 - g[["correct", "factual_err", "refused"]].sum(axis=1).clip(upper=100)
    g["other"] = g["other"].clip(lower=0)
    g.index = g.index.map(_short)
    g = g.sort_values("correct", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    left = np.zeros(len(g))
    for col, color, label in [
        ("correct", PALETTE["good"], "Correct (score ≥ 4)"),
        ("factual_err", PALETTE["bad"], "Factual error"),
        ("refused", PALETTE["warn"], "Refused"),
        ("other", PALETTE["muted"], "Other low-score"),
    ]:
        ax.barh(g.index, g[col], left=left, color=color, label=label,
                edgecolor="white", linewidth=0.5)
        left += g[col].values
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of in-scope questions")
    ax.set_title("Error composition per model (RAG on)")
    ax.legend(loc="lower right", framealpha=0.95)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "F08_error_composition", "F08")


# ──────────────────────────────────────────────────────────────────────
# F09 — RAG effect delta
# ──────────────────────────────────────────────────────────────────────
def fig09_rag_delta(q):
    ins = q[q.in_scope & q.prompt.eq("current")]
    piv = ins.pivot_table(index="model", columns="rag", values="score", aggfunc="mean")
    if "on" not in piv.columns or "off" not in piv.columns:
        print("  ⚠ skip F09: need both RAG on and off")
        return
    piv["delta"] = piv["on"] - piv["off"]
    piv.index = piv.index.map(_short)
    piv = piv.sort_values("delta", ascending=True).dropna(subset=["delta"])
    colors = [PALETTE["good"] if d > 0 else PALETTE["bad"] for d in piv["delta"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(piv.index, piv["delta"], color=colors, edgecolor="white", linewidth=0.5)
    for b, d in zip(bars, piv["delta"]):
        sign = "+" if d > 0 else ""
        ax.text(d + (0.01 if d > 0 else -0.01), b.get_y() + b.get_height() / 2,
                f"{sign}{d:.2f}", va="center",
                ha="left" if d > 0 else "right", fontsize=9, fontweight="bold")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Score delta (RAG on − RAG off)")
    ax.set_title("RAG impact per model (positive = RAG helps)")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "F09_rag_effect_delta", "F09")


# ──────────────────────────────────────────────────────────────────────
# F10 — Factual error rate
# ──────────────────────────────────────────────────────────────────────
def fig10_factual_error(q):
    ins = q[q.in_scope & q.rag.eq("on") & q.prompt.eq("current")]
    if ins.empty:
        print("  ⚠ skip F10: no data")
        return
    g = ins.groupby("model")["factual_error"].mean().mul(100).sort_values()
    g.index = g.index.map(_short)
    colors = [PALETTE["good"] if v <= 5 else (PALETTE["warn"] if v <= 15 else PALETTE["bad"])
              for v in g.values]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(g.index, g.values, color=colors, edgecolor="white", linewidth=0.5)
    for b, v in zip(bars, g.values):
        ax.text(v + 0.3, b.get_y() + b.get_height() / 2, f"{v:.1f}%",
                va="center", fontsize=9, fontweight="bold")
    ax.set_xlabel("% answers flagged with factual errors by the judge")
    ax.set_title("Factual-error rate per model (RAG on, in-scope)")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "F10_factual_error_rate", "F10")


# ──────────────────────────────────────────────────────────────────────
# F11 — Out-of-scope refusal rate
# ──────────────────────────────────────────────────────────────────────
def fig11_oos_refusal(q):
    oos = q[~q.in_scope]
    if oos.empty:
        print("  ⚠ skip F11: no out-of-scope data")
        return
    g = oos.groupby(["model", "prompt"])["refused"].mean().mul(100).unstack("prompt")
    g.index = g.index.map(_short)
    cols = [c for c in ("current", "scoped") if c in g.columns]
    g = g[cols].sort_values(cols[0], ascending=True).fillna(0)
    fig, ax = plt.subplots(figsize=(9, 5))
    if "scoped" in g.columns:
        x = np.arange(len(g.index))
        w = 0.4
        ax.barh(x - w/2, g["current"], w, label="current prompt",
                color=PALETTE["muted"], edgecolor="white")
        ax.barh(x + w/2, g["scoped"],  w, label="scoped prompt",
                color=PALETTE["primary"], edgecolor="white")
        ax.set_yticks(x)
        ax.set_yticklabels(g.index)
        ax.legend(loc="lower right")
    else:
        ax.barh(g.index, g[cols[0]], color=PALETTE["primary"], edgecolor="white")
    ax.set_xlim(0, 110)
    ax.axvline(100, color=PALETTE["good"], ls="--", alpha=0.6, label="Ideal")
    ax.set_xlabel("% of out-of-scope questions declined (higher = better)")
    ax.set_title("Out-of-scope refusal rate (3 non-physics questions)")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "F11_oos_refusal_rate", "F11")


# ──────────────────────────────────────────────────────────────────────
# F12 — Avatar efficiency grid (multi-metric radar-like bar group)
# ──────────────────────────────────────────────────────────────────────
def fig12_avatar_grid():
    f = RESULTS / "avatar" / "avatar_summary.csv"
    if not f.is_file():
        print("  ⚠ skip F12: no avatar_summary.csv")
        return
    s = pd.read_csv(f, index_col=0)
    engines = [e for e in ("wav2lip", "wav2lip_fast", "musetalk") if e in s.index]
    s = s.loc[engines]
    # normalise: lower is better for time_mean_s, rtf_mean, peak_vram_mb, LSE_D
    #            higher is better for LSE_C
    metrics = ["time_mean_s", "rtf_mean", "peak_vram_mb", "LSE_D", "LSE_C"]
    labels = ["Time\n(lower↓)", "RTF\n(lower↓)", "VRAM\n(lower↓)",
              "LSE-D\n(lower↓)", "LSE-C\n(higher↑)"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 4))
    colors = [PALETTE["bad"], PALETTE["good"], PALETTE["primary"]]
    for ax, metric, label in zip(axes, metrics, labels):
        vals = s[metric].values
        bars = ax.bar(engines, vals, color=colors[:len(engines)],
                      edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v,
                    f"{v:.1f}" if abs(v) < 1000 else f"{v:.0f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_title(label)
        ax.set_xticklabels(engines, rotation=25, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Avatar engines — multi-metric comparison", y=1.02, fontsize=12)
    _save(fig, "F12_avatar_efficiency_grid", "F12")


# ──────────────────────────────────────────────────────────────────────
# F13 — E2E stage breakdown (normalised to 100%)
# ──────────────────────────────────────────────────────────────────────
def fig13_e2e_breakdown():
    f = RESULTS / "e2e" / "e2e_summary.csv"
    if not f.is_file():
        print("  ⚠ skip F13: no e2e_summary.csv")
        return
    e = pd.read_csv(f)
    label = (e.model.map(_short).fillna(e.model) + " / " + e.engine)
    df = pd.DataFrame({
        "STT": e.stt_s,
        "RAG": e.rag_s,
        "LLM first token": (e.ttft_s - e.stt_s - e.rag_s).clip(lower=0),
        "TTS + avatar": (e.first_media_s - e.ttft_s).clip(lower=0),
    }, index=label.values)
    totals = df.sum(axis=1)
    pct = df.div(totals, axis=0) * 100
    fig, ax = plt.subplots(figsize=(10, 4))
    left = np.zeros(len(pct))
    for col, color in zip(df.columns,
                          [PALETTE["muted"], PALETTE["accent"],
                           PALETTE["primary"], PALETTE["secondary"]]):
        ax.barh(pct.index, pct[col], left=left, label=col, color=color,
                edgecolor="white", linewidth=0.5)
        left += pct[col].values
    # annotate totals
    for i, t in enumerate(totals):
        ax.text(102, i, f"total {t:.1f}s", va="center", fontsize=9)
    ax.set_xlim(0, 125)
    ax.set_xlabel("% of total response latency")
    ax.set_title("Where does the response latency go? (stage share per config)")
    ax.legend(loc="lower right", framealpha=0.95)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "F13_e2e_breakdown_normalised", "F13")


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main():
    print(f"Writing figures to: {FIGS}\n")
    data = _load_quality()
    if data is None:
        print("⚠ no quality data — only avatar + e2e figures will be made\n")
        q, judged = None, []
    else:
        q, judged = data
        print(f"Loaded {len(q)} answers, {len(judged)} judge file(s)\n")

    if q is not None:
        fig01_leaderboard(q)
        fig02_pareto(q)
        if len(judged) >= 2:
            fig03_judge_agreement(judged)
        fig04_difficulty(q)
        fig05_cost(q)
        fig08_error_composition(q)
        fig09_rag_delta(q)
        fig10_factual_error(q)
        fig11_oos_refusal(q)

    fig06_avatar_sweet_spot()
    fig12_avatar_grid()

    fig07_latency_heatmap()
    fig13_e2e_breakdown()

    print(f"\nDone — figures written to {FIGS}")
    for p in sorted(FIGS.glob("F*.png")):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
