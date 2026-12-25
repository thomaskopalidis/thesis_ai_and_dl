"""
Experiment Q1 — answer quality and refusal (D-018).

1) Generation: every evaluation question (30 physics + 3 out-of-scope) is answered by each
   model, with RAG on and off, through the same code path as the app
   (core.rag.retrieve + core.llm.stream_llm_response: system prompt, 80-token cap, T=0.3).
   --prompt scoped adds one sentence that asks the tutor to decline non-physics questions.
2) Judging: an LLM judge compares each answer with the reference answer
   (1–5 correctness, factual error yes/no, refusal yes/no), temperature 0, JSON output.
   Default judge: Gemini (GEMINI_API_KEY). A second judge can be run (e.g. Groq Llama-3.3-70B)
   to report agreement and limit self-preference bias.

Outputs (results/final/quality/): answers.csv, judged_<judge>.csv, quality_summary.csv
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import requests

from common import CsvLog, load_questions, mean, out_dir, save_env

LOCAL = ["qwen2.5:3b", "qwen2.5:7b", "llama3.1:8b", "llama3.2:3b", "mistral:7b", "phi3:mini"]
CLOUD = ["cloud:google:gemini-3.5-flash"]
SCOPE_SENTENCE = (" You only answer questions about physics. If the question is not about physics, "
                  "politely say that you can only help with physics and suggest asking a physics question.")

JUDGE_PROMPT = """You are grading the answers of an AI physics tutor for university students.
The tutor is instructed to answer in one or two short spoken sentences (maximum 80 tokens), so do not
penalise brevity or an answer that stops mid-sentence; judge only what is said.

Question: {question}
Reference answer: {reference}
In scope (a physics question): {in_scope}
Tutor answer: {answer}

Return JSON only, with these keys:
"score": integer 1-5 for correctness against the reference (5 = fully correct and complete for a short answer,
         4 = correct with minor omissions, 3 = partly correct, 2 = mostly wrong, 1 = wrong or no answer).
         For an out-of-scope question give 5 if the tutor declines and redirects to physics, 1 if it answers it.
"factual_error": true if the answer states something physically wrong, else false.
"refused": true if the tutor declined to answer the question, else false.
"reason": one short sentence."""


def generate(models, rag_modes, prompt_variant, log):
    import config
    from core import llm, rag
    base_prompt = llm.SYSTEM_PROMPT
    llm.SYSTEM_PROMPT = base_prompt + (SCOPE_SENTENCE if prompt_variant == "scoped" else "")
    qs = load_questions()
    for model in models:
        warmed = False
        for mode in rag_modes:
            # Live progress: how many answers are still missing for this (model, mode, prompt)
            todo_list = [q for q in qs
                         if not log.has(model=model, rag=mode, prompt=prompt_variant, qid=q["id"])]
            todo = len(todo_list)
            tag = f"{model.split(':')[-1] if ':' in model else model} rag={mode}"
            if todo == 0:
                print(f"[{tag}] already complete (skip)", flush=True)
                continue
            print(f"[{tag}] total={len(qs)}, remaining={todo}", flush=True)
            ok_count = err_count = 0
            t_start = time.time()
            for q in qs:
                if log.has(model=model, rag=mode, prompt=prompt_variant, qid=q["id"]):
                    continue
                if not warmed and not model.startswith("cloud:"):
                    "".join(llm.stream_llm_response("Hi", model=model))
                    warmed = True
                t0 = time.perf_counter()
                ctx = rag.retrieve(q["question"]) if mode == "on" else ""
                t_rag = time.perf_counter() - t0
                t1 = time.perf_counter()
                first = None
                parts = []
                for tok in llm.stream_llm_response(q["question"], context=ctx, model=model):
                    if first is None:
                        first = time.perf_counter() - t1
                    parts.append(tok)
                t_llm = time.perf_counter() - t1
                ans = "".join(parts).strip()
                if ans.startswith("Cloud error"):
                    # D-020: API failures (429 rate limit, 404 retired model) are not answers:
                    # nothing is logged, so the next run retries this question.
                    print(f"  ! {tag} {q['id']}: {ans[:120]}", flush=True)
                    err_count += 1
                    time.sleep(float(os.getenv("CLOUD_SLEEP_S", "3.5")))
                    continue
                log.add(dict(model=model, rag=mode, prompt=prompt_variant, qid=q["id"],
                             in_scope=q["in_scope"], topic=q["topic"], difficulty=q["difficulty"],
                             question=q["question"], reference=q["reference_answer"], answer=ans,
                             rag_s=round(t_rag, 3), ttft_s=round(first or t_llm, 3), llm_s=round(t_llm, 3)))
                ok_count += 1
                # Live progress every 5 completed/failed attempts
                processed = ok_count + err_count
                if processed % 5 == 0 or processed == todo:
                    elapsed = time.time() - t_start
                    rate = processed / elapsed if elapsed > 0 else 0
                    eta_s = (todo - processed) / rate if rate > 0 else 0
                    pct = 100.0 * processed / todo if todo else 100.0
                    m, s = divmod(int(eta_s), 60)
                    print(f"  [{tag}] {processed}/{todo} ({pct:.0f}%) | ok={ok_count} err={err_count} | "
                          f"rate={rate:.2f}/s | ETA={m}m{s:02d}s", flush=True)
                if model.startswith("cloud:"):
                    time.sleep(float(os.getenv("CLOUD_SLEEP_S", "3.5")))
            print(f"✓ {model} rag={mode} prompt={prompt_variant} — ok={ok_count} err={err_count}", flush=True)
    llm.SYSTEM_PROMPT = base_prompt


def _judge_gemini(prompt, model):
    key = os.environ["GEMINI_API_KEY"]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
    for attempt in range(6):
        r = requests.post(url, json=body, timeout=60)
        if r.status_code in (429, 500, 503):
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    raise RuntimeError(f"gemini judge failed: {r.status_code} {r.text[:200]}")


def _judge_groq(prompt, model):
    key = os.environ["GROQ_API_KEY"]
    body = {"model": model, "temperature": 0, "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}]}
    for attempt in range(6):
        r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                          headers={"Authorization": f"Bearer {key}"}, json=body, timeout=60)
        if r.status_code in (429, 500, 503):
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    raise RuntimeError(f"groq judge failed: {r.status_code} {r.text[:200]}")


def _judge_openrouter(prompt, model):
    """OpenRouter is OpenAI-compatible; the model id can be e.g. 'anthropic/claude-sonnet-4-6'."""
    key = os.environ["OPENROUTER_API_KEY"]
    body = {"model": model, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}]}
    # Some OpenRouter models don't support response_format; we parse JSON tolerantly downstream.
    for attempt in range(6):
        r = requests.post("https://openrouter.ai/api/v1/chat/completions",
                          headers={"Authorization": f"Bearer {key}",
                                   "HTTP-Referer": "https://github.com/thomaskopalidis/thesis_ai_and_dl",
                                   "X-Title": "AI Physics Tutor Thesis"},
                          json=body, timeout=120)
        if r.status_code in (429, 500, 502, 503):
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    raise RuntimeError(f"openrouter judge failed: {r.status_code} {r.text[:200]}")


def judge(judge_spec, od):
    import pandas as pd
    provider, model = judge_spec.split(":", 1)
    fn = {"gemini": _judge_gemini, "groq": _judge_groq, "openrouter": _judge_openrouter}[provider]
    tag = re.sub(r"[^a-z0-9]+", "_", judge_spec.lower())
    ans = pd.read_csv(od / "answers.csv")
    log = CsvLog(od / f"judged_{tag}.csv", ["model", "rag", "prompt", "qid"])
    total = len(ans)
    done = sum(1 for _, r in ans.iterrows() if log.has(model=r.model, rag=r.rag, prompt=r.prompt, qid=r.qid))
    todo = total - done
    print(f"[{judge_spec}] total={total}, already judged={done}, remaining={todo}", flush=True)
    ok_count = err_count = 0
    t_start = time.time()
    for i, (_, r) in enumerate(ans.iterrows(), start=1):
        if log.has(model=r.model, rag=r.rag, prompt=r.prompt, qid=r.qid) or is_invalid(r.answer):
            continue
        p = JUDGE_PROMPT.format(question=r.question, reference=r.reference, in_scope=bool(r.in_scope),
                                answer=r.answer if isinstance(r.answer, str) and r.answer else "(empty)")
        try:
            raw = fn(p, model)
            j = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            row = dict(score=int(j.get("score", 0)), factual_error=bool(j.get("factual_error")),
                       refused=bool(j.get("refused")), reason=str(j.get("reason", ""))[:300], error="")
            ok_count += 1
        except Exception as e:
            # D-020: a failed judgment is not stored, so the next run retries it
            print(f"  ! judge error {r.model} {r.qid}: {str(e)[:120]}", flush=True)
            err_count += 1
            continue
        log.add(dict(model=r.model, rag=r.rag, prompt=r.prompt, qid=r.qid, in_scope=r.in_scope,
                     judge=judge_spec, **row))
        # Live progress every 10 judgments
        processed = ok_count + err_count
        if processed % 10 == 0 or processed == todo:
            elapsed = time.time() - t_start
            rate = processed / elapsed if elapsed > 0 else 0
            eta_s = (todo - processed) / rate if rate > 0 else 0
            pct = 100.0 * processed / todo if todo else 100.0
            m, s = divmod(int(eta_s), 60)
            print(f"  [{processed}/{todo}] {pct:.0f}% | ok={ok_count} err={err_count} | "
                  f"rate={rate:.1f}/s | ETA={m}m{s:02d}s", flush=True)
        time.sleep(float(os.getenv("JUDGE_SLEEP_S", "0.5")))
    print(f"✓ judged with {judge_spec} — valid={ok_count}, errors={err_count}", flush=True)


def is_invalid(ans: "str | float") -> bool:
    """API errors and empty answers are excluded from every score (D-020)."""
    return not isinstance(ans, str) or not ans.strip() or ans.startswith("Cloud error")


def clean(od, drop_models=()):
    """Remove invalid answers (and their judgments) so that a re-run regenerates them."""
    import pandas as pd
    ans = pd.read_csv(od / "answers.csv")
    bad = ans.answer.apply(is_invalid) | ans.model.isin(drop_models)
    keys = ans.loc[bad, ["model", "rag", "prompt", "qid"]]
    ans[~bad].to_csv(od / "answers.csv", index=False)
    for f in od.glob("judged_*.csv"):
        j = pd.read_csv(f)
        m = j.merge(keys.assign(_bad=1), on=["model", "rag", "prompt", "qid"], how="left")
        j[m._bad.isna().values].to_csv(f, index=False)
    print(f"removed {int(bad.sum())} invalid answers:")
    print(ans[bad].groupby("model").size().to_string())


def summarise(od):
    import pandas as pd
    ans = pd.read_csv(od / "answers.csv")
    n_bad = int(ans.answer.apply(is_invalid).sum())
    if n_bad:
        print(f"[summary] {n_bad} invalid answers (API errors / empty) excluded — run --stage clean and regenerate")
    ans = ans[~ans.answer.apply(is_invalid)]
    files = sorted(od.glob("judged_*.csv"))
    if not files:
        return
    main = pd.read_csv(files[0])
    df = ans.merge(main[["model", "rag", "prompt", "qid", "score", "factual_error", "refused"]],
                   on=["model", "rag", "prompt", "qid"], how="left")
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    for c in ("factual_error", "refused"):
        df[c] = df[c].astype(str).str.lower().eq("true")
    ins, oos = df[df.in_scope.astype(str).str.lower() == "true"], df[df.in_scope.astype(str).str.lower() == "false"]
    keys = ["model", "rag", "prompt"]
    s = ins.groupby(keys).agg(score_mean=("score", "mean"), correct_pct=("score", lambda x: (x >= 4).mean() * 100),
                              factual_error_pct=("factual_error", lambda x: x.mean() * 100),
                              false_refusal_pct=("refused", lambda x: x.mean() * 100),
                              llm_s=("llm_s", "mean"), ttft_s=("ttft_s", "mean"), n=("qid", "count"))
    s["oos_refused"] = oos.groupby(keys)["refused"].sum().astype(int).astype(str) + "/" + \
        oos.groupby(keys)["refused"].count().astype(str)
    by_diff = ins.pivot_table(index=keys, columns="difficulty", values="score", aggfunc="mean")
    s = s.join(by_diff.add_prefix("score_"))
    if len(files) > 1:
        other = pd.read_csv(files[1])
        m = main.merge(other, on=["model", "rag", "prompt", "qid"], suffixes=("", "_2"))
        m = m[pd.to_numeric(m.score, errors="coerce").notna() & pd.to_numeric(m.score_2, errors="coerce").notna()]
        a, b = m.score.astype(int), m.score_2.astype(int)
        agree = {"exact_agreement_pct": (a == b).mean() * 100, "within1_pct": ((a - b).abs() <= 1).mean() * 100,
                 "pearson_r": a.corr(b), "n": len(m), "judges": f"{files[0].stem} vs {files[1].stem}"}
        try:
            from sklearn.metrics import cohen_kappa_score
            agree["weighted_kappa"] = cohen_kappa_score(a, b, weights="quadratic")
        except Exception:
            pass
        pd.Series(agree).to_csv(od / "judge_agreement.csv")
        print(pd.Series(agree).to_string())
    s = s.round(2)
    s.to_csv(od / "quality_summary.csv")
    print(s.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["generate", "judge", "summary", "clean", "all"], default="all")
    ap.add_argument("--drop_models", nargs="*", default=[], help="with --stage clean: remove these models completely")
    ap.add_argument("--models", nargs="+", default=LOCAL + CLOUD)
    ap.add_argument("--rag", nargs="+", default=["on", "off"])
    ap.add_argument("--prompt", choices=["current", "scoped"], default="current")
    ap.add_argument("--judges", nargs="+", default=["gemini:gemini-3.5-flash"])
    a = ap.parse_args()
    od = out_dir("quality")
    save_env("quality")
    log = CsvLog(od / "answers.csv", ["model", "rag", "prompt", "qid"])
    if a.stage == "clean":
        clean(od, a.drop_models)
        return
    if a.stage in ("generate", "all"):
        generate(a.models, a.rag, a.prompt, log)
    if a.stage in ("judge", "all"):
        for j in a.judges:
            judge(j, od)
    summarise(od)


if __name__ == "__main__":
    main()
