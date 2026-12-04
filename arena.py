"""ModelArena: run the same business questions through several AI models and compare
cost, speed and quality.

Commands
  python arena.py --check                 test every enabled model with one tiny question
  python arena.py                         run all questions on all enabled models
  python arena.py --limit 3               run only the first 3 questions (quick test)
  python arena.py --list-models gemini    show the model names a provider offers you
  python arena.py --report results/FILE.csv   build the HTML report from a scored results file

All settings (models, prices, files) are in settings.toml.
"""
import argparse
import csv
import json
import os
import sys
import time
import tomllib
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent

# Providers that speak the OpenAI chat format. Anthropic uses its own SDK (below).
OPENAI_STYLE = {
    "openai": {"base_url": None, "key": "OPENAI_API_KEY"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "key": "GEMINI_API_KEY"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key": "GROQ_API_KEY"},
    "ollama": {"base_url": "http://localhost:11434/v1", "key": None},
}
KEY_FOR = {**{p: v["key"] for p, v in OPENAI_STYLE.items()}, "anthropic": "ANTHROPIC_API_KEY"}

RESULT_COLUMNS = ["question_id", "category", "question", "model_label", "model", "answer",
                  "latency_s", "input_tokens", "output_tokens", "cost_usd", "cost_inr",
                  "error", "quality_score_1_to_5", "notes"]


# ---------- settings ----------

def load_settings():
    with open(HERE / "settings.toml", "rb") as f:
        s = tomllib.load(f)
    s["run"].setdefault("usd_to_inr", 88.0)
    s["run"].setdefault("timeout_seconds", 120)
    return s


def has_key(provider):
    env = KEY_FOR.get(provider)
    return env is None or bool(os.getenv(env, "").strip())


# ---------- calling the models ----------

def make_client(provider, timeout):
    if provider == "anthropic":
        import anthropic
        return anthropic.Anthropic(timeout=timeout, max_retries=2)
    from openai import OpenAI
    cfg = OPENAI_STYLE[provider]
    key = os.getenv(cfg["key"]) if cfg["key"] else "ollama"
    return OpenAI(api_key=key, base_url=cfg["base_url"], timeout=timeout, max_retries=2)


def ask(client, m, system_prompt, question):
    """Send one question. Returns (answer_text, input_tokens, output_tokens)."""
    if m["provider"] == "anthropic":
        kwargs = {}
        if m.get("effort"):
            kwargs["output_config"] = {"effort": m["effort"]}
        r = client.messages.create(
            model=m["model"], max_tokens=4000, system=system_prompt,
            messages=[{"role": "user", "content": question}], **kwargs)
        if r.stop_reason == "refusal":
            return "[model declined to answer]", r.usage.input_tokens, r.usage.output_tokens
        text = "".join(b.text for b in r.content if b.type == "text")
        return text.strip(), r.usage.input_tokens, r.usage.output_tokens

    kwargs = {}
    if m.get("reasoning_effort"):
        kwargs["reasoning_effort"] = m["reasoning_effort"]
    r = client.chat.completions.create(
        model=m["model"],
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": question}], **kwargs)
    text = (r.choices[0].message.content or "").strip()
    u = r.usage
    return text, (u.prompt_tokens if u else 0) or 0, (u.completion_tokens if u else 0) or 0


def cost_usd(m, tin, tout):
    return tin / 1e6 * float(m.get("price_in", 0)) + tout / 1e6 * float(m.get("price_out", 0))


# ---------- commands ----------

def enabled_models(s):
    out = []
    for m in s["models"]:
        if not m.get("enabled", True):
            continue
        if m["provider"] not in KEY_FOR:
            print(f"  ! {m['label']}: unknown provider '{m['provider']}', skipped")
            continue
        if not has_key(m["provider"]):
            print(f"  ! {m['label']}: {KEY_FOR[m['provider']]} is empty in .env, skipped")
            continue
        out.append(m)
    return out


def cmd_check(s):
    print("Checking each model with one tiny question...\n")
    for m in enabled_models(s):
        try:
            c = make_client(m["provider"], s["run"]["timeout_seconds"])
            t = time.perf_counter()
            text, tin, tout = ask(c, m, "Reply in one word.", "Say OK.")
            print(f"  OK   {m['label']:<32} {time.perf_counter() - t:5.1f}s  -> {text[:30]!r}")
        except Exception as e:
            print(f"  FAIL {m['label']:<32} {type(e).__name__}: {str(e)[:150]}")


def cmd_list_models(provider, s):
    if provider not in KEY_FOR:
        sys.exit(f"Unknown provider. Use one of: {', '.join(KEY_FOR)}")
    if not has_key(provider):
        sys.exit(f"{KEY_FOR[provider]} is empty in .env")
    c = make_client(provider, s["run"]["timeout_seconds"])
    for item in c.models.list():
        print(item.id)


def cmd_run(s, limit):
    run = s["run"]
    system_prompt = (HERE / run["system_prompt_file"]).read_text(encoding="utf-8")
    with open(HERE / run["questions_file"], encoding="utf-8-sig", newline="") as f:
        questions = list(csv.DictReader(f))
    if limit:
        questions = questions[:limit]
    models = enabled_models(s)
    if not models:
        sys.exit("No model is ready. Add at least one key to .env, or start Ollama.")

    out_dir = HERE / run["results_folder"]
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"results_{datetime.now():%Y%m%d_%H%M}.csv"
    rate = float(run["usd_to_inr"])
    print(f"Running {len(questions)} questions on {len(models)} models...\n")

    rows = []
    for m in models:
        client = make_client(m["provider"], run["timeout_seconds"])
        print(f"== {m['label']} ({m['model']})")
        for q in questions:
            row = {"question_id": q["id"], "category": q["category"], "question": q["question"],
                   "model_label": m["label"], "model": m["model"], "error": "",
                   "quality_score_1_to_5": "", "notes": ""}
            t = time.perf_counter()
            try:
                text, tin, tout = ask(client, m, system_prompt, q["question"])
                c = cost_usd(m, tin, tout)
                row.update(answer=text, input_tokens=tin, output_tokens=tout,
                           cost_usd=f"{c:.6f}", cost_inr=f"{c * rate:.4f}")
                status = f"{tin}+{tout} tokens"
            except Exception as e:
                row.update(answer="", input_tokens=0, output_tokens=0, cost_usd="0", cost_inr="0",
                           error=f"{type(e).__name__}: {str(e)[:200]}")
                status = "ERROR " + row["error"][:60]
            row["latency_s"] = f"{time.perf_counter() - t:.2f}"
            rows.append(row)
            print(f"   Q{q['id']:<3} {row['latency_s']:>6}s  {status}")
        print()

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    print_summary(rows, rate)
    print(f"\nSaved: {out_path}")
    print("Next: open it in Google Sheets or Excel, give each answer a quality score (1 to 5),")
    print(f"save it as CSV, then run:  python arena.py --report {out_path.relative_to(HERE)}")


# ---------- summary and report ----------

def summarise(rows):
    by = {}
    for r in rows:
        d = by.setdefault(r["model_label"], {"model": r["model"], "n": 0, "ok": 0, "lat": 0.0,
                                             "cost": 0.0, "scores": [], "tin": 0, "tout": 0})
        d["n"] += 1
        if not r.get("error"):
            d["ok"] += 1
            d["lat"] += float(r["latency_s"] or 0)
            d["cost"] += float(r["cost_usd"] or 0)
            d["tin"] += int(r["input_tokens"] or 0)
            d["tout"] += int(r["output_tokens"] or 0)
        sc = str(r.get("quality_score_1_to_5", "")).strip()
        if sc:
            try:
                d["scores"].append(float(sc))
            except ValueError:
                pass
    for d in by.values():
        d["avg_lat"] = d["lat"] / d["ok"] if d["ok"] else 0
        d["cost_per_1000"] = d["cost"] / d["ok"] * 1000 if d["ok"] else 0
        d["avg_score"] = sum(d["scores"]) / len(d["scores"]) if d["scores"] else None
    return by


def print_summary(rows, rate):
    by = summarise(rows)
    print(f"{'Model':<34}{'OK':>6}{'Avg time':>10}{'Cost/1000 Q (Rs)':>18}")
    for label, d in by.items():
        print(f"{label:<34}{d['ok']:>3}/{d['n']:<2}{d['avg_lat']:>9.1f}s{d['cost_per_1000'] * rate:>18.2f}")


def cmd_report(path, s):
    """Build a self-contained HTML report from a (scored) results CSV.
    The page design lives in report_template.html; this function only prepares the data."""
    p = Path(path)
    if not p.is_absolute():
        p = HERE / p
    with open(p, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("The results file is empty.")
    rate = float(s["run"]["usd_to_inr"])
    providers = {m["label"]: m["provider"] for m in s.get("models", [])}

    models = []
    for label, d in summarise(rows).items():
        models.append({
            "label": label, "model": d["model"], "provider": providers.get(label, ""),
            "ok": d["ok"], "n": d["n"], "avg_lat": round(d["avg_lat"], 2),
            "cost_1000_inr": round(d["cost_per_1000"] * rate, 2),
            "avg_score": round(d["avg_score"], 2) if d["avg_score"] is not None else None,
            "tokens_in": d["tin"], "tokens_out": d["tout"]})

    # the "what a good answer has" column comes from questions.csv, if it is still there
    good = {}
    qfile = HERE / s["run"]["questions_file"]
    if qfile.exists():
        with open(qfile, encoding="utf-8-sig", newline="") as f:
            good = {q["id"]: q.get("what_a_good_answer_has", "") for q in csv.DictReader(f)}

    questions, answers = [], {}
    for r in rows:
        qid = r["question_id"]
        if qid not in answers:
            questions.append({"id": qid, "category": r["category"], "question": r["question"],
                              "good": good.get(qid, "")})
            answers[qid] = {}
        sc = str(r.get("quality_score_1_to_5", "")).strip()
        try:
            sc = float(sc) if sc else None
        except ValueError:
            sc = None
        answers[qid][r["model_label"]] = {
            "answer": r.get("answer", ""), "error": r.get("error", ""), "score": sc,
            "notes": r.get("notes", ""), "latency": float(r.get("latency_s") or 0),
            "cost_inr": float(r.get("cost_inr") or 0)}

    data = {"meta": {"source": p.name, "rate": rate, "generated": f"{datetime.now():%d %b %Y, %I:%M %p}"},
            "models": models, "questions": questions, "answers": answers}
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = (HERE / "report_template.html").read_text(encoding="utf-8").replace("/*__DATA__*/null", blob)
    out = p.with_suffix(".html")
    out.write_text(page, encoding="utf-8")
    print(f"Report saved: {out}")
    if all(m["avg_score"] is None for m in models):
        print("Tip: no quality scores found yet. Score the answers in the CSV and run --report again.")


def main():
    load_dotenv(HERE / ".env")
    ap = argparse.ArgumentParser(description="ModelArena: compare AI models on your own business questions.")
    ap.add_argument("--check", action="store_true", help="test each enabled model with one tiny question")
    ap.add_argument("--limit", type=int, default=0, help="run only the first N questions")
    ap.add_argument("--list-models", metavar="PROVIDER", help="list model names for a provider")
    ap.add_argument("--report", metavar="CSV", help="build the HTML report from a results CSV")
    a = ap.parse_args()
    s = load_settings()
    if a.check:
        cmd_check(s)
    elif a.list_models:
        cmd_list_models(a.list_models, s)
    elif a.report:
        cmd_report(a.report, s)
    else:
        cmd_run(s, a.limit)


if __name__ == "__main__":
    main()
