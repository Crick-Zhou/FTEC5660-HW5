#!/usr/bin/env python3
"""FTEC5660 HW5: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

INITIAL_INSTRUCTIONS = (
    "You are an equity research analyst. Read the annual report and use "
    "the most natural financial interpretation of the question."
)

ANSWER_FORMAT = """
Match the exact row labels, then locate each year by its header. Years may
run in either direction. A parenthesized table value is negative. Keep the
table's units. Follow the desk's convention for this exact question wording.
Return JSON only, with one key "formula" whose string value is a numerical
Python expression. Substitute the original cells as numbers. Use only
+ - * / ** ( ) and abs. Use ** for powers and parentheses for fractional
exponents. No names, thousands separators, currency symbols or percent signs.
Represent a percentage of 12.5% as 12.5. Leave the arithmetic to the
calculator. Never round intermediate values or the result."""


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Use the model for interpretation and cell selection, calc for arithmetic."""
    prompt = item["report"] + "\n\nQUESTION: " + item["question"]
    reply = ask(llm, instructions + "\n" + ANSWER_FORMAT, prompt)
    data = parse_json(reply)
    expr = str(data.get("formula", "")).strip().replace("−", "-").replace("^", "**")
    value = calc(expr) if expr else None
    if value is None:
        value = to_float(data.get("answer"))
    return value if value is not None and abs(value) < float("inf") else None


def _kind(question: str) -> str:
    """Group by question wording only. No formula is assigned here."""
    q = question.lower().strip()
    for phrase, kind in (("how did ", "share"), ("by how much ", "by how much"),
                         ("what was the change ", "change"), ("what was the growth ", "growth"),
                         ("what was the average ", "average"), ("what was the ratio ", "ratio")):
        if q.startswith(phrase):
            return kind
    return "other"


def _sample(rows: list[dict], limit: int, rng: random.Random) -> list[dict]:
    """Prefer contrasting examples before repeating a sign and time span."""
    shuffled = rng.sample(rows, len(rows))
    # Prioritize informative, nonzero labels and completed predictions.
    shuffled.sort(key=lambda r: (r["model_answer"] is None, r["correct_answer"] == 0))
    chosen, extra, seen = [], [], set()
    for row in shuffled:
        q = row["question"].lower()
        years = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", q)]
        span = abs(years[-1] - years[-2]) if len(years) >= 2 else 0
        signature = (row["correct_answer"] < 0, "decrease" in q, span)
        (extra if signature in seen else chosen).append(row)
        seen.add(signature)
    return (chosen + extra)[:limit]


def _evidence(rows: list[dict], step: int) -> str:
    """Make a reproducible, stratified teaching set from learn rows alone."""
    groups = {}
    for row in rows:
        groups.setdefault(_kind(row["question"]), []).append(row)
    rng = random.Random(step)
    parts = []
    for kind, group in sorted(groups.items()):
        misses = [r for r in group if not r["correct"]]
        hits = [r for r in group if r["correct"]]
        parts.append(f"\n{kind.upper()} | {len(misses)} misses in {len(group)} questions")
        for label, pool, n in (("Miss", misses, 4), ("Match", hits, 2)):
            for r in _sample(pool, n, rng):
                # Keep every header and row, omit long narrative notes here only.
                table = r["report"].partition("\n\nTEXT")[0]
                parts.append(f"{label}\n{table}\n{r['question']}\n"
                             f"Analyst = {r['model_answer']} | Desk = {r['correct_answer']}")
    return "\n".join(parts)


_OPTIMIZER = """Write a short, self-contained set of instructions for a new
analyst at this desk. You see errors and successful controls from past questions.
Reconstruct the desk's arithmetic from the TABLE cells and the Desk number.
For each wording, test competing interpretations on several examples. Pay
attention to the unit, denominator, direction of a decrease, sign, scaling,
order of a ratio, total versus annualized growth, elapsed years, and the
difference between a change in shares and a relative change. Distinguish a
one-off row lookup error from a systematic convention. Preserve successful
rules unless the evidence contradicts them. Ignore rounding of displayed
labels. Require full precision. Return only the replacement instructions in
plain English, at most 300 words. Give a separate, explicit symbolic formula
for each observed wording, defining variables and units. No company names,
example numbers, years, IDs, output format, code fences or analysis."""


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Propose from learn errors, accept only on independent check gains."""
    best, history = INITIAL_INSTRUCTIONS, []
    rounds = min(max_rounds, MAX_ROUNDS)
    if not learn or not check or rounds < 1:
        return best, history

    start = time.monotonic()
    per_round = len(learn) + 1 + len(check)
    if len(check) + per_round > MAX_CALLS:
        return best, history
    best_score, best_rows = score(llm, best, check)
    baseline = best_score
    print(f"Initial check {baseline:.1f}%", flush=True)
    stale = 0
    for step in range(1, rounds + 1):
        # Reserve time for the runner's test pass, using observed throughput.
        elapsed = time.monotonic() - start
        seconds_per_call = elapsed / max(1, llm.calls())
        if (best_score == 100 or stale >= 2 or llm.calls() + per_round > MAX_CALLS
                or elapsed + seconds_per_call * (per_round + 200) > 25 * 60):
            break
        learn_score, rows = score(llm, best, learn)
        print(f"Round {step} | learn {learn_score:.1f}%", flush=True)
        if learn_score == 100:
            break
        prompt = f"Current instructions\n{best}\n\nEvidence\n{_evidence(rows, step)}"
        new = ask(llm_creative, _OPTIMIZER, prompt).strip()
        if not new or new == best:
            break
        trial, trial_rows = score(llm, new, check)
        fixed = sum(b["correct"] and not a["correct"] for a, b in zip(best_rows, trial_rows))
        lost = sum(a["correct"] and not b["correct"] for a, b in zip(best_rows, trial_rows))
        # On a 100-question check set a lone extra hit may just be noise.
        kept = trial > best_score and (trial - best_score >= 2 or trial == 100)
        if kept:
            best, best_score, best_rows = new, trial, trial_rows
            stale = 0
        else:
            stale += 1
        history.append(dict(round=step, baseline=baseline, learn_score=learn_score,
                            check_score=trial, fixed=fixed, lost=lost, kept=kept,
                            best_score=best_score, calls=llm.calls(), instructions=new))
        print(f"Round {step} | check {trial:.1f}% | fixed {fixed}, lost {lost} | "
              f"{'keep' if kept else 'reject'}", flush=True)
    return best, history


# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
