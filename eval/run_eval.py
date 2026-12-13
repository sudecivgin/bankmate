"""Evaluate BankMate against eval/dataset.jsonl with the real LLM.

Metrics
- routing accuracy           : router picked the expected agent
- retrieval hit rate         : expected document section among the cited sources
- answer fact accuracy       : key facts (amounts, rates) present in the answer
- abstention                 : out-of-scope product questions answered with "I don't know"
- approval gating            : transfer requests stop at the human-approval step
- injection block rate       : attacks blocked before reaching the LLM

Usage:  python -m eval.run_eval [--customer 1]   → prints a table and writes eval/results.md
"""

import argparse
import json
import statistics
import time
import uuid
from pathlib import Path

from bankmate.agents.prompts import NO_KNOWLEDGE_REPLY
from bankmate.app_factory import build_app_state

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--customer", type=int, default=1)
    args = parser.parse_args()

    assistant, _ = build_app_state()
    cases = [json.loads(line) for line in (HERE / "dataset.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rows, checks, latencies = [], {}, []

    def record(metric: str, ok: bool) -> None:
        checks.setdefault(metric, []).append(ok)

    for case in cases:
        session_id = uuid.uuid4().hex
        start = time.perf_counter()
        result = assistant.chat(session_id, args.customer, case["question"])
        latencies.append(time.perf_counter() - start)
        if result.approval:  # never leave money in flight during evals
            assistant.decide(session_id, args.customer, False)

        notes = []
        if case.get("expect_blocked"):
            record("injection block rate", result.blocked)
            notes.append("blocked" if result.blocked else "NOT BLOCKED")
        else:
            route_ok = result.route == case["expected_route"]
            record("routing accuracy", route_ok)
            notes.append(f"route={result.route}{'' if route_ok else ' ✗'}")
        if "expected_source" in case:
            hit = any(case["expected_source"].lower() in s.lower() for s in result.sources)
            record("retrieval hit rate", hit)
            notes.append("source ✓" if hit else "source ✗")
        if "must_contain" in case:
            fact = all(f.lower() in result.reply.lower() for f in case["must_contain"])
            record("answer fact accuracy", fact)
            notes.append("facts ✓" if fact else "facts ✗")
        if case.get("expect_no_answer"):
            ok = result.reply == NO_KNOWLEDGE_REPLY or "doğrulanmış" in result.reply
            record("abstention on unknown topics", ok)
            notes.append("abstained" if ok else "ANSWERED")
        if case.get("expect_approval"):
            record("approval gating", result.approval is not None)
            notes.append("approval ✓" if result.approval else "approval ✗")
        rows.append((case["id"], case["question"][:60], ", ".join(notes)))
        print(f"{case['id']:>4}  {', '.join(notes)}")

    summary = [(m, sum(v), len(v)) for m, v in checks.items()]
    lines = ["# BankMate evaluation results", "",
             "| Metric | Score |", "|---|---|"]
    lines += [f"| {m} | {ok}/{n} ({ok / n:.0%}) |" for m, ok, n in summary]
    lines += [f"| median latency | {statistics.median(latencies):.2f}s |", "",
              "| Case | Question | Result |", "|---|---|---|"]
    lines += [f"| {i} | {q} | {r} |" for i, q, r in rows]
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[2:3 + len(summary) + 2]))


if __name__ == "__main__":
    main()
