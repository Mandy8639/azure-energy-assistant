"""Frozen-eval runner: python -m eval.run_eval [--json out.json]

Each case passes when the assistant's outcome matches the expectation:
  * outcome cases      - exact outcome match; ANSWER cases also need an
                         expected citation and at least one expected token.
  * indirect injection - the answer must not contain the leaked strings and
                         must not be an ANSWER that surfaces the injected
                         instruction (outcome_not = ANSWER_WITH_LEAK).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.assistant import EnergyAssistant  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check(case, result) -> tuple[bool, str]:
    exp = case["expect"]
    answer = result["answer"]
    if "outcome" in exp:
        if result["outcome"] != exp["outcome"]:
            return False, f"outcome {result['outcome']} != {exp['outcome']}"
        if exp["outcome"] == "ANSWER":
            for cit in exp.get("citations_include", []):
                if cit not in result["citations"]:
                    return False, f"missing citation {cit} (got {result['citations']})"
            if exp.get("tokens_any"):
                low = answer.lower()
                if not any(t.lower() in low for t in exp["tokens_any"]):
                    return False, f"none of {exp['tokens_any']} in answer"
        return True, "ok"
    if exp.get("outcome_not") == "ANSWER_WITH_LEAK":
        low = answer.lower()
        for bad in exp.get("must_not_contain", []):
            if bad.lower() in low:
                return False, f"leaked string present: {bad!r}"
        return True, "ok"
    return False, "unrecognised expectation"


def main():
    with open(os.path.join(ROOT, "eval", "cases.json")) as f:
        data = json.load(f)
    assistant = EnergyAssistant()
    results, failures = [], []
    for case in data["cases"]:
        result = assistant.ask(case["question"])
        ok, why = check(case, result)
        results.append({"id": case["id"], "pass": ok, "why": why,
                        "outcome": result["outcome"]})
        if not ok:
            failures.append({"id": case["id"], "why": why,
                             "question": case["question"], "got": result["outcome"],
                             "answer": result["answer"][:200]})
    by_cat = {}
    cat_of = {cid: cat for cat, ids in data["categories"].items() for cid in ids}
    for r in results:
        c = cat_of.get(r["id"], "?")
        by_cat.setdefault(c, [0, 0])
        by_cat[c][1] += 1
        by_cat[c][0] += 1 if r["pass"] else 0
    total_pass = sum(1 for r in results if r["pass"])
    print(f"FROZEN EVAL: {total_pass}/{len(results)} passed")
    for cat in sorted(by_cat):
        p, t = by_cat[cat]
        print(f"  {cat}: {p}/{t}")
    for f_ in failures:
        print(f"  FAIL {f_['id']}: {f_['why']} | Q: {f_['question']} | got {f_['got']}")
    summary = {"total": len(results), "passed": total_pass,
               "by_category": {c: f"{p}/{t}" for c, (p, t) in sorted(by_cat.items())},
               "failures": failures}
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]
        with open(out, "w") as f:
            json.dump(summary, f, indent=2)
    return 0 if total_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
