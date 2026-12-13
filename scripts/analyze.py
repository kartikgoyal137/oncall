"""Summarise vf-run outputs.  uv run python scripts/analyze.py <run_dir> [--show N] [--failures]"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def load(run_dir: Path) -> list[dict]:
    rows = []
    for line in (run_dir / "traces.jsonl").read_text().splitlines():
        ep = json.loads(line)
        for t in ep["traces"]:
            info = t.get("info") or {}
            rows.append({
                "seed": t["task"]["data"]["seed"],
                "ok": t.get("ok", False),
                "errors": t.get("errors") or ep.get("errors"),
                "reward": t.get("reward") or 0.0,
                "grade": info.get("grade", {}),
                "incident": info.get("incident", {}),
                "stop": t.get("stop_condition"),
                "turns": sum(1 for n in t["nodes"] if n["message"]["role"] == "assistant"),
                "tool_calls": [c["name"] for n in t["nodes"] if n["message"]["role"] == "assistant"
                               for c in n["message"].get("tool_calls") or []],
                "nodes": t["nodes"],
            })
    return rows


def summary(rows: list[dict]) -> None:
    ok = [r for r in rows if r["ok"]]
    print(f"rollouts {len(rows)}  ok {len(ok)}  infra-failed {len(rows) - len(ok)}")
    if not ok:
        return
    print(f"mean reward {mean(r['reward'] for r in ok):.3f}   "
          f"solved {mean(r['grade'].get('resolved', False) for r in ok):.1%}")
    by_kind = defaultdict(list)
    for r in ok:
        by_kind[r["incident"].get("kind", "?")].append(r["grade"].get("resolved", False))
    for k, v in sorted(by_kind.items()):
        print(f"  {k:12s} solved {mean(v):.1%}  (n={len(v)})")
    by_seed = defaultdict(list)
    for r in ok:
        by_seed[r["seed"]].append(r["grade"].get("resolved", False))
    rates = Counter(round(mean(v), 2) for v in by_seed.values())
    print(f"per-task solve rate distribution: {dict(sorted(rates.items()))}")
    print(f"turns mean {mean(r['turns'] for r in ok):.1f}  max {max(r['turns'] for r in ok)}   "
          f"collateral mean {mean(r['grade'].get('collateral', 0) for r in ok):.2f}")
    print(f"stop conditions: {dict(Counter(r['stop'] for r in ok))}")
    print(f"tool usage: {dict(Counter(c for r in ok for c in r['tool_calls']).most_common())}")


def show(r: dict) -> None:
    print(f"\n=== seed {r['seed']}  reward {r['reward']}  incident {r['incident']}  grade {r['grade']}")
    for n in r["nodes"]:
        m = n["message"]
        if m["role"] == "assistant":
            if (m.get("content") or "").strip():
                print(f"  [model] {m['content'].strip()[:300]}")
            for c in m.get("tool_calls") or []:
                print(f"  >>> {c['name']}({c['arguments']})")
        elif m["role"] == "tool":
            print("      " + str(m["content"]).replace("\n", "\n      ")[:400])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--show", type=int, default=0, help="print N transcripts")
    ap.add_argument("--failures", action="store_true", help="only show failed rollouts")
    a = ap.parse_args()
    rows = load(a.run_dir)
    summary(rows)
    pool = [r for r in rows if r["ok"] and (not a.failures or not r["grade"].get("resolved"))]
    for r in pool[: a.show]:
        show(r)
