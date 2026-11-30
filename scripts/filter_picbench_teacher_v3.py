"""Filter v3 teacher trajectories by SAX spectrum equality; emit both SFT arms.

Reuses the Batch-1 judge (1000 wavelengths, 10-decimal |S|^2 equality,
identity-model repair only) from filter_picbench_teacher.py. Writes:

  visible  -- teacher's visible <result> reply as the training answer
  reference -- the question's reference JSON inside <result>, same prompt

Both files share the same kept ids in the same order.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from filter_picbench_teacher import (
    _init_worker,
    _score,
    training_messages,
)
from repo_paths import REPO

ROOT = REPO
QUESTIONS = ROOT / "data" / "weakness_questions_v3" / "questions.jsonl"
TRAJ_DIR = ROOT / "logs" / "sft" / "glm-5.3-v3"
OUT_DIR = ROOT / "data" / "sft_v3"
REPORT = ROOT / "logs" / "sft" / "picbench_v3_filter.json"


from filter_picbench_teacher import _base  # noqa: E402


def _score_with_naming(task: dict) -> dict:
    row = _score(task)
    row["naming"] = task.get("naming")
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    os.environ["JAX_PLATFORMS"] = "cpu"
    questions = {}
    for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            questions[row["id"]] = row
    paths = sorted(TRAJ_DIR.glob("q*.json"))
    if args.limit:
        paths = paths[: args.limit]
    tasks = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        qid = payload["id"]
        if qid not in questions:
            raise SystemExit(f"{qid} has no v3 question")
        tasks.append(
            {
                "id": qid,
                "content": payload.get("content") or "",
                "messages": payload["messages"],
                "locus": payload.get("locus"),
                "template": payload.get("template"),
                "naming": questions[qid].get("naming"),
                "reference": questions[qid]["reference"],
            }
        )
    print(f"scoring {len(tasks)} v3 trajectories", flush=True)
    if args.workers <= 1:
        scored = [_score_with_naming(task) for task in tasks]
    else:
        ctx = mp.get_context("spawn")
        scored = []
        with ctx.Pool(args.workers, initializer=_init_worker) as pool:
            for index, row in enumerate(pool.imap_unordered(_score_with_naming, tasks, chunksize=1), start=1):
                scored.append(row)
                if index % 50 == 0 or index == len(tasks):
                    print(f"teacher spectra {index}/{len(tasks)} {row['id']} {row['verdict']}", flush=True)

    scored.sort(key=lambda row: row["id"])
    counts = Counter(row["verdict"] for row in scored)
    by_locus = Counter()
    by_naming = Counter()
    kept_visible = []
    kept_reference = []
    kept_ids = []
    report_rows = []
    for row in scored:
        report_rows.append(
            {
                "id": row["id"],
                "verdict": row["verdict"],
                "locus": row.get("locus"),
                "template": row.get("template"),
                "naming": row.get("naming"),
                "detail": row.get("detail", ""),
                "added_models": row.get("added_models", []),
            }
        )
        if row["verdict"] not in {"func", "func_repaired"}:
            continue
        by_locus[row["locus"]] += 1
        by_naming[row.get("naming") or "?"] += 1
        kept_ids.append(row["id"])
        kept_visible.append({"messages": row["messages"]})
        reference = questions[row["id"]]["reference"]
        rendered = json.dumps(reference, ensure_ascii=False, indent=2)
        answer = f"<result>\n{rendered}\n</result>"
        # The prompt turns come from the trajectory, so both arms match.
        traj = json.loads((TRAJ_DIR / f"{row['id']}.json").read_text(encoding="utf-8"))
        kept_reference.append({"messages": training_messages(traj["messages"], answer)})

    report = {
        "teacher": "glm-5.3-shouyun",
        "batch": 3,
        "n_scored": len(scored),
        "n_kept": len(kept_visible),
        "counts": dict(counts),
        "kept_by_locus": dict(by_locus),
        "kept_by_naming": dict(by_naming),
        "wavelengths": {"start_um": 1.51, "stop_um": 1.59, "n": 1000, "round_decimals": 10},
        "repair": "identity model names only; instances, connections, and ports are unchanged",
        "kept_ids": kept_ids,
        "rows": report_rows,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("visible", kept_visible), ("reference", kept_reference)):
        dest = OUT_DIR / f"{name}.jsonl"
        with dest.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows)} rows to {dest}", flush=True)
    print(json.dumps({"n_scored": len(scored), "n_kept": len(kept_visible), "counts": dict(counts),
                      "kept_by_locus": dict(by_locus), "kept_by_naming": dict(by_naming)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
