"""Data behind the site's results pages.

    uv run --all-packages python scripts/site_results.py

Writes web/src/content/results.json (front page numbers, bundled into the page),
web/src/content/answers.json (full before-and-after answers, bundled into /answers),
web/src/content/groups.json (real training groups, bundled into /how-it-learns) and
web/public/problems.json (every test problem with every model's answer, fetched by /problems).

evals/ and runs/ are gitignored, so the outputs are committed: the site then builds from a clean
checkout (and in CI) without them. Rerun this when the eval results change.
"""

import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from grpo_lab.algo.advantages import group_advantages
from grpo_lab.rewards.math import extract_final_answer, gold_answer, parse_number

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web/src/content/results.json"
PROBLEMS_OUT = ROOT / "web/public/problems.json"
ANSWERS_OUT = ROOT / "web/src/content/answers.json"
SEEDS = ["seed0", "seed1", "seed2"]
# Problem map: run key (used in its URLs) -> evals/ directory. Base first, then recipe by seed.
EVALS = {
    "base": "base",
    **{f"grpo-{i}": f"seed{i}" for i in range(3)},
    **{f"drgrpo-{i}": f"m7-drgrpo-s{i}" for i in range(3)},
    **{f"dapo_lite-{i}": f"m7-dapo-lite-s{i}" for i in range(3)},
}
# Answers page: test index -> the passage that decided the base answer, then the trained one (from
# the seed the front page shows). Copied exactly, whole formulas only, so the page can mark them.
EXAMPLES = {
    1305: ("7995 - 2595 - 3075 = 1415", r"\[ 7995 - 5670 = 2325 \]"),
    72: ("Therefore, Tommy raises $221.", r"\(\boxed{221}\)"),
    943: (
        "\\[\n   \\text{Money out} = \\$90 - \\$40 = \\$50\n   \\]",
        "\\[\n   5 \\text{ CDs} \\times \\$40 \\text{ per CD} = \\$200\n   \\]",
    ),
    522: (
        r"\[ 6 + 5 + 10 + 8 = 29 \text{ quarts per hour} \]",
        "\\[\n6 + 5 + 10 + 8 = 39 \\text{ quarts per hour}\n\\]",
    ),
    159: (
        "\\[\n11 \\text{ (initial)} + 6 \\text{ (from lily pad)} + 2 \\text{ (from rock)}"
        " = 19 \\text{ tadpoles}\n\\]",
        "\\[\n   17 + 2 = 19\n   \\]",
    ),
}
GROUPS_OUT = ROOT / "web/src/content/groups.json"
# How-it-learns page: the kinds of group to show, as (right, boxed) counts out of 8. The page gets
# the shortest question of each kind, so the examples are chosen by rule and not by hand.
GROUP_KINDS = {
    "one_right": (1, 8),
    "half_right": (4, 8),
    "one_wrong": (7, 8),
    "format_only": (0, 7),
    "all_wrong": (0, 8),
}
KS = [1, 4, 8, 16]
ENTROPY_BIN = 15  # steps averaged per plotted point
LAST_STEPS = 20  # window for end-of-training values, as in the README's recipe table
RUNS = {
    "grpo": ["gsm8k-grpo", "gsm8k-grpo-seed1", "gsm8k-grpo-seed2"],
    "drgrpo": ["m7-drgrpo-s0", "m7-drgrpo-s1", "m7-drgrpo-s2"],
    "dapo_lite": ["m7-dapo-lite-s0", "m7-dapo-lite-s1", "m7-dapo-lite-s2"],
}
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def outcomes(base: np.ndarray, trained: np.ndarray) -> dict[str, int]:
    """How each problem moved between two models scored on the same problems."""
    if base.shape != trained.shape:
        raise ValueError(f"unpaired results: {base.shape} vs {trained.shape}")
    return {
        "kept": int((base & trained).sum()),
        "fixed": int((~base & trained).sum()),
        "broke": int((base & ~trained).sum()),
        "wrong": int((~base & ~trained).sum()),
    }


def last_number_correct(text: str, gold: str) -> bool:
    """Whether the last number written anywhere in the answer is right, boxed or not."""
    found = _NUMBER.findall(text)
    pred, target = parse_number(found[-1]) if found else None, parse_number(gold)
    return pred is not None and target is not None and abs(pred - target) <= 1e-6


def load(label: str) -> dict[str, np.ndarray]:
    """Strict (boxed) and lenient (boxed, or last number) greedy correctness for one model."""
    cols = ["id", "gold", "greedy_correct", "greedy_text", "n_correct", "n_samples"]
    d = pq.read_table(ROOT / f"evals/{label}/problems.parquet", columns=cols).to_pydict()
    strict = np.array(d["greedy_correct"]) == 1
    last = [last_number_correct(t, g) for t, g in zip(d["greedy_text"], d["gold"], strict=True)]
    return {
        "id": np.array(d["id"]),
        "strict": strict,
        "lenient": strict | np.array(last),
        "text": np.array(d["greedy_text"], dtype=object),
        "solved": np.array(d["n_correct"]),  # of n sampled answers
        "n": np.array(d["n_samples"]),
    }


def solve_rates(base: dict[str, np.ndarray], trained: dict[str, np.ndarray]) -> dict:
    """Share of sampled answers that are right, by how the single greedy answer moved."""
    b, t = base["strict"], trained["strict"]
    before, after = base["solved"] / base["n"], trained["solved"] / trained["n"]
    groups = {"kept": b & t, "fixed": ~b & t, "broke": b & ~t, "wrong": ~b & ~t}
    return {
        k: {
            "base": float(before[m].mean()),
            "trained": float(after[m].mean()),
            "fell": int((after[m] < before[m]).sum()),
        }
        for k, m in groups.items()
    }


def answer_rows(
    base: dict[str, np.ndarray], trained: dict[str, np.ndarray], problems: list[dict]
) -> list[dict]:
    """The EXAMPLES in full, with the passage to mark in each answer."""
    rows = []
    for i, marks in EXAMPLES.items():
        row = {"problem": i, "q": problems[i]["q"], "gold": problems[i]["gold"]}
        for key, d, mark in (("base", base, marks[0]), ("trained", trained, marks[1])):
            if d["text"][i].count(mark) != 1:
                raise ValueError(f"test-{i}: {key} answer doesn't contain its passage exactly once")
            row[key] = {
                "text": d["text"][i].strip(),
                "mark": mark,
                "correct": bool(d["strict"][i]),
                "solved": int(d["solved"][i]),
            }
        rows.append(row)
    return rows


def seed_mean(db: sqlite3.Connection, names: list[str], key: str) -> np.ndarray:
    """One metric per step, averaged over the runs with these names."""
    curves = []
    for name in names:
        rows = db.execute(
            "SELECT m.value FROM metrics m JOIN runs r ON r.id = m.run_id "
            "WHERE r.name = ? AND r.status = 'finished' AND m.key = ? ORDER BY m.step",
            (name, key),
        ).fetchall()
        curves.append([v for (v,) in rows])
    return np.mean(np.array(curves), axis=0)  # raises if runs have different lengths


def problem_rows(questions: list[str]) -> list[dict]:
    """Each test problem with the boxed answer and the verdict of every run in EVALS."""
    cols = ["id", "gold", "greedy_correct", "greedy_text"]
    evals = [
        pq.read_table(ROOT / f"evals/{d}/problems.parquet", columns=cols).to_pydict()
        for d in EVALS.values()
    ]
    ids = [f"test-{i}" for i in range(len(questions))]
    if any(e["id"] != ids for e in evals):
        raise ValueError("eval files don't cover the test set in order")
    return [
        {
            "q": q,
            "gold": evals[0]["gold"][i],
            "answers": [extract_final_answer(e["greedy_text"][i]) for e in evals],
            "correct": "".join(str(int(e["greedy_correct"][i])) for e in evals),
        }
        for i, q in enumerate(questions)
    ]


def load_groups(db: sqlite3.Connection, names: list[str]) -> list[list[dict]]:
    """Every logged rollout group of the finished runs with these names, samples in order."""
    groups = []
    for name in names:
        ((run_id,),) = db.execute(
            "SELECT id FROM runs WHERE name = ? AND status = 'finished'", (name,)
        ).fetchall()
        for path in sorted((ROOT / "runs/rollouts" / run_id).glob("step_*.parquet")):
            step = defaultdict(list)
            for row in pq.read_table(path).to_pylist():
                row["reward"] = json.loads(row["reward_components"])
                step[row["group_idx"]].append(row)
            groups += [sorted(g, key=lambda r: r["sample_idx"]) for g in step.values()]
    return groups


def group_counts(groups: list[list[dict]]) -> dict:
    """How many groups had each number of right answers, and how many of those were wasted."""
    size = len(groups[0])
    by_right = [{"groups": 0, "wasted": 0} for _ in range(size + 1)]
    for g in groups:
        row = by_right[int(sum(r["reward"]["correct"] for r in g))]
        row["groups"] += 1
        row["wasted"] += len({r["reward_total"] for r in g}) == 1  # as zero_advantage_fraction
    right = sum(k * row["groups"] for k, row in enumerate(by_right))
    # All-wrong groups whose rewards differ only because some answers hit the token limit unboxed.
    cut_off = 0
    for g in groups:
        unboxed = [r for r in g if not r["reward"]["format"]]
        if not any(r["reward"]["correct"] for r in g) and 0 < len(unboxed) < len(g):
            cut_off += all(r["truncated"] for r in unboxed)
    return {
        "logged": len(groups),
        "wasted": sum(row["wasted"] for row in by_right),
        "right_rate": right / (size * len(groups)),
        "all_wrong_cut_off": cut_off,
        "by_right": by_right,
    }


def example_group(groups: list[list[dict]], right: int, boxed: int) -> dict:
    """The group with the shortest question among those with these counts."""

    def total(g: list[dict], key: str) -> int:
        return int(sum(r["reward"][key] for r in g))

    matches = [g for g in groups if (total(g, "correct"), total(g, "format")) == (right, boxed)]
    g = min(matches, key=lambda g: (len(g[0]["prompt"]), g[0]["run_id"], g[0]["step"]))
    rewards = torch.tensor([r["reward_total"] for r in g])
    logged = torch.tensor([r["advantage"] for r in g])
    if not torch.allclose(group_advantages(rewards, len(g)), logged, atol=1e-3):
        raise ValueError(f"{g[0]['prompt_id']}: logged advantages don't follow from the rewards")
    return {
        "prompt_id": g[0]["prompt_id"],
        "run_id": g[0]["run_id"],
        "step": g[0]["step"],
        "q": g[0]["prompt"],
        "answers": [extract_final_answer(r["completion"]) for r in g],
        "correct": [int(r["reward"]["correct"]) for r in g],
        "boxed": [int(r["reward"]["format"]) for r in g],
    }


def main() -> None:
    from datasets import load_dataset  # slow import; the tests only need the helpers above

    report = json.loads((ROOT / "report/gsm8k-3seed.json").read_text())
    across = report["across_seeds"]
    base, trained = load("base"), [load(s) for s in SEEDS]
    if any((t["id"] != base["id"]).any() for t in trained):
        raise ValueError("eval files list the problems in different orders")
    moved = [outcomes(base["strict"], t["strict"]) for t in trained]
    shown = int(np.argsort([t["strict"].mean() for t in trained])[len(SEEDS) // 2])  # median seed

    db = sqlite3.connect(f"file:{ROOT / 'runs/store.sqlite'}?mode=ro", uri=True)
    entropy = {k: seed_mean(db, names, "entropy") for k, names in RUNS.items()}
    dead = {k: seed_mean(db, names, "adv/zero_group_frac") for k, names in RUNS.items()}
    groups = load_groups(db, RUNS["grpo"])
    db.close()

    result = {
        "num_problems": report["num_problems"],
        "base": report["base"]["greedy_correct"]["mean"],
        "trained": across["greedy_correct"]["trained"]["mean"],
        "gain": across["greedy_correct"]["diff"],
        "mean_fixed": float(np.mean([m["fixed"] for m in moved])),
        "mean_broke": float(np.mean([m["broke"] for m in moved])),
        "shown": {"seed": shown, **moved[shown]},
        "lenient_gain": float(np.mean([t["lenient"].mean() for t in trained]))
        - float(base["lenient"].mean()),
        "pass_at_k": [
            {
                "k": k,
                "base": report["base"][f"pass@{k}"]["mean"],
                "trained": across[f"pass@{k}"]["trained"]["mean"],
            }
            for k in KS
        ],
        "steps": len(entropy["grpo"]),
        "entropy": {
            k: [round(float(b.mean()), 4) for b in np.split(v, len(v) // ENTROPY_BIN)]
            for k, v in entropy.items()
        },
        "dead_groups": {k: round(float(v[-LAST_STEPS:].mean()), 4) for k, v in dead.items()},
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    questions = list(load_dataset("openai/gsm8k", "main", split="test")["question"])
    problems = {"runs": list(EVALS), "problems": problem_rows(questions)}
    PROBLEMS_OUT.write_text(json.dumps(problems, ensure_ascii=False, separators=(",", ":")) + "\n")

    rates = [solve_rates(base, t) for t in trained]
    fixed = [~base["strict"] & t["strict"] for t in trained]
    answers = {
        "seed": shown,
        "samples": int(base["n"][0]),
        "examples": answer_rows(base, trained[shown], problems["problems"]),
        # Means over the seeds, like mean_fixed and mean_broke above.
        "solve_rates": {
            k: {m: float(np.mean([r[k][m] for r in rates])) for m in ("base", "trained", "fell")}
            for k in rates[0]
        },
        "format_fixes": float(np.mean([(f & base["lenient"]).sum() for f in fixed])),
        "never_solved": int(((base["solved"] == 0) & (trained[shown]["solved"] == 0)).sum()),
    }
    ANSWERS_OUT.write_text(json.dumps(answers, indent=2, ensure_ascii=False) + "\n")

    examples = {k: example_group(groups, *counts) for k, counts in GROUP_KINDS.items()}
    train = load_dataset("openai/gsm8k", "main", split="train")
    for e in examples.values():
        row = train[int(e["prompt_id"].removeprefix("train-"))]
        if row["question"] != e["q"]:
            raise ValueError(f"{e['prompt_id']}: logged question differs from the dataset")
        e["gold"] = gold_answer(row["answer"])
    GROUPS_OUT.write_text(
        json.dumps({**group_counts(groups), "examples": examples}, indent=2, ensure_ascii=False)
        + "\n"
    )
    for path in (OUT, PROBLEMS_OUT, ANSWERS_OUT, GROUPS_OUT):
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
