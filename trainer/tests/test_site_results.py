"""scripts/site_results.py: the counting and lenient scoring behind the site's pages."""

import json

import numpy as np
import pytest
import torch
from site_results import (
    ANSWERS_OUT,
    EVALS,
    EXAMPLES,
    GROUP_KINDS,
    GROUPS_OUT,
    OUT,
    PROBLEMS_OUT,
    ROOT,
    example_group,
    group_counts,
    last_number_correct,
    outcomes,
    solve_rates,
)

from grpo_lab.algo.advantages import group_advantages
from grpo_lab.rewards.math import extract_final_answer, parse_number


def test_outcomes_partition_the_problems():
    base = np.array([True, True, False, False, False])
    trained = np.array([True, False, True, True, False])
    assert outcomes(base, trained) == {"kept": 1, "fixed": 2, "broke": 1, "wrong": 1}


def test_outcomes_rejects_unpaired_results():
    with pytest.raises(ValueError, match="unpaired"):
        outcomes(np.array([True]), np.array([True, False]))


@pytest.mark.parametrize(
    ("text", "gold", "expected"),
    [
        ("$129 + $92 = $221\n\nTherefore, Tommy raises $221.", "221", True),  # never boxed
        ("The total is \\(\\boxed{1,200}\\).", "1200", True),
        ("so 7995 - 2595 - 3075 = 1415", "2325", False),
        ("It was 50, no, 40", "50", False),  # only the last number counts
        ("No idea.", "5", False),
    ],
)
def test_last_number_correct(text, gold, expected):
    assert last_number_correct(text, gold) is expected


def test_committed_results_match_the_report():
    """The front page can't drift from the README's headline without failing here."""
    site = json.loads(OUT.read_text())
    report = json.loads((ROOT / "report/gsm8k-3seed.json").read_text())
    assert site["gain"] == report["across_seeds"]["greedy_correct"]["diff"]
    shown = site["shown"]
    assert sum(shown[k] for k in ("kept", "fixed", "broke", "wrong")) == site["num_problems"]
    net = (site["mean_fixed"] - site["mean_broke"]) / site["num_problems"]
    assert net == pytest.approx(site["gain"]["mean"])


def test_committed_problems_match_the_front_page():
    """The problem map and the front page show the same counts for the same run."""
    data = json.loads(PROBLEMS_OUT.read_text())
    site = json.loads(OUT.read_text())
    assert data["runs"] == list(EVALS)
    assert len(data["problems"]) == site["num_problems"]
    verdicts = np.array([[c == "1" for c in p["correct"]] for p in data["problems"]])
    seed = site["shown"]["seed"]
    shown = outcomes(verdicts[:, 0], verdicts[:, data["runs"].index(f"grpo-{seed}")])
    assert {"seed": seed, **shown} == site["shown"]


def test_committed_verdicts_agree_with_the_answers():
    """A problem is marked correct exactly when the answer shown for it equals the gold."""
    for p in json.loads(PROBLEMS_OUT.read_text())["problems"]:
        for answer, verdict in zip(p["answers"], p["correct"], strict=True):
            right = (
                answer is not None and abs(parse_number(answer) - parse_number(p["gold"])) < 1e-6
            )
            assert right == (verdict == "1"), p


def test_solve_rates_group_samples_by_the_greedy_outcome():
    n = np.array([4, 4, 4])
    base = {"strict": np.array([True, True, False]), "solved": np.array([2, 1, 0]), "n": n}
    trained = {"strict": np.array([False, False, True]), "solved": np.array([1, 4, 3]), "n": n}
    with np.errstate(invalid="ignore"), pytest.warns(RuntimeWarning):  # two groups are empty
        rates = solve_rates(base, trained)
    assert rates["broke"] == {"base": 0.375, "trained": 0.625, "fell": 1}
    assert rates["fixed"] == {"base": 0.0, "trained": 0.75, "fell": 0}


def test_committed_answers_match_the_problem_map():
    """/answers shows the same questions, answers and verdicts as /problems for its run."""
    answers = json.loads(ANSWERS_OUT.read_text())
    data = json.loads(PROBLEMS_OUT.read_text())
    assert answers["seed"] == json.loads(OUT.read_text())["shown"]["seed"]
    assert [e["problem"] for e in answers["examples"]] == list(EXAMPLES)
    columns = {"base": 0, "trained": data["runs"].index(f"grpo-{answers['seed']}")}
    for e in answers["examples"]:
        p = data["problems"][e["problem"]]
        assert (e["q"], e["gold"]) == (p["q"], p["gold"])
        for key, k in columns.items():
            assert extract_final_answer(e[key]["text"]) == p["answers"][k]
            assert e[key]["correct"] == (p["correct"][k] == "1")
            assert e[key]["text"].count(e[key]["mark"]) == 1


def _group(prompt, rewards):
    adv = group_advantages(torch.tensor([c + 0.1 * f for c, f in rewards]), len(rewards)).tolist()
    return [
        {
            "prompt_id": "train-0",
            "run_id": "r",
            "step": 1,
            "prompt": prompt,
            "completion": "\\boxed{1}" if f else "1",
            "reward": {"correct": c, "format": f},
            "reward_total": c + 0.1 * f,
            "advantage": a,
            "truncated": not f,
        }
        for (c, f), a in zip(rewards, adv, strict=True)
    ]


def test_group_counts_call_a_group_wasted_only_when_every_reward_matches():
    groups = [
        _group("a", [(0, 1), (0, 1)]),  # all wrong, all boxed: wasted
        _group("b", [(0, 1), (0, 0)]),  # all wrong, but one unboxed: still teaches the format
        _group("c", [(1, 1), (0, 1)]),
        _group("d", [(1, 1), (1, 1)]),
    ]
    counts = group_counts(groups)
    assert counts["by_right"] == [
        {"groups": 2, "wasted": 1},
        {"groups": 1, "wasted": 0},
        {"groups": 1, "wasted": 1},
    ]
    assert (counts["wasted"], counts["right_rate"]) == (2, 3 / 8)
    assert counts["all_wrong_cut_off"] == 1
    groups[1][1]["truncated"] = False  # it finished, and just didn't use the box
    assert group_counts(groups)["all_wrong_cut_off"] == 0


def test_example_group_takes_the_shortest_match_and_checks_its_advantages():
    short, long = _group("ab", [(1, 1), (0, 1)]), _group("abcd", [(1, 1), (0, 1)])
    assert example_group([_group("a", [(1, 1), (1, 1)]), long, short], 1, 2)["q"] == "ab"
    short[0]["advantage"] += 1
    with pytest.raises(ValueError, match="advantages"):
        example_group([short], 1, 2)


def test_committed_groups_are_of_the_kinds_they_claim():
    site = json.loads(GROUPS_OUT.read_text())
    assert sum(row["groups"] for row in site["by_right"]) == site["logged"]
    assert list(site["examples"]) == list(GROUP_KINDS)
    for kind, e in site["examples"].items():
        assert (sum(e["correct"]), sum(e["boxed"])) == GROUP_KINDS[kind]
        for answer, correct in zip(e["answers"], e["correct"], strict=True):
            right = answer is not None and parse_number(answer) == parse_number(e["gold"])
            assert right == bool(correct)
