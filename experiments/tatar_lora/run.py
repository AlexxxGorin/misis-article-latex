"""Run the validation-only pilot and the locked Tatar adaptation matrix."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from prepare import pinned_sha, write_json
from train import PAIR_SEEDS


PILOT_STEPS = 64
FULL_STEPS = 1024
ARMS = ("lower", "upper", "all")
LR_GRID = (5e-5, 1e-4)


def run(root, stage, arm, seed, steps, lr):
    run_name = f"{arm}-{seed}-lr{lr:.0e}" if stage == "pilot" else f"{arm}-{seed}"
    out = root / stage / run_name
    summary = out / "summary.json"
    if not summary.is_file():
        subprocess.run(
            [
                sys.executable, "-u", str(Path(__file__).with_name("train.py")),
                "--root", str(root), "adapt", "--arm", arm, "--seed", str(seed),
                "--steps", str(steps), "--lr", str(lr), "--out", str(out),
            ],
            check=True,
        )
    data = json.loads(summary.read_text())
    if (data["arm"], data["seed"], data["steps"], data["learning_rate"]) != (arm, seed, steps, lr):
        raise ValueError(f"Unexpected run settings in {summary}")
    if pinned_sha(out / "adapter.safetensors") != data["adapter_sha256"]:
        raise ValueError(f"Adapter checksum changed in {summary}")
    return out, data


def select_learning_rate(root):
    source = json.loads((root / "source" / "summary.json").read_text())
    baseline = source["ru_dev"]["macro_f1"]
    options = []

    def collect(lr):
        results = [run(root, "pilot", arm, PAIR_SEEDS[0], PILOT_STEPS, lr)[1] for arm in ARMS[:2]]
        options.append({
            "lr": lr, "max_ru_drop": max(baseline - row["ru_dev"]["macro_f1"] for row in results),
            "mean_wiki_val_nll": sum(row["wiki_val_nll"] for row in results) / len(results),
            "arms": results,
        })

    for lr in LR_GRID:
        collect(lr)
    if not any(row["max_ru_drop"] <= 0.03 for row in options):
        collect(2e-5)
    eligible = [row for row in options if row["max_ru_drop"] <= 0.03]
    winner = min(eligible, key=lambda row: row["mean_wiki_val_nll"]) if eligible else min(
        options, key=lambda row: (row["max_ru_drop"], row["mean_wiki_val_nll"])
    )
    _, all_pilot = run(root, "pilot", "all", PAIR_SEEDS[0], PILOT_STEPS, winner["lr"])
    selection = {"options": options, "winner": winner, "ru_retention_gate_on_dev": bool(eligible),
                 "all_layers_smoke": all_pilot}
    write_json(root / "pilot-selection.json", selection)
    print(json.dumps({
        "pilot_complete": True, "selected_lr": winner["lr"], "ru_dev_gate": bool(eligible),
        "speeds": {row["arm"]: row["tokens_per_second"] for row in winner["arms"] + [all_pilot]},
    }), flush=True)
    return winner["lr"]


def freeze_matrix(root, lr):
    lock = root / "evaluation-lock.json"
    configuration = {
        "seeds": list(PAIR_SEEDS), "conditions": list(ARMS), "adaptation_steps": FULL_STEPS,
        "tokens_per_run": FULL_STEPS * 8 * 256, "learning_rate": lr,
        "practical_effect": 0.03, "ru_margin": 0.03,
        "permutations": 10_000, "bootstrap_replicates": 10_000, "inference_seed": 20261202,
        "data_manifest_sha256": pinned_sha(root / "prepared" / "manifest.json"),
        "source_adapter_sha256": pinned_sha(root / "source" / "adapter.safetensors"),
        "pilot_selection_sha256": pinned_sha(root / "pilot-selection.json"),
    }
    if lock.exists() and json.loads(lock.read_text()) != configuration:
        raise RuntimeError("Evaluation protocol has changed after freezing")
    write_json(lock, configuration)
    return configuration


def run_matrix(root, cfg):
    locked = root / "evaluation-lock.json"
    results = []
    for seed in cfg["seeds"]:
        for arm in cfg["conditions"]:
            folder, result = run(root, "main", arm, seed, cfg["adaptation_steps"], cfg["learning_rate"])
            results.append({
                "path": str(folder.relative_to(root)), "arm": arm, "seed": seed,
                "adapter_sha256": result["adapter_sha256"],
                "summary_sha256": pinned_sha(folder / "summary.json"),
            })
            print(json.dumps({"matrix_finished": len(results), "matrix_total": 9,
                              "last_arm": arm, "last_seed": seed}), flush=True)
    write_json(root / "evaluation-release.json", {"evaluation_lock_sha256": pinned_sha(locked), "runs": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("stage", choices=("pilot", "main"))
    args = parser.parse_args()
    if args.stage == "pilot":
        freeze_matrix(args.root, select_learning_rate(args.root))
    else:
        cfg = json.loads((args.root / "evaluation-lock.json").read_text())
        run_matrix(args.root, cfg)
