"""Evaluate the locked matrix once, then report paired uncertainty and training costs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx.core as mx
import numpy as np

from prepare import CLASSES, LANGUAGES, load_sib, pinned_sha, write_json
from train import (
    ADAPTERS, apply_weights, classify, configure, install_adapter, load_prepared, load_source,
    scores_metrics, wiki_loss,
)


def load_json(path):
    return json.loads(path.read_text())


def release_matrix(root):
    lock = root / "evaluation-lock.json"
    released = load_json(root / "evaluation-release.json")
    if released["evaluation_lock_sha256"] != pinned_sha(lock):
        raise ValueError("Evaluation settings changed after release")
    cfg = load_json(lock)
    if cfg["data_manifest_sha256"] != pinned_sha(root / "prepared" / "manifest.json"):
        raise ValueError("Prepared data changed after freezing")
    if cfg["source_adapter_sha256"] != pinned_sha(root / "source" / "adapter.safetensors"):
        raise ValueError("Source checkpoint changed after freezing")
    expected = {(mode, seed) for mode in cfg["conditions"] for seed in cfg["seeds"]}
    if {(item["arm"], item["seed"]) for item in released["runs"]} != expected or len(released["runs"]) != len(expected):
        raise ValueError("Expected exactly one run for each condition and seed")
    for item in released["runs"]:
        path = root / item["path"]
        if item["adapter_sha256"] != pinned_sha(path / "adapter.safetensors"):
            raise ValueError(f"Changed adapter for {item['path']}")
        if item["summary_sha256"] != pinned_sha(path / "summary.json"):
            raise ValueError(f"Changed summary for {item['path']}")
        # Ensure a summary actually belongs to the final training matrix.
        s = load_json(path / "summary.json")
        if (
            s["arm"] != item["arm"] or s["seed"] != item["seed"] or s["tokens"] != cfg["tokens_per_run"]
            or s["learning_rate"] != cfg["learning_rate"] or s["source_sha256"] != cfg["source_adapter_sha256"]
            or s["prepared_manifest_sha256"] != cfg["data_manifest_sha256"]
        ):
            raise ValueError(f"Unfrozen settings for {item['path']}")
    return cfg, released


def test_data(root):
    data = {}
    for language in LANGUAGES:
        array = load_prepared(root, language, "test")
        if "label" in array:
            raise ValueError("Test labels appeared in prepared files")
        labels = load_sib(root, language, "test", labelled=True)
        if array["ids"].tolist() != [row["id"] for row in labels]:
            raise ValueError("Unexpected test IDs")
        array["label"] = np.array([row["label"] for row in labels], dtype=np.int32)
        data[language] = array
    ru, tt = (data[lang] for lang in LANGUAGES)
    if not np.array_equal(ru["ids"], tt["ids"]) or not np.array_equal(ru["label"], tt["label"]):
        raise ValueError("Russian and Tatar test records are not aligned")
    return data


def evaluate_models(root, data, release, out):
    test_corpus = np.load(root / "prepared" / "wiki-test.npy", mmap_mode="r")
    source = load_source(root)
    labels = {lang: values["label"].tolist() for lang, values in data.items()}
    runs = [({"arm": "source", "seed": None}, source)]
    records = []

    def record(info, model):
        predicts = {lang: classify(model, values).tolist() for lang, values in data.items()}
        metrics = {lang: scores_metrics(values["label"], np.array(predicts[lang]))
                   for lang, values in data.items()}
        nll = wiki_loss(model, test_corpus)
        row = info | {"predictions": predicts, "metrics": metrics, "wiki_test_nll": nll}
        records.append(row)
        write_json(out / "predictions.json", {"ids": data[LANGUAGES[0]]["ids"].tolist(),
                                              "labels": labels, "runs": records})
        print(json.dumps({"evaluated": info["arm"], "seed": info["seed"], "metrics": metrics,
                          "wiki_test_nll": nll}, ensure_ascii=False), flush=True)

    record(runs[0][0] | {"trainable_parameters": 0, "tokens": 0, "training_sec": 0.0}, source)
    del runs, source
    mx.clear_cache()
    for item in release["runs"]:
        run_dir = root / item["path"]
        model = load_source(root)
        install_adapter(model, ADAPTERS[item["arm"]])
        apply_weights(model, run_dir / "adapter.safetensors")
        record(load_json(run_dir / "summary.json"), model)
        del model
        mx.clear_cache()
    return {"labels": labels, "runs": records}


def confusion_contributions(labels, predictions):
    indices = labels * len(CLASSES) + predictions
    return np.eye(len(CLASSES) ** 2, dtype=np.float32)[indices]


def macro(counts):
    size = len(CLASSES)
    matrix = counts.reshape(*counts.shape[:-1], size, size)
    denominator = matrix.sum(-1) + matrix.sum(-2)
    numerator = 2 * np.diagonal(matrix, axis1=-1, axis2=-2)
    return np.mean(np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0), axis=-1)


def bootstrap_weights(truth, replicates, rng):
    weights = np.zeros((replicates, len(truth)), dtype=np.float32)
    for category in range(len(CLASSES)):
        rows = np.flatnonzero(truth == category)
        for replicate, sample in enumerate(rng.choice(rows, (replicates, len(rows)), replace=True)):
            np.add.at(weights[replicate], sample, 1)
    return weights


def differences(predictions, source, truth, bootstrap):
    reference = macro(bootstrap @ confusion_contributions(truth, source))
    estimate = np.zeros(len(bootstrap), dtype=np.float32)
    for row in predictions:
        estimate += macro(bootstrap @ confusion_contributions(truth, row)) - reference
    return np.quantile(estimate / len(predictions), [0.025, 0.975]).tolist()


def paired_depth(older, newer, truth, bootstrap, permutations, rng):
    observed, bootstrapped = 0.0, np.zeros(len(bootstrap), dtype=np.float32)
    each_seed = []
    for lower, upper in zip(older, newer):
        low = confusion_contributions(truth, lower)
        high = confusion_contributions(truth, upper)
        each_seed.append(float(macro(high.sum(0)) - macro(low.sum(0))))
        bootstrapped += macro(bootstrap @ high) - macro(bootstrap @ low)
    observed = float(np.mean(each_seed))
    contributions = [
        (confusion_contributions(truth, lower), confusion_contributions(truth, upper))
        for lower, upper in zip(older, newer)
    ]
    as_extreme = 0
    for start in range(0, permutations, 256):
        batch = min(256, permutations - start)
        same_swaps = rng.integers(0, 2, size=(batch, len(truth))).astype(np.float32)
        effects = np.zeros(batch, dtype=np.float32)
        for low, high in contributions:
            delta = same_swaps @ (low - high)
            effects += macro(high.sum(0) + delta) - macro(low.sum(0) - delta)
        as_extreme += int(np.sum(np.abs(effects / len(contributions)) >= abs(observed) - 1e-7))
    return {"mean": observed, "per_seed": each_seed,
            "interval95": np.quantile(bootstrapped / len(contributions), [0.025, 0.975]).tolist(),
            "permutation_p": (as_extreme + 1) / (permutations + 1),
            "between_seed_sd": float(np.std(each_seed, ddof=1)) if len(each_seed) > 1 else None}


def summarize(cfg, predictions):
    ru, tt = LANGUAGES
    truth = np.array(predictions["labels"][tt])
    if not np.array_equal(truth, predictions["labels"][ru]):
        raise ValueError("Shared bootstrap requires aligned classes")
    rng = np.random.default_rng(cfg["inference_seed"])
    weights = bootstrap_weights(truth, cfg["bootstrap_replicates"], rng)
    by_arm = {key: [row for row in predictions["runs"] if row["arm"] == key]
              for key in ("source", *cfg["conditions"])}
    source = by_arm["source"][0]
    conditions = {}
    for arm, rows in by_arm.items():
        mean = {f"{lang}_{metric}": float(np.mean([r["metrics"][lang][metric] for r in rows]))
                for lang in LANGUAGES for metric in ("macro_f1", "accuracy")}
        row = mean | {
            "n_seeds": len(rows) if arm != "source" else 0,
            "wiki_test_nll": float(np.mean([r["wiki_test_nll"] for r in rows])),
            "trainable_parameters": rows[0]["trainable_parameters"],
            "tokens": rows[0]["tokens"],
            "mean_training_sec": float(np.mean([r["training_sec"] for r in rows])),
            "peak_memory_bytes": max(r.get("peak_memory_bytes", 0) for r in rows),
            "per_seed": [{"seed": r["seed"], "metrics": r["metrics"], "wiki_test_nll": r["wiki_test_nll"]} for r in rows],
        }
        for lang in LANGUAGES:
            src = np.array(source["predictions"][lang])
            arm_predictions = np.array([r["predictions"][lang] for r in rows])
            row[f"{lang}_delta_f1"] = row[f"{lang}_macro_f1"] - source["metrics"][lang]["macro_f1"]
            row[f"{lang}_delta_f1_interval95"] = differences(arm_predictions, src, truth, weights)
        row["russian_retention_confirmed"] = row[f"{ru}_delta_f1_interval95"][0] > -cfg["ru_margin"]
        conditions[arm] = row

    def paired_preds(arm):
        return np.array([next(row for row in by_arm[arm] if row["seed"] == seed)["predictions"][tt]
                         for seed in cfg["seeds"]])

    depth = paired_depth(paired_preds("lower"), paired_preds("upper"), truth, weights, cfg["permutations"], rng)
    low, high = depth["interval95"]
    depth["difference_confirmed"] = depth["permutation_p"] < 0.05 and (low > 0 or high < 0)
    depth["estimate_beyond_practical_threshold"] = abs(depth["mean"]) >= cfg["practical_effect"]
    depth["practical_effect_confirmed"] = low > cfg["practical_effect"] or high < -cfg["practical_effect"]
    return {"configuration": cfg, "conditions": conditions, "tatar_depth": depth, "test_examples": len(truth)}


def export(summary, out):
    ru, tt = LANGUAGES
    with (out / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("condition", "seeds", "tt_macro_f1", "tt_accuracy", "ru_macro_f1", "ru_accuracy",
                         "tt_delta_f1", "ru_delta_f1", "wiki_nll", "trainable_parameters",
                         "tokens", "training_sec", "peak_memory_bytes"))
        for name, row in summary["conditions"].items():
            writer.writerow([name, row["n_seeds"], row[f"{tt}_macro_f1"], row[f"{tt}_accuracy"],
                             row[f"{ru}_macro_f1"], row[f"{ru}_accuracy"], row[f"{tt}_delta_f1"],
                             row[f"{ru}_delta_f1"], row["wiki_test_nll"], row["trainable_parameters"],
                             row["tokens"], row["mean_training_sec"], row["peak_memory_bytes"]])
    fig, ax = plt.subplots(figsize=(7.0, 4.4), dpi=200, layout="constrained")
    ax.axhline(0, color="#aaa", linewidth=0.8)
    ax.axvline(0, color="#aaa", linewidth=0.8)
    ax.axhline(-100 * summary["configuration"]["ru_margin"], color="#b34d5e", linestyle="--", linewidth=0.9,
               label="Порог падения на русском")
    for name, caption, color in (
        ("source", "Исходное состояние", "#444"), ("lower", "Нижние блоки", "#22577a"),
        ("upper", "Верхние блоки", "#d57725"), ("all", "Все блоки", "#38856b"),
    ):
        r = summary["conditions"][name]
        x, y = 100 * r[f"{tt}_delta_f1"], 100 * r[f"{ru}_delta_f1"]
        left, right = (100 * point for point in r[f"{tt}_delta_f1_interval95"])
        down, up = (100 * point for point in r[f"{ru}_delta_f1_interval95"])
        ax.errorbar(x, y, xerr=[[max(0, x - left)], [max(0, right - x)]],
                    yerr=[[max(0, y - down)], [max(0, up - y)]],
                    fmt="o", color=color, capsize=3, label=caption)
    ax.set(xlabel="Изменение macro-F1 на татарском, п.п.", ylabel="Изменение macro-F1 на русском, п.п.")
    ax.grid(alpha=0.18)
    ax.legend()
    fig.savefig(out / "ru-tatar-effect.png")
    plt.close(fig)
    write_json(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    config, release = release_matrix(args.root)
    output = args.root / "evaluation"
    output.mkdir(exist_ok=True)
    if (output / "summary.json").exists():
        raise FileExistsError("A final evaluation already exists")
    configure()
    predictions = evaluate_models(args.root, test_data(args.root), release, output)
    summary = summarize(config, predictions)
    export(summary, output)
    print(json.dumps(summary["tatar_depth"], ensure_ascii=False), flush=True)
