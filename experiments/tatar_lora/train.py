"""Train the shared Russian checkpoint, then matched Tatar LoRA runs using MLX."""

import argparse
from dataclasses import dataclass
from functools import partial
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm import load
from mlx_lm.tuner.lora import LoRALinear
import numpy as np

from prepare import CLASSES, SEQ_LEN, pinned_sha, write_json


@dataclass(frozen=True)
class Adapter:
    layers: tuple
    rank: int
    scale: float = 2.0


ADAPTERS = {
    "source": Adapter(tuple(range(28)), 16),
    "lower": Adapter(tuple(range(7)), 8),
    "upper": Adapter(tuple(range(21, 28)), 8),
    "all": Adapter(tuple(range(28)), 2),
}
TARGETS = ("q_proj", "v_proj")
PAIR_SEEDS = (42, 43, 44)


def load_base(root):
    model, _ = load(root / "sources" / "model")
    if len(model.model.layers) != 28 or not model.args.tie_word_embeddings:
        raise ValueError("Unexpected Qwen architecture")
    return model


def install_adapter(model, spec):
    model.freeze()
    for index in spec.layers:
        attn = model.model.layers[index].self_attn
        for key in TARGETS:
            setattr(attn, key, LoRALinear.from_base(getattr(attn, key), r=spec.rank, scale=spec.scale, dropout=0.0))
    trainable = dict(tree_flatten(model.trainable_parameters()))
    expected_keys = {
        f"model.layers.{layer}.self_attn.{key}.lora_{factor}"
        for layer in spec.layers for key in TARGETS for factor in ("a", "b")
    }
    if set(trainable) != expected_keys:
        raise ValueError(f"Unexpected trainable weights: {set(trainable) ^ expected_keys}")
    size = sum(array.size for array in trainable.values())
    expected = 5120 * len(spec.layers) * spec.rank
    if size != expected:
        raise ValueError(f"LoRA parameter mismatch: {size} != {expected}")
    return size


def fuse_adapter(model, spec):
    for index in spec.layers:
        attention = model.model.layers[index].self_attn
        for key in TARGETS:
            setattr(attention, key, getattr(attention, key).fuse())
    model.freeze()
    model.eval()
    mx.eval(model.parameters())
    return model


def apply_weights(model, path):
    weights = mx.load(str(path))
    expected = dict(tree_flatten(model.trainable_parameters()))
    if weights.keys() != expected.keys():
        raise ValueError(f"Mismatched adapter weight names in {path}")
    if any(expected[name].shape != weight.shape for name, weight in weights.items()):
        raise ValueError(f"Mismatched adapter shapes in {path}")
    model.update(tree_unflatten(list(weights.items())))
    mx.eval(model.parameters())


def load_source(root):
    model = load_base(root)
    install_adapter(model, ADAPTERS["source"])
    apply_weights(model, root / "source" / "adapter.safetensors")
    return fuse_adapter(model, ADAPTERS["source"])


def load_prepared(root, language, split):
    with np.load(root / "prepared" / f"sib-{language}-{split}.npz") as f:
        return {key: f[key] for key in f.files}


def scores_metrics(truth, guess):
    matrix = np.bincount(
        truth * len(CLASSES) + guess, minlength=len(CLASSES) ** 2
    ).reshape(len(CLASSES), len(CLASSES))
    denominator = matrix.sum(0) + matrix.sum(1)
    f1 = np.divide(2 * matrix.diagonal(), denominator, out=np.zeros(len(CLASSES)), where=denominator != 0)
    return {"macro_f1": float(f1.mean()), "accuracy": float(np.mean(truth == guess)),
            "class_f1": dict(zip(CLASSES, f1.tolist()))}


def class_logits(model, x, position, candidates):
    h = model.model(x)
    final = h[mx.arange(h.shape[0]), position, :]
    weights = model.model.embed_tokens.weight[candidates]
    return final @ weights.T


def classify(model, data, batch_size=16):
    model.eval()
    candidates = mx.array(data["candidate_ids"])
    predictions = []
    for start in range(0, len(data["input"]), batch_size):
        stop = start + batch_size
        x = mx.array(data["input"][start:stop])
        position = mx.array(data["position"][start:stop])
        scores = class_logits(model, x, position, candidates).astype(mx.float32)
        predicted = mx.argmax(scores, axis=-1)
        mx.eval(predicted)
        predictions.extend(predicted.tolist())
    return np.array(predictions, dtype=np.int32)


def class_metrics(model, data):
    return scores_metrics(data["label"], classify(model, data))


def save_checkpoint(path, model, optimizer=None):
    tmp = path.with_name(".tmp-" + path.name)
    weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(tmp), weights)
    tmp.replace(path)
    if optimizer is not None:
        state_path = path.with_name("optimizer-" + path.name)
        tmp_state = state_path.with_name(".tmp-" + state_path.name)
        mx.save_safetensors(str(tmp_state), dict(tree_flatten(optimizer.state)))
        tmp_state.replace(state_path)


def emit(logfile, row):
    line = json.dumps(row, ensure_ascii=False)
    with logfile.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def configure():
    if not mx.metal.is_available():
        raise RuntimeError("A Metal GPU is required for this local experiment")
    mx.set_default_device(mx.gpu)
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(2 * 1024 ** 3)


def train_source(root, epochs=16, batch_size=16, learning_rate=0.0003):
    out = root / "source"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite {out / 'summary.json'}")
    mx.random.seed(42)
    random = np.random.default_rng(42)
    model = load_base(root)
    count = install_adapter(model, ADAPTERS["source"])
    training = load_prepared(root, "rus_Cyrl", "train")
    validation = load_prepared(root, "rus_Cyrl", "dev")
    majority = np.bincount(training["label"], minlength=len(CLASSES)).argmax()
    majority_score = scores_metrics(validation["label"], np.full(len(validation["label"]), majority))
    candidates = mx.array(training["candidate_ids"])
    optimizer = optim.AdamW(learning_rate=learning_rate, weight_decay=0.0)
    optimizer.init(model.trainable_parameters())

    def loss_fn(m, x, position, labels):
        scores = class_logits(m, x, position, candidates).astype(mx.float32)
        return nn.losses.cross_entropy(scores, labels, reduction="mean")

    grad_fn = nn.value_and_grad(model, loss_fn)
    state = [model.state, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, position, labels):
        loss, gradients = grad_fn(model, x, position, labels)
        optimizer.update(model, gradients)
        return loss

    best = None
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        shuffle = random.permutation(len(training["input"]))
        weighted_loss = 0.0
        for start in range(0, len(shuffle), batch_size):
            batch = shuffle[start:start + batch_size]
            loss = step(*(mx.array(training[key][batch]) for key in ("input", "position", "label")))
            mx.eval(loss, *state)
            weighted_loss += float(loss) * len(batch)
        result = class_metrics(model, validation)
        row = {"epoch": epoch, "loss": weighted_loss / len(shuffle), "ru_dev": result,
               "elapsed_sec": perf_counter() - started}
        emit(out / "epochs.jsonl", row)
        if best is None or result["macro_f1"] > best["ru_dev"]["macro_f1"]:
            save_checkpoint(out / "adapter.safetensors", model)
            best = row

    apply_weights(model, out / "adapter.safetensors")
    unmerged_predictions = classify(model, validation)
    fuse_adapter(model, ADAPTERS["source"])
    merged_predictions = classify(model, validation)
    metrics = scores_metrics(validation["label"], merged_predictions)
    if metrics["macro_f1"] < 0.50 or metrics["macro_f1"] <= majority_score["macro_f1"]:
        raise RuntimeError(f"Russian baseline gate failed: {metrics['macro_f1']:.3f}")
    summary = {
        "mode": "source", "seed": 42, "epochs": epochs, "trainable_parameters": count,
        "source_adapter_sha256": pinned_sha(out / "adapter.safetensors"),
        "learning_rate": learning_rate, "batch_size": batch_size, "validation_majority": majority_score,
        "best_unmerged": best, "ru_dev": metrics, "predictions_before_merge": unmerged_predictions.tolist(),
        "predictions_after_merge": merged_predictions.tolist(),
        "elapsed_sec": perf_counter() - started, "peak_memory_bytes": mx.get_peak_memory(),
        "mlx_version": mx.__version__, "machine": platform.machine(),
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary | {"predictions_after_merge": [], "predictions_before_merge": []}, ensure_ascii=False), flush=True)


def wiki_loss(model, sequence_rows, batch_size=2):
    model.eval()
    total = 0.0
    for index in range(0, len(sequence_rows), batch_size):
        x = mx.array(sequence_rows[index:index + batch_size])
        logits = model(x[:, :-1])
        loss = nn.losses.cross_entropy(logits.astype(mx.float32), x[:, 1:], reduction="sum")
        mx.eval(loss)
        total += float(loss)
        del logits
    return total / (len(sequence_rows) * SEQ_LEN)


def adapt(root, arm, seed, steps, lr, path, micro_batch=2, grad_accum=4, evaluation_rows=128, checkpoint_every=64):
    path.mkdir(parents=True, exist_ok=True)
    if (path / "summary.json").exists():
        raise FileExistsError(f"Already completed: {path}")
    mx.random.seed(seed)
    model = load_source(root)
    ru_dev = load_prepared(root, "rus_Cyrl", "dev")
    source = json.loads((root / "source" / "summary.json").read_text())
    if not np.array_equal(classify(model, ru_dev), np.array(source["predictions_after_merge"])):
        raise RuntimeError("Russian source checkpoint does not reproduce")
    count = install_adapter(model, ADAPTERS[arm])
    if count != 286_720:
        raise ValueError("Unequal LoRA parameter count")
    data = np.load(root / "prepared" / "wiki-train.npy", mmap_mode="r")
    valid = np.load(root / "prepared" / "wiki-validation.npy", mmap_mode="r")
    batch = micro_batch * grad_accum
    sample_count = steps * batch
    if sample_count > len(data):
        raise ValueError(f"Expected {sample_count} prepacked sequences, have {len(data)}")
    order = np.random.default_rng(seed).permutation(len(data))[:sample_count].reshape(steps, batch)
    configuration = {
        "arm": arm, "layers": list(ADAPTERS[arm].layers), "rank": ADAPTERS[arm].rank,
        "scale": ADAPTERS[arm].scale, "dropout": 0.0, "targets": list(TARGETS), "seed": seed,
        "steps": steps, "micro_batch": micro_batch, "grad_accum": grad_accum,
        "seq_len": SEQ_LEN, "tokens": sample_count * SEQ_LEN, "learning_rate": lr,
        "trainable_parameters": count, "source_sha256": source["source_adapter_sha256"],
        "batch_order_sha256": hashlib.sha256(order.tobytes()).hexdigest(),
        "prepared_manifest_sha256": pinned_sha(root / "prepared" / "manifest.json"),
        "eval_sequences": min(len(valid), evaluation_rows),
    }
    config_file = path / "configuration.json"
    if config_file.exists() and json.loads(config_file.read_text()) != configuration:
        raise RuntimeError("Cannot resume a run with different settings")
    write_json(config_file, configuration)
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.0)
    optimizer.init(model.trainable_parameters())
    resume_marker = path / "progress.json"
    start_step = 0
    prior_sec = 0.0
    if resume_marker.exists():
        progress = json.loads(resume_marker.read_text())
        start_step = progress["step"]
        prior_sec = progress["elapsed_sec"]
        filename = f"step-{start_step:04d}.safetensors"
        apply_weights(model, path / filename)
        optimizer.state = tree_unflatten(list(mx.load(str(path / ("optimizer-" + filename))).items()))

    def loss_fn(m, sample):
        logits = m(sample[:, :-1])
        return nn.losses.cross_entropy(logits.astype(mx.float32), sample[:, 1:], reduction="mean")

    grad_fn = nn.value_and_grad(model, loss_fn)
    state = [model.state, optimizer.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, running, update):
        loss, gradients = grad_fn(model, x)
        if running is not None:
            gradients = tree_map(lambda left, right: left + right, running, gradients)
        if update:
            optimizer.update(model, tree_map(lambda value: value / grad_accum, gradients))
            gradients = None
        return loss, gradients

    model.train()
    mx.reset_peak_memory()
    started = perf_counter()
    window_start = started
    losses = []
    progress_every = min(16, steps)
    for step_idx in range(start_step, steps):
        gradients = None
        train_loss = 0.0
        for start in range(0, batch, micro_batch):
            x = mx.array(data[order[step_idx, start:start + micro_batch]])
            loss, gradients = step(x, gradients, start + micro_batch == batch)
            mx.eval(loss, gradients, *state)
            train_loss += float(loss)
        losses.append(train_loss / grad_accum)
        current = step_idx + 1
        if current % progress_every == 0 or current == steps:
            elapsed = perf_counter() - window_start
            emit(path / "training.jsonl", {
                "step": current, "loss": float(np.mean(losses)),
                "tokens_per_second": len(losses) * batch * SEQ_LEN / elapsed,
                "peak_memory_bytes": mx.get_peak_memory(),
            })
            losses.clear()
            window_start = perf_counter()
        if current % checkpoint_every == 0 or current == steps:
            filename = f"step-{current:04d}.safetensors"
            save_checkpoint(path / filename, model, optimizer)
            write_json(resume_marker, {"step": current, "elapsed_sec": prior_sec + perf_counter() - started})
    training_sec = prior_sec + perf_counter() - started
    peak = mx.get_peak_memory()
    save_checkpoint(path / "adapter.safetensors", model)
    validation_metrics = class_metrics(model, ru_dev)
    validation_nll = wiki_loss(model, valid[:evaluation_rows], micro_batch)
    summary = configuration | {
        "ru_dev": validation_metrics,
        "wiki_val_nll": validation_nll,
        "training_sec": training_sec,
        "tokens_per_second": (sample_count * SEQ_LEN) / max(training_sec, 1e-6),
        "peak_memory_bytes": peak,
        "adapter_sha256": pinned_sha(path / "adapter.safetensors"),
    }
    write_json(path / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    first = sub.add_parser("source")
    first.add_argument("--epochs", type=int, default=16)
    first.add_argument("--batch-size", type=int, default=16)
    first.add_argument("--source-lr", type=float, default=0.0003)
    second = sub.add_parser("adapt")
    second.add_argument("--arm", choices=("lower", "upper", "all"), required=True)
    second.add_argument("--seed", type=int, required=True)
    second.add_argument("--steps", type=int, required=True)
    second.add_argument("--lr", type=float, required=True)
    second.add_argument("--out", type=Path, required=True)
    second.add_argument("--micro-batch", type=int, default=2)
    second.add_argument("--grad-accum", type=int, default=4)
    second.add_argument("--eval-rows", type=int, default=128)
    args = parser.parse_args()
    configure()
    if args.command == "source":
        train_source(args.root, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.source_lr)
    else:
        adapt(args.root, args.arm, args.seed, args.steps, args.lr, args.out,
              micro_batch=args.micro_batch, grad_accum=args.grad_accum, evaluation_rows=args.eval_rows)
