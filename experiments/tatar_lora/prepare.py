"""Prepare fixed SIB-200 classifications and an audited Tatar Wikipedia corpus."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import tarfile
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from rapidfuzz import fuzz
from tokenizers import Tokenizer


MODEL_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
SIB_REVISION = "38977a667f6fc264d5c26ec57a01e16db040b358"
WIKI_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
LANGUAGES = ("rus_Cyrl", "tat_Cyrl")
SPLITS = {"train": 701, "dev": 99, "test": 204}
TOPICS = {
    "entertainment": "развлечения",
    "geography": "география",
    "health": "здоровье",
    "politics": "политика",
    "science/technology": "наука и технологии",
    "sports": "спорт",
    "travel": "путешествия",
}
CLASSES = tuple(TOPICS)
CODES = tuple("ABCDEFG")
PREFIX = (
    "Определи тему текста. Выбери одну букву.\n"
    + "\n".join(f"{code} — {topic}" for code, topic in zip(CODES, TOPICS.values()))
    + "\nТекст: "
)
SUFFIX = "\nОтвет:"
SEQ_LEN = 256
CROSS_SENTENCE = re.compile(r"(?<=[.!?…])\s+|[\r\n]+")
WORD = re.compile(r"[^\W_]+")
CYRILLIC = re.compile(r"[\u0400-\u052f]")
TATAR = re.compile("[әөүҗңһ]")
FLORES_FILE = re.compile(r"/(dev|devtest)/([\w]+)\.(dev|devtest)$")


def normalize(text):
    return " ".join(WORD.findall(unicodedata.normalize("NFKC", text).casefold()))


def pinned_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def load_sib(root, language, split, labelled=False):
    path = root / "sources" / "sib" / "data" / language / f"{split}.tsv"
    with path.open(encoding="utf-8", newline="") as f:
        raw = list(csv.DictReader(f, delimiter="\t"))
    rows = [
        {"id": int(row["index_id"]), "text": row["text"]}
        | ({"label": CLASSES.index(row["category"])} if labelled else {})
        for row in raw
    ]
    rows.sort(key=lambda row: row["id"])
    if len(rows) != SPLITS[split] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Unexpected SIB-200 split {language}/{split}")
    return rows


def classification_inputs(tokenizer, rows):
    prompts = [PREFIX + row["text"].strip() + SUFFIX for row in rows]
    encodings = [enc.ids for enc in tokenizer.encode_batch(prompts, add_special_tokens=False)]
    candidate_ids = None
    for code in CODES:
        suffixes = tokenizer.encode_batch([prompt + " " + code for prompt in prompts], add_special_tokens=False)
        tokens = {tuple(enc.ids[len(base):]) for enc, base in zip(suffixes, encodings) if enc.ids[:len(base)] == base}
        if len(tokens) != 1 or len(next(iter(tokens))) != 1 or any(
            enc.ids[:len(base)] != base or len(enc.ids) != len(base) + 1
            for enc, base in zip(suffixes, encodings)
        ):
            raise ValueError(f"Label {code} is not a unique single continuation token")
        if candidate_ids is None:
            candidate_ids = []
        candidate_ids.append(next(iter(tokens))[0])
    if len(set(candidate_ids)) != len(CODES):
        raise ValueError("Classification codes must map to distinct tokens")
    width = max(len(ids) for ids in encodings)
    x = np.zeros((len(rows), width), dtype=np.int32)
    pos = np.array([len(ids) - 1 for ids in encodings], dtype=np.int32)
    for index, ids in enumerate(encodings):
        x[index, :len(ids)] = ids
    result = {
        "input": x, "position": pos, "candidate_ids": np.array(candidate_ids, dtype=np.int32),
        "ids": np.array([row["id"] for row in rows], dtype=np.int32),
    }
    if "label" in rows[0]:
        result["label"] = np.array([row["label"] for row in rows], dtype=np.int32)
    return result


def load_exclusions(root, sib_rows):
    same_script_refs = {normalize(row["text"]) for rows in sib_rows.values() for row in rows}
    exact = set(same_script_refs)
    languages = set()
    count = 0
    with tarfile.open(root / "sources" / "flores200.tar.gz", "r:gz") as archive:
        for member in archive:
            match = FLORES_FILE.search(member.name)
            if not member.isfile() or not match or match.group(1) != match.group(3):
                continue
            language = match.group(2)
            languages.add(language)
            handle = archive.extractfile(member)
            assert handle is not None
            values = {normalize(line) for line in handle.read().decode("utf-8").splitlines() if line.strip()}
            count += len(values)
            exact.update(values)
            if language in (*LANGUAGES, "eng_Latn"):
                same_script_refs.update(values)
    if not set(LANGUAGES).issubset(languages) or len(languages) < 190:
        raise ValueError("Incomplete FLORES-200 archive")
    anchors = defaultdict(list)
    for text in sorted(same_script_refs):
        words = text.split()
        if len(words) >= 5:
            for a, b, c in set(zip(words, words[1:], words[2:])):
                anchors[(a, b, c)].append(text)
    return exact, anchors, count, sorted(languages)


def overlap_reason(body, exact, anchors):
    for segment in CROSS_SENTENCE.split(body):
        candidate = normalize(segment)
        if candidate in exact:
            return "reference_exact"
        words = candidate.split()
        if len(words) < 5:
            continue
        refs = set()
        for trigram in zip(words, words[1:], words[2:]):
            refs.update(anchors.get(trigram, ()))
        for reference in refs:
            if abs(len(reference) - len(candidate)) <= 0.2 * max(len(reference), len(candidate)):
                if fuzz.ratio(reference, candidate, score_cutoff=90) >= 90:
                    return "reference_near"
    return None


def prepare(root):
    raw = root / "sources"
    output = root / "prepared"
    output.mkdir(parents=True, exist_ok=True)
    model_dir = raw / "model"
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    all_rows = {(lang, split): load_sib(root, lang, split) for lang in LANGUAGES for split in SPLITS}
    ids_by_split = {}
    for split in SPLITS:
        paired = [[row["id"] for row in all_rows[(lang, split)]] for lang in LANGUAGES]
        if paired[0] != paired[1]:
            raise ValueError(f"Mismatched SIB IDs in {split}")
        ids_by_split[split] = paired[0]
    if len(set().union(*ids_by_split.values())) != sum(SPLITS.values()):
        raise ValueError("SIB index_id overlaps across splits")

    lengths = {}
    candidate_ids = None
    for (language, split), rows in all_rows.items():
        lengths[f"{language}/{split}"] = np.percentile(
            [len(x.ids) for x in tokenizer.encode_batch([r["text"] for r in rows], add_special_tokens=False)],
            [0, 50, 95, 100],
        ).tolist()
        if language == "rus_Cyrl" and split in ("train", "dev"):
            labelled = load_sib(root, language, split, labelled=True)
            inputs = classification_inputs(tokenizer, labelled)
        else:
            inputs = classification_inputs(tokenizer, rows)
        current = inputs["candidate_ids"].tolist()
        if candidate_ids is None:
            candidate_ids = current
        if current != candidate_ids:
            raise ValueError("Candidate token IDs differ across splits")
        np.savez_compressed(output / f"sib-{language}-{split}.npz", **inputs)

    exact, anchors, flores_count, flores_languages = load_exclusions(root, all_rows)
    config = json.loads((model_dir / "config.json").read_text())
    eos = config["eos_token_id"]
    targets = {"train": 2_200_000, "validation": 65_537, "test": 65_537}
    split_docs = defaultdict(list)
    accepted_docs = Counter()
    accepted_chars = Counter()
    rejected = Counter()
    seen = set()
    group_first = {}
    buffered = defaultdict(list)
    token_count = Counter()
    shards = sorted((raw / "wiki" / "20231101.tt").glob("*.parquet"))
    if len(shards) != 2:
        raise ValueError("Expected both Tatar Wikipedia shards")

    def flush(split):
        articles = buffered[split]
        if not articles:
            return
        encodings = tokenizer.encode_batch([text for _, text in articles], add_special_tokens=False)
        for (doc_id, _), enc in zip(articles, encodings):
            token_count[split] += len(enc.ids) + 1
            if len(split_docs[split]) < targets[split]:
                split_docs[split].extend(enc.ids)
                split_docs[split].append(eos)
                selected[split].append(doc_id)
        articles.clear()

    selected = defaultdict(list)
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=512, columns=["id", "text"]):
            for row in batch.to_pylist():
                body = row["text"].strip()
                if len(body) < 240:
                    rejected["short"] += 1
                    continue
                normalized = normalize(body)
                cyrillic = len(CYRILLIC.findall(normalized))
                letters = sum(ch.isalpha() for ch in normalized)
                if cyrillic < 0.75 * letters or not TATAR.search(normalized):
                    rejected["script_filter"] += 1
                    continue
                key = hashlib.blake2b(normalized.encode(), digest_size=16).digest()
                if key in seen:
                    rejected["duplicate_exact"] += 1
                    continue
                seen.add(key)
                excluded = overlap_reason(body, exact, anchors)
                if excluded:
                    rejected[excluded] += 1
                    continue
                prefix = " ".join(normalized.split(" ", 24)[:24])
                group = hashlib.blake2b(prefix.encode(), digest_size=16).digest()
                fraction = int.from_bytes(group[:8], "big") % 100
                split = "train" if fraction < 94 else "validation" if fraction < 97 else "test"
                earlier = group_first.get(group)
                if earlier is not None and fuzz.ratio(earlier, normalized, score_cutoff=92) >= 92:
                    rejected["duplicate_same_prefix_near"] += 1
                    continue
                group_first.setdefault(group, normalized)
                accepted_docs[split] += 1
                accepted_chars[split] += len(body)
                buffered[split].append((str(row["id"]), body))
                if len(buffered[split]) >= 128:
                    flush(split)
        print(f"{shard.name}: kept={sum(accepted_docs.values())}, excluded={sum(rejected.values())}", flush=True)

    for split in targets:
        flush(split)
        stream = np.array(split_docs[split][:targets[split]], dtype=np.int32)
        if len(stream) < targets[split]:
            raise ValueError(f"Not enough clean tokens in {split}: {len(stream)}")
        view = np.lib.stride_tricks.sliding_window_view(stream, SEQ_LEN + 1)[::SEQ_LEN]
        np.save(output / f"wiki-{split}.npy", np.ascontiguousarray(view))
    manifest = {
        "revisions": {"model": MODEL_REVISION, "sib200": SIB_REVISION, "wikipedia": WIKI_REVISION},
        "datasets": {"sib200": "Davlan/sib200", "wikipedia": "wikimedia/wikipedia/20231101.tt",
                     "flores200": FLORES_URL},
        "licenses": {"model": "Apache-2.0", "sib200": "CC-BY-SA-4.0",
                     "wikipedia": ["CC-BY-SA-3.0", "GFDL"], "flores200": "CC-BY-SA-4.0"},
        "source_hashes": {
            str(path.relative_to(raw)): pinned_sha(path)
            for path in [
                raw / "flores200.tar.gz", model_dir / "model.safetensors", model_dir / "tokenizer.json",
                *shards, *sorted((raw / "sib" / "data").glob("*/*.tsv")),
            ]
        },
        "sib_ids": ids_by_split,
        "sib_token_length_percentiles": lengths,
        "splits_pairwise_disjoint": True,
        "candidate_ids": candidate_ids,
        "label_codes": dict(zip(CLASSES, CODES)),
        "prompt_prefix": PREFIX,
        "prompt_suffix": SUFFIX,
        "training_labels_materialized": ["rus_Cyrl/train", "rus_Cyrl/dev"],
        "wiki_rejections": dict(rejected),
        "wiki_accepted_docs": dict(accepted_docs),
        "wiki_accepted_chars": dict(accepted_chars),
        "wiki_audited_tokens": dict(token_count),
        "wiki_prepared_supervised_tokens": {split: int(np.load(output / f"wiki-{split}.npy", mmap_mode="r").shape[0]) * SEQ_LEN
                                            for split in targets},
        "wiki_selected_doc_ids": dict(selected),
        "wiki_overlap_method": {
            "exact_reference": "normalized full sentences in all archive languages plus SIB-200 rus/tat",
            "near_reference": "same sentence trigram, RapidFuzz ratio >=90, length gap <=20%, rus/tat/eng",
            "near_document": "same normalized 24-word prefix, RapidFuzz ratio >=92 against first accepted document",
            "group_split": "Blake2b hash of normalized 24-word prefix, 94/3/3",
            "limitations": "matching past pretraining data and cross-language paraphrases is incomplete",
        },
        "flores_reference_sentences": flores_count,
        "flores_languages": flores_languages,
        "prepared_hashes": {path.name: pinned_sha(path) for path in sorted(output.glob("*.npy")) + sorted(output.glob("*.npz"))},
    }
    write_json(output / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in (
        "wiki_rejections", "wiki_accepted_docs", "wiki_audited_tokens", "wiki_prepared_supervised_tokens",
        "candidate_ids", "flores_reference_sentences",
    )}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    prepare(parser.parse_args().root)
