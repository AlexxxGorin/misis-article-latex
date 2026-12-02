"""Download the three pinned Hugging Face sources and the public FLORES archive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve

from huggingface_hub import snapshot_download

from prepare import FLORES_URL, MODEL_REVISION, SIB_REVISION, WIKI_REVISION


def download(root):
    sources = root / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    requests = (
        ("Qwen/Qwen3-0.6B-Base", MODEL_REVISION, "model", ["*.json", "merges.txt", "model.safetensors"], "model"),
        ("Davlan/sib200", SIB_REVISION, "dataset", ["data/rus_Cyrl/*.tsv", "data/tat_Cyrl/*.tsv"], "sib"),
        ("wikimedia/wikipedia", WIKI_REVISION, "dataset", ["20231101.tt/*.parquet"], "wiki"),
    )

    def fetch(item):
        repository, revision, repo_type, patterns, directory = item
        return snapshot_download(repository, revision=revision, repo_type=repo_type, allow_patterns=patterns,
                                 local_dir=sources / directory, max_workers=4)

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(fetch, entry) for entry in requests]
        path = sources / "flores200.tar.gz"
        if not path.exists():
            temporary = path.with_suffix(".part")
            urlretrieve(FLORES_URL, temporary)
            temporary.replace(path)
        for job in futures:
            print(job.result(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    download(parser.parse_args().root)
