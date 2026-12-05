"""Package a reviewed checkpoint for the starter slot used by the updater."""

import argparse
from collections import Counter
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from notai.config import NEURAL_STARTER_ID, STARTER_BUNDLE, model_name
from notai.conversation import prompt_keywords
from notai.corpus import scan
from notai.lexical import build_index
from notai.workshop import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    weights = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    manifest = json.loads(args.checkpoint.with_name("model.json").read_text(encoding="utf-8"))
    corpus = scan("starter", "")
    STARTER_BUNDLE.mkdir(parents=True, exist_ok=True)
    index = STARTER_BUNDLE / "corpus.building"
    index.unlink(missing_ok=True)
    build_index(index, corpus, 0, 1, lambda: False, lambda **_: None)
    index.replace(STARTER_BUNDLE / "corpus.sqlite3")
    saved = {name: weights[name] for name in ("format", "size", "merges", "model", "lexicon", "epoch")}
    saved["instruction_revision"] = 11
    counts = Counter(word for p in corpus.passages if p.source.endswith("/05-practical-chat.txt")
                     for word in set(prompt_keywords(p.question)))
    saved["topic_priority"] = {word: 1 / count ** .5 for word, count in counts.items()}
    staging = STARTER_BUNDLE / "latest.building"
    torch.save(saved, staging)
    staging.replace(STARTER_BUNDLE / "latest.pt")
    manifest.update(id=NEURAL_STARTER_ID, model=model_name(weights["size"]), instruction_revision=11,
                    inference_only=True, bundled_epoch=weights["epoch"], corpus=corpus.summary())
    manifest.pop("best_epoch", None)
    manifest.pop("best_val_loss", None)
    write_json(STARTER_BUNDLE / "model.json", manifest)
    print(f"Packaged {manifest['model']} from epoch {weights['epoch']}.")


if __name__ == "__main__":
    main()
