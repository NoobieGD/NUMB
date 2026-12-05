"""Package a reviewed checkpoint for the starter slot used by the updater."""

import argparse
import base64
from collections import Counter
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from notai.config import NEURAL_STARTER_ID, STARTER_BUNDLE, model_name
from notai.conversation import prompt_keywords
from notai.corpus import scan
from notai.fluency import calibrated_guard
from notai.lexical import build_index
from notai.workshop import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=STARTER_BUNDLE)
    args = parser.parse_args()
    weights = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    manifest = json.loads(args.checkpoint.with_name("model.json").read_text(encoding="utf-8"))
    corpus = scan("starter", "")
    args.output.mkdir(parents=True, exist_ok=True)
    index = args.output / "corpus.building"
    index.unlink(missing_ok=True)
    build_index(index, corpus, 0, 1, lambda: False, lambda **_: None)
    index.replace(args.output / "corpus.sqlite3")
    saved = {name: weights[name] for name in ("format", "size", "merges", "model", "lexicon", "epoch")}
    if "network" in weights:
        saved["network"] = weights["network"]
    saved["instruction_revision"] = 111
    counts = Counter(word for p in corpus.passages if p.source.endswith(("/05-practical-chat.txt", "/06-everyday-objects.txt"))
                     for word in set(prompt_keywords(p.question)))
    saved["topic_priority"] = {word: 1 / count ** .5 for word, count in counts.items()}
    human = [p for p in corpus.passages if "/dolly-" in p.source]
    random.Random(11119).shuffle(human)
    clean = [p.text for p in human[120:]]
    clean.extend(p.text for p in corpus.passages if "/dolly-" not in p.source)
    guard = calibrated_guard(clean, (p.text for p in human[:120]))
    saved["fluency_guard"] = {**guard, "table": base64.b64encode(guard["table"]).decode("ascii")}
    staging = args.output / "latest.building"
    torch.save(saved, staging)
    staging.replace(args.output / "latest.pt")
    manifest.update(id=NEURAL_STARTER_ID, model=model_name(weights["size"]), instruction_revision=111,
                    inference_only=True, bundled_epoch=weights["epoch"], corpus=corpus.summary())
    manifest.pop("best_epoch", None)
    manifest.pop("best_val_loss", None)
    write_json(args.output / "model.json", manifest)
    print(f"Packaged {manifest['model']} from epoch {weights['epoch']}.")


if __name__ == "__main__":
    main()
