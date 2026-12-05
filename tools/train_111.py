"""Train the native Starter across the bundled corpus."""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from notai import VERSION
from notai.config import NEURAL_STARTER_ID, model_name
from notai.corpus import scan
from notai.neural import Example, fit
from notai.workshop import training_options, write_json
from train_starter import concise_rows, prompt_practice


def datum(passage):
    question, separator, notes = passage.question.partition("\n\n")
    if not separator:
        notes = ""
    return Example(question, passage.text, notes, passage.system or "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--focus", action="store_true")
    parser.add_argument("--architecture", choices=["transformer", "gru"], default="transformer")
    parser.add_argument("--seed-embeddings", action="store_true", help="reuse the vocabulary and word embeddings only")
    args = parser.parse_args()
    corpus = scan("starter", "")
    human = [p for p in corpus.passages if "/dolly-" in p.source]
    original = [p for p in corpus.passages if "/dolly-" not in p.source]
    random.Random(11119).shuffle(human)
    practical = [p for p in original if p.source.endswith(("05-practical-chat.txt", "06-everyday-objects.txt"))]
    concise = list(concise_rows(practical))
    examples = [datum(p) for p in human[120:] + original if p.question]
    direct = list(prompt_practice(72331, 448))
    heldout = [datum(p) for p in human[:120]] + list(prompt_practice(72822, 126))
    rows = (examples[::24] + concise * 2 + direct if args.focus else examples + concise + direct)
    name = f"NUMB {VERSION} Starter"
    options = training_options({"engine": "transformer", "size": "Small", "name": name,
        "device": "cpu", "workers": args.workers, "epochs": args.epochs, "batch": 24, "seed": 11001,
        "lr": (.0016 if args.seed_embeddings else .0012) if args.architecture == "gru" else
              (.00065 if not args.focus else .0008), "validation": 0})
    options["network"] = {"architecture": args.architecture}
    counts = sum(p.stat().st_size for p in (ROOT / "presets/starter").iterdir() if p.is_file())
    base = hashlib.sha256(args.base.read_bytes()).hexdigest()
    digest = hashlib.sha256(repr(rows).encode()).hexdigest()
    report_data = {"source_bytes": counts, "supervised_rows": len(rows), "heldout_rows": len(heldout),
                   "base_sha256": base, "focused_phase": args.focus, "architecture": args.architecture,
                   "seed_embeddings_only": args.seed_embeddings}
    args.out.mkdir(parents=True, exist_ok=True)
    record = {"id": NEURAL_STARTER_ID, "name": name, "model": model_name("Small"),
        "options": options, "size": "Small", "engine": "transformer", "architecture": args.architecture,
        "corpus": corpus.summary(), "metrics": [], "created": time.time(), "training_recipe": report_data}

    def report(message=None, metric=None, **fields):
        for key in ("params", "vocab", "device_used", "best_epoch", "best_val_loss", "network"):
            if key in fields:
                record[key] = fields[key]
        if metric is not None:
            record["metrics"].append(metric)
            record["updated"] = time.time()
            write_json(args.out / "model.json", record)
            print(metric, flush=True)
        elif fields.get("done") == 0:
            print(message, flush=True)
        elif fields.get("done", 0) % 70 == 0 and fields.get("done"):
            print(message, flush=True)

    print(json.dumps(report_data), flush=True)
    fit(args.out / "latest.pt", rows, heldout, options, report, lambda: False, lambda *_: None,
        digest, warm=None if args.seed_embeddings else args.base,
        word_seed=args.base if args.seed_embeddings else None)


if __name__ == "__main__":
    main()
