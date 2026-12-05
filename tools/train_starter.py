"""Reproduce the native NUMB Starter upgrade using only bundled training data."""

import argparse
from collections import Counter
import hashlib
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from notai.config import NEURAL_FORMAT, model_name
from notai.conversation import prompt_keywords
from notai.corpus import scan
from notai.neural import Example, examples, fit, practice_examples
from notai.workshop import training_options, write_json


def practical_rows(items):
    """Keep short social turns and varied direct instructions in the mix."""
    for passage in items:
        question, answer = passage.question, passage.text
        if not question or len(answer) > 540:
            continue
        variants = [question, *passage.aliases]
        lower = question.casefold().rstrip("?.!")
        variants.append(lower)
        rewrites = {
            "how can i ": ("what's a good way to ", "any advice on how to "),
            "how do i ": ("could you explain how to ", "any tips on how to "),
            "what should i ": ("what would you recommend i ",),
            "why does ": ("could you explain why ",),
            "write a ": ("can you draft a ", "help me write a "),
            "can you ": ("could you ",),
        }
        for prefix, substitutions in rewrites.items():
            if lower.startswith(prefix):
                variants.extend(value + lower[len(prefix):] for value in substitutions)
                break
        yield from (Example(value, answer) for value in dict.fromkeys(variants))


def concise_rows(items):
    rng = random.Random(1601)
    topics = [tuple(prompt_keywords(passage.question)) for passage in items]
    occurrences = Counter(word for topic in topics for word in set(topic))
    for passage in items:
        if not passage.question:
            continue
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", passage.text)
        answer = " ".join(sentences[:2])
        for item in practical_rows([passage]):
            yield Example(item.prompt, answer)
            if len(item.prompt) >= 20:
                lead = rng.choice(("Quick question: ", "Could you help? ", "I'm curious: ", "In simple terms, "))
                yield Example(lead + item.prompt[0].lower() + item.prompt[1:], answer)
        key = prompt_keywords(passage.question)
        if len(key) >= 2:
            # A different surface form for the same topic without learning
            # that exact spelling and punctuation are required.
            yield Example(" ".join(key), answer)
            for word in key:
                if occurrences[word] <= 2:
                    yield Example(word, answer)
                    for other in rng.sample([term for term in key if term != word], min(2, len(key) - 1)):
                        yield Example(" ".join(rng.sample([word, other], 2)), answer)


def prompt_practice(seed, count):
    rng = random.Random(seed)
    colors = ("violet", "red", "green", "blue", "black", "gold", "white", "orange", "silver", "yellow", "pink")
    places = ("shed", "museum", "lobby", "gallery", "shop", "hall", "theatre", "station", "bakery", "garage")
    names = ("Ada", "Noor", "Ira", "Nadia", "Leah", "June", "Tariq", "Kai", "Sam", "Pip", "Cleo", "Niko", "Mina")
    objects = ("folder", "pen", "scarf", "coat", "lamp", "key", "notebook", "cup", "box", "umbrella")
    for i in range(count):
        first, second = rng.sample(names, 2)
        place, other = rng.sample(places, 2)
        thing, that = rng.sample(objects, 2)
        color, shade = rng.sample(colors, 2)
        mode = i % 7
        if mode == 0:
            evidence = [f"{first} left a {color} {thing} in the {place}.",
                        f"{second} left a {shade} {that} in the {other}."]
            rng.shuffle(evidence)
            prompt = rng.choice((f"What colour was the {thing}?", f"Which color is {first}'s {thing}?",
                                 f"Tell me the color of the {thing}, in one word."))
            answer = color if "one word" in prompt else f"The {thing} was {color}."
            yield Example(prompt, answer, " ".join(evidence))
        elif mode == 1:
            evidence = [f"{first} put a {thing} inside the {place}.", f"{second} put a {that} in the {other}."]
            rng.shuffle(evidence)
            prompt = rng.choice((f"Where did {first} put the {thing}?", f"Where can I find the {thing}?",
                                 f"In which place is the {thing}?"))
            yield Example(prompt, f"The {thing} is in the {place}.", " ".join(evidence))
        elif mode == 2:
            evidence = [f"{first} brought the {thing}.", f"{second} brought the {that}."]
            rng.shuffle(evidence)
            yield Example(f"Who brought the {thing}?", f"{first} brought the {thing}.", " ".join(evidence))
        elif mode == 3:
            names_in_order = sorted((first, second))
            yield Example(rng.choice((f"Sort these names alphabetically: {second}, {first}.",
                                     f"Put these in alphabetical order: {first}, {second}.")), ", ".join(names_in_order) + ".")
        elif mode == 4:
            past = (("user", f"My cat is named {first}."), ("assistant", "I'll remember that in this chat."))
            yield Example(rng.choice(("What's my cat's name?", "What did I say my cat is called?",
                                      "Do you remember the name of my cat?")), f"Your cat's name is {first}.", history=past)
        elif mode == 5:
            status, new = rng.sample(("open", "closed", "busy", "quiet"), 2)
            yield Example(rng.choice((f"Does the note say the {place} is {status}?",
                                     f"Is the {place} {status} right now?")),
                          (f"Yes, the {place} is {status}." if i % 2 else f"No, the {place} is {new}."),
                          f"The {other} is quiet. The {place} is {status if i % 2 else new}.")
        else:
            yield Example(rng.choice((f"Reply with only the word {color}.", f"Say exactly this word: {color}.")),
                          color)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="previous NUMB weights")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lr", type=float, default=.0008)
    parser.add_argument("--focus", action="store_true", help="second stage using concise instructions and supplied facts")
    args = parser.parse_args()
    corpus = scan("starter", "")
    human = [p for p in corpus.passages if "/dolly-" in p.source]
    original = [p for p in corpus.passages if "/dolly-" not in p.source]
    random.Random(113).shuffle(human)
    # Keep this slice out of the current fine-tuning stage. The earlier
    # checkpoint may already have seen some records from the same source.
    heldout = [*practical_rows(human[:75]), *prompt_practice(1803, 224)]
    own = list(practical_rows(original))
    broad = list(practical_rows(human[75:575]))
    if args.focus:
        practical = [p for p in original if p.source.endswith("/05-practical-chat.txt")]
        concise = list(concise_rows(practical))
        training = [*concise, *concise, *prompt_practice(9012, 700), *own[::3], *broad[::6]]
        heldout = [*prompt_practice(1803, 224), *practical_rows(human[:30])]
    else:
        training = [*own, *broad, *prompt_practice(7421, 980), *practice_examples(49031, 448)]
    options = training_options({"engine": "transformer", "size": "Small", "name": "NUMB 1.1 Starter",
        "device": args.device, "workers": args.workers, "epochs": args.epochs, "batch": args.batch,
        "seed": 71, "lr": args.lr, "validation": 0})
    record = {"id": "starter-neural-11", "name": "NUMB 1.1 Starter", "model": model_name("Small"),
        "options": options, "size": "Small", "engine": "transformer", "architecture": NEURAL_FORMAT,
        "corpus": corpus.summary(), "metrics": [], "created": time.time(),
        "training_recipe": {"base": "NUMB 1.0 Starter", "train_examples": len(training), "heldout_examples": len(heldout),
                            "focused_phase": args.focus,
                            "training_note": "Original, generated, and Dolly examples. No external model used."}}
    args.out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(repr(training).encode()).hexdigest()

    def report(message=None, metric=None, **fields):
        for key in ("params", "vocab", "device_used", "best_epoch", "best_val_loss"):
            if key in fields:
                record[key] = fields[key]
        if metric is not None:
            record["metrics"].append(metric)
            record["updated"] = time.time()
            write_json(args.out / "model.json", record)
            print(metric, flush=True)
        elif fields.get("done") == 0:
            print(message, flush=True)

    print(f"{len(training)} training examples, {len(heldout)} validation examples", flush=True)
    fit(args.out / "latest.pt", training, heldout, options, report, lambda: False, lambda *_: None,
        digest, warm=args.base)


if __name__ == "__main__":
    main()
