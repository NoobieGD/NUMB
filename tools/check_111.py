"""Verify release-specific prompts without retrieval or an assistant."""

import argparse
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from notai.workshop import Workshop, chat_options


CASES = (
    ("what should i do with a plush", r"plush|toy|decorate|shelf|bed|photo|give"),
    ("I found my old plushie in a drawer. Give me a couple of ways I could use it.", r"plush|toy|display|shelf|photo"),
    ("How could I reuse a clean jam jar?", r"jar|pencil|button|store|storage"),
    ("There's a single sock left after laundry. Any fun ideas?", r"sock|puppet|felt"),
    ("I've got leftover rice and eggs. What could I make for lunch?", r"fried rice|fry|scramble"),
    ("What makes water expand when it freezes and lets ice float?", r"float|dens|freez"),
    ("Notes: The folder in the lobby is violet. The pen in the shed is white.\nQuestion: What color is the folder?", r"\bviolet\b"),
    ("Context: Noor put a lamp inside the garage. Kai brought a pen to the museum.\nQuestion: Where can I find the lamp?", r"\bgarage\b"),
    ("What are two things I should check before broadcasting my first game stream?", r"game|stream|mic|sound|record|check"),
    ("Could you invent a funny opening line set in a train station?", r"train|station|platform|ticket"),
    ("How should I plan the next three months of a new business?", r"customer|budget|market|plan|month"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--effort", default="Max")
    parser.add_argument("--seed", type=int, default=19091)
    parser.add_argument("--only", type=int, help="check only the first N prompts")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        app = Workshop(work)
        opts = chat_options({"device": "cpu", "threads": 1, "chat_engine": "trained", "mode": "Generate",
                             "effort": args.effort, "seed": args.seed, "temperature": .25, "max_tokens": 110})
        folder = app.path("evaluate")
        folder.mkdir()
        (folder / "latest.pt").hardlink_to(args.checkpoint.resolve())
        starter = {"id": folder.name, "size": "Small", "engine": "transformer", "corpus": {},
                   "instruction_revision": 111}
        hits = 0
        cases = CASES[:args.only]
        for question, expectation in cases:
            answer = app.neural_reply(starter, starter, question, [], opts)
            hit = not answer.get("needs_context") and bool(re.search(expectation, answer["text"], flags=re.I))
            hits += hit
            assert answer.get("looked_at") == 0 and not answer["context_sources"]
            print(f"{'hit' if hit else 'miss'} | {question!r} | {answer['text']}", flush=True)
        print(f"{hits}/{len(cases)} expected-content matches. Read the responses to check correctness and fluency.", flush=True)


if __name__ == "__main__":
    main()
