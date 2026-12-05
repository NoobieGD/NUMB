"""Compare native checkpoints on held-back prompts with retrieval and editor off."""

import argparse
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from notai.workshop import Workshop, chat_options


CASES = (
    ("Hey there, what can you do for me?", r"help|answer|write|generate|chat"),
    ("Before I go live, how can I tell whether my mic sounds okay?", r"record|test|listen|audio|microphone|mic"),
    ("I've got some cold rice and two eggs. Any ideas for lunch?", r"fried rice|fry|scrambl|pan"),
    ("I'm studying vocabulary for Spanish and forgetting everything. What should I try?", r"review|practi[cs]e|test|use .+ sentence|repeat"),
    ("Why did a change to my second list also change the first one in Python?", r"same list|refer|reference|copy|object"),
    ("In plain English, what's overfitting?", r"memor|training|unseen|new (data|examples)"),
    ("Why does a cube of ice sit at the surface of a glass of water?", r"dens|freez|expand"),
    ("Help me phrase a quick message to thank a friend for carrying boxes to my new place.", r"thank|appreciate|help"),
    ("Write one opening line for a mystery that begins at a train station.", r"train|station|platform|ticket|rail"),
    ("Notes: June stored a white umbrella in the lobby. Mina put a black pen in the shed.\nQuestion: What color was the umbrella?", r"\bwhite\b"),
    ("Context: Noor put a lamp inside the garage. Kai brought a pen to the museum.\nQuestion: Where can I find the lamp?", r"\bgarage\b"),
    ("Notes: Leah carried the red scarf. Niko brought a blue notebook.\nQuestion: Who carried the scarf?", r"\bLeah\b"),
    ("Text: The station is closed. The gallery is open.\nQuestion: Is the station open?", r"\bno\b|\bclosed\b"),
    ("Please say the single word yellow and nothing else.", r"^yellow[.!]?$"),
    ("Can I paste several questions here to work through one by one?", r"\b(yes|sure|paste|send|questions)\b"),
    ("I have a two-hour layover in a city I've never visited. Should I leave the airport?", r"airport|security|time|layover|flight"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="+")
    parser.add_argument("--effort", default="High")
    parser.add_argument("--tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=.25)
    parser.add_argument("--new", action="store_true", help="treat all supplied checkpoints as 1.1")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        app = Workshop(work)
        opts = chat_options({"device": "cpu", "threads": 1, "chat_engine": "trained", "mode": "Generate",
                             "effort": args.effort, "seed": 90091, "max_tokens": args.tokens,
                             "temperature": args.temperature})
        for i, original in enumerate(args.checkpoint):
            folder = app.path(f"evaluate-{i}")
            folder.mkdir()
            (folder / "latest.pt").hardlink_to(original.resolve())
            actual = 0
            starter = {"id": folder.name, "size": "Small", "engine": "transformer", "corpus": {}}
            if i or args.new:
                starter["instruction_revision"] = 11
            print(original, flush=True)
            for question, expectation in CASES:
                answer = app.neural_reply(starter, starter, question, [], opts)
                ok = not answer.get("needs_context") and bool(re.search(expectation, answer["text"], flags=re.I))
                actual += ok
                assert answer.get("looked_at") == 0 and not answer["context_sources"]
                print(f"{'hit' if ok else 'miss'} | {question!r} | {answer['text']}", flush=True)
            print(f"{actual}/{len(CASES)} easy-to-check requirements met. Review answers for coherence separately.", flush=True)


if __name__ == "__main__":
    main()
