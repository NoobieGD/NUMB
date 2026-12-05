"""Extend the public starter corpus to approximately 4 MiB."""

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help="Original Databricks Dolly JSONL at the revision in DOLLY-DATA.md")
    args = parser.parse_args()
    starter = ROOT / "presets" / "starter"
    output = starter / "dolly-extra-qa.jsonl"
    files = [path for path in starter.iterdir() if path.is_file() and path != output]
    included = {json.loads(line)["instruction"].strip().casefold()
                for path in files if path.name.startswith("dolly-")
                for line in path.read_text(encoding="utf-8").splitlines() if line}
    remaining = 4 * (1 << 20) - sum(path.stat().st_size for path in files)
    upstream = [json.loads(line) for line in args.upstream.read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(11101).shuffle(upstream)
    current = 0
    kept = 0
    with output.open("wb") as stream:
        for row in upstream:
            question = row["instruction"].strip()
            answer = row["response"].strip()
            context = row["context"].strip()
            if not (12 <= len(question) <= 480 and 24 <= len(answer) <= 1100 and len(context) <= 1200):
                continue
            if row["category"] not in {"general_qa", "open_qa", "brainstorming", "creative_writing", "summarization",
                                      "closed_qa", "information_extraction", "classification"}:
                continue
            key = question.casefold()
            if key in included:
                continue
            raw = (json.dumps(row, ensure_ascii=False) + "\n").encode()
            if len(raw) > remaining - current:
                continue
            stream.write(raw)
            current += len(raw)
            kept += 1
            included.add(key)
            if remaining - current < 100:
                break
    print(f"{kept} additional Dolly records; {sum(p.stat().st_size for p in files) + current:,} source bytes.")


if __name__ == "__main__":
    main()
