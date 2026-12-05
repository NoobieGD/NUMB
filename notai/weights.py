"""Transfer format for NOTAI Transformer inference weights."""

import time
import uuid
import zipfile

from .config import NEURAL_FORMAT, NEURAL_SIZES, model_name, network_config
from .corpus import Corpus
from .lexical import build_index
from .workshop import checkpoint_format, training_options, write_json


def export_weights(source, destination, dialogue):
    import torch

    record = torch.load(source, map_location="cpu", weights_only=True)
    if checkpoint_format(record) != NEURAL_FORMAT:
        raise ValueError("Downloads require a current-format neural checkpoint.")
    if record.get("size") not in NEURAL_SIZES:
        raise ValueError("Invalid checkpoint size.")
    # The tokenizer is required for inference. Optimizer state, source paths,
    # excerpts, lexicon, metrics, and user-assigned names are never exported.
    torch.save({"format": NEURAL_FORMAT, "size": record["size"], "merges": record["merges"],
                "model": record["model"], "shared_dialogue": bool(dialogue),
                "instruction_revision": record.get("instruction_revision", 0),
                "network": network_config(record["size"], record.get("network"))}, destination)


def import_weights(app, source, name):
    import torch

    from .neural import load

    if not source.is_file() or source.stat().st_size > 200 * 1024 * 1024:
        raise ValueError("Choose a shared weight file up to 200 MiB.")
    if not zipfile.is_zipfile(source):
        raise ValueError("Choose a NUMB server inference-weight download.")
    with zipfile.ZipFile(source) as bundle:
        if sum(item.file_size for item in bundle.infolist()) > 200 * 1024 * 1024:
            raise ValueError("This checkpoint expands beyond the weight size limit.")
    record = torch.load(source, map_location="cpu", weights_only=True)
    allowed = {"format", "size", "merges", "model", "shared_dialogue"}
    if (not isinstance(record, dict) or not allowed <= set(record) <= allowed | {"instruction_revision", "network"}
            or record["format"] != NEURAL_FORMAT):
        raise ValueError("Choose a NUMB server inference-weight download.")
    size = record["size"]
    if size not in NEURAL_SIZES:
        raise ValueError("Invalid model size.")
    network = network_config(size, record.get("network"))
    if not isinstance(record["merges"], list) or len(record["merges"]) + 264 > network["vocab"]:
        raise ValueError("Invalid model tokenizer.")
    lengths = [0] * 8 + [1] * 256
    for pair in record["merges"]:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(
            type(index) is not int or not 8 <= index < len(lengths) for index in pair
        ):
            raise ValueError("Invalid tokenizer merge.")
        lengths.append(lengths[pair[0]] + lengths[pair[1]])
        if lengths[-1] > 65536:
            raise ValueError("Invalid tokenizer piece length.")
    load(source, torch.device("cpu"), record)  # Verify the tensor names and shapes.
    identifier = "shared-" + uuid.uuid4().hex[:12]
    target = app.path(identifier)
    target.mkdir()
    options = training_options({"size": size, "engine": "transformer", "index_passages": False, "network": network})
    corpus = Corpus([], [], [], "")
    build_index(target / "corpus.sqlite3", corpus, 0, 1, lambda: False, lambda **_: None)
    torch.save(record, target / "latest.pt")
    now = time.time()
    write_json(target / "model.json", {"id": identifier, "size": size, "engine": "transformer",
               "name": name.strip()[:70] or model_name(size), "model": model_name(size), "options": options,
               "network": network, "architecture": network["architecture"],
               "instruction_revision": record.get("instruction_revision", 0),
               "inference_only": True, "corpus": {**corpus.summary(), "discord_pairs": int(bool(record["shared_dialogue"]))},
               "metrics": [], "created": now, "updated": now})
    return identifier
