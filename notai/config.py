import os
from pathlib import Path

from . import VERSION


ROOT = Path(__file__).resolve().parents[1]
SIZES = {
    "Tiny":    dict(order=2, context=96, width=64, layers=2, heads=4, vocab=768, batch=16),
    "Small":   dict(order=3, context=160, width=128, layers=4, heads=4, vocab=1024, batch=12),
    "Oeuvre":  dict(order=4, context=256, width=192, layers=6, heads=6, vocab=1536, batch=8),
    "Ode":     dict(order=5, context=384, width=320, layers=8, heads=8, vocab=2048, batch=4),
    "Parable": dict(order=6, context=512, width=512, layers=12, heads=8, vocab=3072, batch=2),
}
# (passage lookups, lexical drafts, neural drafts)
EFFORTS = {"Low": (9, 2, 1), "Medium": (22, 5, 2), "High": (44, 10, 3), "Max": (80, 18, 5)}
BASE_STYLE = "Use clear, conversational language."
DEFAULT_ALTERATION = 85
CPU_THREADS = min(8, os.cpu_count() or 1)
STARTER_ID = "starter-native"
NEURAL_STARTER_ID = "starter-neural-112"
LEGACY_NEURAL_STARTER_ID = "starter-neural"
BUNDLED_STARTER_IDS = (NEURAL_STARTER_ID, "starter-neural-111", "starter-neural-11", LEGACY_NEURAL_STARTER_ID)
STARTER_BUNDLE = ROOT / "bundled" / LEGACY_NEURAL_STARTER_ID
NEURAL_FORMAT = "notai-subword-1"
ARCHITECTURES = {"transformer": "Transformer", "gru": "GRU", "lstm": "LSTM",
                 "wavenet": "WaveNet-style CNN", "ssm": "Selective state space"}
NEURAL_SIZES = {
    **SIZES,
    "Tiny": {**SIZES["Tiny"], "context": 144, "vocab": 1024, "batch": 24},
    "Small": {**SIZES["Small"], "context": 192, "width": 96, "layers": 3, "vocab": 1536, "batch": 20},
}


def model_name(size, effort=None):
    base = f"NUMB-{VERSION}-{size}"
    return f"{base} [{effort}]" if effort else base


def parameter_budget(config):
    d = config["width"]
    embeddings = (config["vocab"] + config["context"]) * d
    blocks = config["layers"] * (12 * d * d + 13 * d)
    return embeddings + blocks + 3 * d + d * d + 1


def network_config(size, settings=None):
    """Resolve and validate the shape of a saved or requested decoder."""
    settings = settings or {}
    if not isinstance(settings, dict) or size not in NEURAL_SIZES:
        raise ValueError("Invalid decoder configuration.")
    base = NEURAL_SIZES[size]
    architecture = settings.get("architecture", "transformer")
    if architecture not in ARCHITECTURES:
        raise ValueError("Choose Transformer, GRU, LSTM, WaveNet-style CNN, or selective state space.")

    def integer(key, default, low, high):
        raw = settings.get(key)
        if raw in (None, "", 0, "0"):
            return default
        try:
            value = int(raw)
        except (ValueError, TypeError, OverflowError):
            raise ValueError(f"{key} must be an integer from {low} to {high}.") from None
        if not low <= value <= high:
            raise ValueError(f"{key} must be between {low} and {high}.")
        return value

    width = integer("width", base["width"], 32, 768)
    if width % 8:
        raise ValueError("Hidden width must be a multiple of 8.")
    heads = integer("heads", base["heads"], 1, 16) if architecture == "transformer" else 0
    if heads and width % heads:
        raise ValueError("Hidden width must divide evenly across the attention heads.")
    try:
        dropout = float(settings.get("dropout") if settings.get("dropout") not in (None, "")
                        else (.1 if architecture != "transformer" else 0))
    except (ValueError, TypeError):
        raise ValueError("Dropout must be a number from 0 to 0.5.") from None
    if not 0 <= dropout <= .5:
        raise ValueError("Dropout must be between 0 and 0.5.")
    tied = settings.get("tied", True)
    if not isinstance(tied, bool):
        raise ValueError("Weight tying must be on or off.")
    return {"architecture": architecture, "width": width, "heads": heads,
            "layers": integer("layers", base["layers"] if architecture == "transformer" else 4 if architecture == "wavenet" else 2, 1, 16),
            "context": integer("context", base["context"], 48, 768),
            "vocab": integer("vocab", base["vocab"], 320, 8192), "dropout": dropout, "tied": tied,
            "kernel": integer("kernel", 3, 2, 7) if architecture == "wavenet" else 0,
            "state_size": integer("state_size", 4, 2, 16) if architecture == "ssm" else 0}
