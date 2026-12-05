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
NEURAL_STARTER_ID = "starter-neural-111"
LEGACY_NEURAL_STARTER_ID = "starter-neural"
BUNDLED_STARTER_IDS = (NEURAL_STARTER_ID, "starter-neural-11", LEGACY_NEURAL_STARTER_ID)
STARTER_BUNDLE = ROOT / "bundled" / LEGACY_NEURAL_STARTER_ID
NEURAL_FORMAT = "notai-subword-1"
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
