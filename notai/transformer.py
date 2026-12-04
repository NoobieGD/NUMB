import contextlib
import math
import os
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from .checkpoint import portable_weights

from .config import SIZES, model_name
from .tokenizer import ASSISTANT, BOS, BYTE_OFFSET, EOS, PAD, PIECE_OFFSET, SYSTEM, USER, Tokenizer


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.head_size = width // heads
        self.qkv = nn.Linear(width, width * 3)
        self.output = nn.Linear(width, width)

    def forward(self, x, previous):
        batch, length, width = x.shape
        q, k_new, v_new = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_size).permute(2, 0, 3, 1, 4)
        if previous is None:
            k, v = k_new, v_new
        else:
            k = torch.cat((previous[0], k_new), dim=2)
            v = torch.cat((previous[1], v_new), dim=2)
        if x.device.type == "privateuseone":
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_size)
            if previous is None:
                mask = torch.ones((length, length), dtype=torch.bool).triu(1).to(x.device)
                scores = scores.masked_fill(mask, -1e9)
            attended = F.softmax(scores, dim=-1) @ v
        else:
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=previous is None)
        return self.output(attended.transpose(1, 2).reshape(batch, length, width)), (k, v)


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm_attention = nn.LayerNorm(width)
        self.norm_mlp = nn.LayerNorm(width)
        self.attention = Attention(width, heads)
        self.mlp = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))
        self.dropout = nn.Dropout(.10)

    def forward(self, x, previous):
        update, state = self.attention(self.norm_attention(x), previous)
        x = x + self.dropout(update)
        return x + self.dropout(self.mlp(self.norm_mlp(x))), state


class Transformer(nn.Module):
    def __init__(self, size, vocab):
        super().__init__()
        config = SIZES[size]
        width = config["width"]
        self.context = config["context"]
        self.words = nn.Embedding(vocab, width)
        self.positions = nn.Embedding(self.context, width)
        self.blocks = nn.ModuleList(Block(width, config["heads"]) for _ in range(config["layers"]))
        self.final_norm = nn.LayerNorm(width)
        for layer in self.modules():
            if isinstance(layer, (nn.Embedding, nn.Linear)):
                nn.init.normal_(layer.weight, mean=0, std=.02)
            if isinstance(layer, nn.Linear) and layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, ids, cache=None, keep_cache=False):
        offset = cache[0][0].size(2) if cache else 0
        positions = torch.arange(offset, offset + ids.size(1), device=ids.device)
        x = self.words(ids) + self.positions(positions)
        states = []
        for i, block in enumerate(self.blocks):
            x, state = block(x, cache[i] if cache else None)
            if keep_cache:
                states.append(state)
        return F.linear(self.final_norm(x), self.words.weight), states


def directml():
    try:
        import torch_directml
        return torch_directml if torch_directml.is_available() else None
    except (ImportError, OSError, RuntimeError):
        return None


def choose_device(name, index=-1):
    if isinstance(name, torch.device):
        return name
    if name == "auto":
        name = os.environ.get("NUMB_AUTO_DEVICE", "auto")
    if name in {"auto", "cuda"} and torch.cuda.is_available():
        return indexed_device("cuda", index, torch.cuda.device_count(), torch.cuda.current_device)
    if name in {"auto", "mps"} and torch.backends.mps.is_available():
        return indexed_device("mps", index, 1, lambda: 0)
    if name in {"auto", "xpu"} and hasattr(torch, "xpu") and torch.xpu.is_available():
        return indexed_device("xpu", index, torch.xpu.device_count(), torch.xpu.current_device)
    if name in {"auto", "directml"}:
        backend = directml()
        if backend:
            return backend.device(adapter_index("DirectML", index, backend.device_count(), backend.default_device))
        if name == "directml":
            raise ValueError("DirectML is unavailable. Use Start-NUMB-GPU.cmd with the DirectML environment installed.")
    if name in {"auto", "cpu"}:
        if name == "auto" and index >= 0:
            raise ValueError("No GPU backend is available for the selected adapter.")
        return torch.device("cpu")
    raise ValueError(f"{name.upper()} is unavailable in this PyTorch installation.")


def adapter_index(name, index, count, default):
    selected = default() if index < 0 else index
    if not 0 <= selected < count:
        raise ValueError(f"{name} adapter {index} is unavailable. Choose a detected adapter or Automatic.")
    return selected


def indexed_device(name, index, count, default):
    return torch.device(name, adapter_index(name.upper(), index, count, default))


def device_label(device):
    if device.type == "privateuseone":
        backend = directml()
        return "DirectML · " + backend.device_name(device.index or 0).rstrip("\x00")
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "xpu":
        return torch.xpu.get_device_name(device)
    return device.type.upper()


def use_cuda_bf16(device, enabled):
    if not enabled or device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return torch.cuda.is_bf16_supported()


def hardware():
    backend = directml()
    adapters = {
        "cuda": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "xpu": [torch.xpu.get_device_name(i) for i in range(torch.xpu.device_count())]
                if hasattr(torch, "xpu") and torch.xpu.is_available() else [],
        "directml": [backend.device_name(i).rstrip("\x00") for i in range(backend.device_count())] if backend else [],
        "mps": ["Apple GPU"] if torch.backends.mps.is_available() else [],
    }
    return {
        "torch": torch.__version__,
        "adapters": adapters,
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "mps": bool(torch.backends.mps.is_available()),
        "directml": backend.device_name(backend.default_device()).rstrip("\x00") if backend else "",
        "xpu": torch.xpu.get_device_name(0) if hasattr(torch, "xpu") and torch.xpu.is_available() else "",
    }


def examples(passages, tokenizer, context):
    for passage in passages:
        answer = tokenizer.encode(passage.text)
        if passage.question:
            for question in (passage.question, *passage.aliases):
                prefix = chat_prefix(tokenizer, context, question, [], passage.system, [])
                yield from windows([*prefix, *answer, EOS], context, len(prefix))
        else:
            yield from windows([BOS, *answer, EOS], context, 1)


def windows(sequence, context, first_target):
    start = 0
    while first_target < len(sequence):
        end = min(start + context + 1, len(sequence))
        yield sequence[start:end], first_target - start - 1
        if end == len(sequence):
            break
        first_target = end
        start = end - context // 2 - 1


def batches(items, batch_size, device):
    for start in range(0, len(items), batch_size):
        rows = items[start:start + batch_size]
        length = max(len(ids) for ids, _ in rows) - 1
        x = [ids[:-1] + [PAD] * (length + 1 - len(ids)) for ids, _ in rows]
        y = [[-100] * mask + ids[mask + 1:] + [-100] * (length + 1 - len(ids)) for ids, mask in rows]
        tokens = sum(len(ids) - 1 - mask for ids, mask in rows)
        yield torch.tensor(x, device=device), torch.tensor(y, device=device), tokens


def loss_for(model, x, y):
    logits, _ = model(x)
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)


def validation(model, items, batch_size, device, cancelled):
    if not items:
        return None
    model.eval()
    loss = tokens = 0
    with torch.no_grad() if device.type == "privateuseone" else torch.inference_mode():
        for x, y, weight in batches(items, batch_size, device):
            if cancelled():
                raise InterruptedError("Training stopped before the epoch was saved.")
            loss += float(loss_for(model, x, y)) * weight
            tokens += weight
    return loss / max(1, tokens)


def train(path, corpus, options, report, cancelled, on_checkpoint, previous=None):
    config = SIZES[options["size"]]
    device = choose_device(options["device"], options.get("device_index", -1))
    torch.set_num_threads(options["workers"])
    torch.manual_seed(options["seed"])
    old = torch.load(previous, map_location="cpu", weights_only=True) if previous else None
    if old and old["fingerprint"] != corpus.fingerprint:
        raise ValueError("This corpus changed. Restore the original text to resume, or start a new model.")
    if old and old["size"] != options["size"]:
        raise ValueError("Resume requires the original model size.")
    # Keep the original data split and tokenizer when resuming.
    split_seed = old["split_seed"] if old else options["seed"]
    split_percent = old["split_percent"] if old else options["validation"]
    passages = list(corpus.passages)
    random.Random(split_seed).shuffle(passages)
    held_out = min(len(passages) - 1, max(1, round(len(passages) * split_percent / 100))) if split_percent and len(passages) >= 5 else 0
    training = passages[held_out:]
    tokenizer = Tokenizer(old["pieces"]) if old else Tokenizer.learn(training, config["vocab"])
    train_rows = list(examples(training, tokenizer, config["context"]))
    val_rows = sorted(examples(passages[:held_out], tokenizer, config["context"]), key=lambda item: len(item[0]))
    model = Transformer(options["size"], len(tokenizer)).to(device)
    if old:
        model.load_state_dict(old["model"])
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["lr"], weight_decay=.05, foreach=False if device.type == "privateuseone" else None)
    if old:
        optimizer.load_state_dict(old["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = options["lr"]
    batch_size = options["batch"] or config["batch"]
    start_epoch = old["epoch"] if old else 0
    steps = math.ceil(len(train_rows) / batch_size)
    if options["steps"]:
        steps = min(steps, options["steps"])
    total = options["epochs"] * steps
    label = device_label(device)
    use_bf16 = use_cuda_bf16(device, options["mixed_precision"])
    report(message=f"{model_name(options['size'])} · {parameters:,} parameters · {label}",
           done=0, total=total, params=parameters, device_used=label, vocab=len(tokenizer),
           validation_passages=held_out, train_sequences=len(train_rows), precision="bfloat16" if use_bf16 else "float32")
    done = 0
    for local_epoch in range(options["epochs"]):
        epoch = start_epoch + local_epoch + 1
        model.train()
        shuffled = list(train_rows)
        random.Random(options["seed"] + epoch).shuffle(shuffled)
        shuffled = shuffled[:steps * batch_size]
        total_loss = total_tokens = 0
        start = time.monotonic()
        for batch, (x, y, tokens) in enumerate(batches(shuffled, batch_size, device), 1):
            if cancelled():
                raise InterruptedError("Training stopped before the epoch was saved.")
            optimizer.zero_grad(set_to_none=True)
            autocast = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
            with autocast:
                loss = loss_for(model, x, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True, foreach=False if device.type == "privateuseone" else None)
            optimizer.step()
            done += 1
            total_loss += float(loss.detach()) * tokens
            total_tokens += tokens
            if batch == 1 or batch == steps or batch % max(1, steps // 30) == 0:
                report(done=done, total=total, batch_loss=round(total_loss / total_tokens, 4),
                       message=f"Epoch {epoch} · step {batch}/{steps}")
        val_loss = validation(model, val_rows, batch_size, device, cancelled)
        if cancelled():
            raise InterruptedError("Training stopped before the epoch was saved.")
        loss_value = total_loss / total_tokens
        metric = {"epoch": epoch, "train_loss": round(loss_value, 5),
                  "val_loss": round(val_loss, 5) if val_loss is not None else None,
                  "tokens_per_second": round(total_tokens / max(.001, time.monotonic() - start))}
        record = {"size": options["size"], "epoch": epoch, "pieces": tokenizer.pieces, "model": model.state_dict(),
                  "optimizer": optimizer.state_dict(), "fingerprint": corpus.fingerprint, "metric": metric,
                  "split_percent": split_percent, "split_seed": split_seed}
        staging = Path(path).with_suffix(".tmp")
        try:
            torch.save(portable_weights(record), staging)
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
        on_checkpoint(metric)
        report(message=f"Saved epoch {epoch} · loss {loss_value:.3f}", metric=metric)
    return label


def load_for_chat(path, requested, record=None):
    device = choose_device(requested)
    if record is None:
        record = torch.load(path, map_location="cpu", weights_only=True)
    model = Transformer(record["size"], BYTE_OFFSET + 256 + len(record["pieces"]))
    model.load_state_dict(record["model"])
    model.to(device).eval()
    return model, Tokenizer(record["pieces"]), device


def chat_prefix(tokenizer, context, prompt, history, system, grounding):
    encode = tokenizer.encode
    quota = max(30, context * 2 // 3)
    policy = encode(system)[:quota // 4]
    user = encode(prompt)
    recent = []
    for turn in history[-4:]:
        marker = USER if turn["role"] == "user" else ASSISTANT
        recent.extend([marker, *encode(turn["text"])[-quota // 4:]])
    evidence = encode("\nNotes: " + "\n".join(grounding))[:quota // 5] if grounding else []
    current = user[:quota // 4] + user[-(quota // 2):] if len(user) > quota * 3 // 4 else user
    left = max(0, quota - len(policy) - len(current) - len(evidence) - 5)
    return [BOS, SYSTEM, *policy, *(recent[-left:] if left else []), USER, *evidence, *current, ASSISTANT]


@torch.no_grad()
def generate(loaded, prompt, history, system, grounding, options, count):
    model, tokenizer, device = loaded
    prefix = chat_prefix(tokenizer, model.context, prompt, history, system, grounding)
    generator = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(options["seed"])
    drafts = []
    for _ in range(count):
        output = []
        cache = None
        ids = prefix
        for _ in range(options["max_tokens"]):
            logits, cache = model(torch.tensor([ids], device=device), cache, keep_cache=True)
            scores = logits[0, -1].float().clone()
            scores[:BYTE_OFFSET] = -torch.inf
            scores[EOS] = -torch.inf if len(output) < 3 else logits[0, -1, EOS]
            for token in {token for token in output[-30:] if token >= PIECE_OFFSET}:
                scores[token] -= .32
            if len(output) > 3 and min(output[-2:]) >= PIECE_OFFSET:
                tail = tuple(output[-2:])
                for a, b, c in zip(output, output[1:], output[2:]):
                    if (a, b) == tail and c >= PIECE_OFFSET:
                        scores[c] = -torch.inf
            temperature = options["temperature"]
            if temperature == 0:
                token = int(scores.argmax())
            else:
                values, indices = torch.topk(scores, min(options["top_k"], len(scores)))
                probs = F.softmax(values / temperature, dim=-1)
                sample_probs = probs.cpu() if device.type != "cuda" else probs
                token = int(indices[int(torch.multinomial(sample_probs, 1, generator=generator))])
            if token == EOS:
                break
            output.append(token)
            ids = [token]
            if cache[0][0].size(2) >= model.context:
                cache = None
                ids = (prefix + output)[-(model.context // 2 + 1):]
        drafts.append(tokenizer.decode(output).strip())
    return drafts
