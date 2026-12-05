import base64
import binascii
import contextlib
from itertools import islice
import math
import random
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from .checkpoint import portable_weights

from .config import ARCHITECTURES, BASE_STYLE, NEURAL_FORMAT, NEURAL_SIZES, model_name, network_config
from .decoding import WordDecoder, build_lexicon, clean_reply, reply_words
from .subword import ASSISTANT, BOS, BYTE, END_EVIDENCE, EOS, EVIDENCE, FIRST_MERGE, PAD, SYSTEM, USER, Subwords
from .sequence import CausalWave, SelectiveState, directml_recurrent
from .transformer import Block, choose_device, device_label, use_cuda_bf16


FORMAT = NEURAL_FORMAT
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])|\n+")
_STYLES = ("Keep it brief.", "Use clear, conversational language.", "Answer in one sentence.")


@dataclass(frozen=True)
class Example:
    prompt: str
    answer: str
    evidence: str = ""
    system: str = ""
    history: tuple = ()


def sentences(value):
    return [piece.strip() for piece in _SENTENCE.split(value.strip()) if piece.strip()]


def examples(passages, seed, use_practice=False):
    rng = random.Random(seed)
    for passage in passages:
        body = passage.text.strip()
        if not body:
            continue
        if passage.conversation_group is not None:
            yield Example(passage.question, body, system=passage.system, history=passage.history)
            continue
        if passage.dialogue_block is not None:
            yield Example(passage.question, body)
            continue
        if not passage.question:
            yield Example("", body)
            pieces = sentences(body)
            if len(pieces) > 1:
                yield Example("Briefly summarize the passage.", " ".join(pieces[:2]), body)
            continue
        variants = [passage.question, *passage.aliases]
        style = passage.system or rng.choice(("", *_STYLES))
        for variant in variants:
            yield Example(variant, body, system=style)
        parts = sentences(body)
        if parts and len(body) >= 20:
            context = list(parts[:4])
            rng.shuffle(context)
            # The decoder learns to put context in order without depending on its first position.
            yield Example(rng.choice(variants), " ".join(parts[:3]), " ".join(context), style)
            if len(parts) >= 2 and (use_practice or rng.random() < .18):
                yield Example("In one sentence, " + rng.choice(variants), parts[0], " ".join(context),
                              "Answer in one sentence.")


def practice_examples(seed, count):
    rng = random.Random(seed)
    places = ("observatory", "workshop", "library", "bakery", "greenhouse", "studio", "café", "museum",
              "field station", "reading room", "garden", "repair shop", "boat office", "visitor centre")
    names = ("Alex", "Asha", "Ava", "Ben", "Cleo", "Devi", "Eli", "Ira", "Jo", "Kai", "Leah", "Mara", "Mina",
             "Niko", "Noor", "Omar", "Pip", "Quinn", "Rae", "Ren", "Rowan", "Sam", "Teo", "Vera", "Zoe")
    colors = ("blue", "yellow", "red", "green", "purple", "orange", "white", "gray", "pink", "silver")
    objects = ("key", "notebook", "backpack", "ticket", "map", "scarf", "mug", "bridge", "lantern", "door",
               "envelope", "button", "box", "room", "jacket", "bicycle")
    days = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    for index in range(count):
        task = index % 8
        name, other = rng.sample(names, 2)
        place, second = rng.sample(places, 2)
        item, item2 = rng.sample(objects, 2)
        color, color2 = rng.sample(colors, 2)
        day, day2 = rng.sample(days, 2)
        hour = f"{rng.randint(8, 21):02d}:{rng.choice((0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55)):02d}"
        if task == 0:
            evidence = [f"The {place} opens at {hour} on {day}.", f"The {second} is closed on {day2}."]
            rng.shuffle(evidence)
            prompt = rng.choice((f"When does the {place} open?", f"What time can I visit the {place}?",
                                 f"Could you check when the {place} opens?", f"Tell me the opening time for the {place}."))
            answer = rng.choice((f"It opens at {hour} on {day}.", f"The {place} opens at {hour} on {day}."))
            yield Example(prompt, answer, " ".join(evidence), rng.choice(("", *_STYLES)))
        elif task == 1:
            evidence = [f"{name} left a {color} {item} beside the window.", f"{other} brought a {color2} {item2}."]
            rng.shuffle(evidence)
            prompt = rng.choice((f"What color is the {item} {name} left?", f"Which color is {name}'s {item}?",
                                 f"Tell me the color of the {item}."))
            answer = f"The {item} is {color}." if index % 3 else f"It is {color}."
            yield Example(prompt, answer, " ".join(evidence), rng.choice(("", *_STYLES)))
        elif task == 2:
            town, other_town = rng.sample(("Bristol", "Madrid", "Lyon", "Oslo", "Lisbon", "Leeds", "Dublin",
                                           "Bath", "Girona", "Bergen", "Porto", "York"), 2)
            notes = [f"{name} lives in {town} and works at a {place}.", f"{other} lives in {other_town}."]
            rng.shuffle(notes)
            prompt = rng.choice((f"Where does {name} live and where do they work?",
                                 f"Tell me the city and workplace for {name}."))
            yield Example(prompt, f"{name} lives in {town} and works at a {place}.", " ".join(notes))
        elif task == 3:
            request = rng.choice(("What is my cat called?", "What’s my dog's name?", "Do you remember my pet's name?",
                                  "What is my cat's name again?"))
            animal = "dog" if "dog" in request else "cat"
            past = (("user", f"My {animal} is called {name}."), ("assistant", "I’ll remember that in this chat."))
            yield Example(request, rng.choice((name, f"Your {animal} is named {name}.")), history=past)
        elif task == 4:
            value = rng.randrange(2, 95)
            get = rng.randrange(2, 45)
            prompt = rng.choice((f"What is {value} plus {get}?", f"Calculate {value} + {get}.",
                                 f"If I have {value} and get {get} more, how many do I have?"))
            yield Example(prompt, f"The answer is {value + get}.", f"Calculation result: {value + get}.",
                          rng.choice(("", *_STYLES)))
        elif task == 5:
            greeting = rng.choice(("Hi", "Hello", "Hey!", "Hello there", "Good morning", "Hi, how are you?",
                                   "Hey, what can you do?", "Hi, who are you?"))
            prompts = ("Can you answer to these correctly?", "Can you solve these?", "Could you read the questions?",
                       "Can you answer my questions?", "Can you help me with this?")
            prompt = greeting if rng.random() < .45 else rng.choice(prompts)
            answer = (rng.choice(("Hello! How can I help?", "Hi! I’m NOTAI. What are you working on?",
                                  "Hey! What would you like to talk about?")) if prompt == greeting else
                      rng.choice(("Yes. Send the questions and I’ll answer them one at a time.",
                                  "Sure. Paste the questions here so I can read them.",
                                  "Of course. What would you like me to answer?")))
            yield Example(prompt, answer)
        elif task == 6:
            notes = (f"The {place} is closed on {day}. It opens at {hour} on {day2}. "
                     f"Visitors should use the {color} door.")
            prompt = rng.choice((f"Summarize the schedule for the {place} briefly.",
                                 f"Give me the main point about the {place}.",
                                 f"Which day is the {place} closed?"))
            answer = (f"It is closed on {day}." if prompt.startswith("Which") else
                      f"The {place} is closed on {day} and opens at {hour} on {day2}.")
            yield Example(prompt, answer, notes, "Keep it brief.")
        else:
            prop = rng.choice(("older", "taller", "faster"))
            form = {"older": "oldest", "taller": "tallest", "faster": "fastest"}[prop]
            third = rng.choice([candidate for candidate in names if candidate not in (name, other)])
            prompt = f"{name} is {prop} than {other}, and {other} is {prop} than {third}. Who is the {form}?"
            yield Example(prompt, f"{name} is the {form}.", f"Comparison result: {name} is the {form}.")


def short_answer_practice(seed, count):
    rng = random.Random(seed)
    colors = ("blue", "silver", "orange", "green", "white", "red", "purple", "yellow")
    names = ("Sam", "Noor", "Alex", "Teo", "Ira", "Cleo", "Samir", "Nadia", "Asha", "Vera", "Rowan", "Pip")
    rooms = ("gallery", "kitchen", "study", "workshop", "greenhouse", "attic", "bakery", "library")
    objects = ("map", "scarf", "ticket", "coat", "backpack", "lantern", "envelope", "mug")
    clothing = ("coat", "scarf", "hat", "gloves")
    commands = ("can you answer these correctly", "can you answer to these correctly", "could you solve these",
                "Can you explain these questions?", "will you be able to answer them", "Can you answer my questions?")
    for index in range(count):
        x, y = rng.sample(names, 2)
        obj, other = rng.sample(objects, 2)
        shade, different = rng.sample(colors, 2)
        room, second = rng.sample(rooms, 2)
        if index % 8 == 0:
            query = rng.choice(commands)
            answer = rng.choice(("Yes. Paste the questions and I’ll answer them one at a time.",
                                 "Sure. Send the questions first so I can read them.",
                                 "Yes, I can help. What are the questions?"))
            yield Example(query, answer)
        elif index % 8 == 1:
            query = rng.choice(("Hi! What are you?", "Hi, who are you?", "hello there", "Hey.", "Hello, how are you?",
                                "Who are you and how can you help me?", "What kind of app are you?"))
            yield Example(query, rng.choice(("Hi! I’m NOTAI, a model you can train on this computer.",
                                             "Hello! I’m NOTAI. What would you like to work on?",
                                             "I’m NOTAI. Ask me a question or show me what you’re working on.")))
        elif index % 8 == 2:
            note = f"{x} put a {shade} {obj} in the {room}. {y} put a {different} {other} in the {second}."
            query = rng.choice((f"Which room is the {obj} in?", f"Where did {x} leave the {obj}?",
                                f"Tell me where to look for {x}'s {obj}."))
            yield Example(query, f"The {obj} is in the {room}.", note)
        elif index % 8 == 3:
            source = f"Conversation note: My cat is named {x}."
            query = rng.choice(("What is my cat called?", "What’s the name of my cat again?", "What is my cat's name?"))
            yield Example(query, f"Your cat is named {x}.", source,
                          history=(("user", f"My cat is named {x}."), ("assistant", "Got it.")))
        elif index % 8 == 4:
            value = rng.randint(8, 70)
            people = rng.choice(("volunteers", "visitors", "students", "hikers", "guests"))
            note = f"There are {value} {people} in the {room}. The {second} is closed today."
            query = rng.choice((f"How many {people} are in the {room}?", f"Tell me the number of {people}."))
            yield Example(query, f"There are {value} {people}.", note)
        elif index % 8 == 5:
            query = rng.choice((f"Is {x} taller than {y}? Who is tallest?", f"Which is taller, {x} or {y}?",
                                f"Which person is tallest, {x} or {y}?"))
            yield Example(query, f"{x} is taller.", f"Comparison result: {x} is the tallest.")
        elif index % 8 == 6:
            item = rng.choice(clothing)
            note = (f"The {shade} {item} is beside a door. The {different} {obj} is in a box. "
                    f"{x} will pick up the {item} at noon.")
            yield Example(f"Summarize what matters about the {item}.",
                          f"The {shade} {item} is by the door. {x} will pick it up at noon.", note)
        else:
            note = f"{x} has a {shade} {obj}. It is in the {room}."
            query = rng.choice((f"Tell me two details about {x}'s {obj}.", f"What do we know about the {obj}?",
                                f"Describe the {obj} from the notes in a single sentence."))
            yield Example(query, f"The {obj} is {shade} and it is in the {room}.", note)


def pack_prefix(tokenizer, context, prompt, evidence="", system="", history=()):
    encode = tokenizer.encode
    quota = context * 2 // 3
    user = encode(prompt)
    policy = encode(system)[:quota // 8]
    evidence_ids = encode(evidence)[:quota // 2] if evidence else []
    current = user[:quota // 5] + user[-quota // 3:] if len(user) > quota // 2 else user
    limit = max(0, quota - len(current) - len(policy) - len(evidence_ids) - 7)
    recent = []
    if limit:
        for role, value in history[-4:]:
            recent.extend([USER if role == "user" else ASSISTANT, *encode(value)[:quota // 5]])
    prefix = [BOS]
    if policy:
        prefix.extend([SYSTEM, *policy])
    if evidence_ids:
        prefix.extend([EVIDENCE, *evidence_ids, END_EVIDENCE])
    prefix.extend([*(recent[-limit:] if limit else []), USER, *current, ASSISTANT])
    return prefix


def training_rows(items, tokenizer, context):
    for item in items:
        target = tokenizer.encode(item.answer)
        if not target:
            continue
        if not item.prompt:
            for start in range(0, len(target), context - 1):
                window = target[start:start + context - 1]
                yield [BOS, *window, EOS], 1
            continue
        prefix = pack_prefix(tokenizer, context, item.prompt, item.evidence, item.system, item.history)
        available = context + 1 - len(prefix)
        # Train EOS only when it represents a real ending.
        output = [*target, EOS] if len(target) < available else target[:available]
        yield prefix + output, len(prefix)


def text_stream(items):
    for item in items:
        yield item.prompt
        yield item.answer
        yield item.evidence
        yield item.system
        yield from (turn[1] for turn in item.history)


def evidence_positions(ids):
    try:
        start = ids.index(EVIDENCE) + 1
        return list(range(start, ids.index(END_EVIDENCE, start)))
    except ValueError:
        return []


def batches(rows, batch_size, device):
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        length = max(len(ids) for ids, _ in batch) - 1
        x = [ids[:-1] + [PAD] * (length + 1 - len(ids)) for ids, _ in batch]
        positions = [evidence_positions(ids[:-1]) for ids, _ in batch]
        width = max(map(len, positions))
        if not width and device.type != "privateuseone":
            targets = [token for ids, first in batch for token in ids[first:]]
            prediction_sites = [row * length + index for row, (ids, first) in enumerate(batch)
                                for index in range(first - 1, len(ids) - 1)]
            yield (torch.tensor(x, device=device), torch.tensor(targets, device=device), None,
                   torch.tensor(prediction_sites, device=device))
            continue
        y = [[-100] * (first - 1) + ids[first:] + [-100] * (length + 1 - len(ids))
             for ids, first in batch]
        if not width and length <= 64:
            # Short DirectML batches can keep the entire loss on the GPU.
            # Its backward pass for indexed gathers currently falls back to CPU.
            count = sum(len(ids) - first for ids, first in batch)
            yield (torch.tensor(x, device=device), torch.tensor(y, device=device), None, count)
            continue
        source = [item + [-1] * (width - len(item)) for item in positions]
        yield (torch.tensor(x, device=device), torch.tensor(y, device=device),
               torch.tensor(source, dtype=torch.long, device=device), None)


class Decoder(nn.Module):
    def __init__(self, size, vocab, network=None):
        super().__init__()
        config = network_config(size, network)
        self.context = config["context"]
        self.architecture = config["architecture"]
        width = config["width"]
        self.words = nn.Embedding(vocab, width)
        self.dropout = nn.Dropout(config["dropout"])
        self.recurrent = None
        if self.architecture in ("gru", "lstm"):
            recurrent = nn.GRU if self.architecture == "gru" else nn.LSTM
            self.recurrent = recurrent(width, width, config["layers"], batch_first=True,
                                       dropout=config["dropout"] if config["layers"] > 1 else 0)
        elif self.architecture == "wavenet":
            self.blocks = nn.ModuleList(CausalWave(width, config["kernel"], 2 ** (index % 6))
                                        for index in range(config["layers"]))
        elif self.architecture == "ssm":
            self.blocks = nn.ModuleList(SelectiveState(width, config["state_size"]) for _ in range(config["layers"]))
        else:
            self.positions = nn.Embedding(self.context, width)
            self.blocks = nn.ModuleList(Block(width, config["heads"]) for _ in range(config["layers"]))
        self.output = None if config["tied"] else nn.Linear(width, vocab, bias=False)
        self.norm = nn.LayerNorm(width)
        self.copy_query = nn.Linear(width, width // 2, bias=False)
        self.copy_key = nn.Linear(width, width // 2, bias=False)
        self.copy_gate = nn.Linear(width, 1)
        for layer in self.modules():
            if isinstance(layer, (nn.Embedding, nn.Linear)):
                nn.init.normal_(layer.weight, mean=0, std=.021)
            if isinstance(layer, nn.Linear) and layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def hidden(self, ids, cache=None, keep=False):
        if self.recurrent is not None:
            embedded = self.dropout(self.words(ids))
            if embedded.device.type == "privateuseone":
                hidden, state = directml_recurrent(self.recurrent, embedded, cache, self.architecture == "lstm")
            else:
                hidden, state = self.recurrent(embedded, cache)
            return self.norm(self.dropout(hidden)), state if keep else None
        x = self.words(ids)
        if self.architecture == "transformer":
            offset = cache[0][0].shape[2] if cache else 0
            x = x + self.positions(torch.arange(offset, offset + ids.shape[1], device=ids.device))
        x = self.dropout(x)
        states = []
        for index, block in enumerate(self.blocks):
            x, current = block(x, cache[index] if cache else None)
            if keep:
                states.append(current)
        return self.norm(self.dropout(x)), states

    def logits(self, hidden):
        return F.linear(hidden, self.words.weight) if self.output is None else self.output(hidden)

    def copy_distribution(self, hidden, keys, mask):
        queries = self.copy_query(hidden).unsqueeze(1)
        scores = (queries * keys).sum(-1) / math.sqrt(queries.shape[-1])
        weights = F.softmax(scores.float().masked_fill(~mask, -1e4), dim=-1).masked_fill(~mask, 0)
        gate = torch.sigmoid(self.copy_gate(hidden).float()).masked_fill(~mask.any(dim=-1, keepdim=True), 0)
        return weights, gate

    def loss(self, x, y, source, prediction_sites=None):
        hidden, _ = self.hidden(x)
        if isinstance(prediction_sites, int):
            scores = self.logits(hidden).flatten(0, 1).float()
            return F.cross_entropy(scores, y.flatten(), ignore_index=-100), prediction_sites
        if prediction_sites is not None:
            # The batch already knows which tokens belong to replies. A fixed
            # gather avoids syncing with the GPU to count a boolean mask.
            response = hidden.flatten(0, 1).index_select(0, prediction_sites)
            return F.cross_entropy(self.logits(response).float(), y), y.numel()
        selected = y != -100
        response = hidden[selected]
        target = y[selected]
        own = -F.cross_entropy(self.logits(response).float(), target, reduction="none")
        if not source.shape[1]:
            return -own.mean(), target.numel()
        origin = selected.nonzero(as_tuple=True)[0]
        positions = source.clamp_min(0)
        batch = torch.arange(x.shape[0], device=x.device)[:, None]
        keys = self.copy_key(hidden[batch, positions])[origin]
        ids = x[batch, positions][origin]
        weights, gate = self.copy_distribution(response, keys, source[origin] >= 0)
        copy = weights.masked_fill(ids != target[:, None], 0).sum(dim=-1)
        probability = own.exp() * (1 - gate[:, 0]) + copy * gate[:, 0]
        return -probability.clamp_min(1e-10).log().mean(), target.numel()


def fit(path, training, validation, options, report, cancelled, on_checkpoint, fingerprint, resume=None, warm=None,
        streams=None, dialogue=False, word_seed=None):
    device = choose_device(options["device"], options.get("device_index", -1))
    torch.set_num_threads(options["workers"])
    torch.manual_seed(options["seed"])
    config = network_config(options["size"], options.get("network"))
    old = torch.load(resume or warm, map_location="cpu", weights_only=True) if resume or warm else None
    if old and (old.get("format", FORMAT) != FORMAT or "merges" not in old or old["size"] != options["size"]):
        raise ValueError("This checkpoint requires the matching NOTAI decoder size.")
    if old and network_config(old["size"], old.get("network")) != config:
        raise ValueError("Starting weights and the selected architecture must match.")
    if resume and old["fingerprint"] != fingerprint:
        raise ValueError("Restore the original text to resume, or start a new fine-tune.")
    sample = list(islice(streams[0].chunks(), 16)) if streams else None
    seed_weights = torch.load(word_seed, map_location="cpu", weights_only=True) if word_seed else None
    seed = old or seed_weights
    tokenizer = Subwords(seed["merges"]) if seed else Subwords.learn(sample if streams else text_stream(training), config["vocab"])
    lexicon = sorted(set(build_lexicon(sample if streams else text_stream(training))) | set(old.get("lexicon", ()) if old else ()))
    model = Decoder(options["size"], len(tokenizer), config)
    if seed_weights:
        with torch.no_grad():
            model.words.weight.copy_(seed_weights["model"]["words.weight"])
    model.to(device)
    foreach = True if device.type == "cpu" else False if device.type == "privateuseone" else None
    if options["optimizer"] == "fused" and device.type != "cuda":
        raise ValueError("Fused AdamW is available for CUDA. Choose Auto or Standard on this device.")
    use_fused = device.type == "cuda" and options["optimizer"] != "standard"
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["lr"], weight_decay=options["weight_decay"],
                                  foreach=None if use_fused else foreach, fused=True if use_fused else None)
    if old:
        model.load_state_dict(old["model"])
    if resume:
        optimizer.load_state_dict(old["optimizer"])
        for group in optimizer.param_groups:
            group.update(lr=options["lr"], weight_decay=options["weight_decay"],
                         foreach=None if use_fused else foreach, fused=True if use_fused else None)
    start_epoch = old["epoch"] if resume else 0
    rows = list(training_rows(training, tokenizer, config["context"]))
    heldout = sorted(training_rows(validation, tokenizer, config["context"]), key=lambda item: len(item[0]))
    if not rows and not streams:
        raise ValueError("The training corpus has no usable examples.")
    dialogue_batch = {"Tiny": 64, "Small": 64, "Oeuvre": 24, "Ode": 8, "Parable": 2}
    batch_size = options["batch"] or (dialogue_batch[options["size"]] if dialogue else NEURAL_SIZES[options["size"]]["batch"])
    steps = options["steps"] if streams else math.ceil(len(rows) / batch_size)
    if options["steps"] and not streams:
        steps = min(steps, options["steps"])
    total = options["epochs"] * steps
    params = sum(parameter.numel() for parameter in model.parameters())
    label = device_label(device)
    bf16 = use_cuda_bf16(device, options["mixed_precision"] and config["architecture"] == "transformer")
    report(message=f"{model_name(options['size'])} · {ARCHITECTURES[config['architecture']]} · {params:,} parameters · {label}",
           done=0, total=total, params=params, vocab=len(tokenizer), device_used=label,
           architecture=config["architecture"], network=config,
           train_sequences=len(rows), validation_passages=len(validation), batch_used=batch_size,
           precision="bfloat16" if bf16 else "float32")
    done = 0
    best_path = Path(path).with_name("best.pt")
    best_loss = old.get("best_val_loss", math.inf) if resume and best_path.is_file() else math.inf
    best_epoch = old.get("best_epoch", 0) if resume and best_path.is_file() else 0
    missed = 0

    def learning_rate(step):
        warmup = options.get("warmup", 0)
        if step <= warmup:
            return options["lr"] * step / warmup
        if options.get("schedule") != "cosine" or total <= warmup:
            return options["lr"]
        proportion = min(1.0, (step - warmup - 1) / max(1, total - warmup - 1))
        return options["lr"] * (.1 + .9 * (1 + math.cos(math.pi * proportion)) / 2)

    def save_checkpoint(epoch, metric, resume_step=0, loss_sum=0, tokens=0):
        nonlocal best_loss, best_epoch
        improved = metric and metric["val_loss"] is not None and metric["val_loss"] < best_loss
        if improved:
            best_loss, best_epoch = metric["val_loss"], epoch
        record = {"format": FORMAT, "size": options["size"], "epoch": epoch, "merges": tokenizer.merges, "network": config,
                  "lexicon": lexicon, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                  "fingerprint": fingerprint, "metric": metric, "resume_step": resume_step,
                  "partial_loss": loss_sum, "partial_tokens": tokens,
                  "best_val_loss": best_loss, "best_epoch": best_epoch}
        staging = Path(path).with_suffix(".tmp")
        best_staging = best_path.with_suffix(".tmp")
        try:
            torch.save(portable_weights(record), staging)
            if improved:
                shutil.copyfile(staging, best_staging)
            staging.replace(path)
            if improved:
                best_staging.replace(best_path)
                report(best_epoch=best_epoch, best_val_loss=best_loss)
        finally:
            staging.unlink(missing_ok=True)
            best_staging.unlink(missing_ok=True)
        on_checkpoint(metric)

    def stream_groups(text_stream, limit=0):
        if text_stream is None:
            return
        texts = (Example("", text) for text in text_stream.chunks() if text.strip())
        pending = iter(training_rows(texts, tokenizer, config["context"]))
        count = 0
        while not limit or count < limit:
            group = list(islice(pending, batch_size))
            if not group:
                break
            yield group
            count += 1

    for epoch in range(start_epoch + 1, start_epoch + options["epochs"] + 1):
        model.train()
        started = time.monotonic()
        rng = random.Random(epoch + options["seed"])
        shuffled = list(rows)
        rng.shuffle(shuffled)
        shuffled = shuffled[:steps * batch_size]
        # Mix the batch order while keeping lengths close inside each batch.
        shuffled.sort(key=lambda item: len(item[0]))
        groups = [shuffled[index:index + batch_size] for index in range(0, len(shuffled), batch_size)]
        rng.shuffle(groups)
        offset = old.get("resume_step", 0) if streams and resume and epoch == start_epoch + 1 else 0
        if offset and steps and steps < offset:
            raise ValueError("Set the step limit to zero or at least the number of already saved steps.")
        loss_sum, tokens = (old["partial_loss"], old["partial_tokens"]) if offset else (0, 0)
        source_groups = stream_groups(streams[0], steps) if streams else iter(groups)
        if offset:
            report(message=f"Seeking to saved batch {offset:,}")
        buffered = []
        interval = min(50, max(1, steps // 20)) if steps else 25
        for step, group in enumerate(islice(source_groups, offset, None), offset + 1):
            if cancelled():
                raise InterruptedError("Training stopped before the epoch was saved.")
            batch = next(batches(group, batch_size, device))
            optimizer.zero_grad(set_to_none=True)
            autocast = torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()
            with autocast:
                loss, weight = model.loss(*batch)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), options["clip_norm"], error_if_nonfinite=device.type == "cpu",
                                            foreach=foreach)
            rate = learning_rate(done + 1)
            for group_settings in optimizer.param_groups:
                group_settings["lr"] = rate
            optimizer.step()
            buffered.append((loss.detach(), norm, weight))
            tokens += weight
            done += 1
            saving = bool(streams and step % 1000 == 0)
            reporting = step == 1 or step == steps or step % interval == 0
            if reporting or saving:
                loss_sum += flush_training_metrics(buffered)
            if saving:
                save_checkpoint(epoch - 1, None, step, loss_sum, tokens)
            if reporting:
                report(done=done, total=total, batch_loss=round(loss_sum / tokens, 4), current_lr=rate,
                       message=f"Epoch {epoch} · step {step}" + (f"/{steps}" if steps else ""))
        loss_sum += flush_training_metrics(buffered)
        if not tokens:
            raise ValueError("The training folders contain no usable text.")
        model.eval()
        val_sum = val_tokens = 0
        final_epoch = epoch == start_epoch + options["epochs"]
        evaluating = (epoch - start_epoch) % options["validate_every"] == 0 or final_epoch
        if evaluating and streams and streams[1] is not None:
            report(message=f"Epoch {epoch} · validating on the separate split")
        with torch.no_grad() if device.type == "privateuseone" else torch.inference_mode():
            validation_batches = (batch for group in stream_groups(streams[1]) for batch in batches(group, batch_size, device)
                                  ) if streams else batches(heldout, batch_size, device)
            val_buffer = []
            limit = options["validation_batches"] or None
            for batch in islice(validation_batches, limit) if evaluating else ():
                if cancelled():
                    raise InterruptedError("Training stopped before the epoch was saved.")
                loss, weight = model.loss(*batch)
                val_buffer.append((loss, loss, weight))
                val_tokens += weight
                if len(val_buffer) >= 32:
                    val_sum += flush_training_metrics(val_buffer)
            val_sum += flush_training_metrics(val_buffer)
        if evaluating and streams and streams[1] is not None and not val_tokens:
            raise ValueError("The validation folders contain no usable text.")
        if cancelled():
            raise InterruptedError("Training stopped before the epoch was saved.")
        metric = {"epoch": epoch, "train_loss": round(loss_sum / tokens, 5),
                  "val_loss": round(val_sum / val_tokens, 5) if val_tokens else None,
                  "tokens_per_second": round(tokens / max(.001, time.monotonic() - started))}
        improved = val_tokens and metric["val_loss"] < best_loss
        if val_tokens:
            missed = 0 if improved else missed + 1
        stopping = bool(options["patience"] and missed >= options["patience"])
        saving = improved or final_epoch or stopping or (epoch - start_epoch) % options["checkpoint_every"] == 0
        if saving:
            save_checkpoint(epoch, metric)
        report(message=f"{'Saved' if saving else 'Finished'} epoch {epoch} · loss {metric['train_loss']:.3f}", metric=metric)
        if stopping:
            report(message=f"Early stopping at epoch {epoch} after {missed} validation checks without improvement.")
            break
    return label


def flush_training_metrics(buffered):
    if not buffered:
        return 0.0
    losses, norms, weights = zip(*buffered)
    values, gradients = torch.stack((torch.stack(losses), torch.stack(norms))).tolist()
    if not all(map(math.isfinite, values)) or not all(map(math.isfinite, gradients)):
        raise ValueError("Training became unstable. Lower the learning rate and resume the last saved checkpoint.")
    buffered.clear()
    return sum(value * weight for value, weight in zip(values, weights))


def load(path, device, record=None):
    if record is None:
        record = torch.load(path, map_location="cpu", weights_only=True)
    tokenizer = Subwords(record["merges"])
    tokenizer.lexicon = record.get("lexicon", [])
    tokenizer.topic_priority = record.get("topic_priority", {})
    guard = record.get("fluency_guard") or {}
    try:
        tokenizer.fluency_guard = ({**guard, "table": base64.b64decode(guard["table"], validate=True)}
                                   if isinstance(guard.get("table"), str) else {})
    except binascii.Error:
        tokenizer.fluency_guard = {}
    model = Decoder(record["size"], len(tokenizer), record.get("network"))
    model.load_state_dict(record["model"])
    return model.to(device).eval(), tokenizer, device


@torch.no_grad()
def prompt_preferences(loaded, prompt, history, system, drafts):
    """Compare each draft's likelihood with and without the user's request."""
    model, tokenizer, device = loaded
    turns = tuple((turn["role"], turn["text"]) for turn in history)
    prefixes = (pack_prefix(tokenizer, model.context, prompt, system=system, history=turns),
                pack_prefix(tokenizer, model.context, "", system=system, history=turns))
    texts = list(dict.fromkeys(text for text, _ in drafts if text))
    if not texts:
        return {}
    rows = []
    ranges = []
    for text in texts:
        answer = tokenizer.encode(text)[:min(64, model.context - len(prefixes[0]) + 1)]
        if not answer:
            answer = [EOS]
        for prefix in prefixes:
            rows.append([*prefix, *answer[:-1]])
            ranges.append((len(prefix) - 1, answer))
    width = max(map(len, rows))
    ids = torch.tensor([row + [PAD] * (width - len(row)) for row in rows], device=device)
    hidden, _ = model.hidden(ids)
    scores = []
    for row, (offset, answer) in enumerate(ranges):
        prediction = model.logits(hidden[row, offset: offset + len(answer)]).float()
        scores.append(-F.cross_entropy(prediction, torch.tensor(answer, device=device)))
    likelihoods = torch.stack(scores).tolist()
    return {text: (likelihoods[i], likelihoods[i] - likelihoods[i + 1])
            for i, text in zip(range(0, len(likelihoods), 2), texts)}


@torch.no_grad()
def choose_keyword_views(loaded, keywords, count):
    """Choose useful views of the user's own words by initial decoder confidence."""
    model, tokenizer, device = loaded
    weights = getattr(tokenizer, "topic_priority", {})
    words = [word for word in dict.fromkeys(keywords) if word in weights][:10]
    if not words or count < 1:
        return []
    views = list(dict.fromkeys([" ".join(words[:2]), *words]))
    rows = [pack_prefix(tokenizer, model.context, view) for view in views]
    width = max(map(len, rows))
    ids = torch.tensor([row + [PAD] * (width - len(row)) for row in rows], device=device)
    hidden, _ = model.hidden(ids)
    ends = torch.stack([hidden[i, len(row) - 1] for i, row in enumerate(rows)])
    probs = F.softmax(model.logits(ends).float(), dim=-1)[:, BYTE:]
    strength = probs.max(dim=1).values.tolist()
    ranked = [(view, value * max(weights.get(word, 1) for word in view.split()))
              for value, view in zip(strength, views) if value >= .30]
    ordered = [view for view, _ in sorted(ranked, key=lambda row: row[1], reverse=True)]
    if len(words) <= 2:
        ordered = [views[0], *ordered]
    return list(dict.fromkeys(ordered))[:count]


@torch.no_grad()
def decode(loaded, prompt, history, system, evidence, options, count, accept=None, transcript=False,
           dialogue=False, constrain_words=True, stable=False):
    model, tokenizer, device = loaded
    conversation = tuple((turn["role"], turn["text"]) for turn in history)
    primary = pack_prefix(tokenizer, model.context, prompt, evidence, system, conversation)

    def plain_prefix(log_style):
        def line(role, text=""):
            speaker = "User" if role == "user" else "Assistant"
            timestamp = "[01/01/2025 12:00] " if log_style else ""
            return f"{timestamp}{speaker}: " + " ".join(text.split())
        budget = model.context * 2 // 3
        tail = tokenizer.encode("\n" + line("assistant").rstrip())
        user = tokenizer.encode(line("user", prompt))
        room = budget - len(tail) - 1
        if len(user) > room:
            front = min(16, room // 2)
            user = user[:front] + user[-(room - front):]
        room -= len(user)
        notes = [part for part in (system if system != BASE_STYLE else "", evidence) if part]
        earlier = "\n".join([*(line("user", part) for part in notes),
                             *(line(role, text) for role, text in conversation[-4:])])
        past = tokenizer.encode(earlier + "\n")[-room:] if earlier and room else []
        return [BOS, *past, *user, *tail]

    prefixes = [plain_prefix(False), plain_prefix(True), primary] if transcript else [primary]
    if dialogue and count > 1:
        normalized = prompt[:1].upper() + prompt[1:]
        if re.match(r"^(?:what|when|where|why|who|how|do|does|did|can|could|will|would|is|are|have)\b",
                    normalized, re.I) and not normalized.endswith((".", "!", "?")):
            normalized += "?"
        alternate = pack_prefix(tokenizer, model.context, normalized, evidence, system, conversation)
        if alternate != primary:
            prefixes.append(alternate)
    contexts = {}
    rng = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(options["seed"])
    drafts = []
    word_decoder = WordDecoder(tokenizer, prompt, evidence) if constrain_words and getattr(tokenizer, "lexicon", ()) else None
    bounds = [index for index, symbol in enumerate(tokenizer.symbols)
              if index >= BYTE and (b"\n" in symbol or b"\r" in symbol or b"[" in symbol)] if transcript else []
    start_pieces = [index for index, symbol in enumerate(tokenizer.symbols)
                    if index >= BYTE and (first_char := symbol.lstrip()[:1]).isascii()
                    and first_char and not first_char.isalpha()] if transcript else []
    direct_starts = [index for index, symbol in enumerate(tokenizer.symbols)
                     if symbol.strip().lower() in (b"i", b"im", b"i'm", b"yes", b"no", b"yeah", b"sure", b"nah")]
    direct_question = bool(re.match(r"^(?:how (?:are|is)|do|did|can|could|will|would|is|are|have)\b", prompt, re.I))
    expect_number = bool(re.search(r"\d|\b(?:how many|when|what time|how much)\b", prompt, re.I))
    for draft in range(count):
        slot = draft % len(prefixes)
        prefix = prefixes[slot]
        if slot not in contexts:
            ids = torch.tensor([prefix], device=device)
            first, cache = model.hidden(ids, keep=True)
            positions = evidence_positions(prefix)
            keys = model.copy_key(first[:, positions]) if positions else None
            source_ids = ids[0, positions] if positions else None
            sources = source_ids.tolist() if source_ids is not None else []
            mask = torch.ones((1, len(positions)), dtype=torch.bool, device=device)
            contexts[slot] = (first, cache, keys, source_ids, sources, mask)
        first, state, keys, source_ids, sources, mask = contexts[slot]
        last = first[:, -1]
        output = []
        word = b""
        complete = 0
        limit = min(options["max_tokens"], model.context - len(prefix))
        for step in range(limit):
            logits = model.logits(last)[0].float()
            can_end = bool(output) and (not word_decoder or word_decoder.complete(word))
            if transcript and can_end:
                words = reply_words(tokenizer.decode(output))
                can_end = len(words) >= 3 or bool(words and words[0] in {"yes", "no", "yeah", "nah", "sure", "hi", "hey"})
            scores = logits.clone()
            scores[:BYTE] = -torch.inf
            if can_end:
                scores[EOS] = logits[EOS]
            if bounds:
                if can_end:
                    scores[EOS] = torch.logsumexp(scores[[EOS, *bounds]], dim=0)
                scores[bounds] = -torch.inf
            probabilities = F.softmax(scores, dim=-1)
            if keys is not None:
                weights, gate = model.copy_distribution(last, keys, mask)
                if len(output) >= 2:
                    prior = output[-2:]
                    consecutive = [index for index in range(2, len(sources)) if sources[index - 2:index] == prior]
                    if consecutive:
                        weights[0, consecutive] *= 3.2
                        weights /= weights.sum(dim=-1, keepdim=True)
                probabilities *= 1 - gate[0, 0]
                probabilities.scatter_add_(0, source_ids, weights[0] * gate[0, 0])
            scores = probabilities.clamp_min(1e-30).log()
            scores[:BYTE] = -torch.inf
            if can_end:
                scores[EOS] = probabilities[EOS].clamp_min(1e-30).log()
            if bounds:
                scores[bounds] = -torch.inf
            if transcript and step <= 1 and not reply_words(tokenizer.decode(output)):
                if not expect_number:
                    scores[start_pieces] = -torch.inf
                if direct_question and direct_starts:
                    scores[direct_starts] += 1.15
            if len(output) >= 3:
                tail = tuple(output[-2:])
                for a, b, c in zip(output, output[1:], output[2:]):
                    if (a, b) == tail:
                        scores[c] = -torch.inf
            for token in {token for token in output[-20:] if token >= FIRST_MERGE}:
                scores[token] -= .35
            k = min(options["top_k"], len(scores))
            values, indices = torch.topk(scores, min(max(96, k), len(scores)) if word_decoder else k)
            if word_decoder:
                choices = [index for index, (value, token) in enumerate(zip(values.tolist(), indices.tolist()))
                           if math.isfinite(value) and word_decoder.advance(word, token) is not None][:k]
                if not choices:
                    choices = [token for token, value in enumerate(scores.tolist())
                               if math.isfinite(value) and word_decoder.advance(word, token) is not None]
                    if not choices:
                        break
                    values, positions = torch.topk(scores[choices], min(k, len(choices)))
                    indices = torch.tensor(choices, device=device)[positions]
                else:
                    values, indices = values[choices], indices[choices]
            if not math.isfinite(float(values[0])):
                break
            temperature = min(.75, options["temperature"])
            if stable and 0 < temperature <= .35:
                temperature = 0 if draft == 0 else min(.48, temperature + .035 * (draft - 1))
            elif draft and temperature:
                temperature = min(.8, temperature + .10 * (draft % 4))
            if not temperature:
                token = int(indices[0])
            else:
                sampling = F.softmax(values / temperature, dim=-1)
                token = int(indices[int(torch.multinomial(sampling.cpu() if device.type != "cuda" else sampling,
                                                          1, generator=rng))])
            if token == EOS:
                break
            output.append(token)
            if word_decoder:
                word = word_decoder.advance(word, token)
                if word_decoder.complete(word):
                    complete = len(output)
            if step + 1 < limit:
                hidden, state = model.hidden(torch.tensor([[token]], device=device), state, keep=True)
                last = hidden[:, -1]
        if word_decoder:
            output = output[:complete]
        text = clean_reply(tokenizer.decode(output))
        if text:
            drafts.append((text, len(output)))
            if accept is not None and accept(text):
                break
    return drafts
