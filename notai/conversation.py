import ast
import operator
import re
from fractions import Fraction

from .lexical import terms


_REFERENT = re.compile(
    r"(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?"
    r"(?:answer(?:\s+to)?|respond(?:\s+to)?|solve|explain|do|check)\s+"
    r"(?:these|those|this|that|them|the following|my questions|the questions)"
    r"(?:\s+(?:correctly|please|for me|questions|problems|examples))*[.!?\s]*",
    re.I,
)
_MATERIAL = re.compile(
    r"\b(?:answer|solve|read|explain|check)\b.{0,50}\b(?:screenshot|image|attachment|picture)\b",
    re.I,
)
_SHORT_CONTEXT = {"hello", "hey", "hi", "yes", "no", "okay", "ok", "thanks", "sure", "thank you"}
_QUERY_FILLER = {"answer", "correctly", "check", "question", "please", "tell", "show", "hey", "hi"}
_EXPRESSION = re.compile(
    r"(?:(?:what(?:'s| is)|calculate|compute|evaluate|solve)\s+)?([0-9.()+*/^%×÷−\s-]{3,88})[?=]?\s*",
    re.I,
)
_OPERATIONS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
}


def missing_material(prompt, history):
    stripped = prompt.strip()
    if not (_REFERENT.fullmatch(stripped) or (len(stripped) < 150 and _MATERIAL.search(stripped))):
        return False
    for turn in history[-6:]:
        value = turn["text"].strip()
        if turn["role"] == "user":
            content = value.casefold().strip(".!? ")
            substantive = len(terms(value)) >= (2 if "?" in value else 3)
            if content not in _SHORT_CONTEXT and not _REFERENT.fullmatch(value) and substantive:
                return False
        elif value.count("?") >= 2 or re.search(r"(?m)^\s*2[.)]\s", value):
            return False
    return True


def relevant_passages(ranked, prompt, context):
    keywords = set(terms(prompt)) - _QUERY_FILLER
    previous = set(terms(context)) - _QUERY_FILLER
    selected = []
    for row in ranked:
        hits = keywords.intersection(row["hits"])
        if row["exact"] or len(hits) >= 2:
            selected.append(row)
        elif len(keywords) <= 2 and hits:
            selected.append(row)
        elif not hits and len(keywords) <= 2 and previous:
            row_terms = set(terms(" ".join((row["question"], row["title"], row["body"]))))
            if len(previous.intersection(row_terms)) >= 2:
                selected.append(row)
    return selected


def arithmetic_answer(prompt):
    match = _EXPRESSION.fullmatch(prompt.strip())
    if not match:
        return ""
    original = match[1].strip().rstrip(".")
    expression = original.replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "**")

    def evaluate(node, depth=0):
        if depth > 16:
            raise ValueError
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(ast.get_source_segment(expression, node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand, depth + 1)
            return -value if isinstance(node.op, ast.USub) else value
        if not isinstance(node, ast.BinOp) or type(node.op) not in _OPERATIONS:
            raise ValueError
        left, right = evaluate(node.left, depth + 1), evaluate(node.right, depth + 1)
        if isinstance(node.op, ast.Pow) and (right.denominator != 1 or abs(right) > 24):
            raise ValueError
        if max(abs(left.numerator), left.denominator, abs(right.numerator), right.denominator) > 10**55:
            raise ValueError
        return _OPERATIONS[type(node.op)](left, right)

    try:
        body = ast.parse(expression, mode="eval").body
        if not isinstance(body, ast.BinOp):
            return ""
        result = evaluate(body)
    except ZeroDivisionError:
        return "That expression divides by zero, so it is undefined."
    except (SyntaxError, ValueError, OverflowError):
        return ""
    return f"{original} = {result}"


def prompt_context(prompt):
    """Split user-provided notes from their request without searching files."""
    match = re.match(
        r"\A[ \t]*(?:notes|reference|context|passage|text|source)\s*:[ \t]*(.*?)\r?\n"
        r"[ \t]*(?:question|request|prompt|task)\s*:[ \t]*(\S.*)\Z", prompt, re.I | re.S
    )
    if match and match[1].strip():
        return match[2].strip(), match[1].strip()
    return prompt, ""


def prompt_keywords(prompt):
    """Keep the request's content words as a second view of a long prompt."""
    prompt = re.sub(r"\bwhat['’]s\b", "what is", prompt, flags=re.I)
    prompt = re.sub(r"\bmic\b", "microphone", prompt, flags=re.I)
    prompt = re.sub(r"\bvocabulary\b", "words", prompt, flags=re.I)
    prompt = re.sub(r"\blivestream\b", "stream", prompt, flags=re.I)
    prompt = re.sub(r"\b(?:plushie|stuffed animal|stuffed toy|stuffed bear|soft toy)\b", "plush toy", prompt, flags=re.I)
    prompt = re.sub(r"\bplush\b(?!\s+toy\b)", "plush toy", prompt, flags=re.I)
    return [word for word in terms(prompt) if len(word) >= 3 and word not in {
        "check", "choose", "decide", "best", "suggest", "give", "find", "take", "look", "start",
        "old", "new", "single", "clean", "spare", "extra", "left", "next", "second", "small", "few", "couple",
    }]
