"""Fail-closed executable verifier for the synthetic coding tasks."""
from __future__ import annotations

import ast
import string
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any

from .tasks import CodingTask, EnglishTask

DENIED = (
    ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.With,
    ast.AsyncWith, ast.Lambda, ast.Global, ast.Nonlocal, ast.While, ast.For,
    ast.AsyncFor, ast.Try, ast.Raise, ast.Delete,
)
SAFE_CALLS = {"sum", "len", "abs", "min", "max", "bool", "int", "str"}
SAFE_BUILTINS = {name: __builtins__[name] for name in SAFE_CALLS} if isinstance(__builtins__, dict) else {name: getattr(__builtins__, name) for name in SAFE_CALLS}


@dataclass(frozen=True)
class Evaluation:
    status: str
    passed: bool
    tests_passed: int
    tests_total: int
    pass_fraction: float
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_source(source: str, entry_point: str) -> ast.Module:
    if len(source.encode("utf-8")) > 2048:
        raise ValueError("source too large")
    tree = ast.parse(source)
    functions = []
    for top in tree.body:
        if isinstance(top, ast.Expr) and isinstance(top.value, ast.Constant) and isinstance(top.value.value, str):
            continue
        if isinstance(top, ast.FunctionDef):
            functions.append(top)
            continue
        raise ValueError("top level may contain only the requested function and comments")
    if len(functions) != 1 or functions[0].name != entry_point:
        raise ValueError("required function missing or extra function present")
    for node in ast.walk(tree):
        if isinstance(node, DENIED):
            raise ValueError(f"disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("dunder name disallowed")
        if isinstance(node, ast.Attribute):
            raise ValueError("attribute access disallowed")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_CALLS:
                raise ValueError("unsafe call")
            if node.func.id == entry_point:
                raise ValueError("recursion disallowed")
    return tree


def evaluate_source(task: CodingTask, source: str) -> Evaluation:
    try:
        tree = validate_source(source, task.entry_point)
        namespace: dict[str, Any] = {"__builtins__": SAFE_BUILTINS}
        exec(compile(tree, "candidate.py", "exec"), namespace)
        function = namespace[task.entry_point]
    except (SyntaxError, ValueError, TypeError, KeyError) as error:
        return Evaluation("invalid", False, 0, len(task.cases), 0.0, str(error))
    passed = 0
    for arguments, expected in task.cases:
        try:
            actual = function(*arguments)
            passed += int(type(actual) is type(expected) and actual == expected)
        except Exception:
            pass
    total = len(task.cases)
    return Evaluation(
        "passed" if passed == total else "failed",
        passed == total,
        passed,
        total,
        passed / total,
    )


def completion_is_parseable(task: CodingTask, completion: str) -> bool:
    try:
        validate_source(task.prompt + completion, task.entry_point)
        return bool(completion.endswith("\n"))
    except (SyntaxError, ValueError):
        return False


def normalize_english_answer(text: str) -> str:
    """Return the first-line English answer, lowercased and stripped.

    Leading/trailing whitespace and punctuation are removed. Internal spaces
    stay in place, so a repeated answer such as ``"mat mat"`` does not collapse
    to ``"mat"``.
    """
    first_line = text.replace("\r\n", "\n").replace("\r", "\n").split("\n", 1)[0]
    return first_line.strip().lower().strip(string.punctuation).strip()


def evaluate_english_completion(task: EnglishTask, completion: str) -> Evaluation:
    """Exact-match an English completion after first-line normalization.

    ``passed`` is the exact-match flag. ``pass_fraction`` is 1.0 on a match and
    0.0 otherwise. Validity follows the existing status convention: an empty
    normalized answer is ``invalid``; a non-empty answer is valid even when it
    fails to match.
    """
    normalized = normalize_english_answer(completion)
    expected = {normalize_english_answer(answer) for answer in task.expected_answers}
    if not normalized:
        return Evaluation("invalid", False, 0, 1, 0.0, "empty answer")
    matched = normalized in expected
    return Evaluation(
        "passed" if matched else "failed",
        matched,
        int(matched),
        1,
        1.0 if matched else 0.0,
    )


def evaluate_completion(task: CodingTask | EnglishTask, completion: str) -> Evaluation:
    """Score a completion for either a Python coding task or an English task."""
    if isinstance(task, EnglishTask):
        return evaluate_english_completion(task, completion)
    if isinstance(task, CodingTask):
        return evaluate_source(task, task.prompt + completion)
    raise TypeError(f"unsupported task type: {type(task).__name__}")


def _single_alphabetic_word(text: str) -> bool:
    return bool(text) and text.isalpha()


def _plural_shape_bonus(pred: str, expected: str) -> float:
    if pred.endswith("s") and expected.endswith("s"):
        pred_stem = pred[:-1]
        expected_stem = expected[:-1]
        if pred_stem and expected_stem and (
            pred_stem.startswith(expected_stem) or expected_stem.startswith(pred_stem)
        ):
            return 0.10
    if len(pred) >= 2 and len(expected) >= 2 and pred[:2] == expected[:2]:
        return 0.05
    return 0.0


def shaped_english_score(completion: str, expected_answers: tuple[str, ...]) -> float:
    """Partial-credit English score. Exact match stays 1.0; wrong answers cap at 0.85."""
    pred = normalize_english_answer(completion)
    expected_norm = tuple(normalize_english_answer(answer) for answer in expected_answers)
    if pred and pred in expected_norm:
        return 1.0
    if not pred:
        return 0.0
    best = 0.0
    for expected in expected_norm:
        if not expected:
            continue
        base = 0.10 if _single_alphabetic_word(pred) else 0.05
        ratio = SequenceMatcher(None, pred, expected).ratio()
        score = min(0.85, base + 0.65 * ratio + _plural_shape_bonus(pred, expected))
        best = max(best, score)
    return best


def reward_from_evaluation(
    evaluation: Evaluation | dict[str, Any],
    *,
    mode: str = "case-fraction",
    invalid_penalty: float = -0.1,
    exact_bonus: float = 0.0,
    prediction: str | None = None,
    expected_answers: tuple[str, ...] | None = None,
) -> float:
    """Map an Evaluation or its dict form onto the existing RL reward scale."""
    payload = evaluation.to_dict() if isinstance(evaluation, Evaluation) else evaluation
    passed = bool(payload["passed"])
    status = str(payload["status"])
    pass_fraction = float(payload["pass_fraction"])
    if mode == "binary":
        if passed:
            return 1.0
        return invalid_penalty if status == "invalid" else 0.0
    if mode == "shaped":
        if prediction is None or expected_answers is None:
            raise ValueError("shaped reward requires prediction and expected_answers")
        return shaped_english_score(prediction, expected_answers)
    if mode != "case-fraction":
        raise ValueError(f"unknown reward mode: {mode}")
    penalty = invalid_penalty if status == "invalid" else 0.0
    bonus = exact_bonus if passed else 0.0
    return pass_fraction + bonus + penalty
