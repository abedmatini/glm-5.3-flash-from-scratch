"""Fail-closed executable verifier for the synthetic coding tasks."""
from __future__ import annotations

import ast
import string
from dataclasses import asdict, dataclass
from typing import Any

from .games import GameTask, game_spec
from .tasks import CodingTask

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


_WINNER_ALIASES = {
    "player 1": "player 1",
    "player1": "player 1",
    "p1": "player 1",
    "player 2": "player 2",
    "player2": "player 2",
    "p2": "player 2",
    "draw": "draw",
    "tie": "draw",
}


def normalize_game_answer(text: str) -> str:
    """Return the first-line game answer, lowercased and punctuation-stripped."""
    first_line = text.replace("\r\n", "\n").replace("\r", "\n").split("\n", 1)[0]
    cleaned = first_line.strip().lower().strip(string.punctuation).strip()
    collapsed = " ".join(cleaned.replace("-", " ").split())
    return _WINNER_ALIASES.get(collapsed, collapsed)


def evaluate_game_completion(task: GameTask, completion: str) -> Evaluation:
    """Exact-match a game completion after first-line normalization."""
    normalized = normalize_game_answer(completion)
    expected = {normalize_game_answer(answer) for answer in task.expected_answers}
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


def evaluate_completion(task: CodingTask | GameTask, completion: str) -> Evaluation:
    """Score a completion for either a Python coding task or a game task."""
    if isinstance(task, GameTask):
        return evaluate_game_completion(task, completion)
    if isinstance(task, CodingTask):
        return evaluate_source(task, task.prompt + completion)
    raise TypeError(f"unsupported task type: {type(task).__name__}")


def _legal_game_tokens(task: GameTask) -> set[str]:
    spec = game_spec(task.domain)
    tokens = {normalize_game_answer(move) for move in spec.moves}
    tokens.update({"player 1", "player 2", "draw"})
    return tokens


def shaped_game_score(task: GameTask, completion: str) -> float:
    """Partial-credit game score. Exact match stays 1.0; wrong answers cap at 0.40."""
    evaluation = evaluate_game_completion(task, completion)
    if evaluation.passed:
        return 1.0
    pred = normalize_game_answer(completion)
    if not pred:
        return 0.0
    expected = normalize_game_answer(task.expected_answers[0])
    legal = _legal_game_tokens(task)
    if pred in legal:
        return 0.25
    pred_parts = pred.split()
    expected_parts = expected.split()
    if pred_parts and all(part in legal for part in pred_parts):
        overlap = len(set(pred_parts) & set(expected_parts))
        return min(0.40, 0.10 + 0.15 * overlap)
    if any(token in pred for token in legal):
        return 0.10
    return 0.0


def reward_from_evaluation(
    evaluation: Evaluation | dict[str, Any],
    *,
    mode: str = "case-fraction",
    invalid_penalty: float = -0.1,
    exact_bonus: float = 0.0,
    task: GameTask | None = None,
    prediction: str | None = None,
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
        if task is None or prediction is None:
            raise ValueError("shaped reward requires a game task and prediction")
        return shaped_game_score(task, prediction)
    if mode != "case-fraction":
        raise ValueError(f"unknown reward mode: {mode}")
    penalty = invalid_penalty if status == "invalid" else 0.0
    bonus = exact_bonus if passed else 0.0
    return pass_fraction + bonus + penalty
