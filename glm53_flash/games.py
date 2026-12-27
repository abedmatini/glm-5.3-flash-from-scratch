"""Deterministic Rock-Paper-Scissors and RPSLS task banks.

The suites test rule generalization rather than memorizing a handful of
strings:

* train matchups show only the Player-1-winning direction of each decisive
  pair; confirmation asks the reversed pair (antisymmetry);
* confirmation uses unseen prompt phrasings;
* three-round transcripts are hash-partitioned so confirmation transcripts
  never appear in pretraining, RL, or the other frozen splits.
"""
from __future__ import annotations

import hashlib
import itertools
import random
from dataclasses import dataclass


GAME_DOMAINS = ("rps", "rpsls")
GAME_FAMILIES = ("matchup", "counter", "match")
GAME_SPLITS = ("pretrain", "seen", "dev", "final", "rl", "confirm")

RPS_MOVES = ("rock", "paper", "scissors")
RPSLS_MOVES = ("rock", "paper", "scissors", "lizard", "spock")

# Winner -> frozenset of moves it defeats.
RPS_BEATS = {
    "rock": frozenset({"scissors"}),
    "paper": frozenset({"rock"}),
    "scissors": frozenset({"paper"}),
}
RPSLS_BEATS = {
    "rock": frozenset({"scissors", "lizard"}),
    "paper": frozenset({"rock", "spock"}),
    "scissors": frozenset({"paper", "lizard"}),
    "lizard": frozenset({"paper", "spock"}),
    "spock": frozenset({"rock", "scissors"}),
}

# Canonical directed wins used as the training orientation (Player 1 wins).
RPS_TRAIN_WINS = (("rock", "scissors"), ("paper", "rock"), ("scissors", "paper"))
RPSLS_TRAIN_WINS = (
    ("rock", "scissors"),
    ("rock", "lizard"),
    ("paper", "rock"),
    ("paper", "spock"),
    ("scissors", "paper"),
    ("scissors", "lizard"),
    ("lizard", "paper"),
    ("lizard", "spock"),
    ("spock", "rock"),
    ("spock", "scissors"),
)


@dataclass(frozen=True)
class GameSpec:
    name: str
    title: str
    moves: tuple[str, ...]
    beats: dict[str, frozenset[str]]
    train_wins: tuple[tuple[str, str], ...]


SPECS = {
    "rps": GameSpec("rps", "RPS", RPS_MOVES, RPS_BEATS, RPS_TRAIN_WINS),
    "rpsls": GameSpec("rpsls", "RPSLS", RPSLS_MOVES, RPSLS_BEATS, RPSLS_TRAIN_WINS),
}


@dataclass(frozen=True)
class GameTask:
    task_id: str
    family: str
    domain: str
    prompt: str
    reference_completion: str
    expected_answers: tuple[str, ...]
    kind: str

    @property
    def reference_source(self) -> str:
        return self.prompt + self.reference_completion


def game_spec(domain: str) -> GameSpec:
    try:
        return SPECS[domain]
    except KeyError as error:
        raise ValueError(f"unknown game domain: {domain}") from error


def round_winner(player1: str, player2: str, spec: GameSpec) -> str:
    if player1 not in spec.moves or player2 not in spec.moves:
        raise ValueError(f"illegal move in {player1!r} vs {player2!r}")
    if player1 == player2:
        return "Draw"
    if player2 in spec.beats[player1]:
        return "Player 1"
    if player1 in spec.beats[player2]:
        return "Player 2"
    raise ValueError(f"incomplete rules for {player1!r} vs {player2!r}")


def counters_for(move: str, spec: GameSpec) -> tuple[str, ...]:
    beaten_by = tuple(sorted(candidate for candidate in spec.moves if move in spec.beats[candidate]))
    if not beaten_by:
        raise ValueError(f"no counter for {move}")
    return beaten_by


def counter_answer(move: str, spec: GameSpec) -> str:
    counters = counters_for(move, spec)
    if spec.name == "rps":
        if len(counters) != 1:
            raise ValueError("RPS counters must be unique")
        return counters[0]
    if len(counters) != 2:
        raise ValueError("RPSLS counters must be a pair")
    return f"{counters[0]} {counters[1]}"


def match_winner(rounds: tuple[tuple[str, str], ...], spec: GameSpec) -> str:
    score = {"Player 1": 0, "Player 2": 0}
    for player1, player2 in rounds:
        winner = round_winner(player1, player2, spec)
        if winner != "Draw":
            score[winner] += 1
    if score["Player 1"] > score["Player 2"]:
        return "Player 1"
    if score["Player 2"] > score["Player 1"]:
        return "Player 2"
    return "Draw"


def transcript_key(domain: str, rounds: tuple[tuple[str, str], ...]) -> str:
    body = ";".join(f"{left}-{right}" for left, right in rounds)
    return f"{domain}|{body}"


def transcript_bucket(domain: str, rounds: tuple[tuple[str, str], ...]) -> str:
    digest = hashlib.sha256(transcript_key(domain, rounds).encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 10
    if bucket <= 5:
        return "pretrain"
    if bucket <= 7:
        return "rl"
    if bucket == 8:
        return "dev"
    return "confirm"


def all_transcripts(spec: GameSpec) -> list[tuple[tuple[str, str], ...]]:
    pairs = tuple(itertools.product(spec.moves, spec.moves))
    return [tuple(combo) for combo in itertools.product(pairs, repeat=3)]


def transcripts_for(spec: GameSpec, split: str) -> list[tuple[tuple[str, str], ...]]:
    target = "pretrain" if split in {"pretrain", "seen"} else split
    if target == "final":
        target = "dev"
    selected = [rounds for rounds in all_transcripts(spec) if transcript_bucket(spec.name, rounds) == target]
    selected.sort(key=lambda rounds: transcript_key(spec.name, rounds))
    if not selected:
        raise ValueError(f"no {spec.name} transcripts for split {split}")
    return selected


def _balanced_transcripts(
    spec: GameSpec,
    split: str,
    count: int,
    *,
    seed: int,
) -> list[tuple[tuple[str, str], ...]]:
    buckets: dict[str, list[tuple[tuple[str, str], ...]]] = {"Player 1": [], "Player 2": [], "Draw": []}
    for rounds in transcripts_for(spec, split):
        buckets[match_winner(rounds, spec)].append(rounds)
    rng = random.Random(seed)
    for rows in buckets.values():
        rng.shuffle(rows)
    chosen: list[tuple[tuple[str, str], ...]] = []
    labels = ("Player 1", "Player 2", "Draw")
    index = 0
    while len(chosen) < count:
        label = labels[index % 3]
        pool = buckets[label]
        if pool:
            chosen.append(pool.pop())
        elif not any(buckets.values()):
            raise ValueError(f"not enough {spec.name} {split} transcripts")
        index += 1
        if index > count * 12:
            # Fall back to any remaining transcript if one winner class is thin.
            leftover = [row for rows in buckets.values() for row in rows]
            if not leftover:
                raise ValueError(f"not enough {spec.name} {split} transcripts")
            chosen.append(leftover[0])
            buckets[match_winner(leftover[0], spec)].remove(leftover[0])
    return chosen


def matchup_prompt(spec: GameSpec, player1: str, player2: str, *, phrasing: str) -> str:
    if phrasing == "A":
        return f"{spec.title}\nP1: {player1}\nP2: {player2}\nWinner:"
    if phrasing == "A2":
        return f"{spec.title} round. Player 1 {player1}. Player 2 {player2}. Who wins?"
    if phrasing == "B":
        return f"{spec.title} matchup: {player1} versus {player2}.\nResult:"
    if phrasing == "C":
        return f"In {spec.title}, {player1} is thrown against {player2}. Outcome:"
    raise ValueError(f"unknown matchup phrasing: {phrasing}")


def counter_prompt(spec: GameSpec, move: str, *, phrasing: str) -> str:
    if phrasing == "A":
        if spec.name == "rps":
            return f"{spec.title}\nOpponent: {move}\nCounter:"
        return f"{spec.title}\nOpponent: {move}\nBoth counters, A to Z:"
    if phrasing == "B":
        if spec.name == "rps":
            return f"{spec.title}: name the throw that defeats {move}.\nAnswer:"
        return f"{spec.title}: list both throws that defeat {move}, alphabetical.\nAnswer:"
    if phrasing == "C":
        if spec.name == "rps":
            return f"What is the {spec.title} counter-move to {move}?\nReply:"
        return f"Which two {spec.title} moves beat {move}? Alphabetical, separated by a space.\nReply:"
    raise ValueError(f"unknown counter phrasing: {phrasing}")


def match_prompt(spec: GameSpec, rounds: tuple[tuple[str, str], ...], *, phrasing: str) -> str:
    if phrasing == "A":
        body = "; ".join(
            f"R{index}: {left} vs {right}" for index, (left, right) in enumerate(rounds, 1)
        )
        return f"{spec.title} best of 3\n{body}\nMatch winner:"
    if phrasing == "B":
        body = " ".join(
            f"Round {index} {left}-{right}." for index, (left, right) in enumerate(rounds, 1)
        )
        return f"{spec.title} three rounds. {body}\nWho won the match?"
    if phrasing == "D":
        body = " | ".join(
            f"{left}/{right}" for left, right in rounds
        )
        return f"Score this {spec.title} match: {body}\nFinal winner:"
    raise ValueError(f"unknown match phrasing: {phrasing}")


def make_game_task(
    spec: GameSpec,
    *,
    family: str,
    split: str,
    index: int,
    prompt: str,
    answer: str,
) -> GameTask:
    return GameTask(
        task_id=f"{split}-{spec.name}-{family}-{index:03d}",
        family=family,
        domain=spec.name,
        prompt=prompt,
        reference_completion=f" {answer}\n",
        expected_answers=(answer,),
        kind=family,
    )


def _train_matchup_pairs(spec: GameSpec) -> list[tuple[str, str]]:
    draws = [(move, move) for move in spec.moves[:-1]]  # hold out the last draw
    return list(spec.train_wins) + draws


def _confirm_matchup_pairs(spec: GameSpec) -> list[tuple[str, str]]:
    reversed_pairs = [(right, left) for left, right in spec.train_wins]
    held_draw = (spec.moves[-1], spec.moves[-1])
    return reversed_pairs + [held_draw]


def _dev_matchup_pairs(spec: GameSpec) -> list[tuple[str, str]]:
    # Unseen phrasing on training orientations, never the reversed confirm pairs.
    return list(spec.train_wins[:3]) + [(spec.moves[0], spec.moves[0])]


def _rl_matchup_pairs(spec: GameSpec) -> list[tuple[str, str]]:
    return list(spec.train_wins) + [(move, move) for move in spec.moves]


def _matchup_bank(spec: GameSpec, split: str) -> list[tuple[str, str, str]]:
    if split in {"pretrain", "seen"}:
        phrasing_cycle = ("A", "A2")
        pairs = _train_matchup_pairs(spec)
    elif split == "rl":
        phrasing_cycle = ("A", "A2")
        pairs = _rl_matchup_pairs(spec)
    elif split in {"dev", "final"}:
        phrasing_cycle = ("C",)
        pairs = _dev_matchup_pairs(spec)
    elif split == "confirm":
        phrasing_cycle = ("B",)
        pairs = _confirm_matchup_pairs(spec)
    else:
        raise ValueError(f"unknown split: {split}")
    items = []
    for index, (player1, player2) in enumerate(pairs):
        phrasing = phrasing_cycle[index % len(phrasing_cycle)]
        items.append((player1, player2, phrasing))
    return items


def _counter_bank(spec: GameSpec, split: str) -> list[tuple[str, str]]:
    if split in {"pretrain", "seen", "rl"}:
        return [(move, "A") for move in spec.moves]
    if split in {"dev", "final"}:
        return [(move, "B") for move in spec.moves]
    if split == "confirm":
        return [(move, "C") for move in spec.moves]
    raise ValueError(f"unknown split: {split}")


def frozen_game_tasks(domain: str, split: str, *, per_family: int = 4) -> list[GameTask]:
    if split not in GAME_SPLITS:
        raise ValueError(f"unknown split: {split}")
    spec = game_spec(domain)
    tasks: list[GameTask] = []

    matchups = _matchup_bank(spec, split)
    if split == "confirm":
        # Repeat reversed pairs under a second unseen phrasing so the confirm
        # set is large enough without leaking training orientations.
        extra = [(left, right, "C") for left, right, _ in matchups]
        matchups = matchups + extra
    if per_family > len(matchups) and split != "pretrain":
        # Cycle items rather than inventing new pairs.
        matchups = [matchups[index % len(matchups)] for index in range(per_family)]
    matchup_count = len(matchups) if split in {"pretrain", "seen"} else per_family
    for index in range(matchup_count):
        player1, player2, phrasing = matchups[index % len(matchups)]
        tasks.append(make_game_task(
            spec,
            family="matchup",
            split=split,
            index=index,
            prompt=matchup_prompt(spec, player1, player2, phrasing=phrasing),
            answer=round_winner(player1, player2, spec),
        ))

    counters = _counter_bank(spec, split)
    counter_count = len(counters) if split in {"pretrain", "seen"} else per_family
    for index in range(counter_count):
        move, phrasing = counters[index % len(counters)]
        tasks.append(make_game_task(
            spec,
            family="counter",
            split=split,
            index=index,
            prompt=counter_prompt(spec, move, phrasing=phrasing),
            answer=counter_answer(move, spec),
        ))

    match_count = 12 if split in {"pretrain", "seen"} else per_family
    seed = {"pretrain": 42, "seen": 42, "dev": 1701, "final": 2909, "rl": 3907, "confirm": 8123}[split]
    transcripts = _balanced_transcripts(spec, split, match_count, seed=seed + sum(map(ord, spec.name)))
    if split in {"pretrain", "seen", "rl"}:
        match_phrasing = "A"
    elif split == "confirm":
        match_phrasing = "D"
    else:
        match_phrasing = "B"
    for index, rounds in enumerate(transcripts):
        tasks.append(make_game_task(
            spec,
            family="match",
            split=split,
            index=index,
            prompt=match_prompt(spec, rounds, phrasing=match_phrasing),
            answer=match_winner(rounds, spec),
        ))
    return tasks


def game_pretraining_text(domain: str, index: int, *, seed: int = 42) -> str:
    spec = game_spec(domain)
    rng = random.Random(seed * 10_000_019 + index + sum(map(ord, domain)))
    family = GAME_FAMILIES[rng.randrange(len(GAME_FAMILIES))]
    if family == "matchup":
        pairs = _train_matchup_pairs(spec)
        player1, player2 = pairs[rng.randrange(len(pairs))]
        phrasing = ("A", "A2")[rng.randrange(2)]
        task = make_game_task(
            spec, family=family, split="pretrain", index=index,
            prompt=matchup_prompt(spec, player1, player2, phrasing=phrasing),
            answer=round_winner(player1, player2, spec),
        )
    elif family == "counter":
        move = spec.moves[rng.randrange(len(spec.moves))]
        task = make_game_task(
            spec, family=family, split="pretrain", index=index,
            prompt=counter_prompt(spec, move, phrasing="A"),
            answer=counter_answer(move, spec),
        )
    else:
        transcripts = transcripts_for(spec, "pretrain")
        rounds = transcripts[rng.randrange(len(transcripts))]
        task = make_game_task(
            spec, family=family, split="pretrain", index=index,
            prompt=match_prompt(spec, rounds, phrasing="A"),
            answer=match_winner(rounds, spec),
        )
    return task.reference_source


def sample_game_pretrain_texts(domain: str, count: int, *, seed: int = 42) -> list[str]:
    if count < 0:
        raise ValueError("count must be non-negative")
    return [game_pretraining_text(domain, index, seed=seed) for index in range(count)]


def is_short_answer_task(task: object) -> bool:
    return isinstance(task, GameTask)
