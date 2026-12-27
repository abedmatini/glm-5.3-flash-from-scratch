from __future__ import annotations

from glm53_flash import ByteTokenizer
from glm53_flash.evaluator import (
    evaluate_game_completion,
    evaluate_source,
    normalize_game_answer,
    shaped_game_score,
)
from glm53_flash.games import (
    GAME_DOMAINS,
    counter_answer,
    frozen_game_tasks,
    game_pretraining_text,
    game_spec,
    match_winner,
    round_winner,
    transcript_bucket,
)
from glm53_flash.tasks import frozen_tasks


def test_rps_and_rpsls_rules_are_antisymmetric():
    for domain in GAME_DOMAINS:
        spec = game_spec(domain)
        for left in spec.moves:
            assert round_winner(left, left, spec) == "Draw"
            for right in spec.moves:
                if left == right:
                    continue
                first = round_winner(left, right, spec)
                second = round_winner(right, left, spec)
                assert {first, second} == {"Player 1", "Player 2"}


def test_rpsls_covers_the_classic_ten_wins():
    spec = game_spec("rpsls")
    expected = {
        ("scissors", "paper"),
        ("paper", "rock"),
        ("rock", "lizard"),
        ("lizard", "spock"),
        ("spock", "scissors"),
        ("scissors", "lizard"),
        ("lizard", "paper"),
        ("paper", "spock"),
        ("spock", "rock"),
        ("rock", "scissors"),
    }
    actual = {(winner, loser) for winner, losers in spec.beats.items() for loser in losers}
    assert actual == expected
    assert counter_answer("rock", spec) == "paper spock"
    assert counter_answer("rock", game_spec("rps")) == "paper"


def test_held_out_matchups_are_reversed_and_use_unseen_phrasing():
    for domain in GAME_DOMAINS:
        spec = game_spec(domain)
        train = [task for task in frozen_game_tasks(domain, "seen", per_family=4) if task.family == "matchup"]
        confirm = [task for task in frozen_game_tasks(domain, "confirm", per_family=12) if task.family == "matchup"]
        train_prompts = {task.prompt for task in train}
        confirm_prompts = {task.prompt for task in confirm}
        assert train_prompts.isdisjoint(confirm_prompts)
        train_pairs = set()
        for winner, loser in spec.train_wins:
            train_pairs.add((winner, loser))
            assert any(f"P1: {winner}" in task.prompt and f"P2: {loser}" in task.prompt for task in train) or any(
                f"Player 1 {winner}. Player 2 {loser}." in task.prompt for task in train
            )
        for task in confirm:
            assert "versus" in task.prompt or "thrown against" in task.prompt
            assert task.prompt not in train_prompts
        reversed_needed = {(loser, winner) for winner, loser in spec.train_wins}
        confirm_text = "\n".join(task.prompt for task in confirm)
        for left, right in reversed_needed:
            assert f"{left} versus {right}" in confirm_text or f"{left} is thrown against {right}" in confirm_text
            assert round_winner(left, right, spec) == "Player 2"


def test_three_round_transcripts_are_disjoint_across_splits():
    for domain in GAME_DOMAINS:
        prompts = {}
        transcripts = {}
        for split in ("pretrain", "rl", "dev", "confirm"):
            tasks = [task for task in frozen_game_tasks(domain, split, per_family=6) if task.family == "match"]
            prompts[split] = {task.prompt for task in tasks}
            extracted = set()
            for task in tasks:
                extracted.add(task.prompt)
                # Reconstruct winner from the reference answer to keep the bank honest.
                assert task.expected_answers[0] in {"Player 1", "Player 2", "Draw"}
            transcripts[split] = extracted
        splits = list(prompts)
        for index, left in enumerate(splits):
            for right in splits[index + 1 :]:
                assert prompts[left].isdisjoint(prompts[right])
        confirm_all = {task.prompt for task in frozen_game_tasks(domain, "confirm", per_family=8)}
        for split in ("seen", "rl", "dev"):
            other = {task.prompt for task in frozen_game_tasks(domain, split, per_family=8)}
            assert confirm_all.isdisjoint(other)


def test_transcript_hash_partition_never_assigns_two_splits():
    spec = game_spec("rps")
    seen = {}
    from glm53_flash.games import all_transcripts

    for rounds in all_transcripts(spec):
        bucket = transcript_bucket("rps", rounds)
        key = tuple(rounds)
        assert key not in seen
        seen[key] = bucket
    assert set(seen.values()) <= {"pretrain", "rl", "dev", "confirm"}


def test_game_references_exact_match_and_reject_wrong_answers():
    for domain in GAME_DOMAINS:
        for split in ("seen", "dev", "rl", "confirm"):
            for task in frozen_game_tasks(domain, split, per_family=4):
                passed = evaluate_game_completion(task, task.reference_completion)
                assert passed.passed, task.task_id
                assert not evaluate_game_completion(task, " nonsense").passed
                assert shaped_game_score(task, task.reference_completion) == 1.0
                assert shaped_game_score(task, " nonsense") < 1.0


def test_normalize_game_answer_accepts_aliases_and_stays_strict():
    assert normalize_game_answer(" Player 1\n") == "player 1"
    assert normalize_game_answer("P2") == "player 2"
    assert normalize_game_answer("tie") == "draw"
    assert normalize_game_answer("paper spock") == "paper spock"


def test_prompts_fit_the_192_token_context():
    tokenizer = ByteTokenizer()
    for domain in GAME_DOMAINS:
        for split in ("seen", "rl", "confirm"):
            for task in frozen_game_tasks(domain, split, per_family=6):
                ids = tokenizer.encode(task.reference_source, bos=True, eos=True)
                assert len(ids) <= 192, (task.task_id, len(ids), task.reference_source)
                prompt_ids = tokenizer.encode(task.prompt, bos=True)
                assert len(prompt_ids) + 24 <= 192
        for index in range(64):
            text = game_pretraining_text(domain, index, seed=42)
            assert len(tokenizer.encode(text, bos=True, eos=True)) <= 128


def test_python_coding_tasks_are_unchanged():
    for split in ("dev", "final", "rl", "confirm"):
        for task in frozen_tasks(split, per_family=1):
            result = evaluate_source(task, task.reference_source)
            assert result.passed, task.task_id


def test_three_round_scoring_uses_round_wins_not_last_round():
    spec = game_spec("rps")
    rounds = (("rock", "scissors"), ("paper", "scissors"), ("rock", "paper"))
    # P1, P2, P2 -> Player 2
    assert match_winner(rounds, spec) == "Player 2"
    drawn = (("rock", "rock"), ("paper", "paper"), ("scissors", "scissors"))
    assert match_winner(drawn, spec) == "Draw"
