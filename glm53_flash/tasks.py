"""Deterministic synthetic coding corpus and frozen executable evaluations."""
from __future__ import annotations

import random
import string
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class Family:
    name: str
    arguments: str
    descriptions: tuple[str, ...]
    body: str
    cases: tuple[tuple[tuple[Any, ...], Any], ...]


@dataclass(frozen=True)
class CodingTask:
    task_id: str
    family: str
    entry_point: str
    prompt: str
    reference_completion: str
    cases: tuple[tuple[tuple[Any, ...], Any], ...]

    @property
    def reference_source(self) -> str:
        return self.prompt + self.reference_completion


FAMILIES = (
    Family("increment", "x", ("Return x plus one.", "Increase x by one."), "\n    return x + 1\n", (((-3,), -2), ((0,), 1), ((7,), 8))),
    Family("double", "x", ("Return two times x.", "Double the input."), "\n    return x * 2\n", (((-4,), -8), ((0,), 0), ((6,), 12))),
    Family("square", "x", ("Return x squared.", "Multiply x by itself."), "\n    return x * x\n", (((-4,), 16), ((0,), 0), ((5,), 25))),
    Family("absolute", "x", ("Return the absolute value of x.", "Make a negative x positive."), "\n    return -x if x < 0 else x\n", (((-7,), 7), ((0,), 0), ((9,), 9))),
    Family("nonnegative", "x", ("Clamp x to at least zero.", "Return zero when x is negative."), "\n    return x if x > 0 else 0\n", (((-5,), 0), ((0,), 0), ((8,), 8))),
    Family("even", "x", ("Return whether x is even.", "Check divisibility by two."), "\n    return x % 2 == 0\n", (((-3,), False), ((0,), True), ((8,), True))),
    Family("reverse", "text", ("Return text in reverse order.", "Reverse the string."), "\n    return text[::-1]\n", ((('',), ''), (('abc',), 'cba'), (('level',), 'level'))),
    Family("list_sum", "values", ("Return the sum of values.", "Add every number in the list."), "\n    return sum(values)\n", ((([],), 0), (([1, 2, 3],), 6), (([-2, 5],), 3))),
)
FAMILY_BY_NAME = {family.name: family for family in FAMILIES}


def _name(rng: random.Random, prefix: str) -> str:
    suffix = "".join(rng.choice(string.ascii_lowercase) for _ in range(7))
    return f"{prefix}_{suffix}"


def make_task(family: Family, *, split: str, index: int, seed: int) -> CodingTask:
    rng = random.Random((seed + 1) * 1_000_003 + index * 9176 + sum(map(ord, family.name)))
    entry = _name(rng, family.name)
    description = family.descriptions[rng.randrange(len(family.descriptions))]
    prompt = f"# Complete this Python function.\n# {description}\ndef {entry}({family.arguments}):"
    return CodingTask(
        task_id=f"{split}-{family.name}-{index:03d}",
        family=family.name,
        entry_point=entry,
        prompt=prompt,
        reference_completion=family.body,
        cases=family.cases,
    )


def frozen_tasks(split: str, *, per_family: int = 4) -> list[CodingTask]:
    seeds = {"dev": 1701, "final": 2909, "rl": 3907, "confirm": 8123}
    if split not in seeds:
        raise ValueError(f"unknown split: {split}")
    tasks = []
    for family_index, family in enumerate(FAMILIES):
        for index in range(per_family):
            tasks.append(make_task(family, split=split, index=index, seed=seeds[split] + family_index * 53))
    return tasks


def pretraining_text(index: int, *, seed: int = 42) -> str:
    rng = random.Random(seed * 10_000_019 + index)
    family = FAMILIES[rng.randrange(len(FAMILIES))]
    task = make_task(family, split="pretrain", index=index, seed=seed)
    return task.reference_source


# English items are partitioned into disjoint banks. Pre-training samples only
# pretrain_items. The frozen splits dev/final/rl/confirm each own a separate
# cue list, so confirmation prompts never appear in pre-training, RL, or the
# other held-out splits. Each cue has one unambiguous lowercase answer.
ENGLISH_SPLIT_BANKS = {
    "dev": "dev_items",
    "final": "final_items",
    "rl": "rl_items",
    "confirm": "confirm_items",
}


@dataclass(frozen=True)
class EnglishFamily:
    name: str
    pretrain_items: tuple[tuple[str, str], ...]
    dev_items: tuple[tuple[str, str], ...]
    final_items: tuple[tuple[str, str], ...]
    rl_items: tuple[tuple[str, str], ...]
    confirm_items: tuple[tuple[str, str], ...]

    def items_for(self, split: str) -> tuple[tuple[str, str], ...]:
        if split == "pretrain":
            return self.pretrain_items
        bank = ENGLISH_SPLIT_BANKS.get(split)
        if bank is None:
            raise ValueError(f"unknown split: {split}")
        return getattr(self, bank)


@dataclass(frozen=True)
class EnglishTask:
    task_id: str
    family: str
    prompt: str
    reference_completion: str
    expected_answers: tuple[str, ...]

    @property
    def reference_source(self) -> str:
        return self.prompt + self.reference_completion


ENGLISH_FAMILIES = (
    EnglishFamily(
        "opposites",
        pretrain_items=(
            ("hot", "cold"), ("up", "down"), ("big", "small"), ("tall", "short"),
            ("fast", "slow"), ("day", "night"), ("open", "closed"), ("happy", "sad"),
            ("wet", "dry"), ("full", "empty"), ("young", "old"), ("high", "low"),
            ("black", "white"), ("sweet", "sour"), ("smooth", "rough"), ("alive", "dead"),
        ),
        dev_items=(("in", "out"), ("on", "off"), ("near", "far"), ("early", "late")),
        final_items=(("above", "below"), ("inside", "outside"), ("first", "last"), ("always", "never")),
        rl_items=(
            ("start", "stop"), ("push", "pull"), ("clean", "dirty"), ("strong", "weak"),
            ("thick", "thin"), ("wide", "narrow"), ("front", "back"), ("top", "bottom"),
        ),
        confirm_items=(
            ("left", "right"), ("asleep", "awake"), ("buy", "sell"), ("war", "peace"),
            ("noisy", "quiet"), ("true", "false"), ("win", "lose"), ("enter", "exit"),
        ),
    ),
    EnglishFamily(
        "plurals",
        # Regular +s only: plural is always cue + "s". Banks are disjoint.
        pretrain_items=tuple((word, word + "s") for word in (
            "cat", "dog", "book", "car", "tree", "bird", "ball", "cup", "chair", "table",
            "apple", "lamp", "spoon", "clock", "desk", "bed", "bag", "map", "card", "coat",
            "sock", "shirt", "boat", "train", "plane", "road", "park", "hill", "farm", "lake",
            "girl", "boy", "king", "queen", "prince", "sister", "brother", "uncle", "aunt", "cousin",
            "doctor", "teacher", "student", "worker", "farmer", "driver", "pilot", "sailor", "soldier", "artist",
            "singer", "dancer", "writer", "baker", "room", "wall", "floor", "stair", "hall", "shop",
            "store", "bank", "hotel", "tower", "bridge", "tunnel", "market", "village", "forest", "mountain",
            "valley", "field", "stone", "rock", "stick", "rope", "chain", "wheel", "engine", "motor",
            "cable", "pipe", "tube", "brick", "block", "phone", "screen", "camera", "speaker", "printer",
            "keyboard", "computer", "laptop", "tablet", "pencil", "paper", "notebook", "folder", "envelope", "stamp",
            "page", "cover", "title", "word", "name", "number", "color", "sound", "song", "movie",
            "game", "toy", "doll", "kite", "drum", "horn", "bell", "ring", "crown", "sword",
            "shield", "arrow", "flag", "banner", "medal", "coin", "bill", "gift", "moon", "sun",
            "wind", "storm", "wave", "tide", "coast", "shore", "port", "ship", "sail", "mast",
            "deck", "cabin", "horse", "cow",
        )),
        dev_items=tuple((word, word + "s") for word in ("door", "window", "shoe", "hat")),
        final_items=tuple((word, word + "s") for word in ("fork", "plate", "cloud", "island")),
        rl_items=tuple((word, word + "s") for word in (
            "pen", "star", "flower", "river", "street", "garden", "bottle", "ticket",
            "hammer", "jacket", "kettle", "ladder", "mirror", "needle", "orange", "pocket",
        )),
        confirm_items=tuple((word, word + "s") for word in (
            "cookie", "picture", "school", "friend", "letter", "button", "candle", "pillow",
        )),
    ),
    EnglishFamily(
        "completion",
        pretrain_items=(
            ("The cat sat on the", "mat"),
            ("Twinkle twinkle little", "star"),
            ("Humpty Dumpty sat on a", "wall"),
            ("Jack and Jill went up the", "hill"),
            ("Mary had a little", "lamb"),
            ("Baa baa black", "sheep"),
            ("Old MacDonald had a", "farm"),
            ("Row row row your", "boat"),
            ("Grass is", "green"),
            ("The sky is", "blue"),
            ("Snow is", "white"),
            ("We sleep at", "night"),
            ("A week has seven", "days"),
            ("A triangle has three", "sides"),
            ("Bees make", "honey"),
            ("Cows give us", "milk"),
        ),
        dev_items=(
            ("Rain rain go", "away"),
            ("London bridge is falling", "down"),
            ("The wheels on the bus go round and", "round"),
            ("Head shoulders knees and", "toes"),
        ),
        final_items=(
            ("We eat breakfast in the", "morning"),
            ("An hour has sixty", "minutes"),
            ("The sun rises in the", "east"),
            ("A dozen is", "twelve"),
        ),
        rl_items=(
            ("Once upon a", "time"),
            ("Itsy bitsy spider climbed up the water", "spout"),
            ("I'm a little teapot short and", "stout"),
            ("This little piggy went to", "market"),
            ("One two buckle my", "shoe"),
            ("Five little monkeys jumping on the", "bed"),
            ("Rock a bye baby on the tree", "top"),
            ("Hush little baby don't say a", "word"),
        ),
        confirm_items=(
            ("Hey diddle diddle the cat and the", "fiddle"),
            ("Little Miss Muffet sat on a", "tuffet"),
            ("Polly put the kettle", "on"),
            ("Georgie Porgie pudding and", "pie"),
            ("Star light star", "bright"),
            ("If you're happy and you know it clap your", "hands"),
            ("Pat a cake pat a cake baker's", "man"),
            ("Teddy bear teddy bear turn", "around"),
        ),
    ),
)
ENGLISH_FAMILY_BY_NAME = {family.name: family for family in ENGLISH_FAMILIES}


ENGLISH_SPLIT_MODES = ("disjoint", "phrasing")
ENGLISH_PHRASINGS = ("A", "B")


def phrasing_family_items(family: EnglishFamily) -> tuple[tuple[str, str], ...]:
    """Return the balanced 40-item bank used by --english-split phrasing."""
    if family.name == "plurals":
        items = (
            family.pretrain_items[:16]
            + family.dev_items
            + family.final_items
            + family.rl_items[:8]
            + family.confirm_items
        )
    else:
        items = (
            family.pretrain_items
            + family.dev_items
            + family.final_items
            + family.rl_items
            + family.confirm_items
        )
    if len(items) != 40:
        raise ValueError(f"{family.name} phrasing bank must contain 40 items, got {len(items)}")
    return items


def english_prompt(family: str, cue: str, *, phrasing: str = "A") -> str:
    if phrasing not in ENGLISH_PHRASINGS:
        raise ValueError(f"unknown English phrasing: {phrasing}")
    if phrasing == "A":
        if family == "opposites":
            return f"Question: What is the opposite of {cue}?\nAnswer:"
        if family == "plurals":
            return f"Question: What is the plural of {cue}?\nAnswer:"
        if family == "completion":
            return f"Complete this sentence: {cue}"
    else:
        if family == "opposites":
            return f"Give the antonym of {cue}.\nAnswer:"
        if family == "plurals":
            return f"What is more than one {cue}?\nAnswer:"
        if family == "completion":
            return f"Finish the sentence: {cue}"
    raise ValueError(f"unknown English family: {family}")


def make_english_task(
    family: EnglishFamily,
    *,
    split: str,
    index: int,
    cue: str,
    answer: str,
    phrasing: str = "A",
) -> EnglishTask:
    return EnglishTask(
        task_id=f"{split}-{family.name}-{index:03d}",
        family=family.name,
        prompt=english_prompt(family.name, cue, phrasing=phrasing),
        reference_completion=f" {answer}",
        expected_answers=(answer,),
    )


def _english_eval_phrasing(english_split: str, phrasing: str | None) -> str:
    if english_split not in ENGLISH_SPLIT_MODES:
        raise ValueError(f"unknown English split: {english_split}")
    if phrasing is None:
        return "B" if english_split == "phrasing" else "A"
    if phrasing not in ENGLISH_PHRASINGS:
        raise ValueError(f"unknown English phrasing: {phrasing}")
    return phrasing


def frozen_english_tasks(
    split: str,
    *,
    per_family: int = 4,
    english_split: str = "disjoint",
    phrasing: str | None = None,
) -> list[EnglishTask]:
    if split not in ENGLISH_SPLIT_BANKS:
        raise ValueError(f"unknown split: {split}")
    prompt_phrasing = _english_eval_phrasing(english_split, phrasing)
    tasks = []
    for family in ENGLISH_FAMILIES:
        items = family.items_for(split)
        if english_split == "phrasing" and family.name == "plurals" and split == "rl":
            items = family.rl_items[:8]
        if per_family > len(items):
            raise ValueError(f"{split} has only {len(items)} {family.name} items")
        for index in range(per_family):
            cue, answer = items[index]
            tasks.append(make_english_task(
                family, split=split, index=index, cue=cue, answer=answer, phrasing=prompt_phrasing,
            ))
    return tasks


def build_english_task_suite(
    *,
    split: str,
    per_family: int = 4,
    seed: int | None = None,
    english_split: str = "disjoint",
    phrasing: str | None = None,
) -> list[EnglishTask]:
    tasks = frozen_english_tasks(split, per_family=per_family, english_split=english_split, phrasing=phrasing)
    if seed is None:
        return tasks
    rng = random.Random(seed)
    shuffled = list(tasks)
    rng.shuffle(shuffled)
    return shuffled


def english_pretraining_text(index: int, *, seed: int = 42, english_split: str = "disjoint") -> str:
    if english_split not in ENGLISH_SPLIT_MODES:
        raise ValueError(f"unknown English split: {english_split}")
    rng = random.Random(seed * 10_000_019 + index)
    family = ENGLISH_FAMILIES[rng.randrange(len(ENGLISH_FAMILIES))]
    items = phrasing_family_items(family) if english_split == "phrasing" else family.pretrain_items
    cue, answer = items[rng.randrange(len(items))]
    task = make_english_task(family, split="pretrain", index=index, cue=cue, answer=answer, phrasing="A")
    return task.reference_source


def sample_english_pretrain_texts(count: int, *, seed: int = 42, english_split: str = "disjoint") -> list[str]:
    if count < 0:
        raise ValueError("count must be non-negative")
    return [english_pretraining_text(index, seed=seed, english_split=english_split) for index in range(count)]
