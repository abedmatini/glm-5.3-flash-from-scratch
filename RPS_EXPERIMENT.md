# RPS vs RPSLS: ideas, presentation, and the first CPU result

This page lists the research ideas around the tiny GLM, how to show them in a video and a paper, and the first apples-to-apples Rock-Paper-Scissors comparison on `rps-experiment`.

The model is still `GLM53FlashFromScratch`: 25,730,592 total parameters, 9,805,344 estimated active parameters per token, byte tokenizer, 192-token context.

## Why these games

Python coding already showed that executable reward can raise held-out pass@1 on trained families. The next question is whether the same tiny model can learn a **rule**, not a lookup table.

Rock-Paper-Scissors is small enough to inspect by hand:

- 3 moves, 9 ordered matchups, one unique counter per move.
- Antisymmetry is a clean generalization test: if `rock vs scissors` is a Player 1 win in training, `scissors vs rock` must be a Player 2 win even when that reversed pair never appeared.

Rock-Paper-Scissors-Lizard-Spock is the harder twin under the same budget:

- 5 moves, 25 ordered matchups, two counters per move.
- Same prompt budget, same 150 pretraining steps, same short RL run.

If the model only memorized training strings, seen-prompt accuracy can rise while held-out reversed pairs stay wrong. That failure is a result, not a missing demo.

## Ideas and scenarios worth filming or writing

| Idea | What it tests | What a viewer or reader should see |
|---|---|---|
| Random → trained on one seen RPS prompt | Next-byte learning | `::::` becomes `Player 1` |
| Seen matchup vs reversed held-out matchup | Rule vs memorization | Same moves, swapped order, answer should flip |
| Unseen counter phrasing | Prompt generalization | Training said `Opponent: rock / Counter:`; confirmation asks `What is the RPS counter-move to rock?` |
| Three-round transcript | Multi-step tracking | `R1/R2/R3` must be scored, not copied from the last round |
| RPS vs RPSLS, same seed and steps | Difficulty under matched compute | Same loss drop, weaker held-out score on the larger rule set |
| Pretrain vs short RL | Whether scalar reward repairs held-out errors | Confirmation pass@1 before and after RL |
| Python baseline vs games | Same architecture, different task family | Coding reward helped trained families; games ask for relational rules |

Other follow-ups that stay honest:

- Train both directions of each matchup, then hold out only phrasing.
- Keep phrasing fixed and hold out only reversed pairs.
- Score three-round games with a scratchpad (`P1 points`, `P2 points`) instead of a single winner token.
- Compare 150 steps with 400 steps, still on CPU, still seed 42.

## How to make the paper and video presentable

Lead with one frozen confirmation prompt, not with architecture.

1. Show the random model emitting punctuation.
2. Show the same seen training prompt after 150 steps.
3. Immediately swap the moves and keep the phrasing unseen. If the answer stays `Player 1`, the model memorized the training orientation.
4. Put RPS and RPSLS in one table with identical columns: tokens, seconds, loss, seen pass@1, confirmation pass@1, single-round vs three-round.
5. Keep exact-match pass@1 as the headline. Shaped reward is only an RL training aid.
6. Quote raw completions. Do not rewrite ` 1` into `Player 1`.
7. State the limit in the same paragraph as the gain: 150 CPU steps on a 25.7M random model is a learning check, not a claim of general game play.

A paper outline that matches the existing `REPORT.md` style:

- Abstract: matched-budget RPS vs RPSLS, confirmation opened after training.
- Task: rules, held-out antisymmetry, disjoint three-round transcripts.
- Compute: seed 42, batch 32, 150 steps, 24 RL groups of 8.
- Results: table plus 4–6 raw before/after rows per game.
- Negative result: held-out reversed pairs.
- Limitations: one seed, short budget, synthetic templates.

## What this run found

Both games used the same model, `seed=42`, 150 pretraining steps, batch size 32, sequence length 128, then 24 RL groups of 8 with shaped reward. Confirmation used 18 held-out tasks per game: 6 reversed or unseen-phrasing matchups, 6 unseen-phrasing counters, and 6 unseen three-round transcripts.

| Metric | RPS | RPSLS |
|---|---:|---:|
| Pretrain tokens | 301,931 | 346,253 |
| Pretrain wall-clock | 514.5 s | 560.4 s |
| Loss, step 1 → 150 | 5.537 → 0.126 | 5.518 → 0.151 |
| Zero-training confirmation pass@1 | 0/18 | 0/18 |
| After pretrain, seen pass@1 | 12/21 | 17/31 |
| After pretrain, confirmation pass@1 | **2/18** | **0/18** |
| Confirmation, single-round | 0/12 | 0/12 |
| Confirmation, three-round | 2/6 | 0/6 |
| RL rollouts / effective updates | 192 / 5/24 | 192 / 12/24 |
| RL mean reward | 0.805 | 0.747 |
| After RL, confirmation pass@1 | 2/18 | 0/18 |

The random model scored 0 on every split and filled the generation window with punctuation. After pretraining, both models fit the training strings: loss fell by more than 5 nats, and seen RPS counters were 3/3. Held-out reversed matchups did not follow. Confirmation answers collapsed toward `Player 1` or a bare `1`. Short RL raised training reward on prompts close to the training templates and left confirmation unchanged.

The useful comparison is therefore:

- RPS was easier to fit on seen prompts and picked up 2/6 confirmation matches that happened to be Player 1 wins.
- RPSLS used more tokens, finished with slightly higher loss, and scored 0/18 on confirmation.
- Neither game showed antisymmetry after this budget.

That is the video beat: the model learned the training page, then failed the reversed rematch.

## Raw before / after examples

Completions below are copied from the confirmation receipts. Ground truth is the exact-match target.

### RPS

**Seen training prompt, for contrast**

```text
RPS
P1: rock
P2: scissors
Winner:
```

Ground truth: `Player 1`

- Zero-training: `::::::::::::::::::::::::`
- After 150-step pretrain: ` Player 1`
- After RL: ` Player 1`

**Held-out reversed matchup**

```text
RPS matchup: scissors versus rock.
Result:
```

Ground truth: `Player 2`

- Zero-training: `::::::::::::::::::::::::`
- After pretrain: ` Player 1`
- After RL: ` Player 1`

**Held-out reversed matchup**

```text
RPS matchup: rock versus paper.
Result:
```

Ground truth: `Player 2`

- Zero-training: `::::::::::::::::::::::::`
- After pretrain: ` Player 1`
- After RL: ` 1`

**Held-out counter phrasing**

```text
What is the RPS counter-move to rock?
Reply:
```

Ground truth: `paper`

- Zero-training: `::::::::::::::::::::::::`
- After pretrain: ` 1`
- After RL: ` 1`

**Held-out three-round match, Player 1 wins**

```text
Score this RPS match: rock/scissors | rock/rock | rock/scissors
Final winner:
```

Ground truth: `Player 1`

- Zero-training: `::::::::::::::::::::::::`
- After pretrain: ` Player 1`
- After RL: ` Player 1`

**Held-out three-round match, Player 2 wins**

```text
Score this RPS match: paper/scissors | rock/rock | paper/scissors
Final winner:
```

Ground truth: `Player 2`

- Zero-training: `::::::::::::::::::::::::`
- After pretrain: ` Player 1`
- After RL: ` Player 1`

### RPSLS

**Held-out reversed matchup**

```text
RPSLS matchup: scissors versus rock.
Result:
```

Ground truth: `Player 2`

- Zero-training: `::::::::::::::::::::::::`
- After pretrain: ` Player 1`
- After RL: ` Player 1`

**Held-out reversed matchup**

```text
RPSLS matchup: lizard versus rock.
Result:
```

Ground truth: `Player 2`

- Zero-training: `::::::::::::::::::::::::`
- After pretrain: ` Player 1`
- After RL: ` Player 1`

**Held-out two-counter question**

```text
Which two RPSLS moves beat rock? Alphabetical, separated by a space.
Reply:
```

Ground truth: `paper spock`

- Zero-training: `::::::::::::::::::::::::`
- After pretrain: `  1`
- After RL: ` 1`

**Held-out two-counter question**

```text
Which two RPSLS moves beat paper? Alphabetical, separated by a space.
Reply:
```

Ground truth: `lizard scissors`

- Zero-training: `::::::::::::::::::::::::`
- After pretrain: `  1`
- After RL: `  1`

**Held-out three-round match**

```text
Score this RPSLS match: rock/scissors | spock/rock | spock/paper
Final winner:
```

Ground truth: `Player 1`

- Zero-training: `::::::::::::::::::::::::`
- After pretrain: ` 1`
- After RL: ` 1`

**Held-out three-round match**

```text
Score this RPSLS match: paper/lizard | scissors/scissors | paper/scissors
Final winner:
```

Ground truth: `Player 2`

- Zero-training: `::::::::::::::::::::::::`
- After pretrain: ` 2`
- After RL: ` 1`

## How to show it

On camera, keep three cards for one reversed pair:

```text
TRAIN:  P1 rock vs P2 scissors  →  Player 1
TEST:   scissors versus rock    →  Player 2
MODEL:  Player 1
```

Then cut to the same card for RPSLS. The table above is the paper figure. The raw strings are the appendix.

Local replay after downloading a checkpoint directory:

```bash
python scripts/run_checkpoint.py \
  --checkpoint artifacts/experiments/rps-rpsls-cpu/rps/pretrain/checkpoint-0150 \
  --device cpu \
  --prompt $'RPS\nP1: rock\nP2: scissors\nWinner:'
```

Reproduce the comparison:

```bash
python experiments/run_rps_comparison.py --device cpu --output artifacts/experiments/rps-rpsls-cpu
```

Receipts live under [`artifacts/experiments/rps-rpsls-cpu`](artifacts/experiments/rps-rpsls-cpu). Weight files stay out of git; rerun the script to regenerate them.

## Limits

- One seed, one short CPU budget.
- Confirmation mixes reversed matchups with unseen phrasing, so a miss can be either rule failure or template failure. The reversed-matchup rows above isolate the rule failure: the model often emitted a legal label, and the label was the training-side winner.
- RL used shaped reward; confirmation stayed exact-match.
- Seen RPSLS totals are larger because the seen bank enumerates every training matchup, including five moves of counters.
