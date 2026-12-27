# Relay

Relay is a chess network trained from random weights. It learns which moves to consider and how likely each side is to win. [Leela Chess Zero](https://github.com/LeelaChessZero/lc0) runs the search.

**[Download Relay · New Big](https://github.com/millZach/Relay/raw/refs/heads/main/networks/Relay.pb.gz)** · [Model card](networks/model.json) · [Training record](results/new-big.json) · [Train a network](docs/training.md)

**New Big** has 46,769,811 parameters in 24 blocks with 320 channels. Over 2,828,640 updates it trained on **1,492,238,080 examples**, including 43,974,400 puzzle examples. Counts include repeated positions.

[Download the previous network](https://raw.githubusercontent.com/millZach/Relay/e8ec82e1be233654671558f812e7b98f80ab9795/networks/Relay.pb.gz) · [Previous model card](networks/phase-14.json) · 1,421,459,200 training examples

## Play

Install [Lc0](https://lczero.org/play/download/). Keep `Relay.pb.gz` compressed. In your chess GUI, add Lc0 as a UCI engine and set its **WeightsFile** option to that file. Select a backend supported by your Lc0 build. You can play entirely on CPU.

From a clone, use Python 3.11 or newer to check the file and ask a CPU build of Lc0 to make two moves.

```sh
python -m pip install "chess>=1.11,<3"
python tools/play.py --lc0 /path/to/lc0 --smoke
```

Use `--backend` to override the smoke test's `blas` default. Without `--smoke`, the launcher passes UCI input and output through to Lc0. The [model card](networks/model.json) gives the seed, architecture, training count and SHA-256.

## What changed in New Big?

New Big kept the previous architecture and trained for another 138,240 updates on 70,778,880 game positions. The [two training stages](results/new-big.json) used 75% K2 hybrid and 25% Test91, then an even mix of the two. Neither stage added puzzles. The training count alone does not establish a playing-strength gain.

## Previous Phase 14 results

The [last 8,000 updates of the previous release](results/phase-14.json) used 4,096,000 K2 game positions and 128,000 puzzles. Here is how often that network's first choice matched the recorded best move before search. The parent is the checkpoint immediately before those updates.

| Development source | Games | Parent | Phase 14 |
| --- | ---: | ---: | ---: |
| K2 | 13,324 | 55.24% | 55.34% |
| Test91 | 5,546 | 54.69% | 54.81% |

The evaluation used moving-average weights before export. We averaged positions within each game, games within each file and the two files within each source. These positions helped select the model. The small changes in agreement do not establish an Elo gain.

## Earlier results from Phase 6

The [Phase 6 playing file](https://raw.githubusercontent.com/millZach/Relay/c099df26997e035f72a67e5053c270ed8b3e1437/networks/Relay.pb.gz), its [model card](networks/phase-6.json), [selection results](results/phase-6.json) and the following game belong to an earlier release. Its development positions and scoring procedure differ from the Phase 14 comparison.

Phase 6 combines three late moving-average checkpoints. It has **11,180,787 parameters**. Training used 483,520,000 position presentations, including repeats. The original film network had 3,716,051 parameters.

| Shared development set | Film network | Phase 6 | Difference |
| --- | ---: | ---: | ---: |
| 40,767 game positions | 47.71% | 49.87% | +2.17 pp |
| 18,349 puzzle positions | 69.85% | 73.93% | +4.09 pp |

The measure is exact first-choice agreement with each recorded target before search. Relay gained 883 correct game moves and 750 puzzle moves. A paired bootstrap gives 95% intervals of +1.83 to +2.51 percentage points on games and +3.52 to +4.64 on puzzles. Run `python tools/compare.py` with NumPy to reproduce them from the [group counts](results/paired-counts.json). Each draw resamples whole games or individual puzzles. These intervals describe the sampled positions. Model selection used this same development set, and the estimates exclude variation across training runs.

**Stockfish 19 won the [Phase 6 game](games/relay-6-vs-stockfish-19.pgn) with 64...Qda4#.** Relay had White. Both engines played from the initial position. Lc0 was asked for 1,800 nodes per move and Stockfish for 350,000. The engines count nodes differently. This single game gives neither an Elo estimate nor an equal-time comparison.

## What is here

- [Network and export](src/relay.py) with a residual convolutional tower, squeeze-and-excitation blocks, a legal-move policy and win/draw/loss probabilities.
- [Training](src/trainrelay.py), [continuation](src/continue_train.py), [function-preserving expansion](src/grow.py) and [experimental paired losses](src/pairs.py).
- [Early data manifest](data-sources/cleanvisits.json), [current weights](networks/Relay.pb.gz) and [current training record](results/new-big.json).

The original initialization used no pretrained chess weights. Training is supervised using search records from Leela Chess Zero contributors and puzzles from Lichess. Credit and terms are in [SOURCES.md](SOURCES.md). This is an independent project.
