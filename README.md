# Relay

Relay is a chess network trained from random weights. It learns which moves to consider and how likely each side is to win. [Leela Chess Zero](https://github.com/LeelaChessZero/lc0) runs the search. Stockfish 19 is the opponent.

**[Download the playing file](https://github.com/millZach/Relay/raw/refs/heads/main/networks/Relay.pb.gz)** · [Replay the game](games/relay-6-vs-stockfish-19.pgn) · [Train a network](docs/training.md) · [Check the evidence](results/phase-6.json)

## Play

Install [Lc0](https://lczero.org/play/download/). Keep `Relay.pb.gz` compressed. In your chess GUI, add Lc0 as a UCI engine and set its **WeightsFile** option to that file. Select a backend supported by your Lc0 build. You can play entirely on CPU.

From a clone, use Python 3.11 or newer to check the file and ask a CPU build of Lc0 to make two moves.

```sh
python -m pip install "chess>=1.11,<3"
python tools/play.py --lc0 /path/to/lc0 --smoke
```

Use `--backend` to override the smoke test's `blas` default. Without `--smoke`, the launcher passes UCI input and output through to Lc0. The [model card](networks/model.json) gives the seed, architecture, training count and SHA-256.

## How much did it learn?

Phase 6 combines three late moving-average checkpoints. It has **11,180,787 parameters**. Training used 483,520,000 position presentations, including repeats. The original film network had 3,716,051 parameters.

| Shared development set | Film network | Phase 6 | Difference |
| --- | ---: | ---: | ---: |
| 40,767 game positions | 47.71% | 49.87% | +2.17 pp |
| 18,349 puzzle positions | 69.85% | 73.93% | +4.09 pp |

The measure is exact first-choice agreement with each recorded target before search. Relay gained 883 correct game moves and 750 puzzle moves. A paired bootstrap gives 95% intervals of +1.83 to +2.51 percentage points on games and +3.52 to +4.64 on puzzles. Run `python tools/compare.py` with NumPy to reproduce them from the [group counts](results/paired-counts.json). Each draw resamples whole games or individual puzzles. These intervals describe the sampled positions. Model selection used this same development set, and the estimates exclude variation across training runs.

**Stockfish won the [unassisted game](games/relay-6-vs-stockfish-19.pgn) with 64...Qda4#.** Relay had White. Both engines played from the initial position. Lc0 was asked for 1,800 nodes per move and Stockfish for 350,000. The engines count nodes differently. This single game gives neither an Elo estimate nor an equal-time comparison.

## What is here

- [Network and export](src/relay.py) with a residual convolutional tower, squeeze-and-excitation blocks, a legal-move policy and win/draw/loss probabilities.
- [Training](src/trainrelay.py), [continuation](src/continue_train.py), [function-preserving expansion](src/grow.py) and [experimental paired losses](src/pairs.py).
- [Data manifest](data-sources/cleanvisits.json), [selection results](results/phase-6.json), the playable network and the exact game it played.

The original initialization used no pretrained chess weights. Training is supervised using search records from Leela Chess Zero contributors and puzzles from Lichess. Credit and terms are in [SOURCES.md](SOURCES.md). This is an independent project.
