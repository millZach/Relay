# Training Relay

## Scope

This tree supports initial training from a random seed and contains the model, training loop and recorded settings for later stages. The playing file is an inference export. It cannot restore optimizer moments or the exact point in a shuffled training stream. The historical later stages also need saved parent states, puzzle files and the recorded order of the available game blocks. Those large run artifacts are outside Git. Starting the initial course will produce a new run.

## Set up

Use a fresh Linux environment with Python 3.12 and a PyTorch build for your GPU. For the small CPU tests, install PyTorch from the CPU wheel index instead. Run the commands at the repository root.

```sh
python -m pip install torch
python -m pip install -r requirements.txt
python tools/bootstrap.py
python -m unittest discover -s tests -p "test_network.py"
python tools/fetch_games.py --foundation --plan
```

The bootstrap checks a pinned upstream archive, prepares the two policy maps and generates the protobuf module. It needs no chess weights. The plan lists the size of the 13 initial archives. Allow extra space for decoded rows, value labels, optimizer snapshots and the evaluation split.

## Prepare the first course

```sh
python tools/fetch_games.py --foundation
python src/prepare.py 223
python src/values.py 223
python src/prepare.py 137 39 187 117 61 212 103 159 194 82 123 217
python src/values.py 137 39 187 117 61 212 103 159 194 82 123 217
```

Prepare archive 223 first. Its game identities and position keys define exclusions for training. The converter reads version 7 records, checks move indices and search visits, samples positions and saves a sparse list of moves. Each 1,248-byte row has a matching six-value sidecar. Additional archives enter after the first epoch. The [holdout protocol](../data-sources/holdout-protocol.json) records the stricter symmetry exclusions used for later selection.

## Initialize, train and export

```sh
python src/relay.py init src/relay.json
CUDA_VISIBLE_DEVICES=0 python src/trainrelay.py src/relay.json --seconds 315
python src/relay.py export models/relay/best.pt models/relay/Relay.pb.gz
```

Run initialization once per new directory. The trainer compares the initial state to a reconstruction from seed 15092026. It expects one visible NVIDIA GPU and checks memory through `nvidia-smi`. Repeat the training command to continue from `last.pt`. Export after a nonzero validation step has written `best.pt`. The time limit is checked between batches. Saving and validation require extra time.

## What changed later

The later courses add puzzle examples, shuffled compressed blocks and a larger residual tower. The [phase 6 config](../src/stage6.json) preserves the recorded counters and learning rates. Model expansion duplicates channels, divides outgoing weights among their copies and inserts identity blocks. [The CPU growth test](../tests/test_network.py) checks both output heads.

The [Phase 6 playing file](../networks/phase-6.json) combined the exponential moving averages at steps 854,000, 884,000 and 914,000. Candidates were selected by minimizing game policy cross-entropy plus 1.5 times WDL cross-entropy plus 0.3 times expected-value mean squared error. Puzzle accuracy is reported separately. Keep the sealed test split out of selection.

The two functions in [pairs.py](../src/pairs.py) compare the right move to a specific alternative on each of two related boards. The joint loss puts more gradient on the lower margin. The independent comparison matches its gradient when both margins are zero. They are experimental objectives.

## Current playing file

[New Big](../networks/model.json) exports a single exponential moving average at step 2,828,640 in Lc0 Linear16 format. Its tower has 24 residual blocks of width 320. The network grew from Relay's original randomly initialized training run. The initialization seed and the shuffle seeds for the two latest stages serve different purposes.

The [New Big record](../results/new-big.json) follows the same model through two further training stages. The first used 384 K2 hybrid and 128 Test91 positions per update for 76,800 updates. The second used 256 positions from each source for 61,440 updates. These counts include repeated exposures. Each stage started from the previous moving average with a fresh AdamW optimizer. The public playing file does not include the training state or the ordered data blocks.

## Previous Phase 14 release

The [previous playing file](../networks/phase-14.json) came from step 2,690,400.

The [continuation record](../results/phase-14.json) gives the parent counters, the optimizer settings for the last 8,000 updates and the measurements on two development sources. Each update drew 512 game positions from K2 hybrid and 16 puzzle positions. We used AdamW and an exponential moving average with a coefficient of 0.002 on the new weights. Reproducing this final continuation requires the saved parent optimizer state and ordered training blocks.

The development measurements use the moving average before quantization, without search. Move cross-entropy measures agreement with the recorded move distribution. Outcome Brier error sums squared errors over win, draw and loss. Lower is better for both. First-choice agreement counts exact matches to the recorded best move. We used these games during development, so the measurements do not estimate playing strength against an opponent.
