# Sources and credit

## Training data

Relay contains information from the [Leela Chess Zero training database](https://storage.lczero.org/files/training_data/cleanvisits-bt4tf13g-v7op1/) by Leela Chess Zero and its contributors. The database is made available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Its individual contents are made available under the [Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). See the [upstream notice](https://storage.lczero.org/files/training_data/LICENSE.txt).

The [early manifest](data-sources/cleanvisits.json) records archive indices, byte lengths and SHA-256 digests for the clean-visits source. Later stages also used the [K2 hybrid archives](https://storage.lczero.org/files/training_data/k2hybrid-bt4tf13g-v7op1/) from Leela Chess Zero and its contributors. The [Phase 14 evaluation](results/phase-14.json) includes K2 and [Test91](https://storage.lczero.org/files/training_data/test91/) records from the same project. See the [training database notice](https://storage.lczero.org/files/training_data/LICENSE.txt) for the terms above.

The preparation code describes sampling, filtering and conversion. The repository contains no raw games from those archives. The [training guide](docs/training.md) and [conversion code](src/prepare.py) document how the source records are transformed. The ODbL continues to apply to the underlying database.

[Lichess puzzles](https://database.lichess.org/#puzzles) are provided by Lichess and its contributors under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). The [puzzle manifest](data-sources/puzzle-sources.json) identifies the input snapshot by hash. Lichess updates its downloadable export.

## Tools

- [Leela Chess Zero v0.33.0-rc0](https://github.com/LeelaChessZero/lc0/tree/v0.33.0-rc0) provides the UCI search engine, policy maps and network schema. The bootstrap step verifies its source archive, copies the maps and schema into an ignored directory, and generates Python bindings locally. Upstream files retain their [license](https://github.com/LeelaChessZero/lc0/blob/v0.33.0-rc0/COPYING).
- [Stockfish 19](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19) played Black in the recorded game. Its search code and neural weights are external to Relay.
- [python-chess](https://github.com/niklasf/python-chess) handles game validation and UCI communication in the Python checks.

No engine executable or third-party network is bundled. Each upstream project retains its own terms.

## Methods

Channel duplication and identity insertion follow the principle of [Net2Net](https://arxiv.org/abs/1511.05641). The experimental log-sum-exp margin penalty is related to [Li et al. on pairwise ranking](https://arxiv.org/abs/1704.03135). The implementation tests whether grouping related chess positions helps. The published phase-six network predates that experiment.
