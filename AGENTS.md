# Working on Relay

Relay trains its own chess network from a seeded initialization. Lc0 supplies search. A change to the board orientation, move ordering, history, split or optimizer can silently invalidate an entire experiment. Preserve the evidence needed to compare runs.

Read README.md, CONTEXT.md and docs/training.md first. The JSON files in src describe recorded runs. Keep their values intact and give any new experiment its own configuration. Keep the training set, model state, machine settings and private job logs outside version control. Review any new public artifact for licensing and credentials.

## Checks

Use Python 3.12 from the project root. Run `python -m unittest discover -s tests -p "test_release.py"` for provenance and game checks. After installing the training dependencies and running `python tools/bootstrap.py`, run `python -m unittest discover -s tests -p "test_network.py"` for encoding, export and growth. Verify a changed playing model through Lc0 with `python tools/play.py --smoke` before publishing it. Compare the hash, actual UCI reply and legal moves. A model accuracy gain does not establish a match result.

The required GitHub checks are **Release** and **Network**. Keep CI CPU-only. Coordinate with the compute owner before any GPU experiment. Do not start a second job on a shared GPU or expose machine addresses or credentials.

## Agent skills

### Issue tracker

Track changes in GitHub Issues. See `docs/agents/issue-tracker.md`.

### Triage labels

Use the five default triage labels. See `docs/agents/triage-labels.md`.

### Domain docs

One glossary covers this repository. See `docs/agents/domain.md`.
