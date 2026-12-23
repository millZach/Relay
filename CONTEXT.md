# Relay glossary

**Network** means the policy and win/draw/loss predictor that Relay trains. **Engine** means this network combined with Leela Chess Zero (Lc0) search through UCI. **Stockfish** is an independent opponent.

A **presentation** is one use of a position during training. A position can appear many times. A **step** is an optimizer update. A **checkpoint** can contain model weights, optimizer state and counters. A **playing file** contains only the exported network for Lc0.

The **policy** gives scores to moves. An **exact match** means the highest-scoring legal move equals the recorded target. **WDL** is the side to move's distribution over win, draw and loss. **Development positions** influence model selection. Report them separately from blind evaluations and match results.

An **opening pair** uses the same starting moves twice with colors swapped. A **training pair** contains two related positions that test whether Relay notices how the right move changes. Keep their statistical units distinct.
