# LATS Warm Start

LLM tree search such as LATS starts every task cold and discards its tree afterwards. AST-MCTS keeps what those trees learned as numeric statistics and feeds them into the search on new tasks. AST stands for Abstract Search Tree.

## How it works

**Offline, once per domain**

1. **Collect trees.** Run cold LATS on source tasks. Each node is labelled from the tree alone: *success below*, or *dead* (subtree exhausted without success).
2. **Synthesize lifting rules.** An LLM reads a description of the domain and writes candidate rules as Python. Rules that crash, vary between runs, hard-code task values or carry no information are dropped. The rules whose keys best predict held-out tree labels are kept and frozen.
3. **Lift.** The rules turn a state into a relation graph: entities labelled by role, joined by relations. Its Weisfeiler-Lehman hash gives task-invariant keys on a chain from fine to coarse: `exact → wl2 → wl1 → wl0`.
4. **Count.** The AST memory stores success and dead-end counts per key.

**Online, on each new task**

5. **Warm start.** Lookup backs off from coarse to fine with Beta smoothing, giving each new child a score `m` and pseudo-visits `n0`:

   ```
   Q(c) = (w + n0·m) / (n + n0)        P(c) ∝ v^(1-λ) · m^λ
   ```

   Keys with only dead-end evidence get `m = 0` and a large `n0`. The memory can also propose legal actions the LLM missed.

## Layout

```
astsearch/
  envs/         Environment interface; Game of 24 and Countdown
  lifting/      RuleSet schema, WL lifter, LLM rule synthesis and its sandbox, hand-written reference rules
  memory/       AST memory, matched-feature heuristic, trajectory RAG
  search/       LATS, prompt assembly, non-LLM proposers
  experiment.py condition registry and parallel runner
  llm.py        OpenAI-compatible client with a response cache and spend cap
  tracing.py    search tree -> JSON trace with labels
  metrics.py    success@budget, dead-end rate, paired tests, AUC
experiments/    runnable scripts, see below
tests/
results/        all artifacts, gitignored: traces, plots, diagrams, reports, rules, LLM cache
```

## Setup

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
cp .env.example .env        # then add your API endpoint and key
```

## Running

Run from the repo root, with the virtual environment active.

```
python -m experiments.exp1_game24                 # Game of 24: train memory, run conditions
python -m experiments.exp2_countdown_transfer     # transfer to Countdown
python -m experiments.synthesize_rules            # LLM writes results/rules/arithmetic.json
python -m experiments.exp1_game24 --conditions ast_llm ast_llm_propose
python -m experiments.make_plots                  # results/summary.json, results/plots/
python -m experiments.create_diagrams             # results/diagrams/
python -m experiments.audit                       # stress tests at no API cost: results/audit.json
python -m pytest tests
```

Responses are cached in `results/cache/`, and finished trace files are skipped. `--offline` makes a cache miss an error instead of an API call. Spend is capped in `astsearch/llm.py`.

## Extending

- **Domain:** subclass `Environment` (`envs/base.py`), register it in `envs/__init__.py`, then run `synthesize_rules` on its traces.
- **Lifting:** a new `RuleSet` changes the rules. Anything with a `key(state, env, level)` method can replace `WLLifter`.
- **Baseline:** add one line to `CONDITIONS` in `experiment.py`.

## Status

The preliminary results in `results/reports/PRELIMINARY_REPORT.md` use the hand-written rules in `lifting/handwritten.py`, kept as a reference baseline. `results/reports/AUDIT.md` lists known problems with them, including a token cap that kept the LLM value function from being read, so those numbers need a rerun before they can be cited. LLM-written rules are implemented but have not yet been evaluated in full search runs.
