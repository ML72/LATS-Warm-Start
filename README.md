# LATS Warm Start

LLM tree search such as LATS starts every task cold and discards its tree afterwards. AST-MCTS keeps what those trees learned as numeric statistics and feeds them into the search on new tasks. AST stands for Abstract Search Tree.

## How it works

**Offline, once per domain**

1. **Collect trees.** Run cold LATS on source tasks. Each node is labelled from the tree alone: *success below*, or *dead* (all its children led to failure).
2. **Synthesize lifting rules.** An LLM reads a description of the domain and writes candidate rules as Python. Rules that crash, vary between runs, hard-code task values or carry no information are dropped. The rules whose keys best predict held-out tree labels are kept and frozen.
3. **Lift.** The rules turn a state into a relation graph: entities labelled by role, joined by relations. Its Weisfeiler-Lehman hash gives task-invariant keys on a chain from fine to coarse: `exact → wl2 → wl1 → wl0`. Large states never recur whole, so a second chain, `exact → loc2 → loc1 → loc0`, keys a state by the WL colours of the entities its last move changed: a move in its context.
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
  envs/         Environment interface; Game of 24, Countdown, Blocksworld
  lifting/      RuleSet schema, WL lifter, LLM rule synthesis and its sandbox, hand-written reference rules
  memory/       AST memory, matched-feature heuristic, trajectory RAG
  search/       LATS, prompt assembly, non-LLM proposers
  experiment.py condition registry and parallel runner
  llm.py        OpenAI-compatible client with a response cache and spend cap
  tracing.py    search tree -> JSON trace with labels
  metrics.py    success@budget, dead-end rate, paired tests, AUC
experiments/    runnable scripts, see below
tests/
results/        all artifacts, gitignored
  <run>/        one comparable set of results: traces, plots, rules, summary.json, audit.json
  cache/        LLM responses, shared by all runs
  reports/, diagrams/, data/, tasks_*.json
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
python -m experiments.exp1_game24                 # hard Game of 24: train memory, run conditions
python -m experiments.exp2_countdown_transfer     # 4-number Countdown, transfer from Game of 24
python -m experiments.exp3_game24_tot             # Game of 24 split used by published results
python -m experiments.exp4_countdown_large        # Countdown with 5-6 numbers
python -m experiments.exp5_blocksworld --run blocksworld --seeds 0   # 24-26 blocks, ~160 legal moves per state
python -m experiments.synthesize_rules            # LLM writes results/<run>/rules/arithmetic.json
python -m experiments.synthesize_rules --run blocksworld --traces results/blocksworld/traces/blocksworld_train_cold_s0.jsonl --drafts 3 --score-level loc1 --suffix _loc
                                                  # Blocksworld rules scored on local keys, for the *_llm_local_* conditions
python -m experiments.exp1_game24 --conditions ast_llm ast_llm_propose
python -m experiments.make_plots                  # summary.json and plots for a run
python -m experiments.create_diagrams             # results/diagrams/
python -m experiments.audit                       # tests each claim at no API cost: audit.json
python -m experiments.audit_blocksworld --run blocksworld   # the same for Blocksworld
python -m pytest
```

Scripts take `--run`, `--model`, `--seeds` and `--workers`. A run folder records its settings and refuses different ones, so use a new `--run` after changing the model, search config or prompts. `results/preliminary/` is the frozen record of the first experiments.

Responses are cached in `results/cache/`, and finished trace files are skipped. `--offline` makes a cache miss an error instead of an API call. Spend is capped in `astsearch/llm.py`; `--spend-cap` raises the cap for one script.

## Extending

- **Domain:** subclass `Environment` (`envs/base.py`), register it in `envs/__init__.py`, then run `synthesize_rules` on its traces.
- **Lifting:** a new `RuleSet` changes the rules. Anything with a `key(state, env, level)` method can replace `WLLifter`.
- **Baseline:** add one line to `CONDITIONS` in `experiment.py`.

## Status

`results/reports/RERUN.md` has the current results, from one seed on `gemma-4-31B-it` across the four toy environments. Memory proposals raise success by about 20 points over cold search on three of the four, but a fixed rule on the same features matches them, and the memory prior has no measurable effect. LLM-written rules keep most of the gain. The numbers in `results/reports/PRELIMINARY_REPORT.md` predate the bug fixes and should not be cited; `results/reports/AUDIT.md` explains why.

`results/reports/SCALE_UP.md` covers the scaled-up environment: Blocksworld with 24-26 blocks and about 160 legal moves per state. Whole-state keys never recur there, so the memory keys a state by the move that produced it. With these local keys, memory proposals add about 20 points over cold search with hand-written and with LLM-written rules, but a fixed goal-count rule is 30-40 points stronger.
