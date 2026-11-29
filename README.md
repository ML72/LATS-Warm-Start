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

   Keys with only dead-end evidence get `m = 0` and a large `n0`. The memory also proposes legal actions the LLM missed.

6. **With a heuristic.** The memory can refine a heuristic instead: the heuristic ranks states, and the memory orders the states it ranks alike (`memory/tiebreak.py`).

**Baselines:** cold LATS; trajectory RAG; fixed rules on the memory's own features (`baselines/fixed_rules.py`); and AutoHD, an LLM-written heuristic evolved on train tasks, used both as published (best-first search over the LLM's proposals) and inside LATS (`baselines/autohd.py`).

## Layout

```
astsearch/
  envs/            Environment interface; Game of 24, Countdown, Blocksworld
  search/          LATS, AutoHD's best-first search, prompt assembly, non-LLM proposers
  lifting/         rule schema, WL lifter (whole-state and local keys), hand-written rules, LLM rule synthesis
  memory/          AST memory, and the tie-break that adds it to a heuristic
  baselines/       trajectory RAG, fixed rules on the memory's features, AutoHD
  conditions.py    every experimental condition, and how its memory is built
  runner.py        runs a condition and keeps each run folder to one set of settings
  llm.py           OpenAI-compatible client with a response cache and a spend cap
  sandbox.py       runs LLM-written code under an allow-list
  tracing.py       search tree -> JSON trace with tree-derived labels
  metrics.py       success within a budget, paired tests, AUC
experiments/
  suites.py        the evaluation suites: environment, task split, search config
  run.py           runs conditions on a suite
  synthesize_rules.py, synthesize_heuristic.py
  analyze.py, diagnostics.py
paper_11768/       the paper (LaTeX); scripts/ makes its tables and figures
tests/
results/           generated, gitignored: tasks/, data/, cache/, runs/<run>/ (see astsearch/paths.py)
```

## Setup

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # .venv/bin/pip on Linux and macOS
cp .env.example .env                               # then add your API endpoint and key
python -m pytest
```

## Running

Run from the repo root with the virtual environment active.

```
python -m experiments.run --suite game24 --conditions cold ast_local_propose --seeds 0 1 2
python -m experiments.run --suite countdown --conditions ast_local_propose:game24     # memory from Game of 24
python -m experiments.synthesize_rules --suite blocksworld --drafts 3 --score-level loc1 --suffix _loc
python -m experiments.synthesize_heuristic --suite blocksworld
python -m experiments.analyze --run blocksworld          # success tables and paired tests -> analysis.json
python -m experiments.diagnostics --suite blocksworld    # mechanism analyses -> diagnostics.json
python paper_11768/scripts/make_tables.py                # the paper's tables and in-text numbers
python paper_11768/scripts/make_figures.py               # the paper's figures, Figure 1 included
```

- **Suites** (`experiments/suites.py`): `game24`, `game24_tot`, `countdown` and `countdown_large` share the run `arithmetic`; `blocksworld`, `blocksworld_heldout` and `blocksworld_extra` share the run `blocksworld`. Task splits are generated on first use.
- **Memory sources.** `condition:source` builds the memory from another suite's train trees, and the trace file records it. Train trees are made by cold LATS the first time a memory needs them.
- **Runs.** A run folder records its model, search config and prompt hashes, and refuses to mix in anything else. Use `--run <name>` for a new model.
- **Cost.** Replies are cached in `results/cache/`, so reruns are free, and finished trace files are skipped. `--offline` turns a cache miss into an error. `--spend-cap` stops a script once the tracked spend of the whole cache passes the cap.

## Experiments

The runs behind the paper, one per line. Run each search line with `--seeds 0 1 2`. Report Blocksworld on `blocksworld_heldout`: the `blocksworld` test split informed design choices. Lines marked *(to build)* need code that does not exist yet.

**Prerequisites, once per run**
- LLM-written rules on local keys: `python -m experiments.synthesize_rules --suite game24 --score-level loc1 --suffix _loc`, and the same with `--suite blocksworld --drafts 3`
- LLM-written rules on whole-state keys, for the ablation: `python -m experiments.synthesize_rules --suite game24`, and the same with `--suite blocksworld`
- AutoHD heuristics: `python -m experiments.synthesize_heuristic --suite game24`, and the same with `--suite blocksworld`

**Main comparison**, on `game24`, `game24_tot`, `countdown`, `countdown_large` and `blocksworld_heldout`. On the two Countdown suites, memory and RAG conditions take `:game24`.
1. Cold LATS: `cold`
2. Trajectory RAG: `rag`
3. AST memory, hand-written rules, local keys: `ast_local_propose`
4. AST memory, LLM-written rules: `ast_llm_loc1_propose`
5. Fixed rule on the memory's features: `heur_propose`
6. AutoHD as published, best-first over the LLM's proposals: `autohd`
7. AutoHD's heuristic inside LATS: `autohd_propose`
8. Heuristics whose ties the memory breaks: `heur_ast_local_propose`, `autohd_ast_local_propose`, and `autohd_ast_llm_loc1_propose` with LLM-written rules

**Transfer**
9. In-domain memory against Game-of-24 memory on Countdown: `--suite countdown --conditions ast_local_propose ast_local_propose:game24`
10. Game-of-24 memory on 5-6 numbers: `countdown_large` in the main comparison
11. Blocksworld memory from tasks with short optimal plans (5-6 moves) on tasks with long ones (8-9) *(to build: a split by plan length)*

**Scale**
12. Memory learning curve: memories from the first 10, 30 and 100 source tasks, `ast_local_propose:<source>@<N>` (e.g. `ast_local_propose:blocksworld@10`), against all of them
13. Memory size, 300 against 600 train tasks, with a fixed and a growing label threshold (Blocksworld): `ast_local_propose:more ast_local_propose_support:more ast_llm_loc1_propose:more ast_llm_loc1_propose_support:more`
14. Stronger models: the main comparison with `--model <id> --run <new run>`, one stronger open model and one frontier model

**Ablations**, on `game24` and `blocksworld_heldout`
15. Whole-state against local keys: `ast_propose` vs `ast_local_propose`
16. Prior only, proposals only: `ast_local`, `ast_local_propose_only`
17. No abstraction, exact states only: `ast_exact_propose`
18. No dead-end statistics: `ast_local_posonly_propose`
19. No lookahead relations: `ast_local_nolook_propose`
20. As many random proposals as the memory adds: `cold_random2`
21. As many LLM proposals as LATS and the memory make together: `cold_k7`
22. LLM-written rules on whole-state keys and on the full local chain: `ast_llm_propose`, `ast_llm_local_propose`
23. Memory tie-breaks in AutoHD's best-first search: `autohd_ast_local`
24. Oracle labels instead of tree-derived labels, as an upper bound: `ast_local_propose_oracle`
25. Sensitivity to the warm-start hyperparameters (pseudo-count scale and cap, λ, proposals per expansion) on a validation split *(to build)*

**Further baselines** *(to build)*
26. Textual tree memory: guidelines the LLM writes by contrasting successful and dead-end branches (RoT-style)
27. A classifier on WL features, trained on the same tree labels
28. A small value model fine-tuned on the same tree labels

**Robustness**
29. Rule synthesis and AutoHD synthesis, each repeated with three synthesis seeds. Rules: the LLM-written-rules command above with `--suffix _loc_seed<k> --seed <k>` for k = 1 and 2, then `ast_llm_loc1_propose_seed1 ast_llm_loc1_propose_seed2`. AutoHD *(to build: a `--seed` option)*
30. Cross-model memory: trees from one model, search with another

**Analyses**, from stored traces at no API cost
31. Success by budget and paired tests: `python -m experiments.analyze --run <run>`; anytime curves in `paper_11768/scripts/make_figures.py`
32. Dead-end detection by progress, LLM value against memory, fixed rule and AutoHD heuristic: `python -m experiments.diagnostics --suite <suite> --sections dead_ends`
33. How often tree-derived labels are wrong: `--sections labels`
34. How often the LLM's proposals keep a task solvable, against random legal moves: `--sections ceiling`; the same for the memory's own proposals: `--sections proposals`
35. Key coverage, whole-state against local: `--sections coverage`
36. How often a heuristic's proposals are a pick among tied moves, and whether memory tie-breaks keep more of them solvable: `--sections ties`
37. Zero-token controls, random proposals instead of the LLM's: `--sections llm_free` (on Blocksworld each worker needs about 1 GB of RAM; cap them with `--workers`)
38. Tokens to build a memory against tokens it saves: `--sections amortization`
39. Success against tokens instead of expansions: `tokens()` in `paper_11768/scripts/make_figures.py`
40. Calibration of the memory score, and the tasks where the memory hurt: `--sections calibration`
41. What the memory learned: its best-supported dead-end and success keys, drawn as moves: `python paper_11768/scripts/learned_keys.py`, which `make_figures.py` also runs
42. Figure 1, the method overview: `python paper_11768/scripts/diagrams.py`, which `make_figures.py` also runs

**If time allows** *(to build)*
43. Online memory: updated after every test task, with no separate train set
44. Negative transfer from a mismatched source, and discounting the memory when a task contradicts it
45. A domain with many dead ends (Sokoban), and a text or tool environment (ALFWorld or WebShop)

## Extending

- **Domain:** subclass `Environment` (`astsearch/envs/base.py`), register it in `astsearch/envs/__init__.py`, add a suite in `experiments/suites.py`, then run `synthesize_rules` and `synthesize_heuristic` on it.
- **Lifting:** a new `RuleSet` changes the rules. Anything with a `key(state, env, level, parent)` method can replace `WLLifter`.
- **Condition:** add one line to `CONDITIONS` in `astsearch/conditions.py`.
