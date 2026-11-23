# Group 3 bibliography verification notes

Verified on 2026-11-22. BibTeX: `group3.bib` (same folder). It builds with the project's `paper_11768/acl_natbib.bst` with 0 errors and 0 warnings (17 entries).

## How the entries were checked

- **DBLP was not reachable.** dblp.org and its mirrors (dblp.uni-trier.de, dblp.dagstuhl.de) serve a bot-check page to both curl and WebFetch, so no field below comes from DBLP.
- **Sources used instead:**
  - publisher and proceedings pages: ojs.aaai.org (AAAI/ICAPS), proceedings.neurips.cc (including the official BibTeX), proceedings.mlr.press, jmlr.org, nature.com, ijcai.org, proceedings.scipy.org
  - Crossref API (metadata deposited by the publisher)
  - arXiv API and arXiv HTML full text
  - OpenReview API
  - Semantic Scholar API, used only as a cross-check
  - Hugging Face, ai.google.dev and blog.google for Gemma 4
- **Published PDFs** were opened where the venue page and arXiv disagreed on author names (AAAI, PMLR).
- **Key convention:** first author's last name + year + first word of the title. A leading "On" or "The" is skipped, as Google Scholar does. So the keys are `gupta1992complexity` and `valmeekam2023planning`; under a strict first-word rule they would be `gupta1992on` and `valmeekam2023on`.

---

## 1. `ling2025complex`: VERIFIED (arXiv preprint only)

- **Sources:**
  - https://arxiv.org/abs/2502.19295 (API record and HTML full text https://arxiv.org/html/2502.19295v1)
  - OpenReview API: only the DBLP/CoRR import exists, no venue record
  - co-first author's homepage https://shubhamprshr27.github.io/ lists it as "Preprint 2025"
- **Venue:** none found. arXiv has a single version (v1, 26 Feb 2025) with no journal-ref or comment. There is no OpenReview venue record, and the co-author's homepage says "Preprint 2025". It is cited as `@misc` with arXiv fields.
- **Discrepancies:**
  - Authors, title and year all match your candidate.
  - Semantic Scholar spells "Zheng-Zhong Tu"; arXiv's "Zhengzhong Tu" is used.
  - The paper contradicts itself in two places, which matters if you quote it:
    - The text says AutoHD reaches 71.5% on Blocksworld with GPT-4o, but Table 2 reports 75.1.
    - The text says Greedy BFS expands the frontier state with the *smallest* heuristic value, but Algorithm 2 writes argmax.
- **Abstract summary:** AutoHD has LLMs explicitly generate heuristic functions that guide inference-time search, so intermediate states are evaluated without LLM self-verification or a trained external verifier. The heuristics are refined by a "heuristic evolution" process, and no model training or fine-tuning is needed. The authors report large gains over baselines, nearly twice the accuracy on some datasets.
- **Method details (from the full text, Sections 3-4 and Appendix C):**
  - **What the LLM writes:** heuristic functions as **Python code**, each with a natural-language description. Each function H(s, G) maps a state and the goal set to a real number estimating closeness to the goal. Lower is better in the text. The Blocksworld example in Fig. 2 counts misplaced blocks and adds the cumulative positional differences of those blocks.
  - **How heuristics are evolved and selected (Algorithm 1):**
    1. The LLM generates an initial pool of b heuristics.
    2. Each of K generations adds new candidates by two prompting strategies: "exploration" (new heuristic ideas) and "modification" (small variations of strong heuristics, such as changed parameters).
    3. Every candidate is scored by running heuristic-guided search on a small validation set. This is about 10 instances, similar in size to the in-context examples; for Rubik's Cube it is 15 examples drawn from the XoT training set.
    4. Candidates are sorted by validation accuracy, the top half is kept, and b are sampled for the next generation.
    5. The best heuristic across *all* generations is used for testing. Table 9 shows this beats taking the best of the final generation.
    6. The authors say the procedure follows Liu et al. (2024a) [EoH, `liu2024evolution`] and FunSearch [`romeraparedes2024mathematical`]. Evolution runs once; no LLM heuristic calls happen at test time.
  - **Search at inference:**
    - At each state the LLM proposes the action set and predicts the next state, and the fixed Python heuristic scores each predicted state.
    - Two search algorithms are studied:
      - "Greedy BFS", which the paper calls "greedy breadth-first search" but which expands the frontier state with the best heuristic value, i.e. greedy best-first search.
      - A* with unit step cost, so g is the depth.
    - In the GPT-4o-mini ablation (Table 5), A* and BFS perform comparably.
    - Rubik's Cube uses a fixed, non-LLM transition function, following prior work.
  - **Benchmarks:**
    - Blocksworld (Valmeekam et al. 2022, i.e. PlanBench)
    - Game of 24
    - 2x2 Rubik's Cube (dataset of Ding et al. 2023, XoT)
  - **Models and baselines:**
    - LLMs: GPT-4o-mini, GPT-4o and Llama 3.1 70B, with O1-mini as a reference.
    - Baselines: IO, CoT, CoT-SC@5, ToT, RAP, LLM-Modulo, AoT, and XoT for Rubik's Cube.
  - **Main accuracies (4o-mini / 4o / Llama 3.1 70B):**
    - Blocksworld: 42.4 / 75.1 / 59.1 (Table 2)
    - Game of 24: 54 / 70 / 69
    - Rubik's Cube: 82.5 / 83.1 / 84.7
  - **Code:** released in the Sys2Bench library (https://github.com/divelab/sys2bench/).

## 2. `chen2024return`: VERIFIED

- **Sources:**
  - https://ojs.aaai.org/index.php/ICAPS/article/view/31462 (citation meta tags and abstract)
  - Crossref DOI 10.1609/icaps.v34i1.31462
  - https://arxiv.org/abs/2403.16508 (comment: "Extended version of ICAPS 2024 paper") and its HTML full text
- **Bibliographic data:** Proceedings of ICAPS, vol. 34, pp. 68-76, published 30 May 2024.
- **Discrepancies:**
  - Authors, title and venue match your candidate.
  - **Your description of the models is slightly off.** The paper does not use plain linear regression. The full text names three regression models:
    - support vector regression with the dot-product kernel ("SVR", a kernelised linear model)
    - SVR with the RBF kernel ("SVR-infinity")
    - Gaussian process regression with the dot-product kernel ("GPR")
  - The paper says: "We choose SVR over ridge regression for our kernelised linear model due to its sparsity". It also experiments with the 2-LWL variant.
  - The graph is the new **Instance Learning Graph (ILG)** built from *lifted* planning tasks. The learning target is h*, heuristics are evaluated in GBFS, and the benchmarks are the IPC 2023 Learning Track. The system is called **WL-GOOSE**.
- **Abstract summary:** The authors build new graph representations of lifted planning tasks and use the WL algorithm to generate features. These features train classical ML models that have up to 2 orders of magnitude fewer parameters and train up to 3 orders of magnitude faster than deep-learning planners. WL-GOOSE reliably learns heuristics from scratch, beats hFF in a fair comparison, and outperforms or ties LAMA on 4 of 10 domains for coverage and 7 of 10 for plan quality.

## 3. `correa2025classical`: VERIFIED (NeurIPS 2025)

- **Sources:**
  - https://proceedings.neurips.cc/paper_files/paper/2025/hash/3bf4b55960aaa23553cd2a6bdc6e1b57-Abstract-Conference.html and the official BibTeX from that page
  - OpenReview https://openreview.net/forum?id=UCV21BsuqA ("NeurIPS 2025 poster")
  - https://arxiv.org/abs/2503.18809 (comment: "Accepted to NeurIPS 2025")
- **Bibliographic data:** Advances in Neural Information Processing Systems 38, pp. 42070-42108, DOI 10.52202/085713-1401.
- **Discrepancies:** none against your candidate; NeurIPS 2025 is confirmed. The proceedings print "André G. Pereira" (used here); OpenReview spells "André Grahl Pereira".
- **Abstract summary:** For a given planning domain, an LLM generates several domain-dependent heuristic functions as Python code. Each is evaluated on training tasks inside greedy best-first search, and the strongest is kept. These heuristics solve many more unseen test tasks than state-of-the-art domain-independent heuristics and are competitive with the strongest learning approach for domain-dependent planning. They do this despite running in an unoptimized Python planner against optimized C++ baselines.

## 4. `silver2024generalized`: VERIFIED (AAAI 2024)

- **Sources:**
  - https://ojs.aaai.org/index.php/AAAI/article/view/30006 (meta tags, plus the published PDF's first page)
  - Crossref DOI 10.1609/aaai.v38i18.30006
  - https://arxiv.org/abs/2305.11014 (comment: "AAAI 2024")
- **Bibliographic data:** Proceedings of the AAAI Conference on Artificial Intelligence 38(18), pp. 20256-20264, published 24 March 2024.
- **Discrepancies:**
  - **The AAAI page and published PDF print "Leslie Kaelbling"**, while arXiv prints "Leslie Pack Kaelbling". The peer-reviewed form is used.
  - The issue number 18 is left out of the BibTeX because acl_natbib cannot print both volume and number for an inproceedings entry. It is recorded in a comment.
- **Abstract summary:** The paper asks whether LLMs can act as generalized planners: given a PDDL domain and training tasks, can GPT-4 synthesize a Python program that efficiently produces plans for other tasks? It tests Chain-of-Thought summarization and automated debugging with four types of feedback, on seven PDDL domains against ablations and baselines. GPT-4 is a surprisingly strong generalized planner; debugging matters a lot, CoT has mixed impact, GPT-4 far outperforms GPT-3.5, and two training tasks often suffice.

## 5. `romeraparedes2024mathematical`: VERIFIED (Nature)

- **Sources:** https://www.nature.com/articles/s41586-023-06924-6 (meta tags) and Crossref DOI 10.1038/s41586-023-06924-6.
- **Bibliographic data:** Nature 625(7995):468-475. Published online 14 Dec 2023; the issue is dated January 2024. The full list of 12 authors is in the BibTeX.
- **Discrepancies:** none. Note that some tools give 2023, the online date.
- **Abstract summary:** FunSearch is an evolutionary procedure that pairs a pretrained LLM with a systematic evaluator, to work around LLM confabulation in scientific discovery. It found new large cap-set constructions beyond the best known, in finite dimensions and asymptotically. It also found online bin-packing heuristics that beat widely used baselines. FunSearch searches for programs that describe how to solve a problem rather than for solutions directly, and the programs it finds are interpretable.

## 6. `gupta1992complexity`: VERIFIED

- **Sources:**
  - Crossref DOI 10.1016/0004-3702(92)90028-V
  - full text of the **published journal version** (a scan with an OCR text layer, header "Artificial Intelligence 56 (1992) 223-254, Elsevier"): https://www.cs.umd.edu/~nau/papers/gupta1992complexity.pdf, hosted on Dana Nau's homepage
  - ScienceDirect returned HTTP 403, and Elsevier withholds the abstract from Crossref and Semantic Scholar.
- **Bibliographic data:** Artificial Intelligence 56(2-3):223-254, August 1992. Received July 1991, revised March 1992.
- **Discrepancies:** none.
- **Abstract:** quoted here with OCR errors corrected. "In this paper, we show that in the best-known version of the blocks world (and several related versions), planning is difficult, in the sense that finding an optimal plan is NP-hard. However, the NP-hardness is not due to deleted-condition interactions, but instead due to a situation which we call a deadlock. For problems that do not contain deadlocks, there is a simple hill-climbing strategy that can easily find an optimal plan, regardless of whether or not the problem contains any deleted-condition interactions." The abstract goes on to explain deadlocks through a domain-independent "enabling-condition interaction".
- **Your two questions:**
  1. **NP-hardness: confirmed.** In the abstract and in the introduction's list of results, (1) says: "finding a non-optimal plan is quite easy, and finding an optimal plan is NP-hard (but no worse)". Result (2) adds that the results "still hold even if the goal state is completely specified".
  2. **"Move a block to its final position immediately":**
     - **The abstract does not say this.** It only mentions "a simple hill-climbing strategy" for problems without deadlocks.
     - **The paper body does** (journal p. 229). Algorithm Solve-EBW "is basically a simple hill-climbing algorithm: any time a block can be moved directly to a position consistent with the goal condition, it does so". Its Step 5 moves b onto c only if c's own position is already consistent with the goal; Step 6 moves b to the table.
     - On p. 230: "All of the moves made by Solve-EBW preserve plan optimality except for the moves made in Step 7." Step 7 arbitrarily moves a block from a deadlocked set to the table.
     - Solve-EBW runs in O(n^3) and returns plans at most 2(m - q) long, at most twice optimal (proof in Appendix A).
     - The paper's wording is "a position consistent with the goal condition", not "final position".
  - The quotes are from an OCR'd scan with character errors corrected, so check them against the PDF before quoting verbatim.

## 7. `valmeekam2023planbench`: VERIFIED (NeurIPS 2023 Datasets and Benchmarks Track)

- **Sources:**
  - https://proceedings.neurips.cc/paper_files/paper/2023/hash/7a92bcdede88c7afd108072faf5485c8-Abstract-Datasets_and_Benchmarks.html and its official BibTeX
  - Crossref DOI 10.52202/075280-1693
  - https://arxiv.org/abs/2206.10498 (comment: "NeurIPS 2023 Track on Datasets and Benchmarks")
- **Bibliographic data:** Advances in Neural Information Processing Systems 36, pp. 38975-38987.
- **Discrepancies:** none. The proceedings, Crossref and arXiv all list "Alberto Olmo". DBLP's record key `conf/nips/ValmeekamMHSK23`, seen via Semantic Scholar, has "H" as the third author's initial, which hints that DBLP records a longer surname for him. This could not be checked because DBLP was unreachable; the proceedings form is used.
- **Abstract summary:** PlanBench is an extensible benchmark suite built on the kinds of domains used in the International Planning Competition. It tests whether LLMs can plan and reason about actions and change, rather than just retrieve commonsense knowledge. The authors' studies show that LLM performance falls well short on many critical capabilities, including plan generation, even for state-of-the-art models.

## 8. `valmeekam2023planning`: VERIFIED (NeurIPS 2023, main track)

- **Sources:**
  - https://proceedings.neurips.cc/paper_files/paper/2023/hash/efb2072a358cefb75886a315a6fcf880-Abstract-Conference.html and its official BibTeX
  - https://arxiv.org/abs/2305.15771 (comment: "NeurIPS 2023 Spotlight")
- **Bibliographic data:** Advances in Neural Information Processing Systems 36, pp. 75993-76005, DOI 10.52202/075280-3320.
- **Discrepancies:** none. The proceedings title "On the Planning Abilities of Large Language Models - A Critical Investigation" matches your candidate exactly; arXiv writes " : A Critical Investigation".
- **Abstract summary:** The paper evaluates LLM planning in two modes on IPC-like domains: autonomous, and heuristic (LLM-Modulo), where the LLM guides external planners and verifiers. Autonomous plan generation is limited: the best model, GPT-4, averages about 12% success across domains. In the LLM-Modulo setting, LLM-generated plans improve the search of sound planners, and external verifiers can back-prompt the LLM to improve its plans.

## 9. `stahlberg2022learning`: VERIFIED (ICAPS 2022)

- **Sources:** https://ojs.aaai.org/index.php/ICAPS/article/view/19851 (meta tags and abstract) and Crossref DOI 10.1609/icaps.v32i1.19851.
- **Bibliographic data:** Proceedings of ICAPS, vol. 32, pp. 629-637, published 13 June 2022.
- **Discrepancies:** none.
- **Abstract summary:** The paper uses the correspondence between description logics, the two-variable counting logic C2, and GNN expressiveness to study what GNNs can learn as general optimal policies. A simple GNN is trained by supervision to approximate V*(s) on sample states. As the theory predicts, general optimal policies are learned in domains where V* is definable with C2 features but not where C3 features are needed, and the learned features closely match those needed to express V* in closed form.

## 10. `kambhampati2024position`: VERIFIED (ICML 2024 position paper)

- **Sources:**
  - https://proceedings.mlr.press/v235/kambhampati24a.html (meta tags, PMLR BibTeX, and the PMLR PDF's first page)
  - https://arxiv.org/abs/2402.01817 (journal-ref: ICML 2024, PMLR 235)
- **Bibliographic data:** Proceedings of the 41st International Conference on Machine Learning, PMLR 235:22895-22907.
- **Discrepancies:**
  - **The official ICML title starts with "Position:"**: "Position: LLMs Can't Plan, But Can Help Planning in LLM-Modulo Frameworks". arXiv omits the prefix. The key is `kambhampati2024position`; rename to `kambhampati2024llms` if your .tex already uses that.
  - There are 8 authors, in the order of the PMLR PDF and arXiv: Kambhampati, Valmeekam, Guan, Verma, Stechly, Bhambri, Saldyt, Murthy. Semantic Scholar swaps Verma and Stechly.
  - PMLR's web metadata gives "Lucas Paul Saldyt" and "Anil B Murthy", but the PDF and arXiv print "Lucas Saldyt" and "Anil Murthy" (used here).
- **Abstract summary:** The position paper argues that auto-regressive LLMs cannot plan or self-verify by themselves. They should instead be seen as approximate knowledge sources with roles well beyond format translation. It proposes LLM-Modulo frameworks that combine LLMs with external model-based verifiers in a tight two-way loop, with LLMs also helping to acquire the verifiers' models.

## 11. `shervashidze2011weisfeiler`: VERIFIED (JMLR)

- **Sources:** https://jmlr.org/papers/v12/shervashidze11a.html and JMLR's BibTeX at https://jmlr.org/papers/v12/shervashidze11a.bib.
- **Bibliographic data:** JMLR 12(77):2539-2561, 2011. "77" is JMLR's paper number, kept as in JMLR's own BibTeX.
- **Discrepancies:** none.
- **Abstract summary:** The paper proposes efficient kernels for large graphs with discrete node labels. They are based on a feature-extraction scheme from the Weisfeiler-Lehman isomorphism test, which maps a graph to a sequence of graphs whose node attributes capture topology and labels. The WL subtree kernel runs in time linear in the number of edges and in the sequence length, and outperforms the state of the art in accuracy and runtime on graph classification benchmarks.

## 12. `hagberg2008exploring`: VERIFIED

- **Sources:**
  - https://proceedings.scipy.org/articles/TCWV9851 (meta tags and abstract)
  - the PDF https://proceedings.scipy.org/articles/TCWV9851.pdf (header and footer)
  - Crossref DOI 10.25080/TCWV9851 (event: 7th Python in Science Conference, Pasadena, California)
  - The old URL conference.scipy.org/proceedings/SciPy2008/paper_2/ now returns 404.
- **Bibliographic data:** Proceedings of the 7th Python in Science Conference (SciPy 2008), eds. G. Varoquaux, T. Vaught and J. Millman, pp. 11-15.
- **Discrepancies:**
  - None in authors or title.
  - **Pages:** the PDF footer reads "pp. 11-16", but the paper's 5 pages are numbered 11-15 and Crossref says 11-15. The BibTeX uses 11--15.
  - The SciPy site dates the article 28 June 2008, although the conference was held in August 2008; the year 2008 is unaffected.
- **Abstract summary:** NetworkX is a Python package for exploring and analyzing networks and network algorithms. It supports simple graphs, directed graphs and multigraphs with arbitrary hashable nodes and edge data, and provides many graph algorithms, file formats and generators. The paper illustrates it with work on synchronization of coupled oscillators.

## 13. Gemma 4: VERIFIED. Two entries: `gemmateam2026gemma` (technical report, the official citation) and `googledeepmind2026gemma` (model card web page, optional)

- **Sources:**
  - Hugging Face model card https://huggingface.co/google/gemma-4-31B-it (README and API)
  - https://ai.google.dev/gemma/docs/core/model_card_4, which now redirects to https://gemma.ai/models/gemma-4/model-card/
  - arXiv https://arxiv.org/abs/2607.02770 (API record)
  - launch blog https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/
- **Release:**
  - Google announced Gemma 4 on **2 April 2026** in the blog post "Gemma 4: Byte for byte, the most capable open models" by Clement Farabet and Olivier Lacombe, released under Apache 2.0.
  - The launch sizes were E2B, E4B, 26B MoE and **31B Dense**.
  - The current model card lists five sizes: E2B, E4B, 12B (Unified), 26B A4B and 31B.
  - The `google/gemma-4-31B-it` repository was created on 11 March 2026 and last modified on 20 July 2026.
- **The model:**
  - Official name: **Gemma 4 31B** (dense), instruction-tuned variant with repo id `google/gemma-4-31B-it`, fine-tuned from `google/gemma-4-31B`.
  - The model card lists 30.7B parameters, 60 layers, a 256K context, and text and image input.
- **Official citation:** both the Hugging Face card and the ai.google.dev card give `@misc{gemmateam2026gemma4, title={Gemma 4 Technical Report}, author={Gemma Team}, year={2026}, eprint={2607.02770}, archivePrefix={arXiv}, primaryClass={cs.CL}}`.
  - arXiv: v1 posted 2 July 2026, v2 on 24 July 2026, cs.CL.
  - arXiv lists "Gemma Team" plus 322 named authors; the corporate author "Gemma Team" from the official citation is used.
  - The key is `gemmateam2026gemma`, following your convention; the model card's own key is `gemmateam2026gemma4`.
- **Discrepancies:** none. A Gemma 4 family with a 31B instruction-tuned model exists, and an official technical report exists. The `googledeepmind2026gemma` entry is a web page, not a paper, for citing the exact checkpoint.
- **Abstract summary (tech report):** Gemma 4 is a new generation of open-weight, natively multimodal models in the Gemma family. They use dense and Mixture-of-Experts architectures from 2.3B to 31B parameters, with improved vision and audio encoders, and an encoder-free "unified" architecture for the 12B model. The models add a thinking mode that generates reasoning traces, improve efficiency and long-context ability, and the report claims strong STEM, multimodal and long-context results.

---

## Additional works (each verified the same way)

- **`liu2024evolution`: VERIFIED.**
  - Sources: https://proceedings.mlr.press/v235/liu24bs.html (PMLR BibTeX and PDF) and https://arxiv.org/abs/2401.02051.
  - Data: ICML 2024, PMLR 235:32201-32223.
  - Discrepancy: PMLR's web metadata prints the second author as "Tong Xialiang", but the PDF and arXiv print "Xialiang Tong", which is used here.
  - Relevance: EoH evolves natural-language "thoughts" and executable heuristic code with LLMs and evolutionary computation. AutoHD says its heuristic evolution follows this paper and FunSearch; AutoHD's reference list confirms its "Liu et al. (2024a)" is EoH.
- **`katz2024thought`: VERIFIED.**
  - Sources: https://proceedings.neurips.cc/paper_files/paper/2024/hash/fa080fe0f218871faec1d8ba20e491d5-Abstract-Conference.html (official BibTeX) and https://arxiv.org/abs/2404.11833.
  - Data: Advances in NeurIPS 37, pp. 138491-138568, DOI 10.52202/079017-4395.
  - Relevance: the LLM writes the search components (a Python successor function and goal test, per the full text) once, giving sound and complete search with only a few LLM calls and 100% accuracy on four search problems. This is the efficiency argument against calling an LLM at every search node.
- **`hao2024guiding`: VERIFIED.**
  - Sources: https://www.ijcai.org/proceedings/2024/743 (official BibTeX and PDF) and Crossref DOI 10.24963/ijcai.2024/743.
  - Data: IJCAI-24 Main Track, pp. 6724-6732.
  - Relevance: it learns a *ranking* over states from planning data, including states off the optimal plan, to guide GBFS instead of regressing heuristic values. It uses GNN regression models (STRIPS-HGN, GOOSE-LLG) and is evaluated on the IPC 2023 Learning Track, including Blocksworld. This is relevant to learned rankings used as tie-breakers.

**Seen but not added** (only partly checked):

- Tuisov, Vernik and Shleyfman, arXiv:2501.18784. Retitled in v5 (July 2026) to "Successor-Generator Planning with LLM-generated Heuristics". It is arXiv only, with no venue listed.
- Meneguzzi et al., "Hierarchical Task Network Planning with LLM-Generated Heuristics". OpenReview lists it as a NeurIPS 2026 poster; only the OpenReview metadata was checked.
