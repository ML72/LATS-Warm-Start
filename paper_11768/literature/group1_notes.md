# Group 1 bibliography verification notes

Checked 2026-11-22. BibTeX file: `group1.bib` (same folder), 19 entries.

## How the checks were done

- **Titles, authors and abstracts:** arXiv API (`export.arxiv.org/api/query`), read as raw XML.
- **Venue, pages and volume:** taken from the publisher's own page or BibTeX:
  - PMLR paper pages
  - NeurIPS and ICLR proceedings pages, plus their `/bibtex` links
  - ACL Anthology `.bib` files
  - the AAAI OJS citation metadata
  - OpenReview records (`venue` and `_bibtex` fields)
- **DBLP was not used.** dblp.org, dblp.uni-trier.de and dblp.dagstuhl.de all served an Anubis bot-check page to curl and to WebFetch, and I did not try to get around it.
- **Semantic Scholar API:** used only to locate venues. Every venue below was then confirmed on the primary page.
- **Fields left out on purpose:** publisher `editor`, `abstract` and `pdf` fields. ExpeL's issue number (17) is also left out of the .bib, because `acl_natbib.bst` warns when an `@inproceedings` entry has both `volume` and `number`.
- **Compile test:** ran `bibtex` with the current `acl_natbib.bst` from github.com/acl-org/acl-style-files. Result: 19 entries, 0 warnings, 0 errors. That style prints `@misc` + `eprint`/`archivePrefix` as "*Preprint*, arXiv:XXXX.XXXXX".
- **Titles:** `acl_natbib` converts titles to sentence case. Method names and acronyms are protected with braces.

---

## Candidate references

### 1. `zhou2024language` — VERIFIED (ICML 2024)
- **Sources:** https://arxiv.org/abs/2310.04406 (via arXiv API); https://proceedings.mlr.press/v235/zhou24r.html (PMLR BibTeX, PMLR 235:62138-62160).
- **Discrepancies:** none. The authors match. Your title matches the ICML title. (The arXiv title has no commas: "Reasoning Acting and Planning".)
- **Summary:**
  - LATS puts Monte Carlo Tree Search inside LM agents, using in-context learning. The search adds LM-powered value functions and self-reflections, and the environment provides external feedback.
  - The search tree is built per task. The abstract describes no memory that carries across tasks.
  - Evaluated on programming, interactive QA, web navigation and math. Reported results: 92.7% pass@1 on HumanEval (GPT-4) and an average score of 75.9 on WebShop (GPT-3.5).

### 2. `yao2023tree` — VERIFIED (NeurIPS 2023)
- **Sources:** https://arxiv.org/abs/2305.10601; https://papers.nips.cc/paper_files/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract-Conference.html (NeurIPS BibTeX, vol. 36, pp. 11809-11822, DOI 10.52202/075280-0517).
- **Discrepancy:** NeurIPS lists the author as **"Tom Griffiths"**; arXiv has "Thomas L. Griffiths". The .bib uses the NeurIPS form. All other authors and the author order match.
- **Summary:**
  - ToT generalizes chain-of-thought into a search over "thoughts" (coherent text units). The LM proposes thoughts, evaluates them itself, and can look ahead or backtrack.
  - Nothing is stored across problems.
  - Evaluated on Game of 24, Creative Writing and Mini Crosswords. On Game of 24 with GPT-4, ToT solves 74% versus 4% for CoT.

### 3. `hao2023reasoning` — VERIFIED (EMNLP 2023, main conference)
- **Sources:**
  - https://arxiv.org/abs/2305.14992
  - https://aclanthology.org/2023.emnlp-main.507.bib (pp. 8154-8173, DOI 10.18653/v1/2023.emnlp-main.507)
  - https://ar5iv.labs.arxiv.org/html/2305.14992 (for the task names)
- **Discrepancies:** none in title or venue. Full author list: Shibo Hao, Yi Gu, Haodi Ma, Joshua Hong, Zhen Wang, Daisy Wang, Zhiting Hu. The ACL Anthology uses "Joshua Hong" and "Daisy Wang"; arXiv uses "Joshua Jiahua Hong" and "Daisy Zhe Wang". The .bib uses the Anthology forms.
- **Summary:**
  - RAP uses the LLM both as a world model (predicting the next state) and as the reasoning agent. MCTS builds a reasoning tree guided by the world model and task-specific rewards.
  - Evaluated on plan generation (Blocksworld), math reasoning (GSM8K) and logical inference (PrOntoQA).
  - In plan generation, RAP on LLaMA-33B beats CoT on GPT-4 by a 33% relative margin.

### 4. `yao2023react` — VERIFIED (ICLR 2023, "notable top 5%")
- **Sources:**
  - https://arxiv.org/abs/2210.03629
  - OpenReview record for https://openreview.net/forum?id=WE_vluYUL-X, read through the OpenReview search API: venue "ICLR 2023 notable top 5%"; `_bibtex` booktitle "The Eleventh International Conference on Learning Representations".
- **Discrepancies:** none. Full list: Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, Yuan Cao. OpenReview writes "Karthik R Narasimhan", and the .bib follows it.
- **Summary:**
  - ReAct prompts LLMs to interleave reasoning traces with task actions. The actions query external sources such as a Wikipedia API or an environment.
  - Evaluated on HotpotQA and FEVER (QA and fact verification) and on ALFWorld and WebShop. On the last two it beats imitation and RL methods by 34% and 10% absolute success, using one or two in-context examples.

### 5. `shinn2023reflexion` — VERIFIED (NeurIPS 2023)
- **Sources:** https://arxiv.org/abs/2303.11366; https://papers.nips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html (NeurIPS BibTeX, vol. 36, pp. 8634-8652, DOI 10.52202/075280-0377).
- **Discrepancies:**
  - The **NeurIPS version has 5 authors**: Noah Shinn, Federico Cassano, Ashwin Gopinath, Karthik Narasimhan, Shunyu Yao. arXiv v4 has 6, adding **Edward Berman**. The .bib uses the NeurIPS list.
  - NeurIPS prints the title in lower case ("Reflexion: language agents with verbal reinforcement learning"); arXiv uses title case.
- **Summary:**
  - Reflexion agents reflect verbally on task feedback. They keep the reflective text in an episodic memory buffer and use it in later trials, without any weight updates.
  - Evaluated on sequential decision-making, coding and language reasoning. It reaches 91% pass@1 on HumanEval.

### 6. `wan2024alphazero` — VERIFIED (ICML 2024), with an author-order discrepancy
- **Sources:**
  - https://arxiv.org/abs/2309.17179
  - https://proceedings.mlr.press/v235/wan24c.html (PMLR BibTeX, PMLR 235:49890-49920)
  - First page of the PMLR PDF (https://raw.githubusercontent.com/mlresearch/v235/main/assets/wan24c/wan24c.pdf)
- **Discrepancies:**
  - **First author.** The ICML version lists **Ziyu Wan first**, then Xidong Feng. The PDF footnote reads "*Equal contribution, order determined by flipping a coin." arXiv lists Feng first. The key is therefore `wan2024alphazero`, not `feng2024...`.
  - **Title capitalization.** ICML: "**AlphaZero-Like** Tree-Search can Guide Large Language Model Decoding and Training". arXiv: "Alphazero-like ...".
  - **Full ICML author order:** Ziyu Wan, Xidong Feng, Muning Wen, Stephen Marcus McAleer, Ying Wen, Weinan Zhang, Jun Wang.
  - **Spelling.** PMLR's metadata spells "Mcaleer", but the PDF and arXiv spell "McAleer". The .bib uses McAleer.
- **Summary:**
  - TS-LLM is an AlphaZero-like tree-search framework in which a learned value function guides LLM decoding. The same search is also used during training to improve the LLM iteratively.
  - What it learns is parametric (a learned value function, plus the LLM itself trained with search), not an external memory.
  - Evaluated on reasoning, planning, alignment and decision-making tasks, with search trees up to depth 64.

### 7. `zhang2024rest` — VERIFIED (NeurIPS 2024)
- **Sources:** https://arxiv.org/abs/2406.03816; https://papers.nips.cc/paper_files/paper/2024/hash/76ec4dc30e9faaf0e4b6093eaa377218-Abstract-Conference.html (NeurIPS BibTeX, vol. 37, pp. 64735-64772, DOI 10.52202/079017-2066).
- **Discrepancies:** none. Full list: Dan Zhang, Sining Zhoubian, Ziniu Hu, Yisong Yue, Yuxiao Dong, Jie Tang.
  - The NeurIPS BibTeX writes the title as `ReST-MCTS\ast`, which fails in LaTeX text mode. The .bib uses `{ReST-MCTS*}` instead.
- **Summary:**
  - ReST-MCTS* is reinforced self-training built on process-reward-guided tree search (MCTS*). Given oracle final answers, it infers per-step process rewards, which then train the process reward model and select traces for policy self-training.
  - At equal search budget its search beats Best-of-N and ToT. As a self-training method it beats ReST^EM and Self-Rewarding LM.

### 8. `gandhi2024stream` — VERIFIED (COLM 2024)
- **Sources:** https://arxiv.org/abs/2404.03683; OpenReview record https://openreview.net/forum?id=2cop2jmQVL (venue "COLM", venueid colmweb.org/COLM/2024/Conference; `_bibtex` booktitle "First Conference on Language Modeling", 2024).
- **Discrepancies:** none in venue or year. The COLM version spells two authors **"Denise H J Lee"** and **"Noah Goodman"**; arXiv has "Denise Lee" and "Noah D. Goodman". The .bib uses the COLM forms.
- **Does it use Countdown?** Yes. The abstract demonstrates the approach "using the simple yet difficult game of Countdown".
- **Summary:**
  - SoS writes a search process out as a flattened string (a "stream of search") and pretrains a transformer from scratch on streams produced by heuristic solvers for Countdown.
  - This pretraining raises search accuracy by 25% over training only on optimal trajectories.
  - Further fine-tuning with APA and STaR solves 36% of previously unsolved problems.

### 9. `katz2024thought` — VERIFIED (NeurIPS 2024)
- **Sources:**
  - https://arxiv.org/abs/2404.11833
  - https://papers.nips.cc/paper_files/paper/2024/hash/fa080fe0f218871faec1d8ba20e491d5-Abstract-Conference.html (NeurIPS BibTeX, vol. 37, pp. 138491-138568, DOI 10.52202/079017-4395)
  - https://arxiv.org/html/2404.11833v3 (for the four problems)
- **Discrepancies:** none. The authors match. The full title is "Thought of Search: Planning with Language Models Through The Lens of Efficiency".
- **Summary:**
  - The paper analyzes how sound, complete and efficient LLM planning methods are. It argues that recent methods give up soundness and completeness and are also inefficient.
  - It proposes having the LLM write Python code for the two essential search components, the successor generator and the goal test, then running a sound and complete search with that code.
  - This solves all four datasets (24 game, Mini crosswords, BlocksWorld, PrOntoQA) at 100% accuracy with only a few LLM calls.

### 10. `zhao2024expel` — VERIFIED (AAAI 2024)
- **Sources:**
  - https://arxiv.org/abs/2308.10144 (comment: "Accepted by ... AAAI-24")
  - https://ojs.aaai.org/index.php/AAAI/article/view/29936 (vol. 38, issue 17, pp. 19632-19642, DOI 10.1609/aaai.v38i17.29936)
  - https://arxiv.org/html/2308.10144v3 (for the benchmarks)
- **Discrepancies:** none. Full list: Andrew Zhao, Daniel Huang, Quentin Xu, Matthieu Lin, Yong-Jin Liu, Gao Huang.
- **Summary:**
  - ExpeL gathers experience on a set of training tasks by itself and extracts natural-language insights from it. At inference it recalls those insights and past experiences, with no parameter updates.
  - Evaluated on HotpotQA, ALFWorld and WebShop.
  - A transfer experiment moves HotpotQA insights to FEVER: 70% success versus 63% for ReAct.

### 11. `hui2024rot` — VERIFIED as an arXiv preprint (no peer-reviewed venue found)
- **Sources:**
  - arXiv API for 2404.05449 (v1, v2, v3); https://arxiv.org/abs/2404.05449
  - Full text: https://arxiv.org/html/2404.05449v3
- **Venue checks, all negative:**
  - Semantic Scholar lists the venue as arXiv only.
  - The OpenReview search returned only unrelated "RoT" papers.
  - The ACL Anthology author page https://aclanthology.org/people/w/wenyang-hui/ lists only two 2023 papers.
  - Web search found no proceedings version.
- **Discrepancies:**
  - **No venue found**, so it is cited as `@misc` (arXiv, cs.CL).
  - **The author list changed between versions.** v3 (current, 2024-07-18) lists Wenyang Hui and Kewei Tu, which matches your candidate. v1 listed Wenyang Hui, Yan Wang, Kewei Tu, Chengyue Jiang. v2 listed Wenyang Hui, Chengyue Jiang, Yan Wang, Kewei Tu.
- **What RoT does (your description confirmed, with one nuance):**
  - A strong LLM (gpt-4 in the experiments) reflects on a weak LLM's earlier tree searches and summarizes a natural-language **task-level guideline**.
  - The searches it reflects on are BFS/MCTS trees built on training samples of the same task. For example, for Blocksworld: MCTS with 20 iterations and BFS with beam size 20 on 40 training samples.
  - "Important state selection" keeps the states where a child's value differs from the parent's by more than λ. An iterative-improvement loop then refines the guideline.
  - The guideline goes into the prompts of later BFS/MCTS searches, and also helps CoT and CoT-SC. RoT is compared against LEAP.
  - **Nuance:** the guideline is learned per task from training instances of that task. There is no cross-task retrieval.
- **Tasks:** Blocksworld, GSM8k and CraigslistBargain (confirmed). The weak LLMs are phi-2, mistral-7b and mixtral-8x7b; CraigslistBargain also reports chatgpt and gpt-4.

### 12. `yang2024cops` — VERIFIED as an arXiv preprint (no archival venue)
- **Sources:**
  - https://arxiv.org/abs/2410.16670 and https://arxiv.org/html/2410.16670v1
  - OpenReview record 9W6Z9IeLzc: venue "Submitted to ICLR 2025", venueid ICLR.cc/2025/Conference/Rejected_Submission.
  - OpenReview record 8DLW1saLEY: venue "LanGame Poster", i.e. the NeurIPS 2024 Workshop "Language Gamification".
- **Discrepancies:** none in authors or title.
  - Venue: it was **rejected from ICLR 2025**, and the only acceptance is a **NeurIPS 2024 workshop poster (LanGame)**. The .bib cites the arXiv version.
  - If you want to cite the workshop instead, OpenReview's BibTeX uses booktitle "Language Gamification - NeurIPS 2024 Workshop", year 2024, url https://openreview.net/forum?id=8DLW1saLEY.
- **What it retrieves:** yes, trajectories from other tasks. The paper describes "selecting distribution-matched experiences from previous task trajectories" from a memory bank D = {τ_1, ..., τ_n}.
  - Offline setting: the experiences are fully external.
  - Online setting: they are fully self-derived.
- **Summary:**
  - CoPS picks cross-task experiences through a provable pessimism-based selection strategy. Per Algorithm 1, it samples k trials from the bank with probabilities that trade reward against distance to a state-sampled experience, concatenates them, and conditions every action on them in context.
  - Evaluated on ALFWorld, WebShop and HotPotQA. It claims better sample efficiency than resource-heavy methods such as LATS, and gives a theoretical analysis of both settings.

### 13. `wang2025agent` — VERIFIED (ICML 2025)
- **Sources:** https://arxiv.org/abs/2409.07429; https://proceedings.mlr.press/v267/wang25bx.html (PMLR BibTeX, PMLR 267:63897-63911).
- **Discrepancies:** none. The venue is ICML 2025, as you guessed, and the authors match.
- **Summary:**
  - AWM induces reusable "workflows" (commonly reused routines) from agent trajectories and feeds the relevant ones back to the agent to guide later actions.
  - It works offline (workflows induced from training examples) and online (induced on the fly from test queries).
  - Evaluated on Mind2Web and WebArena: +24.6% and +51.1% relative success. Online AWM beats baselines by 8.9 to 14.0 absolute points in cross-task, cross-website and cross-domain splits.

### 14. `yang2024buffer` — VERIFIED (NeurIPS 2024)
- **Sources:** https://arxiv.org/abs/2406.04271 (comment: "NeurIPS 2024 Spotlight"); https://papers.nips.cc/paper_files/paper/2024/hash/cde328b7bf6358f5ebb91fe9c539745e-Abstract-Conference.html (NeurIPS BibTeX, vol. 37, pp. 113519-113544, DOI 10.52202/079017-3607).
- **Discrepancies:** none. Full list: Ling Yang, Zhaochen Yu, Tianjun Zhang, Shiyi Cao, Minkai Xu, Wentao Zhang, Joseph E. Gonzalez, Bin Cui.
- **Game of 24?** Yes. The abstract reports +11% on Game of 24 over the previous state of the art.
- **Summary:**
  - BoT keeps a "meta-buffer" of high-level thought-templates distilled from problem solving across tasks. For each problem it retrieves a relevant template and instantiates it, and a buffer-manager updates the meta-buffer as more tasks are solved.
  - Evaluated on 10 reasoning tasks, with gains of +11% on Game of 24, +20% on Geometric Shapes and +51% on Checkmate-in-One.
  - On average it costs 12% of multi-query methods such as ToT and GoT.

### 15. `wang2024voyager` — VERIFIED (TMLR 2024)
- **Sources:** https://arxiv.org/abs/2305.16291; OpenReview record https://openreview.net/forum?id=ehfRiF0R3a.
  - Venue "Accepted by TMLR", publication date 2024-03-19, certification "J2C Certification".
  - `_bibtex`: journal Transactions on Machine Learning Research, ISSN 2835-8856, year 2024.
- **Discrepancies:** none. TMLR is correct, and the year is 2024. The 2023 OpenReview records are workshop versions (IMOL, ALOE and FMDM at NeurIPS 2023).
- **Summary:**
  - Voyager is a GPT-4-driven lifelong-learning agent for Minecraft. It has three parts: an automatic curriculum, an ever-growing library of skills stored as executable code, and iterative prompting that uses environment feedback, execution errors and self-verification.
  - It collects 3.3x more unique items and travels 2.3x farther, and reaches tech-tree milestones up to 15.3x faster than the previous state of the art.
  - It reuses its skill library to solve new tasks in a new world.

### 16. `zheng2024synapse` — VERIFIED (ICLR 2024)
- **Sources:**
  - https://arxiv.org/abs/2306.07863 (arXiv ID found via title search; comment "ICLR 2024")
  - OpenReview record https://openreview.net/forum?id=Pc8AU1aF5e: venue "ICLR 2024 poster"; `_bibtex` booktitle "The Twelfth International Conference on Learning Representations".
- **Discrepancies:** none. A workshop version also exists (FMDM@NeurIPS2023).
- **Summary:**
  - Synapse is a computer-control agent with three parts:
    - state abstraction, which filters raw states;
    - trajectory-as-exemplar prompting, which uses complete abstracted trajectories as exemplars;
    - an exemplar memory, which stores exemplar embeddings and retrieves them by similarity for new tasks.
  - Evaluated on MiniWoB++ (99.2% average success over 64 tasks, using demonstrations from only 48) and Mind2Web (56% relative improvement in step success rate).

---

## Additional papers (2023-2026), verified the same way

### 17. `yu2025exact` — VERIFIED (ICLR 2025). Meets criterion (b).
- **Sources:**
  - https://arxiv.org/abs/2410.02052 (v5)
  - https://proceedings.iclr.cc/paper_files/paper/2025/hash/a3b893ba1de12f76020b03f7ae8e1afd-Abstract-Conference.html (ICLR BibTeX, pp. 65157-65184; the `volume = {2025}` field was left out)
  - https://arxiv.org/html/2410.02052v5 (method details)
- **Why it is relevant:** this is an MCTS agent with a persistent memory that carries across tasks.
  - Contrastive reflections on past errors are embedded by (task, state) and stored in a vector database.
  - For each new task the agent retrieves the m=2 most similar reflections, using a cosine-similarity threshold of 0.25, and adds them to the policy and value prompts during search.
- **Summary:**
  - R-MCTS extends MCTS for web agents in two ways: contrastive reflection, which learns from past interactions, and multi-agent debate for state evaluation.
  - "Exploratory Learning" fine-tunes GPT-4o to search without an external search algorithm.
  - On VisualWebArena, R-MCTS with GPT-4o gains 6-30% relative over the previous state of the art. The fine-tuned GPT-4o reaches 87% of R-MCTS performance with less compute (figure from the arXiv v5 abstract).

### 18. `xie2026sga` — VERIFIED (Findings of ACL 2026). Meets criterion (a).
- **Sources:** https://aclanthology.org/2026.findings-acl.60/ (abstract), https://aclanthology.org/2026.findings-acl.60.bib (pp. 1176-1193, DOI 10.18653/v1/2026.findings-acl.60), and the Anthology PDF (for benchmarks and backbones).
  - Xin Xie and Dongyun Xue are marked as equal contributors.
- **Why it is relevant:** it reuses offline MCTS trajectories across tasks as a memory that can be retrieved, without any training. This amounts to amortizing search into a cross-task experience store.
- **Summary:**
  - Offline, MCTS explores the solution space, and high-quality trajectories are distilled into de-lexicalized State-Goal-Action (SGA) "atoms".
  - Online, a retrieval-augmented agent fetches relevant atoms through hybrid symbolic and semantic matching, and uses them as soft hints in the current context.
  - Evaluated on the tool-use benchmarks StableToolBench, ToolHop and BFCL v3 with Qwen3 backbones. Qwen3-8B's average rises from 30.93% (ReAct) to 44.79%. LangMem is a baseline, and GPT-5 is a proprietary reference.

### 19. `ouyang2026reasoningbank` — VERIFIED (ICLR 2026). Meets criterion (a).
- **Sources:**
  - https://arxiv.org/abs/2509.25140 (v2, comment "Accepted to ICLR 2026")
  - https://proceedings.iclr.cc/paper_files/paper/2026/hash/980ea04d23d1f6908964eba2a74afe45-Abstract-Conference.html (ICLR BibTeX, pp. 94327-94354)
  - https://arxiv.org/html/2509.25140v2 (for the benchmarks)
- **Note:** the ICLR proceedings write "Long Le"; arXiv writes "Long T. Le". The .bib uses the proceedings form.
- **Why it is relevant:** it is a persistent memory across tasks built from earlier successful and failed trajectories, coupled with test-time scaling. The scaling is parallel and sequential sampling, not tree search.
- **Summary:**
  - ReasoningBank distills generalizable reasoning strategies from the agent's own self-judged successes and failures. At test time it retrieves relevant memories and writes new learnings back into the bank.
  - Memory-aware test-time scaling (MaTTS) spends more compute per task to generate varied experiences, which give contrastive signals for building better memories.
  - Evaluated on WebArena, Mind2Web and SWE-Bench-Verified.

### Checked but not added
- **MC-DML.** Shi, Fang, Chen, "Monte Carlo Planning with Large Language Model for Text-Based Game Agents", ICLR 2025, pp. 52924-52944, arXiv:2504.16855. Verified on proceedings.iclr.cc (hash 837ff662214b04e7ea8c43f095fe0dd7) and on arXiv.
  - Left out because its "cross-trial memory" holds reflections on failed simulations. Those reflections are reused only "in subsequent simulations under the same root node", i.e. within one search, not across tasks.
  - It is useful as a contrast case (within-search reflective memory in LLM-guided MCTS, Jericho games).
- **RASPberry** (Findings of ACL 2025). Left out: it combines MCTS with document retrieval for multi-hop QA and does not reuse past search experience.
- **Lead only, NOT VERIFIED, do not cite without checking:** BREW (arXiv 2511.20297). It appeared in search results as using MCTS to build an agent knowledge base from past interactions. I did not fetch it.
