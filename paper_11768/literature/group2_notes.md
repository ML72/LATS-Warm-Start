# Group 2 bibliography verification notes

Checked 2026-11-22. Companion file: `group2.bib` (same folder).

## How this was checked

- **DBLP could not be used.** dblp.org and its mirrors (dblp.uni-trier.de, dblp.dagstuhl.de) answered every automated request with an Anubis bot-check or "Access Denied" page. No field in `group2.bib` comes from DBLP.
- **Sources used instead:**
  - Crossref DOI metadata (`api.crossref.org/works/<doi>`). Publishers deposit this metadata themselves.
  - Publisher landing pages: Springer, Nature, IJCAI, NeurIPS proceedings, Routledge.
  - Official proceedings PDFs: AAAI, IJCAI, IFAAMAS, ISAIM 2006.
  - arXiv API, Semantic Scholar API, AMS MathSciNet MRef, zbMATH Open.
- **Sites that blocked automated access:** ACM DL, ScienceDirect, IEEE (not attempted), JSTOR, HAL, CORE, ojs.aaai.org and Taylor & Francis. Where only those hosts carry a fact, these notes say so.
- **Secondary sources:** OpenAlex was used only for two abstracts (Browne; Childs). One page from UT Austin and one from Wikipedia are also used, and each use is labelled.
- **Citation keys:** last name + year + first word of the title. A leading article (A/An/The) is skipped, giving `browne2012survey`, `holm1979simple` and `efron1993introduction`. The other keys follow the `kocsis2006bandit` pattern.
- **Test build:** the file was run through BibTeX with `acl_natbib.bst`, with no errors or warnings.

## Summary table

| # | key | status | discrepancy vs. your candidate |
|---|-----|--------|--------------------------------|
| 1 | kocsis2006bandit | VERIFIED | none |
| 2 | gelly2007combining | VERIFIED | none in the bibliographic data. The claim is confirmed by the authors' own AAAI 2008 account; the ICML full text was unreachable (see entry) |
| 3 | gelly2011monte | VERIFIED | none. RAVE itself first appeared in #2 |
| 4 | finnsson2008simulation | VERIFIED | the paper never uses the names "MAST" or "Move-Average Sampling Technique"; those come later (see entry) |
| 5 | rosin2011multi | VERIFIED | none in the bibliographic data. The paper's algorithm is called PUCB, not PUCT |
| 6 | silver2017mastering | VERIFIED | none |
| 7 | browne2012survey | VERIFIED | none |
| 8 | anand2015asap | VERIFIED | none |
| 9 | jiang2014improving | VERIFIED | none |
| 10 | li2006towards | VERIFIED | none (no page numbers exist) |
| 11 | childs2008transpositions | VERIFIED | none. The venue is formally a *Symposium* (CIG 2008, Perth) |
| 12 | anthony2017thinking | VERIFIED | none (the venue was called NIPS in 2017) |
| 13 | orseau2018single | VERIFIED | minor name forms only ("Levi H. S. Lelis"; accent on "Théophane") |
| 14 | holm1979simple | VERIFIED | none. Do not add DOI 10.2307/4615733: it does not exist |
| 15 | efron1993introduction | VERIFIED, with caveats | publisher is "Chapman & Hall" (New York), not "Chapman & Hall/CRC". The current publisher lists the year as 1994 |
| A1 | hostetler2014state | VERIFIED | (additional work) pages not verifiable, so left out |
| A2 | silver2008sample | VERIFIED | (additional work) |
| A3 | jabbariarfaee2010bootstrap / jabbariarfaee2011learning | VERIFIED | (additional work, conference and journal versions) |
| S | finnsson2010learning | VERIFIED | (supporting citation for the name "MAST") |
| S2 | gelly2008achieving | VERIFIED | (supporting citation: verbatim "equivalent experience" and RAVE definitions) |

---

## 1. kocsis2006bandit — VERIFIED

**Sources**
- https://link.springer.com/chapter/10.1007/11871842_29 — Springer chapter page. It gives the citation meta tags, a "Cite this paper" string, the editors and the abstract.
- https://api.crossref.org/works/10.1007/11871842_29

**Verified fields**
- Levente Kocsis, Csaba Szepesvári.
- "Bandit Based Monte-Carlo Planning".
- In: Johannes Fürnkranz, Tobias Scheffer, Myra Spiliopoulou (eds.), *Machine Learning: ECML 2006*, LNCS vol. 4212, Springer, Berlin/Heidelberg, pp. 282–293, 2006. doi:10.1007/11871842_29.

**Discrepancies:** none. Your venue, LNCS volume and year are correct.

**Summary**
- The paper introduces UCT, which "applies bandit ideas to guide Monte-Carlo planning" for large-state-space MDPs. Finnsson & Björnsson (2008), #4, describe it as UCB1 applied to trees.
- For finite-horizon or discounted MDPs, the authors show UCT is consistent and derive finite-sample bounds on the estimation error caused by sampling.
- Experiments show UCT is significantly more efficient than its alternatives in several domains.

## 2. gelly2007combining — VERIFIED; the claim is confirmed from the authors' companion paper

**Sources**
- https://api.crossref.org/works/10.1145/1273496.1273531 — ACM-deposited record. It gives the title, the authors, "Proceedings of the 24th international conference on Machine learning", pp. 273–280, ACM, 20 June 2007, and the event "ICML '07 & ILP '07".
- Semantic Scholar API record, which gives the full abstract and the DBLP key conf/icml/GellyS07.
- https://mlanthology.org/icml/2007/gelly2007icml-combining — secondary.
- Full-text hosts were all unreachable: the official ICML 2007 proceedings URLs now return 404, ACM DL returned 403, and HAL and CORE are behind bot protection.

**Discrepancies:** none (ICML 2007 is correct).

**Your claim: new nodes are initialised from an offline value function, expressed as equivalent experience / pseudo-visits.**
- **Confirmed by the abstract:**
  - "The TD(λ) algorithm can learn a value function offline for the on-policy distribution."
  - Of the three ways the paper combines it with UCT, "Third, the offline value function is used as prior knowledge in the UCT search tree."
  - "The third algorithm outperforms UCT with handcrafted prior knowledge."
- **Confirmed from the authors' own companion paper.** The ICML text itself was unreachable. The source is Gelly & Silver, "Achieving Master Level Play in 9 × 9 Computer Go", AAAI 2008, pp. 1537–1540 — official PDF https://cdn.aaai.org/AAAI/2008/AAAI08-257.pdf, linked from https://research.google/pubs/achieving-master-level-play-in-9-x-9-computer-go/. It says:
  - "We have introduced two new algorithms to address these weaknesses (Gelly & Silver 2007). The first algorithm, heuristic UCT, uses a heuristic function to initialise the values of new positions in the tree. … we estimate the value function, using a linear combination of a million binary features, trained offline by temporal-difference learning."
  - "When a node is first added to the search tree, it is initialised according to the heuristic function, Q(s,a) = Q_h(s,a) and n(s,a) = n_h(s,a). The quantity n_h indicates our confidence in the heuristic in terms of equivalent experience. This corresponds to the number of simulations that UCT would require to achieve a value of similar accuracy." Footnote: "This is equivalent to a beta prior if binary outcomes are used."
  - "After initialisation, the value and count are updated using standard Monte-Carlo simulation."
- So "prior value plus equivalent-experience (pseudo-visit) count from an offline TD-learned value function" is exactly the authors' description, and they credit it to the ICML 2007 paper.
- **Caveats:**
  - The verbatim wording is from the 2008 companion paper, not the ICML 2007 text. If you quote, quote the 2008 paper (supporting entry `gelly2008achieving` in the .bib).
  - The 2008 paper also compares other priors: a handcrafted MoGo heuristic, a "grandfather" heuristic, and an even-game heuristic.

**Summary**
- The paper studies three ways to combine an offline value function, learned by TD(λ), with UCT's online sample-based value function:
  1. use it as the default (rollout) policy;
  2. combine the UCT value with "a rapid online estimate of action values" (the RAVE idea);
  3. use it as prior knowledge for nodes in the tree.
- In 9×9 Go against GnuGo 3.7.10:
  - (1) beat a random rollout policy but lost to a weaker handcrafted one;
  - (2) outperformed UCT;
  - (3) outperformed UCT with handcrafted priors.
- Combined in MoGo, each technique significantly improved playing strength.

**What statistic is shared, and how.**
- **Prior knowledge (approach 3):** a new node starts from Q_h and the pseudo-count n_h (equivalent experience), as quoted above.
- **Rapid online estimate (approach 2):** this is the origin of RAVE. The authors' own definition is quoted under #3. Finnsson & Björnsson (2010, fetched, ref. "Gelly and Silver 2007") describe it the same way:
  - When a simulation is backed up, each node updates not only Q(s,a) for the action taken. It also updates the RAVE values Q_RAVE(s,a′) of sibling actions a′ that occur *later on the same simulated path* (all-moves-as-first, applied at every tree level).
  - The two estimates are kept separately and mixed as β(s)·Q_RAVE(s,a) + (1−β(s))·Q(s,a).
  - β(s) shrinks as the visit count grows, so RAVE dominates early and plain Monte-Carlo dominates later.

## 3. gelly2011monte — VERIFIED

**Sources**
- https://api.crossref.org/works/10.1016/j.artint.2011.03.007 — Elsevier record.
- https://research.google/pubs/monte-carlo-tree-search-and-rapid-action-value-estimation-in-computer-go/ — abstract.
- Semantic Scholar record (pages 1856–1875; DBLP key journals/ai/GellyS11).
- The same citation appears in the reference list of Jiang et al. 2014 (#9, fetched).

**Verified fields:** Artificial Intelligence 175(11):1856–1875, July 2011, doi:10.1016/j.artint.2011.03.007.

**Discrepancies:** none. One note: RAVE was introduced in #2 (2007). This 2011 article is the full journal treatment. Citing 2011 for RAVE is standard, but the original is #2.

**Summary**
- The abstract says the article describes two extensions to Monte-Carlo tree search. Applied to MoGo, they made it "the first program to achieve dan (master) level in 9×9 Go."
- It surveys the Monte-Carlo revolution in computer Go and gives "a comprehensive description, in theory and in practice, of this extended framework".
- The fetched abstract does not name the two extensions. The title names RAVE. The second extension (heuristic/prior-knowledge MCTS) matches #2, but that is not confirmed from fetched text of this article.

**What is shared (RAVE).** Wording from the same authors' AAAI 2008 paper (fetched, see #2); the 2011 article body was not reachable.
- "The RAVE algorithm provides a simple way to share experience between classes of related positions, resulting in a rapid, but biased value estimate. The RAVE value Q̃(s,a) is the average outcome of all simulations in which move a is selected in position s, or in any subsequent position".
- It "generalises the value of move a across all positions in the subtree" below s.
- It is mixed with the unbiased Monte-Carlo value Q(s,a) by "a linear combination of these values with a decaying weight β". An "equivalence parameter k controls the number of simulations when both estimates are given equal weight".
- In "heuristic UCT–RAVE" the RAVE statistics are also initialised from the heuristic: Q̃(s,a) = Q_h(s,a), ñ(s,a) = ñ_h(s,a), i.e. equivalent experience for the RAVE value.

## 4. finnsson2008simulation — VERIFIED; the name "MAST" is not in this paper

**Sources**
- https://cdn.aaai.org/AAAI/2008/AAAI08-041.pdf — the official AAAI PDF. Its header reads "Proceedings of the Twenty-Third AAAI Conference on Artificial Intelligence (2008)". Printed page numbers run 259–264. It carries "Copyright © 2008, Association for the Advancement of Artificial Intelligence".
- https://www.cs.utexas.edu/~shivaram/readings/b2hd-FinnssonBjornsson2008.html — secondary BibTeX. It gives AAAI Press, editors Dieter Fox & Carla P. Gomes, and ISBN 978-1-57735-368-3. Only "AAAI Press" was used; the editors and ISBN were left out of the .bib.

**Discrepancies**
- Authors, title, venue and year are all correct.
- **The AAAI 2008 paper never uses "MAST" or "Move-Average Sampling Technique".** It describes the technique as an "improved version of our agent" and an "unexplored action selection enhancement".
- The name is introduced in the authors' later papers. Each defines "Move-Average Sampling Technique (MAST) (Finnsson and Björnsson 2008)", crediting this AAAI 2008 paper:
  - "Simulation Control in General Game Playing Agents" (2009, author copy https://staff.ru.is/yngvi/pdf/FinnssonB09a.pdf; workshop venue not verified).
  - "Learning Simulation Control in General Game-Playing Agents", AAAI 2010 (`finnsson2010learning`; author copy https://staff.ru.is/yngvi/pdf/FinnssonB10a.pdf).
- The author copy of their 2009 journal paper also does not use the term (Björnsson & Finnsson, "CadiaPlayer: A Simulation-Based General Game Player", IEEE TCIAIG 1(1):4–15, doi:10.1109/TCIAIG.2009.2018702 per Crossref; copy at https://staff.ru.is/yngvi/pdf/BjornssonF09.pdf).
- **Recommendation:** "MAST (Finnsson and Björnsson, 2008)" matches the authors' own credit. If you spell out the acronym, add `finnsson2010learning`.

**Your claim "move statistics independent of state": confirmed, verbatim.**
- 2008 paper: "the agent also keeps for each action encountered its average return independent of the state where it was played, i.e. Q_h(a). This value is used to bias which unexplored action to investigate next, both in the MC playout phase and when encountering nodes in the UCT tree having unexplored actions."
- Selection uses Gibbs sampling, P(a) = e^{Q_h(a)/τ} / Σ_b e^{Q_h(b)/τ}.
- 2010 paper: Q_h(a) is a global (over all simulations) average, kept in a lookup table, of all values backed up "in any state when action a has been selected".

**Summary**
- The paper describes CadiaPlayer, a general-game-playing agent that picks actions by Monte Carlo/UCT simulation instead of minimax search with a learned evaluation function. It won the 2007 AAAI GGP competition.
- It compares UCT with plain Monte-Carlo players on Connect-4, Checkers, Othello and Breakthrough.
- It introduces a domain-independent way to learn search control from state-independent move averages, as quoted above. Against standard UCT this scored 54–90% across games, and 90% in Breakthrough.

## 5. rosin2011multi — VERIFIED

**Sources**
- https://link.springer.com/article/10.1007/s10472-011-9258-6 — citation meta tags, abstract, keywords.
- https://api.crossref.org/works/10.1007/s10472-011-9258-6

**Verified fields:** Christopher D. Rosin, Annals of Mathematics and Artificial Intelligence 61(3):203–230, 2011, doi:10.1007/s10472-011-9258-6.

**Discrepancies**
- None in author, title, journal, volume, issue or year.
- The issue's cover date is March 2011, but the article went online on 26 Aug 2011.
- **Naming:** the abstract and keywords call the algorithm **PUCB**. "PUCT" does not appear in the abstract or keywords. I could not see the full text to check whether the body uses "PUCT".
- The usual phrase "PUCT (Rosin, 2011)" is how later work refers to the tree version. The AlphaGo Zero article cites Rosin 2011 (confirmed in its reference list on nature.com), but I could not read its text to confirm the word "PUCT" there.
- Safer wording: "the PUCB bandit rule of Rosin (2011), known in tree form as PUCT".

**Summary**
- The paper defines multi-armed bandits with *episode context*. Side information available at the start of an episode lets a predictor weight the arms, and those predictions are then combined with exploration.
- Computer Go, where context biases move choice, is the motivating example.
- With predictor weights M_i, the proposed PUCB algorithm achieves regret O((1/M_*)·sqrt(n log n)), where M_* is the weight on the optimal arm, versus O(sqrt(Kn log n)) for UCB1. The paper adds simulations, extensions and ways to obtain predictors.

## 6. silver2017mastering — VERIFIED

**Sources**
- https://www.nature.com/articles/nature24270 — Dublin Core and citation meta tags, abstract.
- https://api.crossref.org/works/10.1038/nature24270

**Verified fields**
- 17 authors, in order: Silver, Schrittwieser, Simonyan, Antonoglou, Huang, Guez, Hubert, Baker, Lai, Bolton, Chen, Lillicrap, Hui, Sifre, van den Driessche, Graepel, Hassabis.
- Nature 550(7676):354–359, published online 19 Oct 2017. doi:10.1038/nature24270.

**Discrepancies:** none.

**Summary**
- AlphaGo Zero learns Go tabula rasa by reinforcement learning from self-play, with no human data or domain knowledge beyond the rules.
- A neural network is trained to predict "AlphaGo's own move selections and also the winner of AlphaGo's games". That network in turn strengthens the tree search, which produces better self-play in the next iteration.
- It beat the earlier champion-defeating AlphaGo 100–0.

## 7. browne2012survey — VERIFIED

**Sources**
- https://api.crossref.org/works/10.1109/TCIAIG.2012.2186810 — IEEE record. It gives all 10 authors, vol. 4, no. 1, pp. 1–43, and March 2012.
- Abstract from OpenAlex (`api.openalex.org/works/doi:10.1109/tciaig.2012.2186810`). The IEEE page itself was not fetched.

**Discrepancies:** none.

**Summary**
- A survey of the first five years of MCTS research.
- It derives the core algorithm, organises the many proposed variations and enhancements, and summarises results in game and non-game domains.
- It lists open research questions.

## 8. anand2015asap — VERIFIED

**Sources**
- https://ijcai.org/proceedings/2015/216 — page meta tags, embedded IJCAI BibTeX (editors, pages, publisher) and abstract.
- https://ijcai.org/proceedings/2015/0216.pdf — the official PDF, read in full for pp. 1509–1513.

**Verified fields:** Ankit Anand, Aditya Grover, Mausam, Parag Singla. *Proc. IJCAI-15* (eds. Qiang Yang, Michael Wooldridge), pp. 1509–1514, 2015.

**Discrepancies:** none.

**Summary**
- ASAP generalises earlier MDP abstraction frameworks, Givan et al.'s AS and Ravindran & Barto's ASAM.
- It defines equivalence classes over *states* and over *state-action pairs (SAPs)* together, so it finds more symmetries. AS and ASAM are proven to be special cases.
- ASAP-UCT applies these abstractions inside UCT and improves policy quality by up to 26% over UCT and AS-UCT (Jiang et al.).

**What is abstracted:**
- **SAP equivalence.** Two SAPs (s,a) and (s′,a′) are equivalent if:
  - their total transition probability into each abstract next-state class is equal (Condition 1);
  - and their costs are equal (Condition 2).
  - This holds *even when the parent states are not equivalent*.
- **State equivalence.** Two states are equivalent if every applicable action in one has an equivalent SAP in the other, and vice versa.
- **How it is computed.** Abstractions are built bottom-up, level by level (depth by depth), over the current UCT tree. States and SAP layers alternate. All partially explored states at a depth are lumped into one class, following Jiang et al.

**What is shared:**
- "For all the nodes belonging to the same equivalence class, we maintain a single estimate of the expected cost to reach the goal both in the state as well as state-action layers." Abstract nodes start from the average of their members.
- During backup, "any Q-value update for a node in the original tree is shared with all the nodes belonging to the same equivalence class … effectively replicating the rollout sample for every node."
- Node expansion and rollouts stay in the flat (ground) space. Abstractions are recomputed periodically during the decision time, every d_t/(l+1) time units.

## 9. jiang2014improving — VERIFIED

**Source:** https://www.ifaamas.org/Proceedings/aamas2014/aamas/p1289.pdf — the official IFAAMAS PDF. It reads: "Appears in: Alessio Lomuscio, Paul Scerri, Ana Bazzan, and Michael Huhns (eds.), Proceedings of the 13th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2014), May 5–9, 2014, Paris, France". It carries © IFAAMAS, and its printed pages run 1289–1296.

**Discrepancies:** none. Authors are Nan Jiang, Satinder Singh, Richard Lewis.

**Summary**
- Exact homomorphisms are ideal abstractions but rarely exist and are hard to find. The paper instead finds *local* abstractions, defined only on the layered DAG of (state, depth) nodes that UCT explores from the current state.
- It also accepts *approximate* homomorphisms. Within a level, states are merged with a representative state when their rewards match to within ε_R and their transition probabilities into abstract next states match to within ε_T (L1).
- Algorithm 1 builds these abstractions bottom-up in time quadratic in the number of DAG nodes. The paper bounds the performance loss and shows gains on illustrative domains and Othello. It also finds that the smaller UCT's budget, the coarser the best abstraction.

**What is shared:**
- Given an abstraction h, UCT's statistics Q(s,a,d), n(s,d) and n(s,a,d) are stored, retrieved and updated under the key h(s) instead of s.
- So trajectories through any member of an abstract state pool into one value estimate and one visit count. This affects both the exploitation term and the exploration bonus.
- In practice the trajectory budget is split into batches. After each batch the empirical local MDP is rebuilt, the abstraction is recomputed and the UCT values are recomputed.
- State-depth pairs with untried actions are aggressively merged with other such states at the same depth.

## 10. li2006towards — VERIFIED

**Sources**
- http://anytime.cs.umass.edu/aimath06/ — the official symposium site (proceedings.html and top.html; reachable over plain http only). It lists "Towards a Unified Theory of State Abstraction for MDPs — Lihong Li, Thomas J. Walsh, and Michael L. Littman" and links proceedings/P21.pdf.
- http://anytime.cs.umass.edu/aimath06/proceedings/P21.pdf — the paper, read.
- The site title is "Ninth International Symposium on Artificial Intelligence and Mathematics" ("AI & Math 2006"), Fort Lauderdale, Florida, January 4–6, 2006.

**Discrepancies:** none.
- The online proceedings are one PDF per paper, each numbered from page 1, so there are no proceedings page numbers to cite.
- The acronym "ISAIM" is standard but does not appear on the 2006 site itself.

**Summary**
- The paper gives one formal definition of state abstraction for MDPs: an abstraction function φ plus a weighting function w.
- It orders abstractions by fineness and studies five types: model-irrelevance, Q^π-irrelevance, Q*-irrelevance, a*-irrelevance and π*-irrelevance. It proves they form a chain from finest to coarsest in that order.
- **Planning:** the optimal abstract policy is optimal in the ground MDP for the first four types, but not for π*-irrelevance.
- **Q-learning:** it converges to the optimal Q* under model-, Q^π- and Q*-irrelevance. With a*-irrelevance it need not converge, and with π*-irrelevance it may converge to a suboptimal policy.

## 11. childs2008transpositions — VERIFIED

**Sources**
- https://api.crossref.org/works/10.1109/CIG.2008.5035667 — IEEE record. It gives "2008 IEEE Symposium On Computational Intelligence and Games", pp. 389–395, IEEE, and the event "Perth, Australia, 15–18 Dec 2008".
- Abstract from OpenAlex. The IEEE Xplore page was not fetched.

**Discrepancies:** none. "IEEE CIG 2008" is correct; the event is formally a *Symposium*.

**Summary**
- The paper studies two enhancements to UCT.
- First, it treats the search tree as a graph so that statistics are shared among transpositions (the same position reached by different move orders). It considers how the UCT update and selection rules should change in that case.
- Second, it groups moves to reduce the effective branching factor.
- In artificial trees and in Go, both enhancements can increase playing strength.

## 12. anthony2017thinking — VERIFIED

**Sources**
- https://proceedings.neurips.cc/paper_files/paper/2017/file/d8e1344e27a5b08cdfd5d027d9b8d6de-Bibtex.bib — editors, publisher, volume.
- https://proceedings.neurips.cc/paper_files/paper/2017/file/d8e1344e27a5b08cdfd5d027d9b8d6de-Metadata.json — pages 5360–5370 and abstract.
- arXiv:1705.08439 (API record).

**Discrepancies:** none. The venue was then called NIPS 2017; the proceedings are *Advances in Neural Information Processing Systems 30*.

**Summary**
- Expert Iteration (ExIt) splits sequential decision-making into planning, done by tree search, and generalisation, done by a deep network.
- The network's policy then guides the tree search, which produces stronger plans to train on.
- In Hex, ExIt beats REINFORCE for training a network, and the final tabula-rasa tree-search agent defeats MoHex 1.0.

## 13. orseau2018single — VERIFIED

**Sources**
- https://proceedings.neurips.cc/paper_files/paper/2018/file/52c5189391854c93e8a0e1326e56c14f-Bibtex.bib and the matching `-Metadata.json` (pages 3201–3211).
- The proceedings PDF, read.
- arXiv:1811.10928 (API record; journal_ref "NIPS 2018, Montréal").

**Discrepancies**
- None in substance.
- Name forms differ between sources. The paper and arXiv give "Levi H. S. Lelis" and "Théophane Weber". The NeurIPS metadata gives "Levi Lelis" and "Theophane Weber", with no accent. The .bib uses the paper's forms.

**Summary**
- The paper introduces two policy-guided tree search algorithms with guarantees.
- **LevinTS** is best-first search ordered by depth divided by the policy probability of the path (d₀(n)/π(n)). It has a strict upper bound on node expansions before reaching a target.
- **LubyTS** is sampling-based and bounds the *expected* expansions; it suits problems with many solutions.
- On 1,000 Sokoban levels, with a policy trained by A3C, both are competitive with "a state-of-the-art planner that uses GBFS [Hoffmann and Nebel, 2001]".

## 14. holm1979simple — VERIFIED

**Sources**
- AMS MathSciNet MRef BibTeX for MR538597, via https://mathscinet.ams.org/mathscinet-mref. It gives: Holm, Sture; *Scandinavian Journal of Statistics. Theory and Applications*; vol. 6; no. 2; pp. 65–70; 1979; ISSN 0303-6898.
- zbMATH Open, Zbl 0402.62058, via api.zbmath.org. It gives vol. 6, pp. 65–70 (1979).
- Wikipedia "Holm–Bonferroni method", a secondary source. It gives 6(2):65–70 and JSTOR 4615733.
- JSTOR itself blocked automated access.

**Discrepancies:** none. 6(2):65–70, 1979 is correct.
- **Warning:** OpenAlex attaches DOI 10.2307/4615733 to this paper, but doi.org reports "DOI does not exist". No DOI is included.

**Summary.** This is from secondary sources (the Wikipedia article and zbMATH keywords), because the article page was unreachable.
- Holm's sequentially rejective (step-down) Bonferroni procedure sorts the m p-values in ascending order and compares the k-th smallest to α/(m+1−k).
- It rejects hypotheses in order until the first non-rejection, then stops.
- It controls the family-wise error rate at α in the strong sense and is uniformly at least as powerful as the plain Bonferroni correction.

## 15. efron1993introduction — VERIFIED, with a publisher/year caveat

**Sources**
- AMS MathSciNet MRef BibTeX, MR1270903. It gives: Efron, Bradley and Tibshirani, Robert J.; *An introduction to the bootstrap*; Monographs on Statistics and Applied Probability 57; **Chapman and Hall, New York, 1993**; xvi+436 pp.; ISBN 0-412-04231-2; doi:10.1007/978-1-4899-4541-9.
- Crossref for doi:10.1007/978-1-4899-4541-9 gives Springer US, 1993, and ISBNs 9780412042317 / 9781489945419. The SpringerLink page itself now returns 404.
- Crossref for doi:10.1201/9780429246593 gives the Taylor & Francis e-book: "Chapman and Hall/CRC", issued 15 May 1994.
- https://www.routledge.com/An-Introduction-to-the-Bootstrap/Efron-Tibshirani/p/book/9780412042317 — the current publisher's page. It reads "1st Edition … Copyright 1994 … by Chapman & Hall". Its page data shows pubDate 14-05-1994 and imprint "Chapman & Hall", in the series "Chapman & Hall/CRC Monographs on Statistics and Applied Probability".

**Discrepancies**
1. **Publisher.** The 1993 book was published by **Chapman & Hall, New York**. "Chapman & Hall/CRC" appears only in the later series branding and on the Taylor & Francis e-book record.
2. **Year.** MathSciNet and the Springer/Crossref record say **1993**. The current publisher (Routledge/T&F) gives **1994** (copyright line and pub date 14 May 1994).

The .bib follows MathSciNet (Chapman and Hall, New York, 1993), which is the conventional citation. If you would rather follow the T&F record, use "Chapman and Hall/CRC, 1994, doi:10.1201/9780429246593".

**Summary.** From the publisher's description: a book that teaches bootstrap and related computational methods without heavy mathematics. It "arms scientists and engineers, as well as statisticians, with the computational techniques they need to analyze and understand complicated data sets".

---

## Additional works (verified the same way)

### A1. hostetler2014state — VERIFIED (pages left out)

**Sources**
- https://api.crossref.org/works/10.1609/aaai.v28i1.9066 — AAAI-deposited record with abstract. It gives Jesse Hostetler, Alan Fern, Tom Dietterich, "State Aggregation in Monte Carlo Tree Search", *Proceedings of the AAAI Conference on Artificial Intelligence* 28(1), 2014.
- The AAAI article page (ojs.aaai.org) blocked automated access. A web-search summary gave pages 2446–2452, but I could not confirm them, so they are omitted.

**Relevance (a):** the theoretical basis for keying MCTS statistics on abstract states.
- It gives a performance-loss bound for value-function-based state-aggregation criteria in expectimax search trees.
- It shows trajectory-sampling algorithms like UCT can run in the abstract space while using only a ground simulator; sparse sampling cannot easily.
- It shows aggregation can improve UCT's finite-sample performance.
- The ASAP-UCT paper (#8) cites it as defining abstractions without an algorithm to compute them.

**Optional journal follow-up (verified via Crossref, not added to the .bib):** Hostetler, Fern, Dietterich, "Sample-Based Tree Search with Fixed and Adaptive State Abstractions", *JAIR* 60:717–777, 2017, doi:10.1613/jair.5483. It adds a three-part regret bound and the PARSS adaptive-refinement algorithm.

### A2. silver2008sample — VERIFIED

**Sources**
- https://api.crossref.org/works/10.1145/1390156.1390278 — ACM record. It gives David Silver, Richard S. Sutton, Martin Müller, *Proceedings of the 25th International Conference on Machine Learning* (ICML '08), pp. 968–975, ACM Press, Helsinki, 2008.
- http://icml2008.cs.helsinki.fi/abstracts.shtml — the official ICML 2008 abstract, paper ID 564.

**Relevance (b), and also (a):**
- Dyna-2 keeps a *permanent* memory, a value function learned slowly over many moves and games, separate from a *transient* memory, which is computed by search and discarded after each move.
- Both memories use linear function approximation over a million binary board-pattern features, so they generalise across states. Both are updated by Sarsa.
- Using both memories together significantly outperformed UCT in 9×9 Go. This is the classic precedent for combining knowledge kept across problems with search-time statistics.

### A3. jabbariarfaee2010bootstrap (conference) / jabbariarfaee2011learning (journal) — VERIFIED

**Sources**
- https://api.crossref.org/works/10.1609/socs.v1i1.18159 — AAAI-deposited record with abstract; the deposited abstract is missing its first few words. It gives Shahab Jabbari Arfaee, Sandra Zilles, Robert Holte, "Bootstrap Learning of Heuristic Functions", *Proc. International Symposium on Combinatorial Search* (SoCS) 1(1):52–60, 2010.
- https://api.crossref.org/works/10.1016/j.artint.2011.08.001 — Elsevier record. It gives the same authors (with "Robert C. Holte"), "Learning heuristic functions for large state spaces", *Artificial Intelligence* 175(16–17):2075–2098, Oct 2011.
- The journal abstract was not retrievable (ScienceDirect blocked; no abstract on Crossref, OpenAlex or Semantic Scholar). The summary below therefore comes from the SoCS abstract.

**Relevance (b):** transfer of learned search knowledge across problem instances in heuristic search.
- Instances that a weak heuristic h0 can solve provide training data for a stronger learned heuristic h1. This repeats (h_i from h_{i−1}). If h0 solves none of the given instances, random walks create "a sequence of successively more difficult instances starting with ones that are solvable by h0".
- Tested with IDA* on the sliding-tile and pancake puzzles and on 15- and 20-block **blocks world**.
- It solves new random instances quickly with near-optimal solutions. This is directly comparable to learning across Blocksworld instances.

### S. finnsson2010learning — VERIFIED (supporting entry for the name "MAST")

**Sources**
- https://api.crossref.org/works/10.1609/aaai.v24i1.7651 — AAAI record with abstract. It gives *Proceedings of the AAAI Conference on Artificial Intelligence* 24(1):954–959, 2010.
- https://staff.ru.is/yngvi/pdf/FinnssonB10a.pdf — author copy, read.

**What it adds**
- It names and defines MAST, crediting Finnsson & Björnsson 2008.
- It introduces the variants TO-MAST, PAST and FAST, and compares them with RAVE.
- In Skirmish one scheme achieves a 97% win rate against an unmodified agent.

---

### S2. gelly2008achieving — VERIFIED (supporting entry for the claim in #2 and the RAVE details in #3)

**Sources**
- https://cdn.aaai.org/AAAI/2008/AAAI08-257.pdf — the official AAAI PDF, read. Its header reads "Proceedings of the Twenty-Third AAAI Conference on Artificial Intelligence (2008)". Printed pages run 1537–1540, with "Copyright © 2008, Association for the Advancement of Artificial Intelligence".
- https://research.google/pubs/achieving-master-level-play-in-9-x-9-computer-go/ — gives "AAAI, 8 (2008), pp. 1537-1540" and the abstract.
- "AAAI Press" is taken from the same secondary source as #4.

**What it adds**
- A short account of heuristic UCT and UCT–RAVE, which the authors credit to Gelly & Silver 2007.
- It contains the verbatim "equivalent experience" definition quoted under #2.

## Semantic Scholar snippet check (entries 2 and 3)

- I tried Semantic Scholar's full-text snippet search. Every request was rate-limited, so the job was stopped.
- The claim in #2 and the RAVE mechanics in #3 are instead documented from the official AAAI 2008 PDF above.
