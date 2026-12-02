# The library architecture: search that does some of the model's thinking

Decided 29 November 2026 with Avneh Bhatia, after the search tests of 28 November (results/expanse/README.md,
sections 31 to 36). Each decision says who made it. Calls marked "made here" were left to us; they can be changed with
a dated entry in docs/decisions.md.

## Purpose

Move what a bigger model would hold in its weights, mainly facts, into a library the 9B reads. Make the library side
do cheap search and combination work that the model then only has to recognize: picking the right one of 5 to 15
candidates is easier than producing it.

What the tests already say, and why the design looks the way it does:

- The evidence is found but not passed on. E5's top 20 paragraphs of a paper hold QASPER's evidence for 94.5% of
  questions; the top 3 the model reads, 54.9%. The right paragraphs would cut the 3B's bits per byte by 44%.
- Our models keep about 90% of what they read one window back and nothing two windows back (section 27), so more raw
  text cannot close that gap. Vectors can: 20 paragraphs at 8 vectors each is 160 positions.
- Vectors fed to a frozen model collapse to a fixed prefix (the condenser, section 35). Every method that works trains
  the reader (ICAE, PISCO, REFRAG); a projector into a frozen model is weak (xRAG).
- The model's own confidence does not tell good evidence from bad (the stopping rules, section 35), and other
  questions' worked answers do not help as text or as vectors (section 36). Selection needs a trained judge, and the
  reasoning corpus has to earn its place by accuracy.

## Decisions

| | Decision | By |
|---|---|---|
| Training | The 9B learns to use the library in post-training, not pretraining. The frozen-model rule holds only for quick drop-in tests on finished checkpoints. | Avneh |
| Scale | Prototype at 0.5B (Mac Studio and Expanse), confirm at 3B. | Avneh |
| Reading vectors | Computed at question time for the shortlist only, never stored for the whole library. About 8 vectors per paragraph from the model's own states, with each paragraph's exact numbers and names kept as text beside them. | Avneh |
| Combining facts | Facts stay separate; attention relates them. No averaging facts into one vector. | Avneh |
| Spotlight | The search narrows over the library's cluster tree, scored each round by a trained scorer (a small TRM, or gradient-boosted trees as the cheap version). Exploration from neighbouring clusters grows as the search narrows, so it does not settle in a local minimum. | Avneh |
| Candidates | A combination generator trained on multi-hop supporting-fact labels (HotpotQA, MuSiQue) picks which combinations to present. | Avneh |
| Verification | The corpus rejects combinations that contradict it (claim checking, trained on SciFact and FEVER); a gate picks among the rest, trained on hindsight (which candidate lowered the answer's loss); tests break ties in code. | Avneh |
| Exploration in the final set | 2 of the 5 candidates come from outside the spotlight. | Avneh |
| Reasoning corpus | In the first version, with worked reasoning traces written by DeepSeek-V4-Flash. | Avneh |
| Recursion | A TRM reasons over the candidates. It is tested against one pass on multi-hop questions and dropped if it does not beat it. | Avneh |
| Training signal for scorer and gate | GRPO-style reinforcement learning on outcomes that can be checked: the reader's loss on library questions with known answers, unit tests on code, exact answers in math. No human labels. (This is reinforcement learning with checkable rewards, not unsupervised learning: every reward needs a known answer or a test.) | Avneh |
| Domains first | Code and research; math for testing the GRPO rewards, since its answers check exactly. | Avneh |
| Benchmarks | Multi-hop: MuSiQue, HotpotQA, 2WikiMultihopQA. Science: PubMedQA, QASPER, SciFact. Code, pass@1 with tests: BigCodeBench, DS-1000. Math for reward tests: GSM8K, MATH. Literature-based discovery with a time split (below). | Avneh |
| Kill rule | At least 3 points better than the strongest cheap text RAG (E5 top 50, cross-encoder re-ranking, top 5 as text across the two windows the model reads, plus draft and search again), at no more than 2× its response time for short questions. Long research tasks get a budget of minutes, set before each test. | Avneh |
| Names | Funding documents do not name Aadi Tiwari or Naman Jain. | Avneh |

## Calls made here

**What 0.5B result would move the library into the 9B's pretraining** (asked as a harsh reviewer would). Post-training
stays the plan unless, at 0.5B and equal total compute, library-in-pretraining beats library-in-post-training by at
least 3 points on the headline benchmarks, on two seeds, and the gap is larger at 0.5B than at 0.1B. A reviewer asks
two things first: does it survive equal compute (the looped layers did not, section 34), and does it grow with size.
Without both, the extra $20K to $90K of 9B compute is not justified.

**Exploration grows as the spotlight narrows.** Over four narrowing rounds (about 100,000 passages to 10,000, 1,000,
then 100), 10%, 20%, 30% and 40% of each round's candidates come from neighbouring clusters, drawn at increasing
distance in the cluster tree. The final five keep 2 exploration slots. These are starting values for the 0.5B test,
not tuned ones.

**The reasoning corpus.** DeepSeek-V4-Flash writes worked reasoning for about 20,000 library tasks from training
topics (never benchmark questions), each with a one-line statement of the method it used. Both are embedded and
searched. It stays in the first version only if retrieved traces beat random traces by at least 2 points of accuracy
on multi-hop questions or PubMedQA. Cost to be measured on a 500-task sample first.

**The TRM against one pass.** Kept as a test, not assumed. Draft and search again has already lost to one round on
the 0.5B (section 35), so a well-tuned loop can lose. The bar is the one above: at least 1 point of accuracy over
one pass on multi-hop questions, or it goes.

**The headline for funders: the strongest claim we can defend.** "With its library, our 9B matches models several
times its size on multi-hop research questions and on code that passes its tests" (MuSiQue and BigCodeBench, against
released models given no library), with literature-based discovery as the vision demonstration. Every number in it
is one we measured; anything we cannot measure is labelled as the goal it is.

**Literature-based discovery, made testable.** The library is split by publication year. Given only papers before
the cut-off, the system proposes connections between findings; it is scored on how many it recovers of the
connections later papers made (Swanson's 1986 fish-oil and Raynaud's link is the classic case). This is the
"unique combination of existing facts" claim in a form a reviewer can check.

**Memory.** At question time, 20 paragraphs × 8 vectors × 4,096 dimensions in bf16 is 1.3 MB a question. Storing
them for the whole library (36.8M passages) would be about 2.4 TB and stale after every retraining, which is why
they are computed on the fly.

**GPU-hours.** Slurm counts about 390 GPU-hours left, possibly 100 to 200 by Expanse's own check (README section 37),
and the 3B scoring holds about 50. This program spends at most 80 on Expanse before the NAIRR supplement is decided:
about 10 for the reasoning traces, about 20 for 3B confirmations, the rest for 0.5B runs too large for the Mac Studio.
Prototyping runs on the Mac Studio, which costs nothing.

## Order

1. The baseline every later stage must beat: cross-encoder re-ranking of E5's top 50 and the top 5 as text across two
   windows, with draft and search again. Training-free; evidence coverage first, then bits and accuracy.
2. The reader at 0.5B: the model learns in post-training to read 8 vectors per paragraph, by distillation from itself
   reading the right library entry, a contrast term (another question's vectors must do worse) and reconstruction of
   the paragraph from its vectors. The library's 1.2M questions with known sources are the data.
3. The chain selector over the re-ranker's top 10, trained on supporting-paragraph labels: one pick at a time with the
   earlier picks in the query, and a learned count (2 December, below). Then the gate over its candidates (5, 2 from
   exploration), trained on hindsight, then with GRPO rewards.
4. The spotlight and its scorer over the cluster tree, with growing exploration.
5. The reasoning corpus and the TRM, each against its own bar.
6. The literature-based discovery test.
7. 3B confirmation of whatever passes.

Each stage is kept only if it clears its bar; a stage that fails is recorded in results/expanse/README.md with its
numbers, as the condenser and the reasoning vectors were.

## After the first gate (2 December 2026)

**The chain selector comes before the gate** (made here; `experiments/gate/chain.py`, `experiments/gate/chain.sh`).
The first gate scored each paragraph against the question alone and learned from the reader's loss (README, section
40). Those labels drop bridge paragraphs. On HotpotQA the hindsight top 2 holds both annotated paragraphs for 35.9% of
questions and the gate's top 2 for 53.5%, against 73.5% for the re-ranker's top 2. Yet both annotated paragraphs lift
the 3B from 40.4 F1 (the re-ranker's top 2) to 47.9. A bridge paragraph saves the reader few bits once the answer
paragraph is there, so a loss-based label undervalues it. It also shares the bridge entity with the first hop, not
with the question, so no question-only score can find it.

The selector is the combination generator of the decisions table, built as decided: trained on supporting-paragraph
labels (HotpotQA, MuSiQue, and QASPER's evidence paragraphs; train splits only). It picks one paragraph at a time with
the earlier picks in the query, as multi-hop dense retrieval (Xiong et al., 2021) and Beam Retrieval (Zhang et al.,
2024) do, so the second hop is found through the entity the first one names. It picks the empty paragraph to stop, and
at the first hop to abstain. Section 39 found that two paragraphs answer multi-hop questions better than five, while
QASPER wants more of the paper. A count learned per question replaces a fixed number per set.

The gate stays, after the selector. Once a chain holds the hops a question needs, the reader's hindsight can choose
among chains (below).

**What it must show.** Fixed before the run: the main arm is `chain_auto`, the chain as picked. It must be at least 3
F1 points above the baseline's best arm on a set, at no more than twice its time. It is scored on QASPER with the
paper, HotpotQA, MuSiQue and QASPER through the library, with the 0.5B and 3B readers unchanged. A perfect
selector gives the annotated paragraphs: 47.9 on HotpotQA and 25.9 on MuSiQue at 3B, against bars of 43.4 and 19.0,
so it clears them only if it recovers most annotated sets. QASPER with the paper cannot clear its bar this way, since
the annotated evidence is only 0.7 points above it. QASPER through the library is the transfer test: its candidates
come from the library, not from one paper, and the selector never trained on that kind of list. Training on the
multi-hop sets' train splits makes their validation scores the method's best case; any write-up says so.

**Cost.** The annotations are the labels, so no reader runs before training. Training stops at 6.5 hours at most;
with the orders and the two evaluation jobs, about 10 GPU-hours of the about 338 left (README, section 45).

**The gate over chains** (made here; `experiments/gate/chain_gate.py`, `bash experiments/gate/chain.sh gate`). Each
question gets up to six candidate sets:
- The selector's greedy chain (what `chain_auto` gives).
- Its best chains by beam search (width 3), added until there are 3 different sets.
- 2 exploration chains, each starting from the best first-hop paragraph that none of those 3 sets holds, then
  continued by the selector. These are the decisions table's 2 exploration slots of 5.
- The empty set.

The 0.5B reader labels each set with its bits on the known answer, reading the set exactly as `text_rag.py` gives
evidence to the reader it scores. The gate starts from the selector's weights and learns to rank sets by those labels,
with the first gate's listwise distillation (temperature 2 bits). Two choices to state:

- The greedy chain is always a candidate. Ranked by total log-probability, the beam can rank shorter sets, the empty
  one included, above the chain greedy decoding picks, since every hop costs a log-probability; a stand-in test shows
  it. With the greedy chain in the list, the gate can always do what the selector alone does.
- The selector and the gate learn from different halves of the training documents, split by a hash of each document.
  A gate trained on chains for questions the selector memorized would see better chains than it gets at test time.

Arms: `cgate_auto`, the gate's pick, is the main arm. `chind_auto`, the set with the lowest label, uses the answer: it
is the ceiling of these candidates (labelled by the 0.5B reader, for the 3B too). Both are compared with `chain_auto`
and with the bars of section 39, under the same kill rule. If `chind_auto` is not above `chain_auto`, the candidates
hold nothing better than the greedy chain and no gate over them can help; that is reported as such.

**Cost.** About 5.5 GPU-hours after the selector's 10: candidate sets and labels about 1.5, the gate's training and
orders about 0.5, evaluation about 3.5.

