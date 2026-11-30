# Decisions

What ExeaLM is trained as, decided by Avneh Bhatia, and why. Newest first. Change an entry only with a new dated
entry that says what replaced it.

## 29 November 2026: the library architecture

Avneh's decisions on the search architecture, with the calls he left to us, are in `docs/library_architecture.md`.
In short: the 9B learns to use the library in post-training; reading vectors (about 8 a paragraph, from the model's
own states, exact numbers and names kept as text) are computed at question time for a shortlist; a spotlight search
over the library's cluster tree, with exploration that grows as it narrows, feeds a gate over 5 candidates (2 from
exploration) trained on hindsight and GRPO rewards; a reasoning corpus of DeepSeek-V4-Flash traces and a TRM are in
the first version, each with its own bar; everything must beat the strongest cheap text RAG by 3 points at no more
than 2× its time. Prototype at 0.5B, confirm at 3B. Funding documents do not name Aadi Tiwari or Naman Jain.

## 27 November 2026 (10:30 p.m.): what the funding case rests on, and the tests added for it

Avneh's decisions, on the weak points listed that evening:

- Plain-text bits per byte are not a claim the case leads with. The case rests on long memory, the library and cost.
- The attention-only control matching ExeaLM on plain text is acceptable for the funding case (the 9B keeps TONN, entry
  below).
- The gap to released small models trained on 4T and 18T tokens is to be closed or put in proportion. Done by
  measurement, not by leaving it out: released checkpoints at matched training tokens (Pythia-410M and OLMo-2-1B
  checkpoints, `experiments/external/public_ckpts.sb`), so every comparison states the tokens and compute behind it.
- The library's caveats need better tests: questions we did not write (QASPER, PubMedQA, BigCodeBench, DS-1000;
  `experiments/external/indep_build.py`), Qwen3.5-9B shown worked examples of the library question format
  (`score_hf.py --shots 3`), and the same at 3B when the pair finishes.
- A code benchmark waits for the finished 3B.

## 27 November 2026 (2:30 p.m.): the 9B keeps its TONN layer

Avneh's decision. The attention-only control (ExeaLM with its TONN layer replaced by attention) finished the long 0.1B
run slightly ahead on plain text: 0.958 against 0.960 on windows alone and 0.898 against 0.902 on long documents, one
seed each (results section 24). That control measures the TONN layer only as a plain text layer: the study's runs
train without the memory circuits. The library search, the board and the weight edits are TONN circuits, and an
attention layer cannot hold them, so dropping the TONN layer would drop them. The TONN layer stays in the 9B. The
result stays in the record, stated with what it does and does not measure, and the next test of the TONN layer is
with its memory circuits trained.

## 27 November 2026 (1:45 a.m.): a 0.5B three-way run at 20 tokens per parameter

The finished long pair (results section 24) answers "does the lead hold when a small model trains as long as the 9B
would?": yes, in both seeds, and the Qwen3.5-style model needs a growing number of ExeaLM's steps (1.18 to 1.41 times
through step 20,000). Two questions are left before the 9B: does that hold at a larger size, and does the TONN layer
earn its place when training is long? (The strong-attention Llama, ExeaLM with its TONN layer made attention, is 0.003
ahead of ExeaLM at step 24,000 of the long 0.1B run, before either stream phase; one seed, still training.)

So three 0.5B runs train to 20 tokens per parameter (38,173 steps, 10.0B tokens, the Chinchilla ratio, five times the
curve's), seed 0: `exealm_500m_20x_s0` (mixed stream phase), `strongllama_500m_20x_s0` (the same recipe, the TONN layer
made attention) and `qwen_500m_20x_s0`. About 240 GPU-hours (jobs 56095208, 56095210-1); the forecast goes from about
1,260 to about 1,500 of the 2,000, which leaves the 3B pair, its RAG test and evaluations covered. The shared
partition allows 3 GPUs a job, so ExeaLM and the strong Llama run on 2 GPUs each (`--batch 16 --accum 8`: the same 8 rows a GPU and the same
262,144 tokens a step as the 4-GPU runs; jobs 56095305-6 after a first try ran out of memory with `--batch 32`);
the Qwen3.5-style model runs on a full node. Taken under Avneh's standing instruction to adjust the runs as needed.

## 26 November 2026 (midnight): open-book benchmarks, and the same RAG post-training for every model

Avneh's decision: the paper's benchmarks run with the library, since ExeaLM is trained to use it. So that the numbers
hold up: every benchmark is reported closed-book and open-book side by side; every baseline gets the same library and
the same retrieval (`exealm.eval.harness --library`, the question alone as the query, the top written entry and the top
human passage); library entries that share a 13-token window with any of the 14 decontamination benchmarks are never
given (`experiments/library/bench_check.py`, `--rag_exclude`: 10 of v1's 18,545 entries); and open-book results are
claimed only on those 14 benchmarks (MMLU, ARC, SciQ, PubMedQA, HellaSwag, GSM8K, MATH, HumanEval, MBPP and others).

RAG post-training (`experiments/post/rag_post.sh`) on library v2 gives ExeaLM and the Qwen3.5-style model the same
recipe, streams included (`STREAM_ARGS`): the rows hold an entry, a human passage and an item, longer than one window.
"Only ExeaLM streams" is a pretraining decision; post-training for the library test is the same for both.

## 26 November 2026 (7 p.m.): the stream phase mixes streams with windows alone

Avneh asked whether ExeaLM can have the windows-alone score of a run trained without streams and the long-document gain
of one trained with them. The stream phase (rows of four windows in the last 20%, `--stream 4 --stream_from 0.8`) cost
0.007 bits per byte on windows read alone at 0.1B and took most of the 0.5B lead on them (0.004 at the end), and the
lead of the long 0.1B run at 111 tokens per parameter fell from 0.009 to 0.002 within 500 steps of the switch. Tested
at 0.1B (results/expanse/README.md, section 21):

- `--stream_mix 0.5` over the last 20% (half of each step's micro-batches are streams, half windows alone, the same
  tokens): 1.1532 on windows alone, 1.0969 on 4,096-token documents streamed (3 seeds);
  the study's recipe 1.1566 and 1.0955, no streams 1.1496 and 1.1321 (3 seeds each).
- the same over the last 40%: 1.1546 and 1.0956 (3 seeds).
- averaging the weights of the streamed and unstreamed runs (`experiments/expanse/merge.py`): 1.2085 and 1.1523, worse
  than either. Dropped.

So the recipe from here is `--stream_mix 0.5` over the last 20%. It applies to the runs whose stream phase has not
started, through `train.sb`'s new `runs/<run>/extra_args`: `exealm_3b_4.1x_s0` from its next job (Saturday morning; its
stream phase starts near step 36,550, early on 29 November) and `exealm_100m_111x_s1`, stopped and continued at step 28,400
(its stream phase starts at step 31,788). `exealm_100m_111x_s0` and the finished curve runs keep the old recipe; the
qwen and llama baselines never stream. Only ExeaLM streams, as decided on 26 November.

## 26 November 2026 (1 p.m.): papers include the strong-attention baseline; its controls run with streams

Avneh's decision: the papers (the ExeaLM paper and the TONN paper, aimed at an ICML main-track oral) include the Llama
with ExeaLM's four attention changes (gate, QK-norm, value residual, XSA), the comparison a reviewer asks for first;
blog posts may still describe the Llama baseline as plain. It is the same model as ExeaLM with its one TONN layer made
attention, so it measures what the TONN layer itself adds. It is trained with ExeaLM's recipe, streams in the last
20% included: `strongllama_100m_4.1x_s0-2`, `strongllama_250m_4.1x_s0-2` and `strongllama_100m_111x_s0` (jobs
56087562-9, `experiments/expanse/diag/llama_two.json`, about 31 GPU-hours).

## 26 November 2026 (8:30 a.m.): the multi-GPU runs are redone after a gradient-averaging bug

Every run on more than one GPU with gradient accumulation trained without averaging gradients across GPUs
(`results/expanse/README.md` section 17). The 0.5B curve, the 0.5B and 3B learning-rate checks and the 3B pair are void
and are run again with the fix: the checks first (the rate a model wants depends on its real batch), then the 3B pair
and the 0.5B curve. About 190 GPU-hours were lost. The forecast stays near 1,200 of the 2,000. Taken under Avneh's
standing instruction to adjust the runs as needed.

## 26 November 2026 (5 a.m.): a second seed of the long pair

The long pair (0.1B, 111 tokens per parameter, as the 9B would train) is the study's test of whether ExeaLM's lead
holds with long training, and it had one seed. In training, the Qwen3.5-style model needs 1.15 to 1.19 times ExeaLM's
steps to match it through step 5,000 (results §12) while the gap in bits per byte shrinks. Seed 1 of both
(`exealm_100m_111x_s1`, `qwen_100m_111x_s1`, the same arguments with `--seed 1`, the Qwen3.5-style run on the same
kernel as seed 0) costs about 34 GPU-hours of the roughly 800 the forecast leaves spare. Started on GPUs of the shared
partition that were idle. Taken under Avneh's standing instruction to adjust the runs toward the funding case.

## 26 November 2026: one TONN layer at the middle layer; ExeaLM keeps its streams, the baselines do not

ExeaLM is now one TONN layer at the middle layer (layer n/2 of n: 7 of 14 at 0.1B, 8 of 16 at 0.25B, 11 of 22 at
0.5B, 17 of 34 at 3B, 21 of 42 at 9B) and attention with gate, QK-norm, value residual and XSA everywhere else, with
streams of four windows in the last 20% of pretraining (`plan.py --variant mid`, `exealm_mid_<size>.json`). It replaces
a TONN layer every fourth layer. Every run keeps the steps the baselines were trained for. Decided with these results
in hand (`results/expanse/README.md`, sections 4 and 5; 0.1B, 3,000 steps, all 18 held-out sets, windows read alone):

- The planned ExeaLM lost to a Llama with all four attention changes (1.376 against 1.349). The cause was where the
  TONN layers sat: a TONN layer at layer 0 cost about 0.035, and every TONN layer beyond one cost more.
- One TONN layer at the middle layer: 1.3484 against 1.3493 for that Llama (3 seeds each, ahead on every seed and on
  14 of 18 sets), 0.072 ahead of the Qwen3.5-style model and 0.128 ahead of the plain Llama.
- Streams cost 0.015 on windows read alone (1.3639, one seed). Avneh kept them: ExeaLM reads 512-token windows, and
  streams are how it reads papers and code longer than that (on the MI300X, streams in the last 20% gained 0.023 on
  the fourth window of long documents and 0.076 on code, `results/finalize/decision_stream4.json`). Jobs 56082022-28
  measure it again with this layout: three seeds with streams, three without.
- The Qwen3.5-style model and the Llama keep reading every row alone, also at 3B (Avneh's decision, asked whether the
  3B Qwen3.5-style run should stream too). Any long-document comparison against them therefore includes ExeaLM's
  stream phase, a training recipe any model can use, and the report says so where it shows one.

## 25 November 2026 (night): the plan stays as it is after the 0.1B ablations on Expanse

The study keeps its design: ExeaLM (a TONN layer every fourth layer, value residual and XSA, streams in the last 20%)
against the base Qwen3.5-style model at 3B and on the curve, with the plain Llama on the curve. Decided with these
results in hand (`results/expanse/README.md`, sections 1 and 3; 0.1B, 3,000 steps, the study's data, all 18 held-out
sets):

- ExeaLM beats the Qwen3.5-style model on all 18 sets on every seed: 1.393 against 1.420 bits per byte (3 seeds each),
  and also when both have value residual and XSA (1.376 against 1.403, ExeaLM without streams) or neither (1.401
  against 1.420). TONN layers beat Gated DeltaNet layers as a hybrid's non-attention layer.
- A Llama with gated attention, QK-norm, value residual and XSA beats every ExeaLM on all 18 sets: 1.349 against
  1.376 (ExeaLM without streams, 3 seeds each). It is not in the study. Avneh's decision: public posts leave it out and
  describe the Llama baseline as plain; `results/expanse/README.md` keeps its numbers.
- Streams in the last 20% cost ExeaLM 0.017 on windows read alone (1.393 against 1.376); they are kept for long
  documents read as a stream.

## 25 November 2026 (evening): every run serves the funding case for the 9B

Avneh's direction: the study exists to make funders (government grants or investors) confident in a 9B ExeaLM. Three
additions follow from the questions a reviewer of that application will ask first:

- **Does the lead hold at the 9B run's token budget?** Every curve run trains on 4.1 tokens per parameter; the 9B run
  would train on 111. The 0.1B pair (ExeaLM and the Qwen3.5-style model) now also trains to 111 tokens per parameter
  (10.4B tokens, 59 GPU-hours). The reserve falls from 149 to 90.
- **What does the 9B run cost, and can we train it?** `experiments/expanse/nine_b.py` measures the 9B model's speed
  and memory on 1, 2 and 4 nodes, sharded with FSDP2 (`go.sh nine_b`, the 36 GPU-hours already in the plan). Until it
  runs, the plan prices the 9B run at ExeaLM's 3B rate: about 187,000 GPU-hours for 1T tokens.
- **What is the headline number?** `experiments/expanse/report.py` turns the scores into the curve with every seed,
  the compute multiplier against each baseline in FLOPs and in GPU-hours, the long pair, every held-out set, long
  documents, benchmarks and the 9B price, with a figure (`report.md`, `scaling.png`).

## 25 November 2026 (later): the 3B baseline is the base Qwen3.5-style model

The headline comparison is ExeaLM against the base Qwen3.5-style model, at 3B and on the curve. The plain Llama stays
on the curve (0.1B to 0.5B) as the reference everyone knows. The 1B point is dropped to pay for it: 26 runs, 1,635
GPU-hours, a reserve of 149 ([budget.md](budget.md)). What ExeaLM is and what the baselines leave out are unchanged
from the morning entry below.

Why: on paper the Qwen3.5-style model is the stronger claim. It is a modern hybrid like ExeaLM, so beating it says
that TONN layers do better than Gated DeltaNet layers beside the same attention. It also survives the ablation a
reviewer will ask for. With value residual and XSA added to the baselines at 0.1B on the MI300X, the Qwen3.5-style
model reached 1.426 bits per byte (one seed), still behind ExeaLM's 1.387 (2 seeds), while a gated Llama reached 1.369,
ahead of it. A plain Llama without QK-norm or the attention gate gives a bigger gap but is widely read as an easy
baseline. The paper names the model "Qwen3.5-style": our implementation of the architecture, trained on our data, not
Alibaba's model.

This replaces the plain Llama at 3B and the 1B point of the morning entry.

## 25 November 2026 (morning): ExeaLM against a plain Llama, with a base Qwen3.5-style model beside them

**ExeaLM is the whole recipe:** the memory-free hybrid with a TONN layer every fourth layer, value residual and XSA in
its attention layers (with QK-norm and the output gate), and streaming in the last 20% of pretraining. None of these
is added to the baselines.

**The headline comparison is ExeaLM against a plain Llama** (no output gate, no QK-norm, no value residual, no XSA,
one window per row throughout), at every size from 0.1B to 3B. **A base Qwen3.5-style model** (Gated DeltaNet in 3 of
every 4 layers, gated attention with QK-norm, no value residual or XSA, no streaming) trains beside them from 0.1B to
1B. The study's purpose is unchanged: show that ExeaLM's lead holds as it scales, for the 9B application.

Because the plain Llama runs faster (125 TFLOP/s on the MI300X at 0.5B, against ExeaLM's 81), the 3B pair costs 1,161
GPU-hours instead of 1,456. The hours saved add a 1B point to the curve with all three models, so the curve has five
sizes. Plan and costs: [budget.md](budget.md).

This replaces the Qwen3.5-style baseline with value residual and XSA of 24 November (evening) and "value residual and
XSA in every model" and "the baselines stream the same way" of 24 and 25 November.

What the application has to say with it. At 0.1B on the MI300X (`results/finalize/final_text.json`, 3,000 steps, 2
seeds, mean of four held-out sets) ExeaLM reached 1.387 bits per byte, a gated Llama 1.446 and the base Qwen3.5-style
model 1.460. A gated Llama with value residual and XSA added reached 1.369, ahead of ExeaLM by 0.018. The two
attention changes are published work ([ResFormer](https://arxiv.org/abs/2410.17897),
[XSA](https://arxiv.org/abs/2603.09078)) that any transformer can use. A reviewer will ask how much of ExeaLM's lead
over the plain Llama they explain. The 0.1B result without them (`results/funding`, section 3, 3 seeds: the
memory-free hybrid 1.413 against the plain Llama 1.509) is the answer to cite next to the headline.

## 25 November 2026: a TONN layer every fourth layer, value residual and XSA kept

ExeaLM trains with a TONN layer every fourth layer and attention in the other three (`"tonn_every": 4` in
`experiments/expanse/exealm_core.json`; 9 TONN and 25 attention layers at 3B), not every third. At 0.1B on the MI300X,
both with value residual and XSA, every fourth beat every third on both seeds (1.414 and 1.415 against 1.421 and 1.419
bits per byte on English, 3,000 steps). The two attention changes help attention layers, so a hybrid with more of them
gains more. Value residual and XSA stay in every model: with them ExeaLM leads the Qwen3.5-style baseline by about
0.027 (1.414 against 1.441, seed 0), while a gated Llama with them is ahead of ExeaLM by about 0.011 (1.404, 2 seeds).

## 25 November 2026: stream only in the last 20% of pretraining

Pretraining reads one 512-token window per row for the first 80% of steps and rows of four streamed windows for the
last 20% (`--stream 4 --stream_from 0.8`), for ExeaLM and the baselines. On long held-out documents at 0.1B
(`results/finalize/decision_stream4.json`, 24 documents per set): streaming only at the end beat training without it on
the fourth window by 0.023 bits per byte for both the hybrid (2 seeds) and the gated Llama, and cost 0.015 to 0.02 on
the first window. Streaming the whole run was much worse for both (0.07 to 0.12 on the fourth window): at a step of
16,384 tokens it leaves a quarter as many different texts per step. ExeaLM's lead over the Llama, both streamed at the
end, grows from 0.030 on the first window to 0.041 on the fourth. This replaces "pretraining streams" of 24 November.

## 24 November 2026 (evening): the 2,000 GPU-hours and the data

**The baseline is a Qwen3.5-style model**, not a Llama: Gated DeltaNet in 3 of every 4 layers and gated attention in
the rest, with the same attention changes as ExeaLM (value residual, XSA) and read as a stream the same way. It is
the stronger, newer design, and ExeaLM already leads it at 13M and 0.1B.

**The runs:** the pair at 3B on about 12B tokens each, the headline, and the same recipe at 0.1B, 0.25B and 0.5B
(two or three seeds) so the four sizes give one curve. Every hour of the allocation goes to numbers for the next grant
application; post-training work runs on the MI300X. Plan and costs: [budget.md](budget.md).

**The data:** a 23B-token research-and-coding mix with Japanese, from LLM-jp Corpus v4 and IFM's K2 Horizon sets, with
a new 32k tokenizer trained on it, published on Hugging Face under `exea-labs` so the cluster can pull it. LLM-jp's
two Llama-scored English splits (FineWeb edu score, FineMath) are left out, as LLM-jp left them out of its own models,
to keep the trained model's license open.

## 24 November 2026: what the scaling study pretrains, and what comes after

**Pretraining reads text as a stream.** Every row is 2,048 tokens read as four windows of 512, with the TONN layers'
state and the attention layers' keys and values of the window before carried from one window to the next, and the
gradient through all four (`--stream 4`, [brain.md](brain.md)). The baselines stream the same way: a Llama keeps the
keys and values of the window before. Why: models trained one window at a time already predict later windows of long
documents 0.06 to 0.09 bits per byte better when their state is carried in, and the hybrid gains more than the Llama
(0.089 against 0.080 by the fourth window, one seed each, `results/finalize/stream_zero_shot.json`). The run of record
is `experiments/finalize`, stage 7.

**The board (AG), the library (RG) and weight-alter (WA) are post-training and inference features.** The pretrained
model has none of their slots. `python -m exealm.train.graft` adds them to a finished checkpoint, replacing each TONN
layer's weakest circuits, and they are taught afterwards (`pretrain --init`, with the library attached). Why: at 0.1B,
training in swarms put the model 0.02 to 0.03 bits per byte behind the memory-free hybrid after 3,000 steps (0.10 at
step 1,000), the library slot does nothing without a datastore, and a weight-alter slot costs 0.003 to 0.005 on text at
13M. What they are for is collaboration, knowledge and memory after pretraining:

- the library is written by a large open-weight model (text and code, [experiments/library](../experiments/library/README.md)),
  and ExeaLM is trained to find an entry and adapt it to the task rather than copy it;
- the board lets agents split a task;
- weight edits carried across windows let the model change its own weights as it reads (`wa_persist`).

**Value residual and exclusive self-attention (XSA) in every model**, ExeaLM and both baselines. Each was about 0.01 to
0.016 bits per byte ahead of the hybrid without it at the same step on the MI300X (one seed; second seeds running).
Neither costs compute. Peri-LN did not help at 0.1B and Canon layers helped the Llama by 0.004: both are out.

**No circuit search during training.** The starting circuit mix (short convolutions favoured, no rotary-attention
circuits) is the frozen result of the earlier searches ([results/funding](../results/funding/README.md), sections 1 and
3) and is the same at every size. A search at 13M gained 0.001 to 0.002 bits per byte and replaced one circuit in a
run, and on four GPUs three wait during each round.

**Still open:** the optimizer (Muon beat AdamW at 13M on both of 2 seeds; both models of a comparison always use the
same one).
