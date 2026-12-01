# The scaling study on SDSC Expanse: results

Results of the NAIRR Pilot allocation (2,000 GPU-hours on NVIDIA H100s, project `fli100`). The summary first; the
sections after it are the record, in the order results came in, with what each does not show. The plan is
[docs/budget.md](../../docs/budget.md); every command, [docs/runbook.md](../../docs/runbook.md); the decisions,
[docs/decisions.md](../../docs/decisions.md). The finished models are public on Hugging Face:
[exea-labs/exealm-nairr](https://huggingface.co/exea-labs/exealm-nairr).

## Summary (27 November 2026, 4:30 p.m.; the 3B pair is training)

ExeaLM: attention layers with a gate, QK-norm, value residual and XSA, one TONN layer (searched signal-processing
circuits) at the middle layer, and streams of four windows in the last 20% of training. Every comparison below is at
the same size, data, tokens and recipe; bits per byte on held-out text, lower is better.

| What | Result | Basis | Section |
|---|---|---|---|
| Ahead of the Qwen3.5 design | 0.1B: 1.157 against 1.190; 0.25B: 1.014 against 1.026 (plain Llama 1.200, 1.041); 0.5B: 0.933 against 0.939 (Llama 0.958) on windows alone, 0.873 against 0.906 on long documents | 0.1B and 0.25B: 3 seeds, all 54 set-and-seed pairs at each size; 0.5B: 2 seeds, all 36 pairs | 9, 13, 20 |
| Long documents | 4,096 tokens read as a stream: 0.1B 1.096 against 1.157; 0.25B 0.955 against 0.997. 16,384 tokens (8 times the streams it trained on): 0.1B 1.073 against 1.134; 0.25B 0.947 against 0.996, the lead growing along the document | 4,096: 3 seeds, all 54 pairs at each size. 16,384: 3 seeds at 0.1B, 1 at 0.25B | 10, 15, 19 |
| Long-context tasks, exact match | recall of text last seen more than a window back: 14%, 12% and 12% more targets than the Qwen3.5-style model at 0.1B, 0.25B and 0.5B; code next line 10%, 9% and 7% more; a pass key in the same window 0.65, 0.77 and 0.86 against 0.05, 0.02 and 0.19 | 2 or 3 seeds a size, every target scored by both models, p below 0.003 on every task at every size | 26 |
| Learns more per token | at 111 tokens per parameter (the 9B's), the Qwen3.5-style model needs 1.34 and 1.41 times ExeaLM's steps to match it at step 20,000, rising through training, and never reaches its final score. Finished: 0.958 against 0.963 on windows alone, 0.902 against 0.946 on long documents | 2 seeds, 0.1B, both ahead on every reading | 12, 24 |
| A library distilled from a larger model | held-out research questions 1.645 to 0.590 with the library and a BM25 search; 0.110 to 0.116 ahead of the Qwen3.5-style model with the same library | 3 seeds, 0.1B | 7, 8, 11 |
| Against the released Qwen3.5-9B | 0.1B ExeaLM with its library 0.590 against Qwen3.5-9B without one 1.031 on held-out research questions (a system against a model; with the same library Qwen3.5-9B scores 0.313). On text alone Qwen3.5-9B is far ahead (0.674 against 1.011 for ExeaLM 0.25B) | 1 seed | 18 |
| Where the TONN layer goes | one TONN layer at the middle layer beats one in every fourth layer (1.348 against 1.376, 54 of 54 pairs); one at layer 0 costs 0.038 | 12 layouts, 0.1B | 4, 5 |
| What the TONN layer itself adds | against the same model with attention in its place: on text, about 0.1% at 0.1B and 0.25B (0.25B: 1.0141 against 1.0154 on windows alone, 0.9545 against 0.9556 on 4,096-token streams; at 111 tokens per parameter the control is 0.2% ahead, 1 seed). On retrieval across windows it triples: a pass key one window back 0.281 against 0.094 (p = 3e-8). The lead over the Qwen3.5 design on text comes mostly from the attention changes and the streams | 0.1B and 0.25B: 3 seeds each; long run 1 seed | 5, 19, 24, 26 |
| The 9B, priced | 206 effective TFLOP/s per H100 on one node; about 75,000 GPU-hours for 1T tokens | 1 node; 2 and 4 nodes measured, being written up | 16 |
| Streams without most of their cost | mixing windows alone into the stream phase gives back half of what it cost on windows alone (1.1532 against 1.1566; none 1.1496) for 0.0014 of its long-document gain (1.0969 against 1.0955); now the recipe | 3 seeds, 0.1B | 21 |
| Distillation into the weights | 30% teacher text (Qwen3.5-9B) in pretraining: worse, 1.1592 against 1.1549 | 1 seed, 0.1B | 22 |
| Benchmarks at 0.5B | mean of 7 zero-shot tasks 0.429 against 0.421 (Llama 0.417), ahead in both seeds and on 5 of 7 tasks; small: two tasks near chance | 2 seeds | 20 |
| Did not work | ExeaLM's own retrieval circuit: with its learned search 0.1% of questions find their entry; with BM25 candidates 89% do, but reading them gains nothing (section 27); three 0.1B agents sharing a board lose to one model reading as a stream; the library as learned 32-byte codes keeps 6% to 8% of the text's gain (`docs/library_codes_proposal.md`); no model finds a pass key two or more windows back | | 7, 14, 26, 27 |
| Void | the first 0.5B runs and the 3B pair's first 1,100 steps: a multi-GPU bug skipped gradient averaging; rerun with the fix | | 17 |

## 1. The first job (job 56074172, 25 November 2026, 56 minutes on one node)

### Correctness on the H100: every check passed

`gpu_check.txt`. On an NVIDIA H100 80GB HBM3 (torch 2.15.0, CUDA 13.2):

- Every circuit type, the attention block, the Gated DeltaNet block, and each whole model (ExeaLM, Llama, Qwen3.5-style)
  compute on the GPU what they compute on the CPU, to 1e-5 or better in 32-bit; bf16 differs from 32-bit by 5e-3 at
  most.
- A short run trains (validation bits per token 5.61 to 2.68 in 150 steps), and a run stopped and resumed from its
  checkpoint is identical to an uninterrupted one, to the last bit.
- Two processes on two GPUs (DDP) stay in sync at every evaluation, and their resume is identical to the last bit.

### Training speed on one H100 (bf16, no torch.compile)

`throughput_h100.json`. Effective TFLOP/s is 6 x parameters x tokens per second. MI300X figures, which the plan was
first priced at, in brackets.

| Size | ExeaLM | Llama | Qwen3.5-style |
|---|---|---|---|
| 0.1B | 74.8 (56.2) | 135.4 (85.1) | 41.8 |
| 0.25B | 109.8 | 201.2 | 68.3 |
| 0.5B | 119.2 (81.0) | 217.1 (124.8) | 69.8 |
| 3B | 150.1 | 287.0 | 82.7 |

- ExeaLM runs at about half the plain Llama's speed per parameter, and about twice the Qwen3.5-style model's. The
  Qwen3.5-style model's Gated DeltaNet is plain PyTorch, not the flash-linear-attention kernels Qwen itself uses, so
  its speed is ours, not the design's: compare it with ExeaLM in FLOPs, not in GPU-hours.
- torch.compile at 0.5B: ExeaLM 296.8 TFLOP/s (2.5 times eager), Llama 295.4 (1.4 times). Not yet used in training:
  `compile_check.sb` tests it in the real training loop.
- TF32 changes nothing (120.1 and 218.5 at 0.5B): the models run in bf16.
- Four GPUs train 3.68 times as fast as one (0.5B ExeaLM, the real training loop, `scaling_500m.json`): 92% efficient.
- In the real training loop at 0.1B (the lead check below, 32 windows a step), Llama trained at 244,000 tokens a second
  and the Qwen3.5-style model at 73,000, as in the throughput test. ExeaLM trained at about 127,000 in its first 80%
  and about 68,000 while reading streams (its last 20%): streaming runs four windows one after another in rows a
  quarter as many.

At these rates (`plan_at_h100_rates.txt`), the 28 runs of the plan cost 1,309 GPU-hours if four GPUs were four times
one, about 1,410 at the measured 3.68; the reserve is about 390 GPU-hours. **A 9B ExeaLM on 1T tokens costs about
101,000 GPU-hours at ExeaLM's measured 3B rate** (it was 187,000 at the MI300X rate); the 9B measurement
(`nine_b.sb`) will replace this with the 9B model's own speed.

### The lead check: ExeaLM leads both baselines on all 18 held-out sets, on every seed

`lead_100m.json`. At 0.1B (ExeaLM 93.8M, Qwen3.5-style 95.7M, Llama 89.7M parameters), 3,000 steps of 16,384 tokens
(49M tokens), learning rate 1e-3 for all, 3 seeds each, on the study's data (`slice-30b-r2`). ExeaLM read streams in
its last 20% of steps, as the plan trains it; the baselines read one window per row throughout. Scored by
`eval_text.py` on the same fixed windows for every model, each window read alone, on the held-out set of each of the
18 sources. Bits per byte, mean of 3 seeds, lower is better:

| Held-out set | ExeaLM | Qwen3.5-style | Llama | ExeaLM ahead of Qwen3.5-style |
|---|---|---|---|---|
| research_python | **0.936** | 0.974 | 1.033 | 0.037 (3 of 3 seeds) |
| code_reasoning | **0.881** | 0.910 | 0.964 | 0.029 (3 of 3 seeds) |
| algebraic_stack | **1.252** | 1.283 | 1.355 | 0.031 (3 of 3 seeds) |
| pretrain_behaviors | **1.393** | 1.412 | 1.468 | 0.020 (3 of 3 seeds) |
| starcoder | **1.270** | 1.304 | 1.372 | 0.034 (3 of 3 seeds) |
| stackexchange | **1.273** | 1.306 | 1.367 | 0.033 (3 of 3 seeds) |
| pes2o | **1.278** | 1.301 | 1.349 | 0.022 (3 of 3 seeds) |
| arxiv | **1.434** | 1.457 | 1.511 | 0.022 (3 of 3 seeds) |
| wikipedia_en | **1.608** | 1.627 | 1.685 | 0.019 (3 of 3 seeds) |
| megamath | **1.356** | 1.380 | 1.433 | 0.023 (3 of 3 seeds) |
| open_web_math | **1.483** | 1.503 | 1.558 | 0.021 (3 of 3 seeds) |
| math_reasoning | **1.155** | 1.187 | 1.242 | 0.032 (3 of 3 seeds) |
| dclm | **1.648** | 1.662 | 1.710 | 0.014 (3 of 3 seeds) |
| txt360_web | **1.665** | 1.686 | 1.741 | 0.021 (3 of 3 seeds) |
| fineweb2_ja | **1.729** | 1.758 | 1.800 | 0.029 (3 of 3 seeds) |
| wikipedia_ja | **1.930** | 1.981 | 2.042 | 0.051 (3 of 3 seeds) |
| txt360_qa | **1.422** | 1.444 | 1.496 | 0.022 (3 of 3 seeds) |
| sft_pretrain | **1.360** | 1.394 | 1.456 | 0.034 (3 of 3 seeds) |
| **Mean of the 18 sets** | **1.393** | 1.420 | 1.477 | 0.027 |
| **Weighted as the training mix** | **1.281** | 1.309 | 1.367 | 0.027 |

Per seed, mean of the 18 sets: ExeaLM 1.395, 1.393, 1.391; Qwen3.5-style 1.424, 1.420, 1.418; Llama 1.483, 1.475,
1.472. ExeaLM is ahead of the Qwen3.5-style model on all 54 set-and-seed pairs, by 0.014 to 0.051, and further ahead of
Llama on all of them. The largest gaps are on research Python (0.037), Japanese Wikipedia (0.051), worked code
solutions (0.029) and math reasoning (0.032).

What this does not show: one size (0.1B), 49M training tokens, one learning rate shared by all three models (the
learning-rate checks set each model's own), and ExeaLM's two attention changes (value residual, XSA) and its stream
phase are part of ExeaLM and not of the baselines. `ablate.sb` measures what each of them adds, and the baselines with
the two attention changes.

### A bug found and fixed: in-run validation of streamed runs

Training's own validation score (`val_bits_per_byte` in each run's log) drew `--batch` rows, and a streamed run's row
is four windows, so ExeaLM was scored on 64 windows and the baselines on 256: different samples of an 18-source mix.
In this check it read ExeaLM 0.10 bits per byte worse than eval_text did (1.385 against 1.282 weighted as the mix, seed
2), and the baselines right (Llama 1.372 against 1.367). Fixed in commit 039f62b: every model is now scored on the same
windows. The learning-rate checks compare a model only with itself, so they were not affected; the study's results come
from eval_text.py in any case.

## 2. torch.compile in the real training loop (job 56074612, 21 minutes)

`compile_check.json`. 0.5B, 400 steps of 16 windows of 512 per GPU, real data, eager against compiled; tokens per
second over steps 200 to 400, after compiling; held-out bits per byte at step 400 (in-run).

| Model | Eager tokens/s | Compiled | Speed-up | Bits per byte, compiled minus eager |
|---|---|---|---|---|
| Qwen3.5-style, 1 GPU | 22,760 | 54,883 | 2.41x | -0.024 |
| Llama, 1 GPU | 75,931 | 102,202 | 1.35x | +0.003 |
| ExeaLM, 4 GPUs, streams from step 200 | 70,891 | 50,691 | 0.72x | -0.000 |

- Compiled training learns the same model: the scores agree within the noise of 400 steps.
- The baselines are much faster compiled, so the plan trains them compiled (commit after 5e0a6e9). The Qwen3.5-style
  model's 3B run should cost about 300 GPU-hours instead of 721.
- ExeaLM is slower compiled in its stream phase, and its first 200 steps (one window per row) gained nothing either
  (46,103 tokens/s compiled including about 90 s of compiling, 141,809 eager). The bare step compiled 2.5 times as fast
  in the first job, before TONN's running-size update was moved outside the compiled graph (commit fdef3ec) to fix a
  crash in compiled streaming; that move breaks the graph at every TONN layer. ExeaLM trains eager; making it compile
  well is left for later.
- The 1-GPU ExeaLM pair of this job ran code from before that fix: its compiled run stopped at step 200 with the crash
  the fix addresses, so that row is not a measurement.
- ExeaLM reads streams at half its speed (70,891 against 141,809 tokens/s on 4 GPUs): each window's forward pass sees
  a quarter of the rows. Its last 20% costs about 1.2 times what the throughput test suggests.

## 3. Ablations at 0.1B (job 56074735, 40 minutes)

`ablation_100m.json`. The lead check's setting (0.1B, 3,000 steps of 16,384 tokens, warm-up 200, learning rate 1e-3,
the study's data), one change at a time, scored on the same fixed windows as `lead_100m.json`. Bits per byte, mean of
the 18 held-out sets, lower is better:

| Model | Seeds | Bits per byte | Per seed |
|---|---|---|---|
| Llama with gated attention, QK-norm, value residual and XSA | 3 | **1.349** | 1.349, 1.351, 1.348 |
| ExeaLM without its stream phase | 3 | 1.376 | 1.378, 1.376, 1.374 |
| the same at learning rate 2e-3 | 1 | 1.379 | |
| the same with a TONN layer every third layer | 1 | 1.382 | |
| ExeaLM as planned (streams in the last 20%; lead check) | 3 | 1.393 | 1.395, 1.393, 1.391 |
| ExeaLM without streams, learning rate 5e-4 | 1 | 1.397 | |
| ExeaLM without streams, value residual or XSA | 3 | 1.401 | 1.397, 1.406, 1.401 |
| Qwen3.5-style with value residual and XSA | 1 | 1.403 | |
| Qwen3.5-style as planned (lead check) | 3 | 1.420 | 1.424, 1.420, 1.418 |
| Llama as planned (lead check) | 3 | 1.477 | 1.483, 1.475, 1.472 |

What it shows:

- **A Llama with the four attention changes beats every ExeaLM, on all 18 held-out sets** (by 0.016 to 0.064 against
  ExeaLM without streams; 0.027 on the mean, 3 seeds each). At this scale and token count, attention layers with these
  changes do better than TONN layers.
- **TONN layers beat Gated DeltaNet layers as a hybrid's non-attention layer, with or without the two changes, on all
  18 sets.** Without value residual and XSA: ExeaLM 1.401 against the Qwen3.5-style model's 1.420 (3 seeds each). With
  them: ExeaLM 1.376 (3 seeds) against 1.403 (1 seed).
- **The stream phase costs 0.017 on windows read alone** (1.393 against 1.376, 3 seeds each). On the MI300X it gained
  0.023 on the fourth window of long documents read as a stream; the study's single-window comparisons pay for it.
- Value residual and XSA give ExeaLM 0.026 (1.401 to 1.376), the Qwen3.5-style model 0.017 (one seed), and the Llama
  0.128 together with the gate and QK-norm (1.477 to 1.349).
- A TONN layer every fourth layer beats every third (1.376 against 1.382, one seed for every third), as on the MI300X.
  More attention helps; the Llama above is the limit of that trend.
- ExeaLM's learning rate: 1e-3 and 2e-3 are within 0.003 of each other; 5e-4 is 0.021 worse.

What it does not show: one size, 49M training tokens (far below the plan's 4.1 tokens per parameter at 0.1B, 0.38B
tokens, and the long pair's 111), one learning rate for the baselines, single seeds for four rows.

## 4. Layouts with more attention (job 56077551, 35 minutes)

`layout_100m.json`. Same setting as §3, no streams, one seed unless stated. Bits per byte, mean of the 18 sets:

| ExeaLM layout (TONN layers of 14) | Seeds | Bits per byte | Against the Llama with the four attention changes (1.3493, 3 seeds) |
|---|---|---|---|
| only layer 7 (the middle) | 1 | **1.3488** | -0.0005; ahead on 13 of 18 sets |
| only layer 13 (the last) | 1 | 1.3512 | +0.0019 |
| every sixth: 0, 6, 12 | 1 | 1.3728 | +0.0235 |
| every fourth: 0, 4, 8, 12 (§3) | 3 | 1.3758 | +0.0264 |
| every seventh: 0, 7 | 1 | 1.3777 | +0.0284 |
| every eighth: 0, 8 | 2 | 1.3805 | +0.0312 |
| only layer 0 (the first) | 1 | 1.3867 | +0.0374 |

The Llama with the four changes at learning rate 2e-3 scored 1.3553, worse than at 1e-3.

- A TONN layer at layer 0 costs about 0.035, and every "every Nth" layout has one there. That, more than the share of
  attention, is why those layouts trail.
- One TONN layer in the middle ties the Llama with the four attention changes (one seed, inside its seeds' spread of
  1.3477 to 1.3509) and is ahead of it on 13 of 18 sets. It is 0.072 ahead of the Qwen3.5-style model.
- `layout2.sb` follows up: more seeds of the middle layer, and more TONN layers with none at layer 0.

## 5. One TONN layer in the middle beats the Llama with four attention changes (job 56081126)

`layout2_100m.json`, with §3 and §4 for the other rows. Same setting, no streams unless stated. Mean of the 18 sets:

| ExeaLM layout (TONN layers of 14) | Seeds | Bits per byte | Per seed | Against the Llama (1.3493) | Sets ahead |
|---|---|---|---|---|---|
| one, layer 7 (the middle) | 3 | **1.3484** | 1.3488, 1.3501, 1.3464 | -0.0009 | 14 of 18 |
| one, layer 6 | 1 | 1.3497 | | +0.0004 | 9 |
| one, layer 13 | 1 | 1.3512 | | +0.0019 | 0 |
| two, layers 5 and 9 | 1 | 1.3520 | | +0.0027 | 1 |
| three, layers 4, 7, 10 | 2 | 1.3562 | 1.3573, 1.3552 | +0.0069 | 0 |
| three, layers 3, 7, 11 | 1 | 1.3576 | | +0.0083 | 0 |
| one, layer 7, with streams in the last 20% | 1 | 1.3639 | | +0.0146 | 0 |

- With one TONN layer in the middle, ExeaLM is ahead of the Llama with gated attention, QK-norm, value residual and
  XSA on all three seeds, pairing seed with seed (by 0.0006, 0.0008 and 0.0013), and on 14 of 18 sets. The margin is
  small; it is consistent.
- Every TONN layer beyond one costs, and the stream phase costs 0.015 on windows read alone.
- This layout is 0.072 ahead of the Qwen3.5-style model (1.3484 against 1.4204) and 0.128 ahead of the plain Llama.

## 6. The 3B Qwen3.5-style run uses the flash-linear-attention kernel (jobs 56081770, 56081833)

Our Gated DeltaNet layer (`exealm/model/delta.py`) ran its recurrence as `chunk_gated_delta`, chunk by chunk in plain
PyTorch. At 3B that made the Qwen3.5-style run take 13.0 s a step on four H100s (job 56081618, cancelled at step 100):
165 hours, 660 GPU-hours. `--fla 1` runs the same recurrence on the Triton kernel Qwen3-Next uses
(`fla.ops.gated_delta_rule.chunk_gated_delta_rule`, flash-linear-attention 0.6.0). `fla_check.json`: one batch of
random tokens, the same weights, forward and backward, each kernel against our kernel in fp32 without autocast:

| Preset | Kernel, precision | Loss off by | Gradient cosine (median, min) |
|---|---|---|---|
| 0.1B, 8 windows | ours, bf16 | 0.00032 | 0.968, 0.937 |
| | fla, bf16 | 0.00014 | 0.968, 0.946 |
| | fla, fp32 | 0.00002 | 0.9999, 0.9998 |
| 0.5B, 2 windows | ours, bf16 | 0.00184 | 0.900, 0.781 |
| | fla, bf16 | 0.00165 | 0.897, 0.766 |
| | fla, fp32 | 0.00012 | 0.9996, 0.9991 |

- In fp32 the two kernels agree (the rest is TF32 inside the Triton kernel). Under bf16, the precision the study trains
  in, the fla kernel is as far from the fp32 result as ours is: the spread is bf16 rounding of gradients at
  initialisation, the same for both.
- Forward plus backward at 2,048 tokens a window: 3.79 times as fast at 0.1B, 2.82 at 0.5B, 3.38 at 3B (2 windows).
- Only the 3B run uses it (job 56081885). The curve's Qwen3.5-style runs had started on our kernel and keep it, so
  every curve point is trained the same way. Compute is compared in FLOPs, which the kernel does not change.

## 7. The distilled library at 0.1B (jobs 56082586-90)

`library_100m.jsonl`. The library (`exea-labs/exealm-library`): 18,545 entries (13,548 on research topics, 4,997 on
code), written by Qwen3-30B-A3B-Instruct-2507 from source excerpts, 7.9M tokens, with 55,940 question/answer pairs and
60,515 tasks that need an entry adapted on training topics and 6,253 and 6,604 on held-out topics. Three post-training
runs of 600 steps (65,536 tokens a step, half the library's training items and half the pretraining mix,
`experiments/post/library_post.sh`) from the seed-2 curve models: ExeaLM with a library slot (RG) grafted into its
TONN layer and searching the library, ExeaLM without it, and the Qwen3.5-style model. Bits per byte on the targets of
the held-out topics' items:

| Model | Questions, nothing | Questions, entry pasted | Tasks, nothing | Tasks, entry pasted |
|---|---|---|---|---|
| ExeaLM, post-trained | 1.674 | **0.511** | **0.798** | **0.638** |
| Qwen3.5-style, post-trained | **1.646** | 0.631 | 0.815 | 0.686 |
| ExeaLM, before post-training | 1.977 | 0.738 | 1.048 | 0.826 |
| Qwen3.5-style, before post-training | 1.945 | 0.897 | 1.055 | 0.904 |

- With the right entry in its context, ExeaLM's bits per byte on held-out questions fall by 69% (1.674 to 0.511) and
  on tasks by 20%. It uses the entry better than the Qwen3.5-style model, before and after post-training (0.511
  against 0.631 on questions, 0.638 against 0.686 on tasks). Without an entry the two are close: the Qwen3.5-style
  model is 0.028 ahead on questions, ExeaLM 0.017 ahead on tasks.
- ExeaLM's own retrieval does not work yet. The grafted RG slot returned a chunk of the right entry for 0.1% of
  questions and 7.8% of tasks (24% at any chunk of the target), and attaching the library changed nothing (1.6742
  against 1.6741 on questions). The entries reach the model only when something else puts them in its context.
- One seed, 0.1B, 600 steps of post-training that never showed an entry in context. `score.py --conditions bm25`
  measures the same with a keyword search choosing the entry (next section).

## 8. The library with a keyword search: ordinary RAG (job 56082719)

`library_bm25_100m.jsonl`. `score.py --conditions bm25`: for each held-out item, BM25 over the token ids of all 18,545
entries ranks them against the item's prefix (its question, or its instruction and context), and the first is pasted
before the prefix, as in "pasted". The search put the item's own entry first for 86.2% of questions (93.2% in the
first 5) and 72.9% of tasks (79.8%). Bits per byte on the held-out targets:

| Model | Questions: nothing, BM25, pasted | Text tasks: nothing, BM25 | Code tasks: nothing, BM25 |
|---|---|---|---|
| ExeaLM, post-trained | 1.674, **0.689**, 0.511 | 0.933, **0.754** | 0.438, **0.366** |
| Qwen3.5-style, post-trained | 1.646, 0.796, 0.631 | 0.947, 0.803 | 0.462, 0.406 |
| ExeaLM, before post-training | 1.977, 0.923, 0.738 | 1.221, 0.964 | 0.588, 0.479 |
| Qwen3.5-style, before post-training | 1.945, 1.065, 0.897 | 1.219, 1.050 | 0.613, 0.526 |

- With a keyword search choosing the entry, the library cuts ExeaLM's bits per byte on held-out questions by 59%
  (1.674 to 0.689), on text tasks by 19% and on code tasks by 16%.
- ExeaLM gains more from it than the Qwen3.5-style model, on every set, before and after post-training: 0.107 ahead
  on questions with BM25 (0.689 against 0.796), 0.049 on text tasks and 0.040 on code tasks.
- On code tasks the searched entry scores better than the item's own source entry (0.366 against 0.399 for ExeaLM):
  the search often finds an entry closer to the code in the task's context.
- Neither model was trained with entries in its context. One seed, 0.1B.

## 9. The curve at 0.1B (job 56082581, `text_100m.json`)

The study's 0.1B runs: 1,468 steps of 262,144 tokens (0.38B tokens, 4.0 per ExeaLM parameter), each model at the rate
its learning-rate check chose, the last 10% on the anneal mix, 3 seeds. Every row read alone, mean of the 18 held-out
sets:

| Model | Bits per byte | Per seed |
|---|---|---|
| ExeaLM, one TONN layer in the middle, no streams | 1.1496 | 1.1485, 1.1501, 1.1502 |
| **ExeaLM, one TONN layer in the middle, streams in the last 20% (the study's)** | **1.1566** | 1.1549, 1.1574, 1.1575 |
| ExeaLM, a TONN layer every fourth layer, streams (the plan before 26 November) | 1.1685 | 1.1685, 1.1689, 1.1681 |
| Qwen3.5-style | 1.1904 | 1.1917, 1.1906, 1.1890 |
| Plain Llama | 1.1995 | 1.2010, 1.1981, 1.1994 |

- The study's ExeaLM is ahead of the Qwen3.5-style model on all 54 set-and-seed pairs, by 0.024 to 0.061 (0.034 on
  the mean), and of the plain Llama on all 54, by 0.033 to 0.065.
- The lead is half what it was after 49M tokens (0.072 between the same layouts, sections 4-5). The 0.25B runs show the
  same in training: 0.072 at step 500, 0.039 at step 1,000. The long pair (111 tokens per parameter) tests whether the
  lead keeps shrinking with training.
- The new layout beats the old on all 54 pairs (by 0.006 to 0.024). Streams cost 0.007 on windows read alone here,
  against 0.015 in the shorter test.

## 10. Long documents at 0.1B (job 56082581, `stream8_100m.json`)

The curve's 0.1B models (3 seeds each) on the first 4,096 tokens of every held-out document at least that long (up to
64 a set, 18 sets), read as 8 windows of 512: "streamed" carries each window's state into the next (attention keys and
values of the window before; ExeaLM's TONN state; Gated DeltaNet's matrix state), "alone" reads every window by itself.
Bits per byte, mean of windows 1 to 7 (window 0 has nothing before it):

| Model | Streamed | Alone | Window 7, streamed |
|---|---|---|---|
| **ExeaLM, the study's (streams in its last 20%)** | **1.096** | 1.194 | **1.083** |
| ExeaLM, one TONN layer, trained without streams | 1.132 | 1.187 | 1.122 |
| ExeaLM, a TONN layer every fourth layer, streams | 1.110 | 1.206 | 1.097 |
| Qwen3.5-style | 1.157 | 1.230 | 1.144 |
| Plain Llama | 1.584 | 1.238 | 1.586 |

- Read as a stream, the study's ExeaLM is ahead of the Qwen3.5-style model on all 54 set-and-seed pairs, by 0.039 to
  0.098 (0.061 on average): nearly twice its lead on windows read alone (0.034, section 9).
- Part of that is the stream phase, which the baselines do not train. The same ExeaLM trained without streams is still
  ahead on all 54 pairs (by 0.011 to 0.056, 0.025 on average), with neither model trained to stream.
- The plain Llama cannot use the window before without training for it: its scores get worse streamed (1.584 against
  1.238 alone). The Qwen3.5-style model gains 0.073 from streaming untrained, ExeaLM without stream training 0.055,
  ExeaLM with it 0.099.

## 11. The library as trained RAG at 0.1B, 3 seeds (`library_rag_100m_s0.jsonl`, `_s1`, `_s2`)

`experiments/post/rag_post.sh`, once from each of the three seeds of the curve's 0.1B models (`TAG=100m_s0`,
`100m_s1` and `100m_s2`; runs `ragpost_<model>_100m_s<seed>`): the same post-training as section 7, except that half of the library share is the
training items with the entry a BM25 search picks placed before them (`experiments/library/rag_pack.py`), as at test
time. Bits per byte on the held-out topics, mean of 3 seeds:

| Model | Questions: nothing, BM25, pasted | Text tasks: nothing, BM25 | Code tasks: nothing, BM25 |
|---|---|---|---|
| ExeaLM, RAG post-training | 1.645, **0.590**, 0.405 | 0.936, **0.739** | 0.448, **0.364** |
| Qwen3.5-style, RAG post-training | 1.633, 0.704, 0.529 | 0.953, 0.791 | 0.473, 0.403 |
| ExeaLM, post-training without entries (section 8, seed 2) | 1.674, 0.689, 0.511 | 0.933, 0.754 | 0.438, 0.366 |

- With the library and a BM25 search, ExeaLM's bits per byte on held-out questions fall by 64% (1.645 to 0.590; seeds
  0.588, 0.589, 0.592), and 21% on text tasks and 19% on code tasks.
- ExeaLM is ahead of the Qwen3.5-style model with the library on every seed: by 0.110 to 0.116 on questions and 0.047
  to 0.050 on tasks. Without the library the two are within 0.02 of each other.
- Training with searched entries in context gained ExeaLM 0.097 on questions over post-training without them (seed 2).

## 12. How many times the steps the Qwen3.5-style model needs (in training, 26 November 04:20)

`experiments/expanse/step_multiplier.py`: for each in-run evaluation of an ExeaLM run (512 fixed held-out windows, the
same for every model), the step at which the paired Qwen3.5-style run (same size, seed 0) first reaches that score.
A step is the same tokens for both, and the two have the same parameters within 1%, so this is a token and compute
multiplier. Preliminary: one seed, runs still training.

| Pair | ExeaLM step: multiplier |
|---|---|
| 0.1B, 111 tokens per parameter | 1,000: 1.18; 1,500: 1.18; 2,000: 1.14; 2,500: 1.15; 3,000: 1.16; 3,500: 1.17; 4,000: 1.19 |
| 0.25B, 4.1 | 1,000: 1.34; 1,500: 1.29; 2,000: 1.24 |
| 0.5B, 4.1 | 1,000: 1.43; 1,500: 1.35 |

- The gap in bits per byte shrinks as both curves flatten (0.055 to 0.016 on the long pair), but the steps the
  Qwen3.5-style model needs to match ExeaLM do not: about 1.15 to 1.19 times through the first 4,000 of the long pair's
  39,735 steps. The long pair, trained as long per parameter as the 9B would be, decides whether that holds.
- Early in training the multiplier is larger for larger models. Read at the same fraction of each run, once the runs
  finish, before reading anything into the size trend.

## 13. The curve at 0.25B (job 56083853, `text_250m.json`)

The study's 0.25B runs: 3,869 steps (1.0B tokens, 4.0 per ExeaLM parameter), 3 seeds, the same recipe as 0.1B. Every
row read alone, mean of the 18 held-out sets:

| Model | Bits per byte | Per seed |
|---|---|---|
| **ExeaLM (one TONN layer in the middle, streams in the last 20%)** | **1.0141** | 1.0138, 1.0145, 1.0141 |
| Qwen3.5-style | 1.0255 | 1.0257, 1.0256, 1.0252 |
| Plain Llama | 1.0407 | 1.0398, 1.0417, 1.0406 |

- ExeaLM is ahead of the Qwen3.5-style model on all 54 set-and-seed pairs, by 0.007 to 0.026 (0.011 on the mean), and
  of the plain Llama on all 54, by 0.018 to 0.040. Its largest leads are on Japanese (0.024 on Wikipedia) and math
  reasoning (0.016).
- On windows read alone the lead over the Qwen3.5-style model shrinks with size: 0.034 at 0.1B, 0.011 at 0.25B. In
  training, it was 0.020 at step 2,500 and fell to 0.011 over the stream phase and the anneal; the stream phase costs
  ExeaLM on windows read alone (0.007 at 0.1B, section 9). The long-document scores at 0.25B come from the same job.

## 14. Agents on a board against one bigger model, at 0.1B (jobs 56083871-6, 56084006-7, `board_100m.json`)

`experiments/post/board_post.sh`: board slots (AG:2) grafted into the 0.1B ExeaLM's TONN layer, post-trained for 600
steps in swarms of 3 (agent j reads window j of 3 consecutive windows; `board_order` "doc", so an agent sees only the
agents before it); the same 0.1B ExeaLM, the 0.25B ExeaLM and the 0.25B Qwen3.5-style model post-trained the same steps
on the same mix, every row alone. `experiments/swarm_long.py` scores them on the first 1,536 tokens of the held-out
documents at least that long (64 a set, 18 sets). Bits per byte, mean of windows 1 and 2 (seed 0):

| Model | Parameters read per token | Windows 1-2 |
|---|---|---|
| 3 x 0.1B ExeaLM sharing a board | 95M (3 x 95M in all) | 1.181 |
| the same, board cut | 95M | 1.184 |
| 0.1B ExeaLM, reading the windows as a stream | 95M | **1.096** |
| 0.25B ExeaLM, as a stream | 251M | **0.956** |
| 0.25B Qwen3.5-style, as a stream | 252M | 0.992 |
| 0.25B ExeaLM, each window alone | 251M | 1.042 |

- The board does not do what the claim needs. Sharing it gains the swarm 0.0035 over the same agents with the board cut,
  and the swarm loses to one 0.1B model that carries the window before into the next (1.096) by 0.085, let alone to a
  0.25B model. Three small agents on this board do not beat one bigger model, at 0.1B and 600 steps of post-training.
- What does work is the stream: one model carrying its state from window to window. At 0.25B, read as a stream,
  ExeaLM is 0.036 ahead of the Qwen3.5-style model after this post-training (0.038 before it, the curve checkpoints),
  against 0.011 on windows read alone (section 13).
- The board here is narrow: two slots in the one TONN layer, 32 numbers each per 64 tokens. One seed.

## 15. Long documents at 0.25B (job 56083853, `stream8_250m.json`)

The curve's 0.25B models (3 seeds each), scored as in section 10: 4,096 tokens of every long held-out document (up to
64 a set, 18 sets) as 8 windows of 512. Bits per byte, mean of windows 1 to 7:

| Model | Streamed | Alone | Window 7, streamed |
|---|---|---|---|
| **ExeaLM** | **0.955** | 1.048 | **0.947** |
| Qwen3.5-style | 0.997 | 1.060 | 0.992 |
| Plain Llama | 1.185 | 1.076 | 1.181 |

- Read as a stream, ExeaLM is ahead of the Qwen3.5-style model on all 54 set-and-seed pairs, by 0.025 to 0.066
  (0.042 on average), against 0.011 on windows read alone (section 13).
- From 0.1B to 0.25B the lead on long documents goes from 0.061 to 0.042, and on windows read alone from 0.034 to 0.011.

| Lead over the Qwen3.5-style model | 0.1B | 0.25B |
|---|---|---|
| Windows read alone (18 sets) | 0.034 | 0.011 |
| Long documents read as a stream, windows 1-7 | 0.061 | 0.042 |

## 16. The 9B model on one node (job 56084410, `nine_b.json`; speed only, unaffected by section 17)

`experiments/expanse/nine_b.sb`: ExeaLM at 9B as the study now defines it (`exealm_mid_9b.json`: 9,276.8M parameters,
42 layers, one TONN layer at layer 21), sharded over 4 H100s with FSDP2, activation checkpointing on, 512-token rows,
bf16. Speed of the full training step (forward, backward, AdamW), effective TFLOP/s = 6 x parameters x tokens/s:

| Rows per GPU | Seconds a step | Tokens/s per GPU | Effective TFLOP/s per GPU | Peak memory |
|---|---|---|---|---|
| 2 | 0.50 | 2,053 | 114 | 36.8 GB |
| 4 | 0.70 | 2,938 | 164 | 37.8 GB |
| 8 | 1.11 | 3,705 | **206** | 39.8 GB |

- At 206 effective TFLOP/s per GPU, a 9B ExeaLM on 1T tokens takes about 75,000 H100 GPU-hours on one node's worth of
  scaling (6 x 9.28e9 x 1e12 / 206e12 / 3,600). The plan's estimate from ExeaLM's earlier 3B rate (150) was 103,000.
- Memory is at 40 of 80 GB, and speed still rises with the batch: 16 and 32 rows per GPU, and 2 and 4 nodes, are queued
  (jobs 56084546-8). Those rows replace this estimate.

## 17. A bug in multi-GPU training: the first 0.5B and 3B runs are void (fixed 26 November, 08:30)

In `exealm/train/pretrain.py` the gradient-accumulation loop's variable (`for k in range(a.accum)`) was overwritten on
its first line by the stream factor (`k = a.stream if ... else 1`), and `no_sync()` tested that overwritten `k`. On more
than one process with `--accum` above 2, every forward and backward pass ran under `no_sync()`: DDP never averaged the
processes' gradients. Each process trained on its own quarter of every batch; the in-run check saw the processes
drift apart (`processes_in_sync: false` at 13 to 16 of 16 evaluations) and copied process 0's weights to the others.
With `--zero`, each process updated its part of the weights from its own rows alone, and the check could not see it.
ExeaLM's stream phase changed `k` to 4, which switched the averaging back on for ExeaLM's last 20% at 0.5B only.

- Void: the six 0.5B curve runs (the Qwen3.5-style and Llama 0.5B models scored worse than their 0.25B models: 1.053
  and 1.078 against 1.026 and 1.041), the 0.5B and 3B learning-rate checks, and the 3B pair's first 1,100 steps. They
  are in `runs/_broken_ddp/` on Expanse. About 190 GPU-hours.
- Not affected: everything on one GPU, which is every result in sections 1 to 15 except the 0.5B rows: the 0.1B and
  0.25B curve, the long pairs, the layout search, and the library, RAG and board tests. The 9B speed measurement
  (`nine_b.py`, its own loop) measures speed only.
- Fix: the loop variable is `micro`. `tests/test_ddp.py::test_accumulation_averages_gradients_over_processes` runs
  two processes with `--accum 3` (plain and `--zero`) and checks they stay in sync and train the model one process
  trains; it fails on the old code.
- Rerun: the 3B and 0.5B learning-rate checks (jobs 56084938-50), then the 3B pair and the 0.5B curve.
- The checks with gradients averaged pick different rates. Last validation bits per byte (500 steps at 3B, 1,000 at
  0.5B):

| Model | 3e-4 | 6e-4 | 1e-3 | Picked (before the fix) |
|---|---|---|---|---|
| ExeaLM 3B | 1.193 | **1.150** | | 6e-4 (3e-4) |
| Qwen3.5-style 3B | **1.297** | 1.323 | | 3e-4 (3e-4) |
| ExeaLM 0.5B | 1.115 | 1.060 | **1.044** | 1e-3 (1e-3) |
| Qwen3.5-style 0.5B | 1.159 | 1.098 | **1.078** | 1e-3 (1e-3) |
| Llama 0.5B | 1.161 | **1.113** | 1.114 | 6e-4 (6e-4) |

  The 3B pair restarted from scratch at these rates (jobs 56085824-5, 26 November 09:48), the 0.5B curve at 11:31
  (jobs 56086585-90). The 3B pair's checkpoints now take about a minute (each process
  writes its own part of AdamW's state), against 14.5 before.

## 18. The bar: the released Qwen3.5-9B-Base on the same text (job 56087492, `external_qwen35_9b_base.json`)

`experiments/external/`: the 512 windows of each held-out set and the library's held-out items, as text, scored by
`Qwen/Qwen3.5-9B-Base` (Apache-2.0; 32 layers in Qwen3.5's 3:1 Gated DeltaNet / gated attention pattern; trained by
Alibaba on far more tokens than any model here) through vLLM, and by our seed-0 curve models on the same text. Every
number is bits over the bytes a model predicts (the window's text but its first token), so tokenizers do not matter.
Our models' means here (exact bytes, seed 0) differ from sections 9 and 13 (pack-average bytes, 3 seeds) by under 0.004.

| Held-out set | Qwen3.5-9B-Base | ExeaLM 0.25B | Qwen3.5-style 0.25B | ExeaLM 0.1B | ExeaLM 0.25B / Qwen3.5-9B |
|---|---|---|---|---|---|
| research_python | 0.467 | 0.659 | 0.672 | 0.761 | 1.41 |
| code_reasoning | 0.465 | 0.550 | 0.560 | 0.686 | 1.18 |
| algebraic_stack | 0.685 | 0.897 | 0.905 | 1.015 | 1.31 |
| pretrain_behaviors | 0.585 | 0.949 | 0.959 | 1.143 | 1.62 |
| starcoder | 0.565 | 0.871 | 0.882 | 1.014 | 1.54 |
| stackexchange | 0.608 | 0.952 | 0.965 | 1.082 | 1.57 |
| pes2o | 0.682 | 0.965 | 0.974 | 1.083 | 1.42 |
| arxiv | 0.738 | 1.077 | 1.085 | 1.210 | 1.46 |
| wikipedia_en | 0.727 | 1.199 | 1.208 | 1.356 | 1.65 |
| megamath | 0.725 | 1.043 | 1.053 | 1.174 | 1.44 |
| open_web_math | 0.787 | 1.131 | 1.139 | 1.268 | 1.44 |
| math_reasoning | 0.484 | 0.784 | 0.799 | 0.938 | 1.62 |
| dclm | 0.891 | 1.322 | 1.331 | 1.456 | 1.48 |
| txt360_web | 0.841 | 1.265 | 1.275 | 1.404 | 1.50 |
| fineweb2_ja | 0.845 | 1.204 | 1.223 | 1.343 | 1.43 |
| wikipedia_ja | 0.815 | 1.294 | 1.319 | 1.454 | 1.59 |
| txt360_qa | 0.702 | 1.091 | 1.100 | 1.223 | 1.56 |
| sft_pretrain | 0.517 | 0.939 | 0.955 | 1.115 | 1.82 |
| **Mean of the 18 sets** | **0.674** | 1.011 | 1.022 | 1.151 | 1.50 |

The library's held-out items (bits per byte on the targets; ExeaLM 0.1B from section 11, 3 seeds, RAG post-training):

| Items | Qwen3.5-9B: nothing, BM25, pasted | ExeaLM 0.1B: nothing, BM25, pasted |
|---|---|---|
| Questions | 1.031, 0.313, 0.169 | 1.645, 0.590, 0.405 |
| Text tasks | 0.498, 0.321, 0.290 | 0.936, 0.739, 0.715 |
| Code tasks | 0.157, 0.121, 0.131 | 0.448, 0.364, 0.401 |

- This is the bar a 9B ExeaLM is measured against. Our largest finished model (0.25B, 1B tokens) is 1.5 times Qwen3.5-9B's
  bits per byte on the mean; its nearest set is worked code solutions (0.550 against 0.465, 1.18 times).
- With the library and a keyword search, the 0.1B ExeaLM is ahead of Qwen3.5-9B without the library on the held-out
  research questions (0.590 against 1.031). That is a system against a model: given the same library, Qwen3.5-9B
  scores 0.313.

## 19. 16,384-token documents, and the TONN layer against attention (jobs 56088276, 56088365)

`stream32_100m.json`: the curve's models on the first 16,384 tokens of every held-out document at least that long (up
to 40 a set; 15 of the 18 sets have such documents), read as 32 windows of 512, eight times the four windows ExeaLM
streamed in training. "Streamed" and "alone" as in section 10. Bits per byte, means of window ranges:

| Model | Seeds | Streamed, windows 1-31 | Windows 1-7 | Windows 24-31 | Alone |
|---|---|---|---|---|---|
| **ExeaLM 0.1B** | 3 | **1.0726** | **1.0869** | **1.0644** | **1.1885** |
| ExeaLM 0.1B with attention in place of its TONN layer | 3 | 1.0737 | 1.0882 | 1.0654 | 1.1893 |
| Qwen3.5-style 0.1B | 3 | 1.1339 | 1.1459 | 1.1259 | 1.2223 |
| **ExeaLM 0.25B** | 1 | **0.9471** | **0.9527** | **0.9438** | **1.0538** |
| Qwen3.5-style 0.25B | 1 | 0.9956 | 0.9958 | 0.9921 | 1.0656 |

- Streams of four windows in training carry to 32: every model keeps improving deeper into the document.
- ExeaLM's lead over the Qwen3.5-style model is 0.061 at 0.1B (5.4%, 3 seeds) and 0.049 at 0.25B (4.9%, 1 seed). At
  0.25B it grows along the document, from 0.043 in windows 1-7 to 0.048 in windows 24-31.

The TONN layer against attention (`text_100m_strong.json`, `stream8_100m_strong.json` and the table above). The
control is ExeaLM with attention in the place of its TONN layer (`experiments/expanse/diag/llama_two.json`), trained
with the same recipe, streams included; 3 seeds each at 0.1B:

| Reading | ExeaLM | Attention in its place | Seeds where ExeaLM is ahead |
|---|---|---|---|
| Windows of 512 alone (section 9's) | **1.1566** | 1.1574 | 2 of 3 |
| 4,096-token documents as a stream | **1.0955** | 1.0968 | 3 of 3 |
| 16,384-token documents as a stream | **1.0726** | 1.0737 | 3 of 3 |

The TONN layer is ahead by about 0.1%. What puts ExeaLM ahead of the Qwen3.5 design is the rest of it: the attention
changes (gate, QK-norm, value residual, XSA) and the streams. At 111 tokens per parameter the control is ahead of
ExeaLM on every reading (section 24).

At 0.25B, 3 seeds each (eval job 56104720, `text_250m_strong.json`, `stream8_250m_strong.json`), ExeaLM is ahead of
the control on all three readings:

| 0.25B, 3 seeds | ExeaLM | Attention in its place | Where ExeaLM is ahead |
|---|---|---|---|
| Windows of 512 alone, 18 sets | **1.0141** | 1.0154 | 3 of 3 seeds; 48 of 54 set-and-seed pairs |
| 4,096-token documents as a stream, windows 1-7 | **0.9545** | 0.9556 | 2 of 3 seeds; 37 of 54 pairs |
| The same documents, every window alone | **1.0481** | 1.0493 | 3 of 3 seeds |

The TONN layer's lead over attention in its place is about 0.1% at both 0.1B and 0.25B at 4.1 tokens per
parameter, larger at 0.25B on windows alone (0.0013 against 0.0008). These runs train without the memory circuits.

## 20. The 0.5B pair, seed 0 (job 56090409, `text_500m.json`, `stream8_500m.json`)

The fixed-code 0.5B runs (section 17), same data, tokens and recipe; bits per byte on the 18 held-out sets:

| | ExeaLM 0.5B | Qwen3.5-style 0.5B |
|---|---|---|
| Windows of 512 read alone (section 9's reading) | **0.933** | 0.939 |
| 4,096-token documents read as a stream, windows 1-7 | **0.873** | 0.904 |
| The same documents, every window alone | **0.965** | 0.971 |

- On windows alone ExeaLM's lead shrinks with size: 0.034 at 0.1B, 0.012 at 0.25B, 0.006 at 0.5B (seed 0). It
  shrank most in the stream phase: 0.011 at step 6,000 of 7,825 in the training log, 0.004 at the end (section 21).
- Read as a stream it is 0.031 ahead (3.4%), against 0.061 at 0.1B and 0.042 at 0.25B.

**Both seeds and the plain Llama** (eval job 56094554, `text_500m_all.json`, `stream8_500m_all.json`; seed 1 of every
model trained with the study's recipe, like seed 0):

| 0.5B, 2 seeds | ExeaLM | Qwen3.5-style | Llama |
|---|---|---|---|
| Windows alone, 18 sets | **0.9334** (0.9332, 0.9335) | 0.9388 (0.9390, 0.9387) | 0.9576 (0.9575, 0.9577) |
| 4,096-token documents read as a stream | **0.8730** (0.8731, 0.8729) | 0.9057 (0.9041, 0.9072) | 1.0590 (1.0413, 1.0768) |
| The same documents, every window alone | **0.9647** | 0.9711 | 0.9901 |

- ExeaLM is ahead of the Qwen3.5-style model on all 36 set-and-seed pairs (by 0.002 to 0.013) and of the Llama on all
  36 (by 0.017 to 0.039). The seeds agree to 0.0003 on windows alone.
- Read as a stream, ExeaLM is 0.033 ahead of the Qwen3.5-style model (3.6%). The plain Llama, which never trained on
  streams, does worse with the window before carried in than without it (1.059 against 0.990).

Downstream benchmarks (lm-eval harness, zero-shot; `bench_exealm_500m_4.1x_s0.json`, `bench_qwen_500m_4.1x_s0.json`;
accuracy, normalized where the task has it):

| | HellaSwag | ARC-Easy | ARC-Challenge | PIQA | WinoGrande | SciQ | LAMBADA | Mean |
|---|---|---|---|---|---|---|---|---|
| ExeaLM 0.5B | **0.309** | 0.396 | 0.233 | 0.585 | **0.489** | **0.685** | **0.269** | **0.424** |
| Qwen3.5-style 0.5B | 0.303 | **0.409** | 0.233 | **0.596** | 0.484 | 0.677 | 0.249 | 0.421 |

At 2B training tokens both models are near chance on ARC-Challenge and WinoGrande; the means differ by 0.002, within
what one seed can tell apart. Benchmarks start to separate models later in the curve (the 3B pair).

Both seeds, with the plain Llama (`bench_<model>_500m_4.1x_s0.json` and `_s1.json`; mean of the two seeds):

| | HellaSwag | ARC-Easy | ARC-Challenge | PIQA | WinoGrande | SciQ | LAMBADA | Mean (seed 0, seed 1) |
|---|---|---|---|---|---|---|---|---|
| ExeaLM 0.5B | **0.309** | 0.402 | **0.236** | 0.584 | 0.495 | **0.699** | **0.274** | **0.429** (0.424, 0.433) |
| Qwen3.5-style 0.5B | 0.304 | **0.408** | 0.234 | **0.591** | 0.493 | 0.667 | 0.254 | 0.421 (0.422, 0.421) |
| Llama 0.5B | 0.298 | 0.393 | 0.233 | 0.584 | **0.508** | 0.647 | 0.255 | 0.417 (0.416, 0.417) |

ExeaLM's mean is ahead of the Qwen3.5-style model's in both seeds (by 0.002 and 0.012) and ahead on 5 of 7 tasks. The
largest gaps are SciQ (0.032; one seed's standard error on its 1,000 questions is about 0.015) and LAMBADA (0.020, about
0.006), which asks for the last word of a passage and so rewards reading the passage before it. ARC-Challenge and
WinoGrande stay near chance for all three models.

## 21. Keeping the streams' gain without their cost on windows alone (jobs 56090436-41, 56091069)

The stream phase (rows of four windows of one document in the last 20% of steps, at the same tokens per step) gives
ExeaLM most of its long-document lead, but each step then reads a quarter as many documents and three of every four
windows have the window before in memory. On windows read alone it costs 0.007 at 0.1B. Three ways to keep the gain
without the cost, at 0.1B, scored as sections 9 and 10 (`text_mix100m.json`, `stream8_mix100m.json`,
`text_merge100m.json`, `stream8_merge100m.json`):

| ExeaLM 0.1B | Seeds | Windows alone, 18 sets | 4,096-token documents, streamed | Same, windows alone |
|---|---|---|---|---|
| No stream phase | 3 | **1.1496** | 1.1321 | **1.1874** |
| **Stream phase, half of every step's micro-batches streams (`--stream_mix 0.5`), last 20%** | 3 | 1.1532 | 1.0969 | 1.1910 |
| The same over the last 40% (as many stream tokens as the study's recipe) | 3 | 1.1546 | 1.0956 | 1.1922 |
| The study's stream phase, last 20% | 3 | 1.1566 | 1.0955 | 1.1941 |
| The study's run and the no-stream run, weights averaged 50/50 | 3 | 1.2085 | 1.1523 | 1.2457 |
| Qwen3.5-style, for scale | 3 | 1.1904 | 1.1566 | 1.2297 |

- Mixing over the last 20% (3 seeds: 1.1516, 1.1539, 1.1541 on windows alone; 1.0946, 1.0989, 1.0973 streamed)
  gives back 0.0034 of the 0.0070 the stream phase costs on windows alone and gives up 0.0014 of its 0.037 gain on long
  documents: a better balance, not a free one. The first seed alone suggested 0.005 and no loss.
- Averaging the weights of the two runs, which part only in their last 20%, is worse than either: they are not in one
  basin after the stream phase.
- The recipe from here mixes (docs/decisions.md, 26 November, 7 p.m.): the 3B ExeaLM from its next job, before its
  stream phase, and the second long 0.1B seed at 111 tokens per parameter from step 28,400. The finished runs and the
  first long seed keep the old recipe.

## 22. Distillation into the weights at 0.1B: no gain (jobs 56088613-4, `text_mix20distill.json`)

`experiments/distill`: Qwen3.5-9B-Base continued 200,000 openings of 128 tokens from the training mix, and the 0.1B
ExeaLM was pretrained with this teacher text as 30% of its tokens (same steps, seed 0). Against the same seed trained
normally: 1.1592 against 1.1549 on windows alone, 1.0986 against 1.0939 on 4,096-token documents streamed. Teacher text
in place of a third of the data does not help a 0.1B model on held-out human text at 0.4B tokens. What a frontier model
knows goes in the library instead (section 23 when it is built).

## 23. The 3B pair in training (seed 0; the training log's held-out windows)

`runs/exealm_3b_4.1x_s0/log.jsonl` and `runs/qwen_3b_4.1x_s0/log.jsonl`: the fixed-code 3B pair (section 17), 45,688
steps each, scored every 500 steps on the same held-out windows (the training-time check, not section 9's 18-set
reading, which runs on the finished models). Bits per byte:

| Step | ExeaLM 3B | Qwen3.5-style 3B | Lead |
|---|---|---|---|
| 1,000 | **1.1465** | 1.3324 | 0.186 |
| 2,000 | **1.0194** | 1.0741 | 0.055 |
| 3,000 | **0.9482** | 0.9819 | 0.034 |
| 4,000 | **0.9104** | 0.9367 | 0.026 |
| 5,000 | **0.8876** | 0.9100 | 0.022 |
| 6,000 | **0.8693** | 0.8893 | 0.020 |
| 7,000 | **0.8548** | 0.8725 | 0.018 |
| 7,500 | **0.8498** | 0.8659 | 0.016 |
| 8,000 | **0.8446** | 0.8601 | 0.016 |
| 10,000 | **0.8288** | 0.8412 | 0.012 |
| 12,000 | **0.8175** | 0.8268 | 0.009 |
| 14,000 | **0.8080** | 0.8158 | 0.008 |
| 14,500 (27 November, 1:40 p.m.) | **0.8063** | 0.8133 | 0.007 |
| 16,000 | **0.8002** | 0.8063 | 0.006 |
| 18,000 | **0.7945** | 0.7999 | 0.005 |
| 20,000 | **0.7902** | 0.7926 | 0.002 |
| 22,000 | **0.7847** | 0.7870 | 0.002 |
| 24,000 (28 November, 8 a.m.) | **0.7795** | 0.7815 | 0.002 |

The lead narrows as training goes on, by about 0.001 every 1,000 steps from step 8,000 to 20,000, and more slowly
since (0.0024 at step 20,000, 0.0020 at step 24,000). Each model trains at the learning rate its own check picked
(`experiments/expanse/lr_choice.json`: 0.0006 for ExeaLM, 0.0003 for the Qwen3.5-style model), held flat until the
final decay. Early leads shrink like this
at every size in the study, and the finished models settle it: at 0.5B the in-run lead ended at 0.004 and the 18-set
lead at 0.005 (section 20). If the 3B lead keeps shrinking at this rate, ExeaLM and the Qwen3.5-style model will be
about even on windows read alone before the stream phase. Long documents, where the lead held at every finished size
(3.6% to 5.4%), are read on the finished models. ExeaLM's stream phase starts near step 36,550 (early on 29 November) with the
mixed recipe of section 21; both runs end around midnight of 29 to 30 November (measured rates on 27 November, 9:45 p.m.).

## 24. The long pair at 111 tokens per parameter, finished (2 seeds; eval job 56094555, `text_111x.json`, `stream8_111x.json`)

The 0.1B pair of section 12, trained for 39,735 steps (10.4B tokens, 111 tokens per parameter, the 9B plan's ratio),
two seeds of each. ExeaLM seed 0 has the study's stream phase; seed 1 switched to the mixed stream phase of section 21
at step 28,400, before its stream phase began at step 31,788. Bits per byte, read as sections 9 and 10:

| | ExeaLM s0 (study's stream phase) | ExeaLM s1 (mixed) | Qwen3.5-style s0 | Qwen3.5-style s1 |
|---|---|---|---|---|
| Windows of 512 read alone, 18 sets | 0.9599 | **0.9559** | 0.9629 | 0.9640 |
| 4,096-token documents read as a stream, windows 1-7 | 0.9020 | **0.9019** | 0.9438 | 0.9487 |
| The same documents, every window alone | 0.9925 | **0.9889** | 0.9962 | 0.9975 |

- ExeaLM is ahead in both seeds on all three readings. On windows alone the mean lead is 0.0055 (0.958 against 0.963):
  0.003 with the study's stream phase, 0.008 with the mixed one, one seed each.
- On long documents read as a stream it is 0.044 ahead (0.902 against 0.946, 4.7%), in both seeds.
- Against section 9 at the same size and 4.1 tokens per parameter (1.157 against 1.190), the lead on windows alone
  falls from 0.034 to 0.006 when the same model trains 27 times longer, as it falls with size (section 20). The
  long-document lead falls less, from 0.061 to 0.044.

The training log's 512 held-out windows (the in-run check; lead = Qwen3.5-style minus ExeaLM) and section 12's step
multiplier (how many times ExeaLM's steps the Qwen3.5-style run needs to reach the same score):

| Step | Lead, s0 | Lead, s1 | Multiplier, s0 | Multiplier, s1 |
|---|---|---|---|---|
| 5,000 | 0.015 | 0.016 | 1.18 | 1.21 |
| 10,000 | 0.009 | 0.012 | 1.21 | 1.31 |
| 15,000 | 0.010 | 0.011 | 1.30 | 1.30 |
| 20,000 | 0.008 | 0.011 | 1.34 | 1.41 |
| 31,500 (stream phase and learning-rate decay begin) | 0.009 | 0.011 | | |
| 33,000 | 0.001 | 0.008 | | |
| 36,000 | 0.003 | 0.006 | | |
| 39,735 (end) | 0.002 | 0.007 | not reached | not reached |

- Through step 20,000 the multiplier rises, from 1.18 to 1.34 and 1.41: the Qwen3.5-style model needs a third more
  steps, and more as training goes on. After step 20,000 the matching step falls in the Qwen3.5-style run's own
  learning-rate decay (from step 31,788), where its score drops fast, so the multiplier no longer measures the same
  thing and is left out. At the end, the finished Qwen3.5-style runs never reach ExeaLM's final score.
- The study's stream phase cost seed 0 most of its lead within 1,500 steps (0.009 to 0.001). The mixed phase kept seed 1
  at 0.006 to 0.008 through the decay. This is the result behind section 21's recipe change, at the 9B's ratio.
**The attention-only control at the same length** (job 56087569, eval job 56104635, `text_strong_111x.json`,
`stream8_strong_111x.json`). ExeaLM with its TONN layer replaced by attention with the same four changes, trained the
same 39,735 steps with the study's stream phase, like ExeaLM seed 0. One seed each:

| 0.1B, 111 tokens per parameter, seed 0 | ExeaLM | Attention in its place | Qwen3.5-style |
|---|---|---|---|
| Windows of 512 read alone, 18 sets | 0.9599 | **0.9580** | 0.9629 |
| 4,096-token documents read as a stream, windows 1-7 | 0.9020 | **0.8982** | 0.9438 |
| The same documents, every window alone | 0.9925 | **0.9907** | 0.9962 |

- Trained as long per parameter as the 9B would be, the control is ahead of ExeaLM on all three readings: on 17 of
  18 sets read alone (by 0.0019 on the mean) and on all 18 read as a stream (by 0.0017 to 0.0070, 0.0038 on the mean).
  At 4.1 tokens per parameter ExeaLM was ahead by about 0.1% (section 19).
- What this control measures: the TONN layer as a plain text layer. The study's models train without the memory
  circuits (library search, board, weight edits), which are TONN circuits; an attention layer cannot hold them, so
  the control has no counterpart to them and this test says nothing about them.
- Both stay well ahead of the Qwen3.5-style model on long documents (0.898 and 0.902 against 0.944). That lead comes
  from the four attention changes and the stream training, which the control shares.
- One seed each, and ExeaLM's seed 1 with the mixed stream phase (0.9559 alone, 0.9019 streamed) shows the stream
  recipe moves the numbers by as much as the gap. The 0.5B three-way run at 20 tokens per parameter (Saturday
  morning) and the 0.25B control (3 seeds, being scored) add two more readings. The 9B keeps its TONN layer, for its
  memory circuits (`docs/decisions.md`, 27 November).

## 25. Benchmarks with the library at 0.1B, closed and open book (jobs 56094538, 56095280; `openbook/`)

The lm-eval harness, zero-shot, on four 0.1B models (seed 0): the curve's ExeaLM and Qwen3.5-style models (section 9)
and the same two after RAG post-training (section 11). Closed book is the question alone. Open book places the top
passage of each library tier before the question (384 tokens each: the written tier, `data/library/v1/bm25`, and the
public human tier, `bm25_pool_p100000`), read as a stream of 512-token windows as in section 10. The search leaves out
the 10 written entries that share text with a benchmark question (`--rag_exclude`). Both models search the same
library with the same query. Accuracy, normalized where the task has it:

| 0.1B, seed 0 | SciQ | ARC-Easy | ARC-Challenge | MMLU | HellaSwag | Mean without MMLU |
|---|---|---|---|---|---|---|
| ExeaLM, closed | 0.591 | 0.330 | 0.205 | 0.232 | 0.278 | 0.351 |
| ExeaLM, open | 0.592 | 0.337 | 0.206 | 0.231 | 0.281 | 0.354 (+0.003) |
| Qwen3.5-style, closed | 0.547 | 0.341 | 0.226 | 0.231 | 0.275 | 0.347 |
| Qwen3.5-style, open | 0.528 | 0.340 | 0.228 | 0.234 | 0.274 | 0.343 (-0.005) |
| ExeaLM with RAG post-training, closed | 0.697 | 0.349 | 0.212 | 0.231 | 0.279 | 0.384 |
| ExeaLM with RAG post-training, open | **0.700** | **0.361** | **0.229** | 0.231 | **0.281** | **0.393** (+0.008) |
| Qwen3.5-style with RAG post-training, closed | 0.654 | 0.357 | 0.205 | 0.231 | 0.274 | 0.372 |
| Qwen3.5-style with RAG post-training, open | 0.630 | 0.358 | 0.192 | 0.231 | 0.276 | 0.364 (-0.008) |

- Given the library, ExeaLM gains on 4 of the 5 tasks, more after RAG post-training (+0.012 on ARC-Easy, +0.017 on
  ARC-Challenge). The Qwen3.5-style model loses with it, most on SciQ (-0.019, and -0.024 after RAG post-training).
  One seed, at 0.1B: ARC-Challenge has 1,172 questions, so one standard error on an accuracy is about 0.012, and no
  single gain here is beyond two standard errors. It is a lead, consistent with section 11's held-out questions.
- MMLU stays at chance (0.23 for every model, 4 choices), open or closed. A 0.1B model cannot use the passages for it.
- The largest change is closed-book SciQ after RAG post-training: +0.106 for ExeaLM and +0.107 for the Qwen3.5-style
  model, with no library at test time. It comes from post-training on the library's questions and answers. Their overlap
  with the benchmarks has not been checked yet (only the search's has), so we do not claim it.
- The test that counts is the same reading at 0.5B and 3B after post-training on library v2 (section 28).

## 26. Long-context tasks as exact match (job 56105350, `longctx_all.json`, `longctx_all.npz`)

`experiments/longctx_tasks.py`: does the lead on long documents in bits per byte become a lead on tasks? Every finished
curve model reads the first 4,096 tokens of held-out documents (64 a set) as a stream of eight 512-token windows, and
again window by window alone. Under teacher forcing a span is an exact match when the top token is right at every
position, which is what greedy decoding would write. Three tasks:

- **Recall** (all 9 code and prose sets, 11,614 targets): a 6-token run whose first 2 tokens are the cue and last 4
  the target, last seen before the previous window, so neither the window nor the carried keys and values hold it.
- **Code next line** (4 code sets, 12,092 targets): lines in window 2 or later that use an identifier last seen before
  the previous window (RepoBench's next-line task, with the far context in the same file).
- **Pass key** (64 trials at each depth): "The pass key is 48213. Remember it." placed in held-out Wikipedia text,
  then "What is the pass key? The pass key is" in the last window.

Exact-match rates, mean over seeds, read as a stream:

| | Recall | Code next line | Pass key, same window | Pass key, one window back |
|---|---|---|---|---|
| **0.1B, 111 tokens per parameter** (2 seeds; control 1 seed) | | | | |
| ExeaLM | 0.268 | 0.042 | **0.648** | **0.078** |
| Attention in place of the TONN layer (seed 0) | **0.270** | **0.043** | 0.594 | 0.000 |
| Qwen3.5-style | 0.235 | 0.038 | 0.047 | 0.000 |
| **0.25B** (3 seeds; plain Llama 1 seed) | | | | |
| ExeaLM | 0.241 | 0.035 | **0.766** | **0.281** |
| Attention in place of the TONN layer | **0.243** | 0.035 | 0.635 | 0.094 |
| Qwen3.5-style | 0.215 | 0.032 | 0.016 | 0.000 |
| Plain Llama | 0.134 | 0.019 | 0.000 | 0.000 |
| **0.5B** (2 seeds) | | | | |
| ExeaLM | **0.282** | **0.045** | **0.859** | **0.266** |
| Qwen3.5-style | 0.252 | 0.042 | 0.188 | 0.000 |
| Plain Llama | 0.186 | 0.027 | 0.000 | 0.000 |

Paired tests (McNemar, every target scored by both models, seeds pooled):

- **Against the Qwen3.5-style model, ExeaLM is ahead on every task at every size.** Recall: 13.9%, 11.9% and 11.7%
  more targets at 0.1B, 0.25B and 0.5B (p below 1e-40 at each size). Code next line: 10.2%, 8.5% and 6.5% more (p =
  2e-5, 3e-5 and 0.002). Pass key in the same window: 0.65 against 0.05, 0.77 against 0.02, 0.86 against 0.19 (p below
  1e-16). Read without a stream, the pass key still favors ExeaLM: 0.69 against 0.30, 0.68 against 0.07, 0.80 against
  0.35 (p below 1e-9).
- **The recall lead does not shrink with size** (14%, 12%, 12%), unlike the lead on windows alone in bits per byte
  (sections 9, 13, 20).
- **The TONN layer against attention in its place.** Recall and code next line are even (within 1.3%, p = 0.19 and
  0.77 at 0.1B; 0.15 and 1.0 at 0.25B). The pass key is not: ExeaLM finds the key one window back 0.281 of the time
  against 0.094 at 0.25B (3 seeds, 38 trials only ExeaLM gets against 2, p = 3e-8), and 0.109 against 0 at 0.1B
  (seed 0, p = 0.02). In the same window, read as a stream, 0.766 against 0.635 (p = 6e-4) and 0.875 against 0.594
  (p = 3e-4). Read window by window alone, the gap is small and not significant (0.677 against 0.609, p = 0.10): what
  the TONN layer adds is carried across windows, the job it was built for.
- No model finds the pass key two or more windows back (0 of 64 at every depth, every model). Exact retrieval from far
  back is not solved at these sizes.
- Read with care: the Qwen3.5-style model and the plain Llama never train on streams (docs/decisions.md, 25
  November), so they gain little or lose from the carried state; the plain Llama does worse streamed than alone. The
  attention-only control trains on streams like ExeaLM. Code exact-match rates are low at these sizes (3% to 5%).

**On 8,192-token documents** (job 56105899, `longctx16_all.json`; 16 windows, 48 documents a set, 32 pass-key trials
at each depth): the same picture with three times the targets. Against the Qwen3.5-style model ExeaLM recalls 11.0%,
13.9% and 10.6% more at 0.1B (111 tokens per parameter, seed 0), 0.25B (3 seeds) and 0.5B (2 seeds), p below 1e-50 at
each size; it completes 8.5%, 7.5% and 2.8% more code lines (p = 6e-6, 6e-8, 0.03); it finds the pass key in the window
it reads 0.69, 0.54 and 0.75 of the time against 0.03, 0.03 and 0.08, and one window back 0.09, 0.25 and 0.28 against
0. Against attention in place of the TONN layer, recall and code are even again, and the pass key one window back is
0.250 against 0.052 at 0.25B. Nothing finds it two or more windows back.

**The 3B pair in mid-training** (job 56105900, `longctx_3b_mid.json`): the frozen checkpoints of step about 16,000 of
45,688 (`runs/_mid`), before ExeaLM's stream phase (from step 36,550), so neither model has trained on streams yet.
Read as a stream: recall 0.281 for ExeaLM against 0.286 for the Qwen3.5-style model, code next line 0.046 against
0.048, pass key in the same window 0.48 against 0.17 (0.83 against 0.50 read alone), one window back 0 for both. At 3B,
before the stream phase, ExeaLM keeps its lead on exact retrieval but not on recall and code: at the smaller sizes those
leads came with the stream phase, which the 3B ExeaLM has not reached. The finished pair (29 November) settles it.

## 27. The library read inside the TONN layer, with a search that works (Mac Studio, 0.1B; `results/rgtest/`)

`experiments/post/rg_lexical_test.sh`: section 7's RG circuit found its entry for 0.1% of questions with its own
learned search. Here it takes its candidates from BM25 over the chunk just read (`--datastore_lexical`,
`exealm/memory/lexical.py`) and still scores and reads them itself. Three post-training runs of 600 steps (32,768
tokens a step, library v1's training items) from the seed-2 0.1B curve model, one seed, on the Mac Studio (MPS):
the RG circuit grafted into the TONN layer with the BM25 candidates; ordinary RAG (half the items with the BM25 entry
pasted before them); and the items alone. Bits per byte on the held-out topics:

| Run | Questions: nothing | with its library | Tasks: nothing | with its library |
|---|---|---|---|---|
| RG circuit, BM25 candidates (entries never in the context) | 1.725 | 1.725 | 0.821 | 0.820 |
| Ordinary RAG (the BM25 entry pasted) | 1.656 | **0.604** | 0.800 | **0.642** |
| Items alone (the BM25 entry pasted only at test time) | 1.726 | 0.750 | 0.821 | 0.675 |

- The search now works: the RG circuit's top candidate holds a chunk of the right entry for 89% of questions and 76%
  of tasks (0.1% and 7.8% with its learned search, section 7).
- The read does not: with the right chunks in hand, the circuit changes the held-out score by less than 0.001. Six
  hundred steps did not teach its one attention read, inside one slot of one layer, to use what it finds.
- The library reaches ExeaLM when the entry is in its context or in its stream (section 11, and the open-book
  benchmarks read passages as earlier windows). That path works, and it is the one the 9B ships with.

**The entry one or two windows before the question** (`experiments/library/stream_rag.py`, Mac Studio,
`results/streamrag/quick_100m_111x.json`): the 0.1B models trained to 111 tokens per parameter, no library
post-training, 1,195 held-out items of library v1, the BM25 entry (448 tokens) in the question's window, in the window
before it, or two windows before with a window of held-out Wikipedia between. Bits per byte on held-out questions:

| Model (seed 0) | Nothing | Entry in the window | One window back | Two windows back |
|---|---|---|---|---|
| ExeaLM | 1.438 | 0.675 | 0.742 | 1.547 |
| Attention in place of the TONN layer | 1.458 | **0.670** | **0.731** | 1.521 |
| Qwen3.5-style | 1.472 | 0.764 | 0.768 | 1.528 |

One window back every model keeps about 90% of what the entry gives in the window (the Qwen3.5-style model all of
its smaller gain). Two windows back none keeps anything: every model scores worse than with nothing. Retrieved
passages must sit in the question's window or the one before, which is how the open-book benchmarks and the RAG
post-training place them. One seed, 0.1B.

## 28. Library v2 (DeepSeek-V4-Flash) at 0.5B, and against Qwen3.5-9B (jobs 56105274-6, 56105382, 56106520-42)

`experiments/post/rag_post.sh` with library v2 (`LIB=data/library_v2/v2`, the top human-tier passage after the entry,
streams for both models: `--stream 4 --stream_from 0 --stream_mix 0.5 --batch 8 --accum 4`), 3,000 steps from the
0.5B curve models (seed 0); `score.py --limit 4000` (the first 4,000 held-out questions and tasks). The released
Qwen3.5-9B-Base scored on the same items, text and bytes (`experiments/external/build_texts.py --library
data/library_v2/v2 --limit 4000`, `score_hf.py`, `external_qwen35_9b_base_v2.json`). Bits per byte on the targets:

| Model | Questions: nothing | BM25 entry | its own entry | Tasks: nothing | BM25 entry | its own entry |
|---|---|---|---|---|---|---|
| ExeaLM 0.5B, RAG post-training | 1.044 | 0.282 | 0.181 | 0.751 | 0.592 | 0.540 |
| Qwen3.5-style 0.5B, RAG post-training | 1.028 | 0.320 | 0.225 | 0.762 | 0.621 | 0.574 |
| ExeaLM 3B (step 16,265 of 45,688, 4.3B tokens), RAG post-training (4 GPUs, `--zero 1`, lr 1e-4) | **0.910** | **0.239** | **0.147** | **0.666** | **0.523** | **0.472** |
| Qwen3.5-style 3B (step 15,717, 4.1B tokens, frozen at the same moment), the same RAG post-training | 0.916 | 0.258 | 0.166 | 0.682 | 0.546 | 0.498 |
| Qwen3.5-9B-Base (released, no post-training) | 0.811 | 0.220 | 0.129 | 0.545 | 0.383 | 0.309 |
| Qwen3.5-9B-Base, shown 3 worked examples of the format | 0.700 | **0.171** | **0.082** | **0.536** | **0.350** | **0.272** |

The last row (job 56108238, `score_hf.py --shots 3`, `external_qwen35_9b_base_v2_3shot.json`) puts three training
items of the same set before each held-out item, each in the same condition with its own entry, so the 9B sees the
format our post-trained models learned. It is the fair comparison, and it replaces the row above it in every claim
(docs/decisions.md, 27 November, 10:30 p.m.: better tests of the library's caveats).

- With the library, ExeaLM's bits per byte on held-out questions fall 73% (1.044 to 0.282) and it is 0.038 (12%)
  ahead of the Qwen3.5-style model given the same library, search and post-training. One seed.
- The 0.5B ExeaLM with its library scores 60% below Qwen3.5-9B without one, shown the format (0.282 against 0.700;
  65% against the 9B without examples), with 18 times fewer parameters and about the same compute per answer (it
  reads the entry, 510 tokens on average; the 9B reads only the question and answer). On tasks the 9B without a
  library is ahead (0.536 against 0.592).
- Given the same library and the format, Qwen3.5-9B is ahead: 0.171 against 0.282. Without the examples it read 0.220,
  and we first reported its lead closing to within 9% at 3B (below); with them its score is 0.61 of ExeaLM's at 0.5B.
- **3B** (job 56106685; the mid-run 3B ExeaLM checkpoint frozen at step 16,265, 4.3B tokens of pretraining,
  then the same 3,000 steps of library post-training): with the library its
  bits per byte on held-out questions are 0.239, 66% below Qwen3.5-9B without one (0.700, shown the format), and on
  tasks 0.523, below the 9B without a library (0.536). Given the same library and the format, the 9B is ahead, 0.171
  against 0.239: its score is 0.61 of ExeaLM's at 0.5B and 0.72 at 3B (0.78 and 0.92 against the 9B without
  examples, the figures first reported). The gap closes with size, but at 3B a third of the way through pretraining
  the 9B with the library is still 28% lower. ExeaLM had 3,000 steps of post-training on the library's training
  topics in this format; Qwen3.5-9B-Base had none, only the three examples.
- **The Qwen3.5-style 3B with the same library** (jobs 56105444 and 56108615, scored by 56109126,
  `library_rag_3b_v2_qwen.jsonl`): its checkpoint was frozen at the same moment of pretraining as ExeaLM's
  (`runs/_mid/`, 27 November 15:11). ExeaLM's steps are faster, so it had reached step 16,265 and the Qwen3.5-style
  model 15,717: equal compute, and 3.5% more tokens for ExeaLM. On the Qwen3.5-style run's own held-out text, 548
  steps at that point are worth 0.003 bits per byte (0.35%; `qwen_3b_4.1x_s0/log.jsonl`, 0.8075 to 0.8050). With the
  same library, search and post-training, ExeaLM is ahead in every condition: questions with the BM25 entry 0.239
  against 0.258 (7.4% lower), with its own entry 0.147 against 0.166 (11.5%); tasks 0.523 against 0.546 (4.2%) and
  0.472 against 0.498 (5.1%). Without the library the two are close (questions 0.910 against 0.916, tasks 0.666
  against 0.682). At 0.5B ExeaLM's lead with the BM25 entry was 12%; at 3B it is 7%. One seed each. A first scoring
  (job 56105445) read the Qwen3.5-style run's step-2,281 checkpoint after its job hit the time limit and restarted;
  it was not used.
- The questions were written by the model that wrote the entries. Section 30 tests the library on questions written
  by people. Benchmarks with the library are in section 25 (0.1B) and section 29 (0.5B).

## 29. Benchmarks with the library at 0.5B, every question scored (jobs 56105889-90, 56107246-7)

Section 25's reading at 0.5B: the curve models (seed 0) and the same two after RAG post-training on library v2
(section 28), closed book and open book (`experiments/library/openbook.sh`, the written tier v1 and v2 searched as one
plus the human tier; the 278 written entries of v1 and v2 that share a 13-token window with a benchmark never given).
The runs were made again with each question's result kept (`SAMPLES=1`, `openbook_samples/`; the accuracies match the
first runs, `openbook/`, to every digit), so every comparison below is paired, question by question
(`experiments/library/openbook_paired.py`, `openbook_paired_500m.json`; exact McNemar tests). Accuracy, normalized;
"pooled" is the share of the 4,548 SciQ and ARC questions right:

| 0.5B, seed 0 | SciQ | ARC-Easy | ARC-Challenge | Pooled | MMLU |
|---|---|---|---|---|---|
| ExeaLM, closed | 0.685 | 0.396 | 0.233 | 0.418 | 0.249 |
| ExeaLM, open | 0.691 | 0.409 | 0.234 | 0.426 | 0.241 |
| Qwen3.5-style, closed | 0.677 | 0.409 | 0.233 | 0.423 | |
| Qwen3.5-style, open | 0.658 | 0.410 | 0.232 | 0.419 | |
| ExeaLM with library post-training, closed | 0.818 | 0.455 | 0.264 | 0.486 | 0.250 |
| ExeaLM with library post-training, open | **0.838** | **0.464** | **0.265** | **0.495** | 0.248 |
| Qwen3.5-style with library post-training, closed | 0.809 | 0.454 | 0.253 | 0.480 | 0.240 |
| Qwen3.5-style with library post-training, open | 0.825 | 0.460 | 0.251 | 0.486 | |

- **Library post-training raises closed-book accuracy.** ExeaLM gets 575 questions its pretrained self missed and
  loses 266 (pooled 0.418 to 0.486, p = 6e-27): SciQ 0.685 to 0.818 (p = 5e-23), ARC-Easy 0.396 to 0.455 (p = 3e-10),
  ARC-Challenge 0.233 to 0.264 (p = 0.005). The Qwen3.5-style model gains about as much (0.423 to 0.480, p = 2e-21).
  The post-training cost 1.4 H100-hours for ExeaLM (3,000 steps, 197M tokens, half of them the pretraining mix).
- **It is not overlap.** `experiments/library/bench_questions.py` checks every 13-token window of every SciQ and ARC
  question, choice, answer and support passage against all of the post-training items with their entries and
  passages (`data/library_v2/v2/rag2/train`, 1.24B tokens): 9 of 4,548 questions share one
  (`bench_questions_v2.json`; SciQ 7, six of them only in the support passage; ARC-Easy 2, in an answer choice;
  ARC-Challenge 0). Without them the gain is the same (+0.068, p = 1e-26). The pretraining half of the mix is the data
  the pretrained models already saw.
- **Open book after post-training.** ExeaLM gains 0.0095 pooled (221 questions against 178, p = 0.035), most on SciQ
  (0.818 to 0.838, p = 0.014). The Qwen3.5-style model gains 0.0057 (p = 0.19; SciQ 0.809 to 0.825, p = 0.026). The
  difference between the two gains is not significant (0.004, p = 0.51).
- **Open book without post-training.** ExeaLM gains 0.0086 (p = 0.06); the Qwen3.5-style model loses 0.004, and 0.019
  on SciQ (p = 0.04), as at 0.1B (section 25). ExeaLM's gain is larger by 0.0125 (per-question difference of the two
  gains, p = 0.03). The passages come as earlier windows of a stream, and the pretrained Qwen3.5-style model never
  trained on streams (docs/decisions.md, 25 November), so this measures stream training as much as the architecture.
- **Head to head**, the two architectures are even closed book (pretrained: 0.418 against 0.423, p = 0.35; after
  post-training 0.486 against 0.480, p = 0.39). With the library after post-training ExeaLM is ahead by 0.009 (0.495
  against 0.486, p = 0.13), not significant. The benchmark gain at 0.5B comes from the library, which both models read.
- MMLU stays near chance (0.24 to 0.25, 4 choices) for every model, open or closed.
- One seed, at 0.5B trained to 4.1 tokens per parameter (2.1B tokens).

**Released models on the same questions** (job 56107699, `experiments/external/public_bench.sb`: lm-eval 0.4.13
zero-shot, the same version and tasks, every question kept; `public_bench_<model>.json`,
`openbook_samples/public_<model>_closed.jsonl`). Closed book, accuracy normalized:

| Model | Parameters | Training tokens | SciQ | ARC-Easy | ARC-Challenge | Pooled | MMLU |
|---|---|---|---|---|---|---|---|
| ExeaLM 0.5B, pretrained | 508M | 2.1B | 0.685 | 0.396 | 0.233 | 0.418 | 0.249 |
| ExeaLM 0.5B, library post-training, open book | 508M | 2.3B | 0.838 | 0.464 | 0.265 | 0.495 | 0.248 |
| Pythia-410M | 405M | 300B | 0.707 | 0.455 | 0.240 | 0.455 | 0.233 |
| SmolLM2-360M | 362M | 4T | 0.865 | 0.682 | 0.385 | 0.646 | 0.254 |
| Qwen2.5-0.5B | 494M | 18T | 0.908 | 0.584 | 0.323 | 0.588 | 0.472 |
| Qwen3.5-9B-Base | 9B | | 0.954 | 0.782 | 0.569 | 0.765 | 0.774 |

- With its library post-training and library, the 0.5B ExeaLM is ahead of Pythia-410M, trained on 130 times as many
  tokens: 601 questions only ExeaLM gets against 418 (0.495 against 0.455, p = 1e-8), and ahead closed book too (0.486,
  p = 8e-6). Most of it is SciQ (0.838 against 0.707); on ARC-Easy and ARC-Challenge the two are close (0.464 against
  0.455, 0.265 against 0.240).
- It is well behind the small models trained on 4T and 18T tokens of curated data (by 0.15 and 0.09 pooled, p below
  1e-38), and far behind Qwen3.5-9B-Base (0.765). These are the bars for the 9B, which is to train on 1T tokens.
- Compute: the 0.5B ExeaLM's pretraining took about 13 H100-hours (job records) and its library post-training 1.4.
  Writing library v2's entries took 38 H100-hours (job 56091937, 4 GPUs for 9.4 hours), once, for every model that
  reads it; the entries carry knowledge from DeepSeek-V4-Flash, whose own training cost is not ours and not counted.
  By the usual 6 x parameters x tokens, Pythia-410M's pretraining is about 7e20 operations and the 0.5B ExeaLM's
  about 7e18, a hundredth.

**Released checkpoints at matched training tokens** (job 56108256, `experiments/external/public_ckpts.sb`, one lm-eval
process, `public_bench_<checkpoint>.json`, `openbook_paired_matched_tokens.json`). Pythia-410M's checkpoints every
2.1B tokens are public, and OLMo-2-0425-1B's (1.5B parameters, a 2025 data recipe) every 2.1B of its first stage.
Pooled accuracy on the 4,548 SciQ and ARC questions:

| Training tokens | Pythia-410M | OLMo-2-1B | Ours (0.5B) |
|---|---|---|---|
| 1B | | 0.247 | |
| 2.1B | 0.299 | | ExeaLM 0.418, Qwen3.5-style 0.423 |
| 2.3B (with library post-training, open book) | | | ExeaLM **0.495** |
| 4.2B | 0.345 | | |
| 8.4B | 0.405 | | |
| 16.8B | 0.410 | | |
| 21B | | 0.493 | |
| 33.6B | 0.430 | | |
| 42B | | 0.528 | |
| 67B | 0.449 | | |
| 105B | | 0.564 | |
| 134B | 0.452 | | |
| 210B | | 0.596 | |
| 300B (released) | 0.455 | | |
| 4T (released) | | 0.703 | |

- At the same 2.1B tokens our 0.5B models are 12 points ahead of Pythia-410M (ExeaLM 801 questions only it gets
  against 264, p = 2e-63). ExeaLM is even with Pythia at 16.8B tokens (p = 0.19) and behind it at 33.6B (0.430,
  p = 0.04): our recipe reaches that score on about 8 times fewer tokens. This is our data and schedule, not
  ExeaLM's architecture (the Qwen3.5-style model does as well), and Pythia's checkpoints before 300B have not had their
  learning rate decayed, as ours have, which flatters ours.
- With its library post-training and library, the 0.5B ExeaLM (2.3B tokens) is even with OLMo-2-1B, three times its
  parameters and a modern recipe, after 21B tokens (0.495 against 0.493, p = 0.83), and behind it after 42B (0.528,
  p = 4e-6). OLMo-2-1B as released, after 4T tokens, scores 0.703.

## 30. Research and code questions written by people, with and without the library (jobs 56108250-4, 56108301-4)

Section 28's questions were written by the model that wrote the library's entries. These were not
(`experiments/external/indep_build.py`): QASPER test (1,372 questions NLP researchers asked about a paper, answered from
it by others; the first answerable annotation), PubMedQA expert-labelled (1,000; yes, no or maybe with the abstract's
conclusion), BigCodeBench v0.1.4 (1,140 functions from signature and docstring) and DS-1000 (1,000 data-science
problems). Bits per byte on the reference answer, every model on the same text and bytes; Qwen3.5-9B-Base through
`score_hf.py`. Conditions:

- **none**: the question alone.
- **library**: the top passage of each library tier for the question, 384 tokens each, searched as the open-book
  benchmarks search (section 29). A passage that shares a 13-token window with the reference answer is never given.
- **two-step** (QASPER, `qasper_lib2.py`): the paper found by its title in the human tier, then the passage of that
  document a keyword search ranks first for the question (at most 700 tokens).
- **paper in hand** (QASPER, `qasper_paper.py`): the paper given, as QASPER's own setting does, and the three
  paragraphs a keyword search inside it ranks first for the question, best last (at most 2,500 characters).
- **evidence**: the annotator's evidence paragraphs (QASPER) or the abstract without its conclusion (PubMedQA's own
  setting). An upper bound for a search.

| Bits per byte (lower is better) | 0.5B ExeaLM, pretrained | 0.5B Qwen3.5-style, pretrained | 0.5B ExeaLM, library post-training | 0.5B Qwen3.5-style, library post-training | 3B ExeaLM (step 16,265), library post-training | 3B Qwen3.5-style (step 15,717), library post-training | Qwen3.5-9B-Base |
|---|---|---|---|---|---|---|---|
| QASPER, none | 1.258 | 1.264 | 1.295 | 1.313 | 1.211 | 1.231 | **0.945** |
| QASPER, library | 1.228 | 1.243 | 1.283 | 1.307 | 1.176 | 1.210 | **0.928** |
| QASPER, two-step | | | 1.141 | 1.160 | 1.063 | 1.085 | **0.845** |
| QASPER, paper in hand | | | 0.978 | 1.011 | 0.904 | 0.937 | **0.738** |
| QASPER, evidence (1,241 with evidence) | 0.475 | 0.512 | 0.493 | 0.525 | 0.454 | 0.472 | **0.323** |
| PubMedQA, none | 0.832 | 0.834 | 0.912 | 0.922 | 0.871 | 0.857 | **0.617** |
| PubMedQA, library | 0.830 | 0.836 | 0.899 | 0.905 | 0.826 | 0.842 | **0.616** |
| PubMedQA, abstract | 0.672 | 0.691 | 0.708 | 0.714 | 0.658 | 0.662 | **0.477** |
| BigCodeBench, none | 0.321 | 0.346 | 0.312 | 0.336 | 0.257 | 0.274 | **0.142** |
| BigCodeBench, library | 0.327 | 0.354 | 0.320 | 0.351 | 0.267 | 0.291 | **0.146** |
| DS-1000, none | 0.598 | 0.623 | 0.615 | 0.636 | 0.517 | 0.542 | **0.347** |
| DS-1000, library | 0.594 | 0.625 | 0.613 | 0.643 | 0.521 | 0.549 | **0.347** |

(`indep_tests.json`: every cell, and paired comparisons with 95% bootstrap intervals; `indep_tests_rows.jsonl`: every
item's bits, without the benchmarks' text; `qasper_search_check.json`.)

- **Qwen3.5-9B is well ahead on equal terms.** On every set and condition our 3B checkpoint's bits per byte are 1.2
  to 1.8 times the 9B's. These questions test what a model knows and how well it writes code, and a released 9B has
  trained far longer than a 3B a third of the way through 12B tokens.
- **With the paper in hand, the 3B ExeaLM beats Qwen3.5-9B without it**: 0.904 against 0.945 on QASPER (ratio 0.957,
  95% interval 0.928 to 0.985). Given the evidence paragraphs, 0.454 against 0.945. Given the same paragraphs, the 9B
  is ahead (0.738).
- **ExeaLM beats the Qwen3.5-style model on every set**, same data, same training, at 0.5B: BigCodeBench 7% to 9%
  lower (958 of 1,140 functions, after library post-training), DS-1000 3% to 5% (734 of 1,000), QASPER 1% to 3% (936
  of 1,372 with the paper in hand), PubMedQA about 1% (545 of 1,000). No 95% interval includes equality.
- **At 3B the lead holds** (job 56109126; the two library post-trained 3B models of section 28, frozen at the same
  moment of pretraining, equal compute). ExeaLM is lower on 11 of the 12 rows: BigCodeBench 6.5% without the library
  and 8.5% with it (ratios 0.935 and 0.915; 934 and 943 of 1,140 functions), DS-1000 4.5% and 5.1% (731 and 712 of
  1,000), QASPER 1.7% with nothing, 2.8% with the library, 2.0% two-step, 3.5% with the paper in hand (896 of 1,372)
  and 3.8% with the evidence. On PubMedQA it is ahead with the library (1.9%) and the abstract (0.6%), and behind with
  nothing (0.871 against 0.857, ratio 1.017, 95% interval 1.014 to 1.020). Every other interval excludes equality
  (`indep_tests.json`).
- **With the keyword search's paragraphs, only ExeaLM's 3B beats Qwen3.5-9B without the paper.** The Qwen3.5-style 3B
  reads 0.937 against the 9B's 0.945 (ratio 0.992, 95% interval 0.961 to 1.021: even); ExeaLM's 3B reads 0.904
  (0.957, 0.928 to 0.985). With a better search inside the paper (section 31) both 3B models beat it.
- **The one-step library search barely helps on these questions** (QASPER 1.211 to 1.176 at 3B; code not at all, for
  any model). It was built for the library's own questions, where it puts the right entry first for 70% of them. For
  QASPER it puts a passage of the asked-about paper first for 31% of questions; searching the title alone, 49% (77% in
  the top 100, so most of the papers are in the human tier). The two-step search finds the paper's passage for 53% and
  cuts the 3B's bits per byte by 12% (1.211 to 1.063) and the 9B's by 11% (0.945 to 0.845); title search of the
  first 300 questions in `qasper_search_check.json`. Search, not reading, is
  the weak link: given the evidence, the 0.5B's bits per byte fall 62% on the same 1,241 questions (1.288 to 0.493),
  as much as the 3B's (62%) and nearly the 9B's (66%).
- **Library post-training made the 0.5B models worse on these questions** (QASPER library 1.228 to 1.283, PubMedQA 0.830
  to 0.899, DS-1000 0.594 to 0.613; BigCodeBench 0.327 to 0.320 better), while it helps on the library's own questions
  (section 28) and on SciQ and ARC (section 29). Three thousand steps on one writer's question format move the model
  toward that format. Post-training for the 9B needs questions and answers from many sources.
- One seed per model; the 3B models start from checkpoints frozen a third of the way through pretraining (steps
  16,265 and 15,717 of 45,688); the 0.5B pretrained models had no library post-training,
  so their "library" rows read passages they were never trained to read.

## 31. A better search inside the paper (Mac Studio, `results/studio/`; jobs 56109412, 56109423)

Section 30 found search to be the weak link. `experiments/external/qasper_select.py` (Mac Studio, MPS) measures how
often a method's picks hold one of the annotators' evidence paragraphs, on the 1,240 QASPER test questions whose
evidence is among the paper's paragraphs (median 44 a paper). "Kept" is the text the models read: the top 3
paragraphs, at most 2,500 characters, best last, as `qasper_paper.py` gives them.

| How the paragraphs are picked (`qasper_select.json`, `qasper_select2.json`) | Evidence first | In the top 3 | Kept |
|---|---|---|---|
| Keyword search, BM25 (section 30's "paper in hand") | 0.151 | 0.360 | 0.355 |
| E5-large-v2 (335M parameters) | 0.319 | 0.549 | 0.541 |
| Snowflake Arctic-embed-L v2.0 (568M) | 0.323 | 0.549 | 0.546 |
| BGE-M3 (568M) | 0.302 | 0.536 | 0.535 |
| BGE-base-en-v1.5 (110M) | 0.289 | 0.520 | 0.519 |
| BGE-large-en-v1.5 (335M) | 0.281 | 0.490 | 0.487 |
| mxbai-embed-large-v1 (335M) | 0.248 | 0.447 | 0.444 |
| BM25 fused with one embedding model (reciprocal ranks) | 0.240 to 0.267 | 0.455 to 0.510 | 0.452 to 0.498 |
| Our 0.5B ExeaLM reranking the top 20 by the bits of the question after each paragraph | 0.184 | 0.424 | 0.422 |
| All five embedding models fused | 0.321 | 0.564 | **0.556** |

Released embedding models find the evidence half again as often as the keyword search. Adding BM25 to them makes it
worse, and our 0.5B is too small to rerank well. Every model was then scored with E5's picks and with the five-model
fusion's, on the same items, text and bytes as section 30 (`indep_tests.json`, sets `qasper_e5` and `qasper_fuse`):

| QASPER, bits per byte on the answer (lower is better) | Keyword search (section 30) | E5-large-v2 | Five fused |
|---|---|---|---|
| ExeaLM 0.5B, library post-training | 0.978 | 0.854 | 0.838 |
| Qwen3.5-style 0.5B, library post-training | 1.011 | 0.890 | 0.875 |
| ExeaLM 3B (step 16,265), library post-training | 0.904 | **0.791** | **0.776** |
| Qwen3.5-style 3B (step 15,717), library post-training | 0.937 | 0.818 | 0.804 |
| Qwen3.5-9B-Base, the same paragraphs | 0.738 | 0.640 | 0.622 |
| Qwen3.5-9B-Base, no paper | 0.945 | 0.945 | 0.945 |

- **The 3B ExeaLM with the paper in hand is now 16% below Qwen3.5-9B without it** (0.791 against 0.945, ratio 0.838,
  95% interval 0.805 to 0.869; better on 696 of 1,372 questions), from 4% with the keyword search. The 0.5B ExeaLM,
  18 times smaller, now beats it too (0.854, ratio 0.904, 0.870 to 0.938).
- The better search helps every model about equally: 12% to 13% lower bits per byte for ours, 13% for the 9B. Given
  the same paragraphs the 9B stays ahead (0.640 against 0.791, ratio 1.24). So the Qwen3.5-style models also beat the
  9B without the paper with these picks (3B 0.818, ratio 0.866).
- ExeaLM stays ahead of the Qwen3.5-style model given the same paragraphs: 3.3% lower at 3B (877 of 1,372, ratio
  0.967, 0.962 to 0.973) and 4.0% at 0.5B (955 of 1,372).
- Search still leaves most of the gap. With the evidence paragraphs the 3B reads 0.454, so E5's picks close a quarter
  of the distance from the keyword search's 0.904.
- Cost: E5-large-v2 reads each paragraph of a paper once (about 44 of them), about the compute the 3B spends reading
  its three, and a paper is embedded once for all its questions. The fusion runs five models (1.9B parameters) for
  0.015 fewer bits per byte at 3B; E5 alone is the setting we use.
- We have not checked the embedding models' training data for QASPER's test questions. One seed per model; the 3B
  models are the mid-pretraining checkpoints of section 28.

**Through the library, without the paper** (jobs 56110766, 56110801-2, 56110909-11; `qasper_lib2e5_search.json`,
`qasper_lib2te5_search.json`, `indep_tests_lib2.json`). Section 30's two-step search finds the paper by its title in
the human tier, then gives one passage of that document (at most 700 tokens). Two changes, each scored on the same
1,372 questions, text and bytes:

- **The title lookup** (`qasper_lib2.py --title_k 100`): of the title search's top 100 passages, take the one whose
  first line (its document's title) matches the paper's title, at least 0.8 similar, or else the first result, as a
  person scans search results for the title. A match is found for 70.6% of questions.
- **The passage**: E5-large-v2 ranks the found document's passages for the question (`qasper_lib2_rank.py`), in place
  of the keyword search. The title lookup stays a keyword search.

| QASPER through the library, no paper given | Passage from the paper | ExeaLM 0.5B | Qwen3.5-style 0.5B | ExeaLM 3B | Qwen3.5-style 3B | Qwen3.5-9B-Base |
|---|---|---|---|---|---|---|
| Nothing given (section 30) | | 1.295 | 1.313 | 1.211 | 1.231 | **0.945** |
| Title search's first result, keyword passage (section 30) | 0.532 | 1.141 | 1.160 | 1.063 | 1.085 | **0.845** |
| Title search's first result, E5 passage | 0.540 | 1.128 | 1.145 | 1.049 | 1.070 | **0.831** |
| Title matched among the top 100, keyword passage | 0.690 | 1.113 | 1.134 | 1.037 | 1.060 | **0.818** |
| Title matched among the top 100, E5 passage | 0.692 | 1.092 | 1.111 | 1.015 | 1.038 | **0.793** |

- Finding the paper was the weak step: the title match gives a passage from the paper for 69% of questions against
  53%. E5 changes the passage for 70% of questions but rarely whether it is from the paper.
- Together they lower bits per byte by 4.3% for the 0.5B ExeaLM (1.141 to 1.092), 4.5% for the 3B (1.063 to 1.015)
  and 6.2% for the 9B (0.845 to 0.793).
- ExeaLM stays ahead of the Qwen3.5-style model with every search: 2.3% at 3B with the last one (ratio 0.977, 95%
  interval 0.972 to 0.983; better on 816 of 1,372) and 1.7% at 0.5B (0.983, 0.978 to 0.988).
- Through the library alone, the 3B ExeaLM is still behind Qwen3.5-9B given nothing: 1.015 against 0.945 (ratio
  1.074, 1.044 to 1.102), from 1.125 with section 30's search. With the paper in hand it is 16% ahead (above). The
  rest of the gap is the search: 31% of questions still get a passage from another document.

## 32. The 0.5B three-way at 20 tokens per parameter (jobs 56095208, 56095305-6; evaluation 56109237-9)

Three 0.5B models, one seed each, trained 38,173 steps on the same 10.0B tokens (20 per parameter, five times section
20's): ExeaLM, the attention-only control (ExeaLM's attention layers, with attention in place of the TONN layer;
section 19) and the Qwen3.5-style model. All three train at learning rate 0.001 (`lr_choice.json`) with the same
schedule. ExeaLM and the control use the mixed stream phase over the last 20% (section 21); the Qwen3.5-style model
reads windows alone, as published. Parameters are 508.5M, 510.1M and 511.3M, so training FLOPs are equal within 1%.
Bits per byte on the 18 held-out sets (`text_20x.json`, `stream8_20x.json`):

| 0.5B, 20 tokens per parameter, seed 0 | ExeaLM | Attention-only control | Qwen3.5-style |
|---|---|---|---|
| Windows of 512 read alone, 18 sets | 0.8503 | **0.8501** | 0.8533 |
| 4,096-token documents read as a stream, windows 1-7 | **0.7910** | 0.7918 | 0.8168 |
| The same documents, every window alone | 0.8782 | **0.8778** | 0.8818 |

- **ExeaLM is ahead of the Qwen3.5-style model on all 18 sets, both ways**: by 0.0013 to 0.0086 read alone and by
  0.016 to 0.040 read as a stream (3.2% on the mean).
- **The lead narrows a little with five times the training.** At 4.1 tokens per parameter (section 20, 2 seeds) it
  was 0.0054 on windows alone and 0.033 (3.6%) on long documents; here 0.0030 and 0.026 (3.2%). The long pair at 0.1B
  showed the same (section 24).
- **ExeaLM and the control are even on text**: within 0.0034 on every set read alone (ExeaLM ahead on 7, level on 3,
  behind on 8), and ExeaLM 0.0008 lower read as a stream (ahead on 15 of 18 sets).
- **The training-time check disagrees for the Qwen3.5-style model.** On the training log's held-out windows (512
  windows of the training mix), ExeaLM ended 1.8% ahead of it (0.7738 against 0.7881) and level with the control
  (0.7737). The 18-set reading gives 0.35%. The two readings agreed at 4.1 tokens per parameter (0.004 and 0.005).
  We have not found why; the 18-set reading is the study's measure and the one we cite.

Long-context tasks (section 26's tasks; `longctx_20x.json`, `longctx16_20x.json`; McNemar tests in
`longctx_20x_paired.json` and `longctx16_20x_paired.json`, from `experiments/longctx_paired.py`). Exact match, read as
a stream:

| | Recall | Code next line | Pass key, same window | Pass key, one window back |
|---|---|---|---|---|
| **4,096-token documents** (8 windows; 64 pass-key trials a depth) | | | | |
| ExeaLM | **0.322** | 0.056 | 0.906 | **0.422** |
| Attention-only control | **0.322** | **0.057** | **0.953** | 0.203 |
| Qwen3.5-style | 0.292 | 0.053 | 0.688 | 0.000 |
| **8,192-token documents** (16 windows; 32 trials a depth) | | | | |
| ExeaLM | **0.329** | 0.090 | **0.906** | **0.375** |
| Attention-only control | 0.327 | **0.090** | **0.906** | 0.156 |
| Qwen3.5-style | 0.301 | 0.086 | 0.688 | 0.000 |

- Against the Qwen3.5-style model, ExeaLM recalls 10.4% more text last seen more than a window back at 4,096 tokens
  (p = 4e-23) and 9.3% more at 8,192 (p = 2e-55), and finds the pass key one window back 27 of 64 times against none
  (p = 1.5e-8) and 12 of 32 against none (p = 5e-4). Code next line: 4% more (p = 0.18 and 0.005).
- Against the control, recall and code next line are even (p = 0.95 and 0.50 at 4,096 tokens). The pass key one window
  back is not: 0.422 against 0.203 (17 trials only ExeaLM gets, 3 only the control, p = 0.003), and 0.375 against
  0.156 at 8,192 tokens (8 against 1, p = 0.04). It is the pattern of 0.25B (section 26): the TONN layer carries exact
  facts across windows.
- No model finds the pass key two or more windows back.

Questions written by people (section 30's sets and conditions; these models had no library post-training;
`indep_tests_20x.json`, every item in `indep_tests_20x_rows.jsonl` without the benchmarks' text):

| Bits per byte (lower is better) | ExeaLM | Attention-only control | Qwen3.5-style |
|---|---|---|---|
| QASPER, question alone | 1.174 | 1.169 | **1.169** |
| QASPER, library | **1.142** | 1.143 | 1.152 |
| QASPER, evidence (1,241 with evidence) | **0.450** | 0.456 | 0.466 |
| PubMedQA, question alone | **0.770** | 0.770 | 0.775 |
| PubMedQA, library | **0.779** | 0.781 | 0.787 |
| PubMedQA, abstract | **0.626** | 0.634 | 0.642 |
| BigCodeBench, alone | 0.266 | **0.265** | 0.278 |
| BigCodeBench, library | 0.274 | **0.273** | 0.288 |
| DS-1000, alone | 0.529 | **0.520** | 0.539 |
| DS-1000, library | 0.530 | **0.519** | 0.544 |

- **Against the Qwen3.5-style model, ExeaLM is ahead on 9 of 10 rows**, most on code: BigCodeBench 4.4% and 4.8%
  (ratios 0.956 and 0.952, intervals 0.952 to 0.960 and 0.948 to 0.956), DS-1000 1.8% and 2.5%; and with the text
  that holds the answer: QASPER evidence 3.4%, PubMedQA abstract 2.4%. It is behind on QASPER's question alone by 0.5%
  (1.0047, 1.0016 to 1.0077).
- **Against the control, ExeaLM reads given text better**: QASPER evidence 1.3% (0.987, 0.981 to 0.993) and PubMedQA
  abstract 1.2% (0.988, 0.985 to 0.990). The control is ahead on code: DS-1000 1.7% and 2.3%, BigCodeBench 0.3% and
  0.5%.
- Five times the training lowers every row. Against the pretrained 0.5B ExeaLM at 2B tokens (section 30):
  BigCodeBench 0.266 against 0.321, DS-1000 0.529 against 0.598, QASPER alone 1.174 against 1.258.

Benchmarks (lm-eval harness, zero-shot; `bench_<model>_500m_20x_s0.json`; accuracy, normalized where the task has it):

| | HellaSwag | ARC-Easy | ARC-Challenge | PIQA | WinoGrande | SciQ | LAMBADA | Mean |
|---|---|---|---|---|---|---|---|---|
| ExeaLM | 0.341 | 0.450 | **0.265** | 0.611 | 0.504 | **0.752** | **0.354** | **0.468** |
| Attention-only control | **0.345** | 0.450 | 0.256 | **0.618** | **0.509** | 0.741 | 0.346 | 0.467 |
| Qwen3.5-style | 0.341 | **0.452** | 0.254 | 0.610 | 0.508 | 0.728 | 0.342 | 0.462 |

The means are within 0.006 on one seed. ExeaLM's gains are on SciQ (0.752 against 0.728) and LAMBADA (0.354 against
0.342), as at 4.1 tokens per parameter. Its mean rose from 0.429 there to 0.468.

- Cost: ExeaLM trained 31.0 hours on 2 H100s, the control 30.2 on 2 and the Qwen3.5-style model 27.0 on 4. At 0.5B our
  Qwen3.5-style build runs its Gated DeltaNet layers in plain PyTorch (the fast kernel is used at 3B), so its speed is
  ours, not the design's; these runs are compared at equal tokens and FLOPs. At 3B, where it has the kernel, ExeaLM
  reads 40,838 tokens a second against 38,943 to 39,338 on 4 GPUs (3.8% faster).
- What this does not show: one seed per model, one size. The memory circuits (library search, board, weight edits)
  are off in pretraining here, as in section 24, so the control has no counterpart for them.

## 33. Where the library's search fails, and one search for every question (jobs 56111719-23, 56111849-51)

Section 31 left the 3B ExeaLM, searching the library without the paper, behind Qwen3.5-9B given nothing (1.015
against 0.945), while with the paper in hand it is 16% ahead. This section finds where the search loses the
difference and tests one search with fixed settings on all four sets of section 30.

**Two failures, measured on QASPER.** With section 31's search (title matched among the top 100, one ~3,000-character
passage picked by E5):

- The paper is missing for 30% of questions. An exact table of every document title in the human tier
  (`qasper_lib2.py --title_table`, 16.7M titles over 36.8M passages) has the paper's title for 69.5% of questions. For
  132 of the 415 papers (418 questions) no title in the tier is close (0.17 to 0.5 similar among the title search's
  top 100): the paper is not in the library, and no ranking can find it.
- When the paper is found, the model gets a chunk, not the right paragraphs. On the 950 questions whose passage was
  from the paper, the 3B scored 0.971 through the library against 0.820 with E5's paragraphs from the paper in hand.
  The library's copies of papers are passages of about 3,000 characters (about 5 paragraphs each); one passage is
  not the three best paragraphs.

An example (QASPER 1910.01108/1, the DistilBERT paper; how long training took, answered in one paragraph of the
paper): section 31's search gave the 3B a passage without that paragraph and it scored 1.435, no better than with
nothing (1.429). The paper-first search below gave it the paragraph and it scored 0.456 (the evidence paragraph
alone: 0.422). Qwen3.5-9B: 1.266 with nothing, 0.256 with the paragraph. Reading was not the problem.

**Paragraphs inside the found paper** (`qasper_lib2_rank.py --unit paragraph`: the found document's passages split at
blank lines, E5 ranks the paragraphs for the question, the top 3 at most 2,500 characters, best last, as with the
paper in hand). Bits per byte on QASPER through the library, no paper given (`indep_tests_lib2p.json`):

| Title lookup, passage pick | Passage from the paper | ExeaLM 0.5B | Qwen3.5-style 0.5B | ExeaLM 3B | Qwen3.5-style 3B | Qwen3.5-9B-Base |
|---|---|---|---|---|---|---|
| Matched among the top 100, E5 passage (section 31) | 0.692 | 1.092 | 1.111 | 1.015 | 1.038 | **0.793** |
| Matched among the top 100, E5 paragraphs | 0.695 | 1.055 | 1.077 | 0.981 | 1.007 | **0.770** |
| Exact title table first, E5 paragraphs | 0.700 | 1.045 | 1.068 | 0.973 | 0.999 | **0.762** |
| Nothing given | | 1.295 | 1.313 | 1.211 | 1.231 | **0.945** |

- **Where the library holds the paper, the 3B ExeaLM beats Qwen3.5-9B given nothing**: on the 961 questions whose
  first paragraph is from the paper, 0.910 against 0.978 (ratio 0.931, 95% interval 0.893 to 0.965; better on 428 of
  961). Given the same paragraphs the 9B scores 0.695. On the 411 others, 1.097 against 0.879. Over all 1,372 the 3B is
  3% behind (ratio 1.030, 1.003 to 1.060).
- ExeaLM stays ahead of the Qwen3.5-style model: 2.6% at 3B (ratio 0.974, 0.968 to 0.980) and 2.1% at 0.5B.
- The missing 30% is coverage. The human tier holds only text no ExeaLM model trained on: it leaves out each recipe
  source's training slice, and its sources do not hold all of arXiv. A research assistant would fetch a named paper,
  which is the paper-in-hand setting of section 31.

**One search for every question** (`experiments/external/general_search.py`; `general_search.json`,
`indep_tests_general.json`). The same pipeline for research questions and code, its settings fixed before scoring:
the top 10 keyword-search passages of each tier (written entries and the human tier), plus the document a "Paper:"
line names, opened by its exact title; every passage split into paragraphs (at most 1,500 characters), paragraphs
sharing a 13-token window with the answer dropped; E5-large-v2 ranks all of them together for the whole question;
the top 3, at most 2,500 characters, best last. The written tier's explanations compete with the papers' own text, so
a question can get the concept around it as well as a fact. Bits per byte, nothing given and with this search:

| | QASPER | PubMedQA | BigCodeBench | DS-1000 |
|---|---|---|---|---|
| ExeaLM 3B (step 16,265), library post-training | 1.211 → **1.100** | 0.871 → **0.789** | 0.257 → 0.264 | 0.517 → 0.521 |
| Qwen3.5-style 3B (step 15,717), library post-training | 1.231 → 1.129 | 0.857 → 0.801 | 0.274 → 0.281 | 0.542 → 0.544 |
| ExeaLM 0.5B, library post-training | 1.295 → 1.184 | 0.912 → 0.852 | 0.312 → 0.317 | 0.615 → 0.615 |
| ExeaLM 0.5B, 20 tokens per parameter (no post-training) | 1.174 → 1.088 | 0.770 → 0.764 | 0.266 → 0.270 | 0.529 → 0.530 |
| Qwen3.5-9B-Base | 0.945 → 0.879 | 0.617 → 0.613 | 0.142 → 0.147 | 0.347 → 0.348 |
| Top paragraph from the written tier | 9% | 24% | 87% | 44% |

- It helps on research questions for every model: QASPER 9% for the 3B and 7% for the 9B; PubMedQA 9.4% for the 3B
  against 0.7% for the 9B. The library-trained models gain most.
- It does not help on code. Every model, the 9B included, is 1.7% to 3.4% worse on BigCodeBench with it and level
  on DS-1000; the search mostly gives written explanations there, which do not help write the function.
- ExeaLM is ahead of the Qwen3.5-style model with it on every set at 3B: QASPER 2.5%, PubMedQA 1.4%, BigCodeBench
  6.1%, DS-1000 4.3% (95% intervals all below 1). Against the 9B given nothing it is behind on every set.
- On QASPER it is worse than the paper-first search (3B 1.100 against 0.973). The question's long title dominates
  the query: in the DistilBERT example, 36 of 176 candidate paragraphs were from the paper, but E5 ranked a model card
  and notebook cells that repeat the title above them. The next version opens a named document by its name and ranks
  inside it with the question alone; the other paragraphs compete for the remaining places.
- E5 was chosen on QASPER's test questions (section 31). On QASPER's validation split (945 questions,
  `results/studio/qasper_select_dev.json`, Mac Studio) it puts an evidence paragraph in its top 3 for 52.4% of
  questions, against 53.0% for Arctic-embed-l, 51.1% for BGE-M3 and 35.5% for the keyword search: the choice holds.

## 34. Looped layers in library post-training (jobs 56114621-4; checks 56118254-7)

Can ExeaLM spend more computation on what it reads? `ModelConfig.loops` runs a block of layers several times with the
same weights; each extra pass enters through a learned gate that starts at 0, so a looped model starts equal to the
same model without loops, and each pass keeps its own state when a text is read as a stream (`tests/test_loops.py`).
`experiments/loop/loop_post.sh`: three runs of section 28's library v2 post-training from the same 0.5B ExeaLM, with
only the looping changed: no loop (the control, rerun), layers 9 to 13 (four attention layers and the TONN layer)
twice, and the TONN layer alone three times. Scored on the library's held-out questions, the four sets with the
general search, and QASPER with the paper-first search.

**Training.** General validation after 3,000 steps: control 0.8133, middle block twice 0.8122, TONN layer three times
0.8135. The looped runs train slower: 41.8k, 34.0k (19% fewer) and 36.8k tokens per second.

**The library's held-out questions** (`library_rag_loop.jsonl`, 4,000 items each, bits per byte):

| Questions, given | Control | Middle block twice | TONN layer three times |
|---|---|---|---|
| Q&A, nothing | 1.0451 | 1.0424 (0.3% lower) | 1.0455 |
| Q&A, the right entry | 0.1811 | **0.1771 (2.2%)** | 0.1793 (1.0%) |
| Q&A, keyword search | 0.2818 | **0.2780 (1.3%)** | 0.2798 (0.7%) |
| Tasks, nothing | 0.7515 | 0.7484 (0.4%) | 0.7511 |
| Tasks, the right entry | 0.5394 | 0.5348 (0.9%) | 0.5390 |
| Tasks, keyword search | 0.5917 | 0.5874 (0.7%) | 0.5912 |

**Questions written by people** (`indep_general_loop_summary.json`, `indep_qasper_lib2xp_loop_summary.json`; each
looped run's bits over the control's, 95% interval from resampling items):

| Set, given | Middle block twice | TONN layer three times |
|---|---|---|
| BigCodeBench, nothing / general search | 0.997 [0.996, 0.998] / 0.997 [0.996, 0.998] | 1.002 / 1.002 |
| DS-1000, nothing / general search | 0.998 [0.997, 0.999] / 0.997 [0.996, 0.998] | 1.001 / 1.001 |
| PubMedQA, nothing / general search / the abstract | 0.998 / **0.992** [0.991, 0.992] / **0.992** | 1.001 / 0.997 / 0.995 |
| QASPER, nothing / general search / the evidence | 0.993 / **0.993** [0.992, 0.995] / **0.990** | 0.997 / 0.997 / 0.992 |
| QASPER, paper-first search | **0.992** [0.991, 0.993] | 0.997 [0.996, 0.997] |

- Running the middle block twice is better on every set and condition, most when the model reads passages: 0.7% to
  1.0% on research questions with passages, 2.2% on the library's questions with the right entry, against 0.2% to
  0.7% with nothing given. The extra pass helps reading more than recall.
- The TONN layer three times helps research questions with passages (0.3% to 0.8%) and is slightly worse on code.
**The checks** (`loop_post.sh more`, jobs 56118254-7; `library_rag_loop2.jsonl`, `indep_general_loop2_summary.json`,
`indep_qasper_lib2xp_loop2_summary.json`): seed 1 of the control and of the middle block, and the control trained for
3,700 steps, the looped run's training time.

| Set, given | Twice / control, seed 1 | Twice (3,000 steps) / control (3,700) | Control seed 1 / seed 0 |
|---|---|---|---|
| Library Q&A, the right entry / keyword search | 0.975 / 0.986 | 0.997 / 0.997 | 0.955 / 0.981 |
| Library tasks, the right entry / keyword search | 0.992 / 0.994 | 0.999 / 1.001 | 1.001 / 1.001 |
| Library Q&A / tasks, nothing | 0.996 / 0.996 | 1.006 / 1.005 | 1.007 / 1.003 |
| BigCodeBench, nothing / general search | 0.994 / 0.995 | **0.989** / **0.991** | 1.002 / 1.002 |
| DS-1000, nothing / general search | 0.993 / 0.995 | 0.995 / 0.995 | 0.992 / 0.994 |
| PubMedQA, nothing / general search / the abstract | 0.997 / 0.996 / 0.995 | 1.004 / **0.990** / **0.991** | 0.998 / 1.002 / 0.997 |
| QASPER, nothing / general search / the evidence | 0.999 / 0.991 / 0.989 | 1.001 / 0.999 / 1.003 | 1.004 / 1.006 / 1.013 |
| QASPER, paper-first search | 0.990 | 0.997 | 1.011 |

- At equal steps the gain repeats in the second seed, on every set and condition, with the same shape: largest with
  passages (1% to 2.5%), smallest with nothing given.
- At equal training time it is mixed. The looped run still wins on code (0.5% to 1.2%) and on PubMedQA with passages
  (about 1%); it ties on QASPER and on the library's questions, where the longer control catches up, and it is
  slightly worse with nothing given.
- The two seeds of the control differ by up to 1.3% (QASPER with the evidence, library Q&A with the right entry
  4.5%), as much as the loop's effect. Within each seed the loop is ahead, but two seeds cannot say how large the gain
  is at equal training time.
- The loop also costs about 23% more computation per token at inference, which no comparison here pays back.
- So the middle block twice is a small, repeatable gain at equal steps that mostly disappears at equal training time.
  It does not go into the 9B plan; reading more evidence and better evidence are worth far more (section 35).

## 35. Search: where the evidence is lost, and two ways to recover it (28 November)

Every comparison here is on QASPER test (1,372 questions on 415 papers), with the paper in hand unless it says
otherwise; intervals resample papers.

**The probe is not too narrow** (`experiments/probe/broad_probe.py`, `broad_probe.json`). How often E5-large-v2's
ranking of the paper's paragraphs holds an evidence paragraph in its top N, on the 1,240 questions whose evidence is
among the paragraphs:

| Ranking | Top 1 | Top 3 | Top 5 | Top 10 | Top 20 | Top 50 |
|---|---|---|---|---|---|---|
| One E5 query vector | 0.319 | 0.549 | 0.661 | 0.820 | **0.945** | 0.998 |
| Broad probe: 1,000 directions, the question tilted to its top 4 | 0.310 | 0.538 | 0.660 | 0.819 | 0.942 | 0.998 |
| Maximal marginal relevance | 0.319 | 0.406 | 0.497 | 0.665 | 0.852 | 0.988 |

The 1,000 directions are k-means centroids of 50,000 written entries' E5 vectors; tilting toward 16 or 64 of them is
no better. The single vector finds the evidence: it is in the top 20 for 94.5% of questions. The loss is the cut to
the three paragraphs the model is given (54.9%).

Across the library (the general search's candidates), the evidence's exact text is in the pool for only 245 questions,
but that undercounts: the paper is opened by its exact title for 954 questions, and paragraphs sharing a 13-token
window with the paper reach the pool for 979 (71%). The rest are the papers the library does not hold (section 33). A
dense index of the library would not find them.

**Draft and search again, with the model frozen** (`experiments/trm/evidence_loop.py`, `trm_evidence.json`,
`trm_evidence_3b_r5.json`). A training-free version of a recursive model's refinement (TRM, Jolicoeur-Martineau
2025): the model reads E5's top 3 and writes a one-line draft answer (greedy); E5 ranks the paper again for the
question plus the draft; repeat until the evidence stops changing, at most 3 rounds. The rule, fixed beforehand:
build the loop if it is at least 1% better than E5 alone and better than one round, both intervals below 1.

| Evidence | 0.5B | 3B (step 16,265) | 3B, evidence in the top 3 |
|---|---|---|---|
| Nothing | 1.295 | 1.211 | |
| E5 alone | 0.854 | 0.791 | 0.543 |
| A draft written with no evidence, then one search (HyDE) | 0.835 | 0.775 | 0.550 |
| One round | 0.837 | 0.777 | 0.588 |
| **Up to 3 rounds** | **0.823** | **0.755** | 0.597 |
| Up to 3 rounds, fused with E5's ranking | 0.828 | 0.761 | 0.590 |
| The annotators' evidence | 0.480 | 0.445 | |

- The 3B: up to 3 rounds against E5 alone 0.955 (0.924 to 0.982), against one round 0.973 (0.943 to 0.995). The rule
  says build it. The 0.5B: 0.964 (0.934 to 0.992) against E5 alone, but not clearly better than one round (0.983,
  0.959 to 1.008). The loop is worth more for the larger model, whose drafts are better.
- More rounds do not keep helping. Run to 5 rounds, the 3B peaks at round 3 and drifts back: rounds 2 to 5 against E5
  alone 0.968, 0.955, 0.969, 0.978 (0.955 to 1.001). The loop does not settle: 1,074, 482, 316, 242 and 205 questions
  change their evidence in rounds 1 to 5. Fused with E5's ranking it stays ahead at 5 rounds (0.975, 0.960 to 0.991).
- So: two or three rounds, fused with E5, give 3% to 4% with no training and no change to the model.
- Stopping rules from the drafts' own confidence (`experiments/trm/search_loop.py`, `search_loop_3b_paper.json`) do
  not beat three rounds: keeping the evidence whose draft was most confident is 0.968 against E5 alone and 1.013
  (1.000 to 1.028) against three rounds; stopping at the first drop in confidence is 0.986 against E5 alone.
- Out of sample and across designs (Mac Studio, `results/studio/search_loop_3b_dev.json`,
  `search_loop_500m_pair.json`; released checkpoints on the Apple GPU in 32-bit, so drafts differ slightly from the
  H100's). On QASPER's validation split (945 questions, never used to choose anything) the 3B's loop, fused at three
  rounds, is 4.0% better than E5 alone (0.960, 0.939 to 0.979). The best length moves: one round already gives 3.8%,
  three 3.7%, four 4.7%, so the gain is steady and the exact round is noise. On QASPER test the Qwen3.5-style 0.5B
  gains as much as ExeaLM's (fused three rounds 0.972, 0.950 to 0.993, against 0.971, 0.947 to 0.992): the loop
  belongs to the search, not to the design. ExeaLM stays lower with it (0.829 against 0.865). At 3B
  (`results/studio/search_loop_qwen3b.json`) the Qwen3.5-style checkpoint gains 2.8% fused at three rounds (0.972,
  0.947 to 0.995) and 3.6% at three rounds, against ExeaLM's 3.7% and 4.5% on the H100; ExeaLM is lower at every
  stage (E5 alone 0.791 against 0.818, three rounds 0.755 against 0.788).
- It does not carry to the library's general search (`search_loop_3b.json`, 600 questions a set): fused three rounds
  against E5 alone, QASPER 0.993 (0.987 to 0.999, below the 1% bar), PubMedQA 1.000, BigCodeBench 1.000, DS-1000
  1.000. The draft steers well inside one relevant document, the paper; among mixed candidates from the whole library
  it changes little.
- Skipping the search when E5's best score for a question is below 0.836 (the threshold that lowers the bits of one
  half of the questions, all sets together; reported on the other half): BigCodeBench 1.1% better (0.989, 0.986 to
  0.993), DS-1000 0.6% (0.994, 0.992 to 0.997), PubMedQA level, QASPER 0.6% worse (1.006, 1.003 to 1.009). Its rule
  allowed a research set to lose at most 0.5%, so one threshold for every set is not adopted.
- It closes 10% of the gap between E5's picks and the annotators' evidence. The rest is what the model is given.

**The condenser carries no evidence** (`experiments/condense/condenser.py`, job 56119525, `condenser.json`). The frozen
library 0.5B reads E5's top 16 paragraphs and the question; a looped two-level attention head (64 then 16 latents,
three passes) turns its states into 16 vectors, placed before the raw top 3 in the same 512-token window. Only the
head trains (1,000 steps, QASPER train and PubMedQA's automatic split). Bits per byte on QASPER test, one window:
raw top 3 alone 0.908; with the condenser's vectors 0.810 (0.893, 0.885 to 0.900); with another paper's vectors 0.810
(1.0000, 0.9998 to 1.0002, against its own); a learned 16-vector prefix 0.896; the annotators' evidence 0.599. The
vectors help 10.7%, but another question's vectors help exactly as much: the head learned one fixed prefix that suits
QASPER's answers, not a summary of the evidence. By the rule fixed beforehand (shuffled vectors must do worse) it is
dropped. The plain learned prefix did less (1.3%), probably because its raw vectors moved slowly at the shared
learning rate; the gain is prompt tuning, which ordinary fine-tuning on QASPER would also give. A condenser that
carries content would need a training signal the fixed prefix cannot satisfy (a loss on reconstructing the evidence,
or training it after the prefix has been learned).

## 36. A reasoning vector does not specialize the model (job 56119217, `reason_gate.json`)

The bet: embed reasoning chains, generate the right chain vectors for a question and its facts, and let them
specialize part of the architecture. Its cheapest necessary step (`experiments/reason/gate.py`): on the frozen library
0.5B, a low-rank add-on on layers 9 to 13 whose scales are read from one vector, trained the same way with four kinds
of vector. Held-out library tasks (4,200, 600 for each of seven reasoning types: combine, audience, compute; code
rename, combine, edge, extend), bits per byte: no add-on 0.4178; one shared vector 0.4096; the model's own states for
chains of the same type on other topics 0.4096; chains of random types 0.4096; the type given outright 0.4094 (0.9997,
0.9995 to 0.9999, against one shared vector). The add-on helps 2.0%, and what drives it does not matter. By the rule
fixed beforehand the bet is dropped. The instruction already names the kind of reasoning ("Calculate", "Explain to a
child"); the scales start at zero and learn only once the add-on has grown, so the vector's path may be undertrained,
but even the type given outright adds nothing.

**Built from the library's own answers, it still adds nothing** (`experiments/reason/gate2.py`, job 56120736,
`reason_gate2.json`). The bet's own form: each question's state (its entry, instruction and context, read by the
frozen model) retrieves the 4 nearest solved library tasks from 19,908 on other topics; the model's state over their
answers, each read with its own entry, is the reasoning vector. The vector's path is live from the first step (random
scales, a zero-initialized shift on each layer's output that depends on the vector). Same held-out tasks: one shared
vector 0.4103; the retrieved chains 0.4123 (1.0048, 1.0042 to 1.0054, against one shared vector); another question's
retrieved chains 0.4113. Reading the nearest library task as text before the entry, with no add-on, is worse than
nothing (0.4191 against 0.4178). The retrieved tasks share the question's reasoning type for 37% of questions. The
library helps through its facts (the entry, section 28), not through other questions' worked answers. The bet is
dropped.

## 37. GPU-hours (`experiments/expanse/gpu_hours.py`, `gpu_hours.json`)

Slurm's records through 30 November 2026, 20:57 (`sacct -A fli100 -X`, GPUs times elapsed time, every job charged:
279 finished, 53 failed, 33 cancelled): **1,659.8 of 2,000 GPU-hours used in 365 jobs, 340 left.** The forecast after
the 0.5B runs was about 1,500. The NAIRR portal showed none on 28 November.

| Part | Jobs | GPU-hours |
|---|---|---|
| 3B pair, ExeaLM (seed 0, one node of four GPUs, 92 hours) | 2 | 368.7 |
| 3B pair, Qwen3.5-style (seed 0, one node of four GPUs, 85 hours) | 2 | 341.1 |
| 0.5B at 20 tokens per parameter, three designs | 5 | 231.2 |
| 0.5B at 4.1 tokens per parameter, three designs, two seeds | 10 | 88.1 |
| 0.1B at 111 tokens per parameter, two seeds, and the attention-only control | 8 | 89.2 |
| 0.1B and 0.25B curve, layouts, mixes and controls (one GPU each) | 41 | 55.0 |
| Learning-rate checks (after the fix; 0.1B and 0.25B on one GPU) | 38 | 47.5 |
| Library post-training, 0.1B to 3B | 35 | 101.2 |
| Library writing, indexes and tiers | 41 | 55.3 |
| Evaluation and scoring | 124 | 71.9 |
| Speed and correctness checks, the 9B's speed on one node included | 16 | 14.9 |
| Multi-GPU runs before the fix of 26 November (void, failed starts included; section 17) | 43 | 195.7 |
| **Total** | **365** | **1,659.8** |

The 3B pair is 43% of the total. The bug cost 196 (section 17 estimated about 190), 12% of what was used. By GPU
count: 1,260 GPU-hours ran on four-GPU nodes, 272 on one GPU, 123 on two. Expanse's submit check counts queued and
running jobs' whole time limits against the balance, so its own figure may be lower than 340. Another 3B pair (about
710) or the 9B (about 75,000) needs the NAIRR supplement or other compute.

## 38. Next

The 3B pair (Sunday evening, 29 November), then `report.py` against `prediction_3b/`, the scaling fit and the 9B
projection. The looped-layer checks (equal training time, a second seed). The condenser's result. A stopping rule for
draft and search again, and the loop in the library search for the 3B's scoring. Post-training that teaches the model
to quote the facts it needs from what the search gives, written by a teacher and checked. The named-document rule for
the search, and the library's coverage of papers. The NAIRR supplement request. From section 39: a gate that picks
which of the shortlisted paragraphs the reader gets, since selection, not recall, is the gap; PubMedQA's accuracy
calibrated; SciCode's results (jobs 56157193-5).

## 39. The cheap text-search baseline (jobs 56154146-7; `text_rag_500m.json`, `text_rag_3b.json`)

The bar every later stage of the library architecture must clear (`docs/library_architecture.md`, order, step 1),
measured on the post-trained 0.5B (`hf:ragpost_exealm_500m_v2`) and 3B (`ragpost_exealm_3b_v2`, step 16,265), their
weights unchanged (`experiments/baseline/text_rag.py`). E5-large-v2 ranks a question's candidate paragraphs; a
cross-encoder (`BAAI/bge-reranker-v2-m3`) re-orders its top 50; the top 5 fill the two windows the model reads
(evidence and question within 1,024 tokens, 64 kept for the answer); draft and search again runs two rounds, each
fused with the first order. Sets: QASPER test with the paper in hand (1,372), HotpotQA's distractor validation (1,000
sampled with seed 0), MuSiQue-Ans validation (1,000), and the library's general search for QASPER, PubMedQA,
BigCodeBench and DS-1000 (400 each). The answer is the first line of a greedy generation, scored by token F1 against
the reference (SQuAD's normalization). Intervals resample papers (QASPER) or questions.

Answer F1, 3B (0.5B in brackets):

| Set | No evidence | E5 top 3 (sections 31-36) | E5 top 5, two windows | Re-ranker top 5 | Best searched arm | Annotators' evidence | Bar for a later stage |
|---|---|---|---|---|---|---|---|
| QASPER, paper in hand | 9.9 (9.7) | 19.4 (17.2) | 20.7 (17.9) | 20.7 (17.8) | **21.6** (18.6) | 25.3 (22.3) | 24.6 (21.6) |
| HotpotQA | 12.3 (10.3) | 35.2 (25.7) | 35.6 (25.9) | 35.9 (27.8) | **35.9** (27.9) | 47.9 (36.0) | 38.9 (30.9) |
| MuSiQue | 6.8 (5.8) | **13.4** (11.8) | 11.8 (12.2) | 13.0 (13.3) | **13.4** (13.9) | 25.9 (22.5) | 16.5 (16.9) |
| QASPER through the library | 11.2 (10.0) | 15.3 (13.4) | 15.1 (13.7) | 15.6 (13.8) | **15.9** (13.8) | 25.6 (23.3) | 18.9 (16.8) |

The best searched arm is chosen set by set on the same questions, which favours the baseline: at 3B two rounds of
draft and search on QASPER (both kinds) and HotpotQA, E5's top 3 on MuSiQue; at 0.5B E5's top 5 with one round on
QASPER with the paper, the re-ranker with two rounds on HotpotQA, with one round on MuSiQue, alone through the library.
The bar is that arm plus 3 points, at no more than twice its time.

- **More and better evidence lowers bits by much more than it raises F1.** Two windows instead of one lower the bits of
  the reference answer by 9% on QASPER with the paper (ratio 0.909 at 3B, 0.891 to 0.926) and 12% to 14% on the
  multi-hop sets. The re-ranker lowers them a further 11% to 12% on the multi-hop sets (3B: HotpotQA 0.891, MuSiQue
  0.878) and puts every paragraph a question needs in the top 5 more often (MuSiQue 39.1% to 52.4%, HotpotQA 86.7% to
  93.8%; through the library, any evidence paragraph 29.6% to 40.8%). F1 moves by about a point, inside its interval.
- **The reader loses the answer among extra paragraphs.** On HotpotQA the 3B's bits fall 22% from E5's top 3 to the
  re-ranker's top 5 (0.533 to 0.417), while exact match stays at 23.6 and 23.3. Given the two annotated paragraphs
  alone, it reaches 47.9 F1 and 33.5 exact match. The median answer is two words in every arm, so length is not the
  cause. On MuSiQue at 3B, five paragraphs score lower than three (-1.6 F1, -3.1 to -0.1) although their bits are 12%
  lower. The 8 to 13 points between the best search and the annotators' evidence are mostly selection, not recall:
  the job of the gate (step 3). Bits per byte, the measure of sections 27 to 36, overstates what better evidence does
  for answers.
- **Draft and search again adds at most 0.9 F1** (no interval excludes zero) and doubles or triples the time. At 3B it
  lowers bits 2% on QASPER with the paper (one round over the re-ranker, 0.980, 0.963 to 0.998).
- **Where the bar can be cleared.** With the paper in hand the annotators' evidence clears the bar by only 0.7 points
  at both sizes: the reader, not the search, limits that set. The multi-hop sets and the library search leave 5 to 9
  points above the bar.
- **PubMedQA's accuracy is not usable yet.** The likeliest of " Yes", " No" and " Maybe" as the answer's first token
  picks the same answer for every question at 0.5B (30.8% in every arm, the abstract included); at 3B it ranges from
  30.5% (no evidence) to 38.5% (re-ranker), with the abstract 39.8%, all below always answering yes (55% of the
  labelled set). It needs calibration before it counts. The bits are fine: the abstract lowers them from 0.810 to 0.668.
- **Code gains nothing from the general library**, as in section 33: no searched arm is more than 1.3% below no
  evidence in bits (BigCodeBench, re-ranker against E5's top 5, 0.987), and the re-ranker is 1% worse on DS-1000.
- **Time**, per question on one H100, batched (queries and re-ranking measured, every generation counted): the
  re-ranker's top 5 takes 0.10 to 0.18 seconds at 0.5B and 0.31 to 0.55 at 3B; each draft round adds about as much
  again. Embedding a query takes about 2 ms and re-ranking 50 paragraphs 20 to 60 ms; generation is the cost.

**Fewer paragraphs, better answers** (jobs 56157330-1, `text_rag_500m_topk.json`, `text_rag_3b_topk.json`; the
re-ranker's top 2 and top 3 in the same two windows, every other arm reused question by question). F1, 3B (0.5B):

| Set | Re-ranker top 2 | Top 3 | Top 5 | Top 2 against top 5, 3B | New bar |
|---|---|---|---|---|---|
| QASPER, paper in hand | 19.1 (16.9) | 20.1 (17.8) | 20.7 (17.8) | -1.6 (-2.7 to -0.5) | 24.6 (21.6), unchanged |
| HotpotQA | **40.4** (29.7) | 38.4 (29.7) | 35.9 (27.8) | **+4.5** (+2.0 to +7.0) | 43.4 (32.7) |
| MuSiQue | **16.0** (15.0) | 14.8 (13.4) | 13.0 (13.3) | **+3.0** (+1.3 to +4.7) | 19.0 (18.0) |
| QASPER through the library | 16.3 (14.9) | 16.3 (14.1) | 15.6 (13.8) | +0.7 (-0.9 to +2.3) | 19.3 (17.9) |

Two paragraphs answer multi-hop questions better than five, although their bits are 25% to 28% higher: the reader is
distracted by what it does not need. QASPER with the paper wants more of the paper. The bars rise; the annotators'
evidence still leaves 4.5 (HotpotQA) to 6.9 (MuSiQue) points above them at 3B.

**SciCode, a synthesis test the library cannot answer by lookup** (`experiments/synth/scicode.py`, jobs 56157193-5).
SciCode's test split (65 problems, 288 scored steps) never published its reference solutions, so no library holds
them. The test runner reproduces SciCode's own (`scicode_reference_check.json`): SciCode's reference code for the 50
development steps passes 48 (96%), 13 of 15 problems; steps 70.8 and 78.3 fail with the published expected outputs.
On those 50 development steps, our models' bits per byte on the reference code (`scicode_dev_bits.json`; a short
prompt of the dependencies, the problem, the earlier functions' headers and the step, so evidence fits the two
windows): the library's top 3 or 5, by E5 or the re-ranker, gives nothing (3B: 0.441 with none, 0.443 to 0.445 with
search; 0.5B 0.518 against 0.522). The scientists' background for the step lowers bits 4% (3B 0.964, 0.950 to 0.973;
0.5B 0.959, 0.945 to 0.972). The general library does not hold the science these steps need, or the search does not
find it.

**On SciCode's test split the general library makes a strong model worse; the scientists' background makes it
better** (job 56157293, `scicode_qwen35_9b_base.json`). Qwen3.5-9B-Base writes all 288 scored steps in each arm,
carrying its own earlier functions, greedy, continuing a Python file; SciCode's tests score it (intervals resample
the 65 problems):

| Evidence before the code | Steps passed | Problems solved | Against no evidence |
|---|---|---|---|
| None | 28 (9.7%) | 0 | |
| The library's top 5 by E5 | 14 (4.9%) | 0 | -4.9 points (-9.0 to -1.9) |
| The library's top 5 by the re-ranker | 15 (5.2%) | 0 | -4.5 points (-7.9 to -1.8) |
| The scientists' background for the step | 38 (13.2%) | 1 | +3.5 points (0.0 to +7.5) |

The knowledge a step needs helps (the background, on the 208 steps that have one), but what the general library
returns for these steps does not hold it, and it costs half the passes. Part of the cost is form: with the library's
paragraphs above it the model more often writes a placeholder body (a "TODO" comment, `pass` or a returned input) where
it otherwise writes code, 86 steps with the re-ranker's paragraphs against 65 with none (the background, 76). Every
arm writes such placeholders, which keeps all the rates low; the comparison between arms holds, the absolute rates
are not SciCode's leaderboard numbers (a base model continuing a file, not a chat model given SciCode's prompt). For
the library architecture: the gate must be able to give nothing when no candidate helps, and the library needs the
science and code knowledge these steps use (what the background holds), not more general text. The first attempt,
job 56157194, could not load the model from the Hugging Face cache, which holds only its config.

## 40. The gate, first version (jobs 56157534, 56158258, 56159260-1; `gate_v1_*.json`)

The gate (`experiments/gate/gate.py`; `docs/library_architecture.md`, step 3) re-scores the re-ranker's shortlist so
the reader gets the paragraphs that help it answer. Labels are hindsight from the 0.5B reader: the known answer's bits
given each of the re-ranker's top 10 paragraphs alone, and beside the best of them; each paragraph is credited with
what it saves itself, so an irrelevant one is labelled as no evidence. The gate is bge-reranker-v2-m3 fine-tuned to
match those labels (perplexity distillation, as in Atlas and REPLUG; temperature 2 bits, one epoch, 47,427 groups)
on HotpotQA's and MuSiQue's train splits only. Each list also holds the empty paragraph, and a quarter of the
questions also get another question's shortlist, so that it can learn to give nothing. On held-out training
questions its first choice is hindsight's best for 74.3% of questions (the re-ranker's, 20.8%), and it abstains on
69.9% of foreign shortlists. Fixed beforehand: its top 2 is the main arm. The first labelling credited a pair to
both its members, which made any paragraph beside the best one look as good as it; that was found in the label
statistics and fixed before training (the label's best is now a gold paragraph for 83% to 89% of training questions).

Answer F1, the gate's top 2 against the re-ranker's top 2 (the baseline's best arm on these sets but QASPER with the
paper, section 39), intervals over papers or questions:

| Set | 0.5B: re-ranker / gate | Gate - re-ranker | Bar | 3B: re-ranker / gate | Gate - re-ranker | Bar | Hindsight oracle, 0.5B / 3B | Annotators |
|---|---|---|---|---|---|---|---|---|
| MuSiQue | 15.0 / **19.3** | **+4.2** (+2.2 to +6.2) | 18.0, **cleared** | 16.0 / 18.2 | **+2.2** (+0.2 to +4.3) | 19.0 | 25.9 / 25.1 | 22.5 / 25.9 |
| HotpotQA | 29.7 / 29.7 | 0.0 (-2.2 to +2.1) | 32.7 | 40.4 / 40.4 | 0.0 (-2.3 to +2.3) | 43.4 | 38.0 / 49.0 | 36.0 / 47.9 |
| QASPER, paper in hand | 16.9 / 16.3 | -0.7 (-1.6 to +0.3) | 21.6 | 19.1 / 19.1 | 0.0 (-0.9 to +0.9) | 24.6 | 22.5 / 23.9 | 22.3 / 25.3 |
| QASPER through the library | 14.9 / 13.6 | -1.3 (-3.0 to +0.4) | 17.9 | 16.3 / 16.4 | +0.1 (-1.7 to +1.7) | 19.3 | 18.0 / 19.5 | 23.3 / 25.6 |

- **The gate clears its bar once**: MuSiQue at 0.5B, 4.2 points above the best cheap search at the same time per
  question (0.11 seconds against 0.22 allowed). At 3B the MuSiQue gain is 2.2 points, its interval above zero but
  under the 3-point bar. HotpotQA does not move, and the two QASPER sets, which it never trained on, do not move.
  By the kill rule, this version is not adopted.
- **The labels are better than the gate.** The hindsight oracle (the top 2 by the labels themselves, which uses the
  answer) beats the annotators' evidence on HotpotQA at both sizes (38.0 against 36.0; 49.0 against 47.9) and on
  MuSiQue at 0.5B (25.9 against 22.5), and gains 3 to 11 points over the re-ranker on every set. The reader's own
  feedback is a better teacher than the annotation; the gate captures part of it on MuSiQue and none elsewhere.
- **Abstaining changes nothing on these sets** (gatea_top2 within 0.1 of gate_top2): the gate gives nothing for 0
  to 3 questions a set, and 2% to 3% of the code questions.
- Next for the gate: QASPER's train split in training (the paper sets), the 3B reader's own labels for the 3B, and
  more of the training budget spent moving toward the oracle (the held-out agreement had stopped rising at 74%).

## 41. The finished 3B pair (seed 0; jobs 56111081-2, eval 56165227, 56166160, 56165598, 56165229)

ExeaLM 3B and the Qwen3.5-style 3B (section 23), each 45,688 steps (12.0B tokens, 262,144 a step; an earlier version said 11.2B, the same count in binary billions; the run names say 4.1 tokens per parameter), at the
learning rate its own check chose. ExeaLM ran its last 20% streaming (section 21). Training took 91.7 hours for
ExeaLM and 84.8 for the Qwen3.5-style model: ExeaLM is 8% slower, so every comparison below is at equal steps, not
equal compute. One seed each. Scored after 30 November's fixes (two evaluation scripts held a whole checkpoint on the
GPU and ran out of memory loading the second model; `longctx_tasks.py`, `stream_eval.py`).

**Held-out text, windows read alone** (`text_3b.json`): ExeaLM is lower on 17 of 18 sets, 0.7728 against 0.7778 bits
per byte (-0.65%). The largest leads are on reasoning text: math reasoning -2.2%, instruction-style text -1.7%, code
reasoning -1.5%; StarCoder is level (+0.03%). The in-run check ended 0.7155 against 0.7175: the Qwen3.5-style model led
from step 26,000 to 44,000 and ExeaLM passed it again in the final decay.

**Long documents** (`stream8_3b.json`, 64 documents a set, 8 windows of 512): read as a stream, ExeaLM's windows 2 to 8
average 0.7111 against 0.7383, **3.7% lower, on all 18 sets**. Reading each window alone, the two differ by 0.7%; the
gap is what each keeps from earlier windows (ExeaLM 0.085 bits per byte, the Qwen3.5-style model 0.064). At 0.1B to
0.5B the long-document lead was 3.6% to 5.4% (section 24); it holds at 3B.

**Long-context tasks, exact match** (`longctx_3b.json`, `longctx16_3b.json`; section 26's tasks):

| Task | 8 windows: ExeaLM / Qwen3.5-style | Alone: ExeaLM / Qwen3.5-style | 16 windows: ExeaLM / Qwen3.5-style |
|---|---|---|---|
| Recall a span read earlier | **0.372** / 0.338 | 0.300 / 0.298 | **0.372** / 0.344 |
| Pass key from earlier windows | **0.232** / 0.065 | 0.115 / 0.106 | **0.113** / 0.031 |
| Next line of code | **0.074** / 0.067 | 0.059 / 0.057 | **0.107** / 0.103 |

Read alone the two are level; given the document, ExeaLM finds a pass key 3.6 times as often. The Qwen3.5-style
model's pass key is worse with the document than without it.

**Benchmarks, zero-shot** (`bench_*_3b_4.1x_s0.json`, lm-eval): ExeaLM is higher on 10 of 12 scores:

| | ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | SciQ | Winogrande |
|---|---|---|---|---|---|---|---|
| ExeaLM 3B (acc / acc_norm) | 28.0 / 29.4 | 58.0 / 54.0 | 34.2 / 41.4 | 43.0 | 64.7 / 64.1 | 88.1 / 80.7 | 53.8 |
| Qwen3.5-style 3B | 25.2 / 28.6 | 57.1 / 51.7 | 33.7 / 39.9 | 40.7 | 65.8 / 65.9 | 85.5 / 76.1 | 51.5 |

Differences of one or two points are within one seed's noise on these sets (ARC-Challenge has 1,172 questions, about
1.3 points of standard error); the direction is consistent but each single gap is not established.

**Questions written by people, no library** (`$E/indep_3b.jsonl`, bits per byte on the reference answer): ExeaLM is
lower on every set, most on code: BigCodeBench 0.2226 against 0.2353 (-5.4%, 1,140 tasks), DS-1000 0.4578 against
0.4797 (-4.6%), PubMedQA -1.3%, QASPER -1.2%.

**The 3B beat the prediction made before it finished** (`report.md`, `report.json`, `scaling.png`, against
`prediction_3b/`, written on 28 November from the 0.1B to 0.5B runs). ExeaLM's lead over the Qwen3.5-style model, as a
percentage of the Qwen3.5-style model's bits per byte, fitted in log training compute:

| | Predicted at 3B (fit to 0.1B to 0.5B): line / power law | Measured at 3B | Projected at the 9B run (fit to 0.1B to 3B): line / power law |
|---|---|---|---|
| Windows read alone | -2.00% / +0.11% | **+0.64%** | -1.39% / +0.15% |
| Long documents read as a stream | +1.80% / +2.41% | **+3.69%** | **+2.16% / +2.61%** |

The lead's fall slowed at 3B on both readings: on long documents it is 3.61% at 0.5B and 3.69% at 3B, so the refitted
line now loses half a point per tenfold compute and still reads +2.2% at the 9B run (1T tokens, 5.6e22 FLOPs), the power
law +2.6%. Four sizes and one 3B seed, extrapolated across 2.4 decades of compute: a guide, not a law. The compute
multiplier at 3B (0.94x) is a fit artifact: the power law through the baseline's four points passes below its own 3B
point.

What this does not show: equal compute (ExeaLM trained 8% longer); more than one seed; code pass@1 (the code numbers
are bits on the reference solution); the library post-trained pair, whose scoring waits for the Qwen3.5-style model's
library post-training (job 56165230, about 7 hours).

## 42. The library's science-and-code tier, first version (job 56169480; `scicode_qwen35_9b_sci.json`, `sci_tier_v1_verify.json`)

`experiments/library/sci_tier.py`, built because the general library halved a 9B's passed SciCode steps while the
scientists' background raised them (section 39). Qwen3-30B-A3B-Instruct-2507 listed 3,769 methods researchers implement,
in 42 areas of physics, chemistry, biology, materials science and mathematics (written without looking at SciCode),
and wrote an entry for each: the science with every symbol defined, the algorithm, a numpy/scipy function with a check
that asserts a property known without the code, and pitfalls. 2,951 replies parsed (the rest ran out of tokens looping
in code comments); **1,113 passed their own check** run in a separate process (924 failed an assertion, 340 a
ValueError; `sci_tier_v1_verify.json`); 42 shared a 13-word window with SciCode text and were dropped, leaving 1,071
entries: mathematics 342, biology 250, physics 227, chemistry 144, materials science 108.

SciCode's 288 test steps with Qwen3.5-9B-Base, the tier's top 3 entries (whole entries, within 9,000 characters) above
each step, the none and background generations reused from section 39 (greedy, so the same):

| Evidence | Steps passed | Against none |
|---|---|---|
| None | 28 (9.7%) | |
| General library, top 5 (section 39) | 14 to 15 | -4.5 to -4.9 points |
| **Science tier, E5's top 3** | **21 (7.3%)** | -2.4 (-4.6 to -0.6) |
| **Science tier, re-ranker's top 3** | **19 (6.6%)** | -3.1 (-7.2 to +0.4) |
| The scientists' background for the step | 38 (13.2%) | +3.5 (0.0 to +7.5) |

The tier costs half as much as the general library but still costs: entries about a related method do not tell the
model what this step needs, and the scientists' background, written for the step, does. On the 50 development steps it
does not help our models either (3B: 0.441 bits per byte with nothing, 0.443 to 0.445 with the tier's parts; 0.428 with
the background). Not adopted. What would have to change: the step-specific knowledge (an entry per sub-method, found by
what the step asks, not by the problem's topic), and the gate deciding when to give nothing (section 40).

## 43. The finished 3B pair with library post-training (jobs 56165226, 56165230, 56165231; `library_rag_3b_final.jsonl`)

Section 28's recipe from each finished 3B (3,000 steps, 197M tokens, the same for both; `ragpost_*_3b_final`, released
on `exea-labs/exealm-nairr`), scored on the same first 4,000 held-out questions and tasks of library v2 as section 28,
beside the released Qwen3.5-9B-Base shown three worked examples of the format (section 28's last row). Bits per byte:

| Model | Questions: nothing | Keyword-search entry | Its own entry | Tasks: nothing | Keyword-search entry | Its own entry |
|---|---|---|---|---|---|---|
| ExeaLM 3B, finished, library post-training | 0.838 | **0.199** | **0.110** | **0.608** | **0.463** | **0.411** |
| Qwen3.5-style 3B, finished, the same | 0.836 | 0.221 | 0.134 | 0.625 | 0.491 | 0.442 |
| Qwen3.5-9B-Base, shown 3 examples (section 28) | 0.700 | 0.171 | 0.082 | 0.536 | 0.350 | 0.272 |

- Given the same library, search and post-training, ExeaLM is 10% lower than the Qwen3.5-style model with the searched
  entry (0.199 against 0.221) and 18% lower with its own entry; on tasks 6% to 7%. With no library the two are level.
- With its library the 3B ExeaLM is 72% below Qwen3.5-9B with none (0.199 against 0.700), with a third of the parameters.
- Given the same library, the 9B is still ahead (0.171 against 0.199), but the gap closes with size: the 9B's bits per
  byte are 0.61 of ExeaLM's at 0.5B, 0.72 at the 3B checkpoint a third through pretraining (section 28) and 0.86 at the
  finished 3B. ExeaLM had 3,000 steps of post-training in this format and the 9B three examples, so part of the gain is
  that training. One seed.

**Draft and search again on QASPER, the finished 3B pair** (job 56165232, `search_loop_3b_final.json`; section 35's
loop with the paper in hand, 1,372 questions, both models after the same library post-training). Bits per byte on the
answer:

| | E5's top 3 | Round 1 | Round 3 | Fused with E5 at round 3 | Annotators' evidence |
|---|---|---|---|---|---|
| ExeaLM 3B | 0.738 | 0.694 | **0.686** | 0.704 | 0.407 |
| Qwen3.5-style 3B | 0.771 | 0.732 | 0.729 | 0.737 | 0.437 |

The loop helps both (ExeaLM round 3 against E5 alone 0.929, 0.898 to 0.958; the Qwen3.5-style model 0.946), ExeaLM
more, and ExeaLM is 4% to 6% lower at every stage. Against section 31's Qwen3.5-9B-Base on the same questions (0.945
without the paper, 0.640 given E5's paragraphs), the 3B ExeaLM with E5's picks is 22% below the 9B without the paper.
Neither stopping rule beats three rounds, as at the 3B checkpoint.

**Questions written by people, the finished 3B pair after library post-training** (job 56165231,
`indep_3b_final_summary.json`; the rows are in `$E/indep_*_3b_final.jsonl`). Bits per byte on the reference answer,
ExeaLM against the Qwen3.5-style 3B, and Qwen3.5-9B-Base on the same text where it was scored (sections 30, 31, 33):

| Set | No help | Keyword search | General search | Evidence pasted | Qwen3.5-9B: no help / search / evidence |
|---|---|---|---|---|---|
| BigCodeBench | **0.218** / 0.234 (7.1%) | **0.225** / 0.246 (8.6%) | **0.226** / 0.242 (6.9%) | | 0.142 / 0.147 (general) / |
| DS-1000 | **0.456** / 0.477 (4.3%) | **0.458** / 0.483 (5.0%) | **0.460** / 0.481 (4.4%) | | 0.347 / 0.348 (general) / |
| PubMedQA | 0.825 / **0.815** (-1.2%) | **0.801** / 0.810 (1.1%) | **0.759** / 0.770 (1.4%) | **0.613** / 0.650 (5.7%) | 0.617 / 0.613 (general) / 0.477 |
| QASPER | 1.183 / **1.169** (-1.2%) | **1.116** / 1.140 (2.1%) | **1.038** / 1.071 (3.1%) | **0.418** / 0.442 (5.4%) | 0.945 / 0.879 (general) / 0.323 |
| QASPER, the paper's paragraphs by keyword search | | **0.851** / 0.881 (3.5%) | | | 0.738 |
| QASPER, two-step search through the library | | **0.913** / 0.950 (3.9%) | | | 0.762 |

ExeaLM is lower on 14 of 16 rows, most on code (4.3% to 8.6%) and with the evidence pasted (5.4% to 5.7%); it is behind
only with no help on PubMedQA and QASPER (1.2%). On equal terms Qwen3.5-9B, trained on about 36T tokens against our
12.0B, is well ahead on every set (its bits per byte are 0.65 to 0.87 of ours); the 3B ExeaLM given the paper's
paragraphs (0.851) is below the 9B given nothing (0.945).

## 44. A research-code tier from the libraries' own documentation (job 56171714; `scicode_qwen35_9b_api.json`)

`experiments/library/api_tier.py`, built on the Mac Studio in 11 seconds with no model writing anything: a card for each
public function of numpy 1.26.4, scipy 1.13.1 and sympy 1.14 (with math, cmath and itertools), the versions SciCode's
tests run. A card is the function's full name and signature, its docstring's summary, parameters and returns, and its
first example (median 630 characters). 2,910 cards; 11 that share a 13-word window with SciCode text are dropped,
leaving 2,899. A step's cards are found by what the step asks, three ways:

- **deps**: the cards for the functions the problem imports by name (`from scipy.linalg import expm`), for the 73 of
  288 steps whose problem imports any; nothing for the rest.
- **draft**: deps, then the cards for the numpy, scipy and sympy functions that the 9B's own code for the step calls,
  from its run with no evidence (section 39), with common ones such as `np.array` left out (draft and search). 120
  steps get cards.
- **api**: deps, then E5-large-v2's nearest cards to the step's description and function header, up to 4 cards in
  4,000 characters, for every step.

Qwen3.5-9B-Base, SciCode's 288 test steps, the protocol of section 39; none and background are section 39's
generations, tested again in the same run:

| Evidence | Steps passed | Against none | Gained, lost |
|---|---|---|---|
| None | 28 (9.7%) | | |
| deps | 27 (9.4%) | -0.3 (-1.2 to 0.0) | 0, 1 |
| draft | 26 (9.0%) | -0.7 (-1.8 to 0.0) | 0, 2 |
| api | 24 (8.3%) | -1.4 (-3.5 to +0.4) | 2, 6 |
| The scientists' background for the step | 37 (12.8%) | +3.1 (-0.3 to +6.9) | 14, 5 |

- **The cards remove most of the cost and add nothing.** The general library cost 4.5 to 4.9 points (section 39) and
  the science tier 2.4 to 3.1 (section 42); the cards for the functions a step uses cost 0.3 to 0.7, with intervals
  reaching zero. The draft arm changed the prompt of 120 steps and the outcome of 2 (both lost). Given the
  documentation of the functions it calls, the 9B writes the same code: what it lacks on SciCode is not the
  libraries' interfaces.
- **The nearest cards by meaning are often unrelated** (a molecular-dynamics step drew Legendre grids and an ODE
  stepper), and cost more.
- **What helps is the step's science.** The background gains 14 steps and loses 5: it names the equation, the units
  and the boundary conditions a step needs. No tier so far holds that for a step it was not written for.
- **Test noise**: background's code is the same generation as in section 39, and one step (14.2) passed there and
  failed here, so one step either way is the runner's noise.
- Not adopted. Next: short derivations per sub-method (an equation, its units, its conditions), found with the
  model's draft as the query, and the gate deciding when to give nothing (section 40). The job took 0.6 GPU-hours,
  after section 37's accounting.

## 45. A derivations tier: one checked card per formula (job 56172762; `scicode_qwen35_9b_deriv.json`)

`experiments/library/deriv_tier.py`, one level finer than the science tier (section 42), whose 3,769 methods were
listed without looking at SciCode. For each method the writer (Qwen3-30B-A3B-Instruct-2507) listed up to 3 formulas
that code for it evaluates: 7,170 formulas from 2,692 methods (1,077 replies did not parse). It wrote a card for each:
WHAT it computes, the EQUATION in plain text, each SYMBOL with its meaning and units, the CONDITIONS (assumptions,
boundary conditions, conventions that differ between textbooks), and CODE with a check. 6,893 cards parsed, **4,483
passed their own check** (1,617 failed an assertion, 304 a ValueError), and 60 shared a 13-word window with SciCode
text, leaving 4,423: physics 1,166, mathematics 1,149, biology 831, chemistry 676, materials science 601. The model
reads a card without its code, as it reads the scientists' background.

A step's cards: E5-large-v2 shortlists 30, bge-reranker-v2-m3 scores them, at most 2 in 3,000 characters.
`deriv` queries with the step (description and header); `derivd` with the step and the 9B's own code for it from its
run with no evidence (section 39); `derivg`, the main arm chosen before the run, is `derivd` keeping only cards the
re-ranker scores above 0, and gives nothing otherwise (165 of 288 steps got cards). Qwen3.5-9B-Base, SciCode's 288
test steps, the protocol of section 39:

| Evidence | Steps passed | Against none | Gained, lost |
|---|---|---|---|
| None | 28 (9.7%) | | |
| deriv, the step's top 2 | 20 (6.9%) | -2.8 (-5.7 to 0.0) | 4, 12 |
| derivd, the step and the draft's top 2 | 21 (7.3%) | -2.4 (-4.6 to -0.6) | 2, 9 |
| **derivg, gated (main arm)** | **24 (8.3%)** | **-1.4 (-2.8 to -0.3)** | 1, 5 |
| The scientists' background for the step | 38 (13.2%) | +3.5 (0.0 to +7.5) | 15, 5 |

- **Not adopted: the cards cost steps, and the gate halves the cost without making it a gain.** Across sections 39,
  42, 44 and 45, five libraries (general, science tier, documentation, derivations, gated derivations) have cost the
  9B 1 to 14 steps, and none has gained.
- **Two reasons, from the steps that moved.** Coverage: where the background helps (generalized amplitude damping's
  Kraus operators, a hydrogen-like Schroedinger equation, a depletion width, a Bragg mirror, an option-pricing
  recursion), the tier has no card for that formula, the re-ranker scores the nearest cards below 0, and the gate
  correctly gives nothing. Conventions: where the cards hurt, they are on topic and the convention differs. Steps 64.1
  and 77.1 ask to wrap coordinates into the box and the card gives the minimum-image convention; 23.1 asks for a KL
  divergence and gets cards for it; 72.3 asks for an Ising model's total energy and gets `total_energy`. The model
  follows the card over the step.
- So a library helps research code only when it holds the step's own formula in the step's own convention, which the
  scientists' background does by construction. For the 9B this points at two things: post-training that teaches the
  model to follow the task's statement over a retrieved card when they disagree (stage B of `docs/post_training.md`,
  "ignore wrong entries"), and cards that state the alternative conventions next to each other.
- The job took 1.2 GPU-hours, after section 37's accounting (with section 44's 0.6, about 1,661.6 used in all).
