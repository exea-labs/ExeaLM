# Chat, post-training and agents: the code

Written 1 December 2026. This is the code behind stages C, D and E of [post_training.md](post_training.md): a chat
format with tool calls, an SFT data builder, an SFT trainer that shares the pretraining loop's machinery, a chat
command line and server, an agent harness, and RL scaffolding. Everything here has tests on tiny models or stand-ins.
Nothing here has been trained at scale. One smoke run of SFT on a released 0.1B model is in Section 9.

## 1. What was built

| Piece | Files | What it does | Tests |
|---|---|---|---|
| Chat format | `exealm/chat_format.py` | Turns, tool calls and tool results as token ids with a loss mask; one new token, `<\|tool_call\|>`, appended to the tokenizer; new embedding rows set to the mean of the old ones | `tests/test_chat_format.py` |
| Checkpoint loading | `exealm/hub.py`: `load_ckpt` | `hf:<run>` (the released NAIRR models, with the study's tokenizer), run folders, `.pt` files, released folders | `tests/test_sft_chat.py`, `tests/test_rl.py` |
| Stream decoding | `exealm/infer.py` | Reads a conversation as windows with the state carried, keeps the state across turns, forks one prompt into a group | `tests/test_infer.py` |
| SFT data | `exealm/data/sft_build.py`, `exealm/data/conventions.py` | Open sets, the library and our own tasks in the chat format, with license, URL and revision on every row; library entries before the question; convention-conflict tasks | `tests/test_sft_data.py` |
| SFT trainer | `exealm/train/sft.py` | Loss on assistant tokens, packing, windows with the stream state, `--accum`, several GPUs under torchrun, ZeRO-1 | `tests/test_sft.py`, `tests/test_sft_chat.py` |
| Chat | `exealm/chat.py`, `exealm/serve.py` | Terminal chat with the library as a tool; an HTTP server with the OpenAI-style chat call | `tests/test_chat.py`, `tests/test_serve.py` |
| Agent harness | `exealm/agent/` | A tool loop: library search, Python in a sandbox, files in a scratch folder; a JSON-lines transcript; a stand-in model | `tests/test_agent.py` |
| RL | `exealm/train/rl.py`, `exealm/train/grpo.py` | Rewards from unit tests (in the sandbox), exact answers and token F1; a GRPO update and a rejection-sampling update; rollouts with tools | `tests/test_rl.py` |

## 2. The chat format

```
<|im_start|><|system|>You answer research and coding questions. ...<|im_end|>
<|im_start|><|tool|><|retrieved|>[1] Gated DeltaNet\n...<|im_end|>          entries before the question
<|im_start|><|user|>How does the gated delta rule decide what to forget?<|im_end|>
<|im_start|><|assistant|>Let me check.<|tool_call|>{"name": "search", "arguments": {"query": "..."}}<|im_end|>
<|im_start|><|tool|><|retrieved|>[1] ...<|im_end|>
<|im_start|><|assistant|>It multiplies the state by a learned gate ...<|im_end|>
```

**Tokens.** The study's 32k tokenizer already holds `<|im_start|>`, `<|im_end|>`, the four role tokens, `<|tool|>`
and `<|retrieved|>` (ids 0 to 9). Tool calls need one more token, `<|tool_call|>`. It goes after the last id the
released checkpoints know (32,768), followed by 63 reserved tokens (`<|reserved_0|>` to `<|reserved_62|>`), so the
vocabulary is 32,832, a multiple of 64. A later token, for example one that opens a reasoning trace, takes a reserved
slot without another resize. No existing id changes, so every released checkpoint loads and runs as before with its
own tokenizer. `chat_tokenizer(tok)` adds the tokens in memory; nothing new is published.

**How the new rows are initialized.** `extend_vocab(model, 32832)` sets every new row of the embedding to the mean of
the existing rows (and every new row of the output head to the mean of its rows, when the head is not tied to the
embedding), following Hewitt (2021). Then a new token's logit is the mean of the old tokens' logits. By Jensen's
inequality, exp(mean logit) is at most the mean of exp(logit), so each new token gets probability at most 1/V. With n
new tokens, the distribution over the old tokens moves by at most KL = log(1 + n/V): 0.0019 nats for 64 tokens at
V = 32,768. Before any training, the extended model continues text as the released one does. The test checks the
bound and that the old tokens' logits do not change. The existing chat tokens never appeared in pretraining text, so
their rows are still near their random start; SFT trains them with `<|tool_call|>`.

**Content is literal.** `encode_text` encodes a special token's string inside content as ordinary tokens. A user
message, a file or a search result that contains `<|im_end|>` cannot end a turn or fake a tool call. `<|retrieved|>`
is the one special token content may hold, because tool turns use it to mark entries.

**Loss mask.** 1 on what an assistant turn writes: its text, `<|tool_call|>`, the call's JSON and the `<|im_end|>`
that ends the turn. 0 on headers and on system, user and tool turns. An assistant turn marked `"train": false` is read
but not trained on.

**Jinja.** `CHAT_TEMPLATE` gives the same tokens as `render` (tested), after `template_messages` has written tool calls
as the exact JSON `render` uses.

## 3. SFT data

```bash
python -m exealm.data.sft_build list
python -m exealm.data.sft_build build oasst2 --max_rows 20000 --out data/sft
python -m exealm.data.sft_build build library-v2 --max_rows 50000 --out data/sft
python -m exealm.data.sft_build conventions --n 4000 --out data/sft
python -m exealm.data.sft_build mix data/sft/oasst2.jsonl.gz:1 data/sft/library-v2.jsonl.gz:1 \
    data/sft/conventions.jsonl.gz:0.5 --out data/sft/mix_v1
```

`build` streams a set with `datasets`; it does not download the set whole. Run it on the Studio or Expanse. Every row
carries `source`, `license`, `url` and `revision`; a mixture's own subset name goes in `row_source`. `mix` splits by
topic, paper or row id with a stable hash, so all rows from one library topic fall on one side, and its report lists
counts and licenses by source and names the share-alike ones.

**Library rows.** From library v2's written tier (`exea-labs/exealm-library`, `v2/written/entries.jsonl`), each
train-split entry's question and answer pairs become conversations. Half put the entry in a tool turn before the
question (always-retrieve, the layout of RAG post-training in `experiments/post/rag_post.sh`). The other half write a
search call with the question as the query, read the entry in the tool turn, and answer: the format of stage E.
Held-out topics are dropped.

**Entries for other rows** (`--library`, in `build` or in the trainer): a share of rows without entries gets the
library's top entries for its first user message, before that message. A share of those (`--wrong_frac`, 0.25 by
default) gets another row's entries instead. The answer stays the same, so the model learns to answer without
using an entry that does not fit.

### 3.1 Following the task over a retrieved card

On SciCode, library cards in a different convention cost Qwen3.5-9B steps, because it followed the card over the step
([results/expanse/README.md](../results/expanse/README.md), sections 44 and 45). The data builds this lesson in three
ways:

1. **Convention-conflict tasks** (`exealm/data/conventions.py`). Twelve families of a task convention and a rival one
   that textbooks and code both use: wrapping into [0, L) or the minimum image, sample or population standard
   deviation, degrees or radians, bits or nats, 1-based or 0-based positions, inclusive or half-open ranges, KL(p||q)
   or KL(q||p), Ising bonds counted once or twice, the DFT's 1/N on the forward or inverse transform, row-major or
   column-major order, percent or fraction, a Gaussian's FWHM or its standard deviation. Each task states one
   convention and shows a card in a tool turn before the question. The card disagrees in 55% of tasks, agrees in 30%,
   and is absent in 15%, so the lesson is "follow the statement", not "do the opposite of the card". Either side of a
   family can be the task's. The reference answer names the conflict in one line ("The reference uses the minimum-image
   convention, but the task asks for [0, L), so I follow the task.") and gives the code. Each task's tests pass the
   task's solution and fail the rival's, checked by running both in the sandbox. The same tasks are RL tasks: the tests
   are the reward (Section 7).
2. **Wrong entries** in ordinary rows (above).
3. **The system prompt** (`FOLLOW_THE_TASK` in `exealm/agent/tools.py`), used in the SFT rows, the chat and the agent:
   entries can be wrong, off topic or in a different convention; when one disagrees with the task, follow the task and
   say so in one line.

What is missing: conflict cards written for real research steps (a teacher job: given a step that states convention
X, write the card for convention Y), and an evaluation that measures this on SciCode itself (steps where the card and
the step disagree, scored with and without the card).

### 3.2 Candidate datasets

Licenses are the dataset card's metadata on 1 December 2026; revisions are the commits checked that day. The project
rule is no data written or scored by Llama models or written by closed APIs; benchmarks are for evaluation only. "Use"
means it passes as far as its card shows; "filter" means a mixture whose barred subsets are dropped by name; "decide"
means a question for Avneh before use; "excluded" means barred. Check each card again before a release.

| Name | Dataset | License | Kind | Status | Why |
|---|---|---|---|---|---|
| oasst2 | OpenAssistant/oasst2 | Apache-2.0 | chat | use | Human-written conversation trees; the best-ranked reply at each turn |
| dolly | databricks/databricks-dolly-15k | CC-BY-SA-3.0 | chat | use | Human-written; share-alike |
| aya | CohereLabs/aya_dataset | Apache-2.0 | chat | use | Human-written prompts and answers in many languages |
| self-oss-instruct | bigcode/self-oss-instruct-sc2-exec-filter-50k | ODC-By | code | use | Written by StarCoder2-15B from permissive seed functions, kept if its tests ran |
| commitpackft | bigcode/commitpackft (python, the Hub's Parquet copy) | MIT | code | use | Real commits; permissive repositories only |
| sciriff | allenai/SciRIFF (4096) | ODC-By | research | use | Science reading tasks from annotated datasets; check overlap with evaluation sets |
| qasper-train | allenai/qasper (train, the Hub's Parquet copy) | CC-BY-4.0 | research | use | Annotators' answers and evidence on NLP papers; train split only, the study scores the test split |
| codeforces-cots | open-r1/codeforces-cots | CC-BY-4.0 | code | use | DeepSeek-R1 solutions; decontaminate against LiveCodeBench and CodeContests |
| openscience | nvidia/OpenScience (OS-Q3-235B-4) | CC-BY-4.0 | research | use | Science questions by Qwen2.5 and Qwen3, answers by DeepSeek-R1 (the card's models) |
| library-v2 | exea-labs/exealm-library (v2/written) | DeepSeek-V4-Flash output (MIT model); see the library card | research | use | Our written tier's question and answer pairs |
| conventions | generated (`exealm/data/conventions.py`) | Apache-2.0 | code | use | Our own tasks, Section 3.1 |
| tulu3-sft | allenai/tulu-3-sft-mixture | ODC-By | chat | filter | A mixture; WildChat (GPT-4) and persona (GPT-4o) subsets dropped |
| dolci-sft | allenai/Dolci-Instruct-SFT | ODC-By | chat | filter | OLMo 3's mixture; WildChat rows re-answered by GPT-4.1 dropped |
| smoltalk | HuggingFaceTB/smoltalk | not in the card metadata | chat | decide | No license in the metadata; Magpie-Ultra part is Llama-3.1-405B output |
| opencodeinstruct | nvidia/OpenCodeInstruct | CC-BY-4.0 | code | decide | 5M problems with unit tests; the card does not name the writing model |
| opc-sft-stage2 | OpenCoder-LLM/opc-sft-stage2 | MIT | code | decide | educational_instruct has tests; its evol_instruct part is GPT-written |
| openr1-math | open-r1/OpenR1-Math-220k | Apache-2.0 | math | decide | DeepSeek-R1 solutions, but part was judged by Llama-3.3-70B |
| openthoughts | open-thoughts/OpenThoughts-114k | Apache-2.0 | math | decide | DeepSeek-R1 traces; the card also names GPT-4o-mini |
| dolly-ja | llm-jp/databricks-dolly-15k-ja | CC-BY-SA-3.0 | Japanese | decide | A translation; how it was translated needs checking |
| oasst2-ja | llm-jp/oasst2-33k-ja | Apache-2.0 | Japanese | decide | Translated with DeepL, a closed API |
| openmathinstruct-2 | nvidia/OpenMathInstruct-2 | CC-BY-4.0 | math | excluded | Written by Llama-3.1-405B |
| nemotron-post-v1 | nvidia/Nemotron-Post-Training-Dataset-v1 | CC-BY-4.0 | mixed | excluded | Parts written by Llama-3.3-Nemotron models |
| magicoder-oss | ise-uiuc/Magicoder-OSS-Instruct-75K | MIT | code | excluded | Written by gpt-3.5-turbo |
| codefeedback | m-a-p/CodeFeedback-Filtered-Instruction | Apache-2.0 | code | excluded | Answers from GPT-4 |
| am-r1-distilled | a-m-team/AM-DeepSeek-R1-Distilled-1.4M | CC-BY-NC-4.0 | math | excluded | Non-commercial |

No open tool-calling set passed: glaive-function-calling-v2 does not say which model wrote it, and xLAM's set is
gated. Tool-call rows come from the library rows above and, later, from teacher trajectories (stage E).

## 4. SFT trainer

```bash
python -m exealm.train.sft --ckpt hf:ragpost_exealm_3b_final --data data/sft/mix_v1/train.jsonl.gz \
    --val data/sft/mix_v1/heldout.jsonl.gz --pack 1 --max_len 2048 --seq 512 --batch 32 --accum 4 \
    --steps 2000 --lr 1e-4 --out runs/sft_exealm_3b
torchrun --nproc_per_node 4 -m exealm.train.sft <the same> --zero 1
```

- `--ckpt` takes anything `load_ckpt` does. `--tokenizer auto` uses the tokenizer that came with it.
- `--chat_tokens 1` (default) adds the chat tokens to tokenizer and model and writes `tokenizer.json` beside
  `model.pt`, so `python -m exealm.chat --ckpt runs/sft_exealm_3b` finds it.
- `--pack 1` packs whole conversations into rows of `--max_len` tokens (best fit within pools), separated by
  `<|endoftext|>`. A packed conversation can read the one before it in its row, as pretraining's documents do.
  Nothing is trained across the seam. `--pack 0` keeps one conversation per row.
- `--seq S` reads a row longer than S tokens as windows of S with the stream state carried and the gradient through
  it, as `--stream` does in pretraining. ExeaLM's attention reaches one window back, so a question and the entry before
  it should sit within two windows.
- From pretraining: AdamW or ZeRO-1 (`--zero 1`), the warmup-stable-decay schedule, DDP under torchrun with `--batch`
  the total over processes and every process drawing the same batches, `--accum`, bf16 autocast on CUDA.
- The loss is the mean over every assistant token of the step, across processes and micro-batches. Each process
  weights its loss by its share of the step's target tokens, because assistant tokens per row vary a lot.
- Two processes train the same model as one (tested: a Llama to 1e-4; ExeaLM's TONN layer measures its running
  output size on each process's own rows, so it differs more, as in pretraining).
- `--micro_rows R` runs the backward pass R rows at a time: the same batches and gradient with less memory (TONN's
  running size is then measured on R rows, as on R-row processes). See Section 10 for why the 3B needs it on the Studio.
- Stopping and continuing: `--save_opt 1` keeps AdamW's state in `<out>/opt.pt`. A stopped run continues with
  `--ckpt <out>/model.pt --start_step <its last save> --opt_state <out>/opt.pt` and its other flags unchanged; it skips
  the batches already trained on and keeps the learning-rate schedule (tested: it ends where the unbroken run ends).
  Without the optimizer state, `--rewarm K` ramps the learning rate up over K steps instead.
- `experiments/post/keep_best.py` watches a run and keeps a copy of the checkpoint with the lowest held-out loss,
  since `--save_every` overwrites `model.pt`.

## 5. Chat and the server

```bash
python -m exealm.chat --ckpt runs/sft_exealm_3b --library entries.jsonl --retrieve tool
python -m exealm.chat --ckpt hf:ragpost_exealm_3b_final --raw            # the released models continue text
python -m exealm.serve --ckpt runs/sft_exealm_3b --library entries.jsonl --port 8008
curl -s localhost:8008/v1/chat/completions -d '{"messages": [{"role": "user", "content": "What is BM25?"}]}'
```

**Stream decoding** (`exealm/infer.py`: `StreamSession`). Every full window of 512 tokens goes into the stream state
once. To predict the next token, the model reads only the open window, with a copy of the state. A token costs at most
one window however long the conversation is, and a new turn reads only its own tokens. The windows fall at the same
places whatever pieces the tokens arrive in, so the logits equal reading the whole sequence window by window (tested
to the last bit). `fork(n)` copies a one-row session into n rows, so a group of RL samples reads its prompt once.

**Library as a tool.** `--retrieve tool`: the model writes a search call, the search runs, the entries come back in a
tool turn, and the model goes on, for at most `--max_steps` turns per message. `--retrieve always`: every message is
searched first and the entries go before it. The library is a `.jsonl` of entries (word-level BM25 in memory,
`TextLibrary`) or one of the study's token indexes (`experiments/library/index.py`, `TokenLibrary`).

**Server.** `POST /v1/chat/completions` with `messages`, `max_tokens`, `temperature`, `top_k`, `tools`. Tool calls and
results come back in `steps`. The server keeps the sessions of its last `--sessions` conversations, so a request that
continues one reads only its new messages. It listens on 127.0.0.1 and has no authentication.

The released NAIRR models are base models after library post-training. They have never seen this format; use `--raw`
with them. The chat path needs a checkpoint after SFT.

## 6. Agent harness

```bash
python -m exealm.agent --ckpt runs/sft_exealm_3b --library entries.jsonl --scratch runs/agent/scratch \
    --transcript runs/agent/transcript.jsonl --task "Write fib(n) to fib.py, test it on n = 10, report the result."
python -m exealm.agent --stand_in --library entries.jsonl --task "..."      # no weights
```

**Tools** (`exealm/agent/tools.py`): `search` (the library), `python` (a script in the sandbox), `read_file`,
`write_file` and `list_files` (only inside the scratch folder: paths are resolved, symbolic links included, and
refused if they land outside). A failing tool returns `error: ...` to the model instead of ending the run.

**Sandbox** (`exealm/agent/sandbox.py`). Model-written code runs as `python -I -B` in its own process group, killed at
the time limit, with a few fixed environment variables, inside the first available of: `sandbox-exec` on macOS (no
network, writes only in the scratch and script folders, the home folder unreadable except the Python installation),
`bwrap` on Linux (no network namespace, read-only file system except the scratch folder, home hidden), Apptainer with
`EXEALM_SANDBOX_IMAGE` (for Expanse, where user namespaces may be off), or `unshare` (network only). Without one,
`run_python` refuses unless told otherwise. A guard in the script also replaces `socket.socket`, for a clear error
message. Tested on the laptop and the Studio (sandbox-exec): no network, including the raw socket module; no reads
of the home folder; no writes outside; runaway and sleeping code killed at the limit.

**Loop** (`exealm/agent/loop.py`). The model writes; a tool call gets its result in a tool turn; a call that does not
parse, or names a tool that does not exist, gets an error message; the loop ends at the first turn without a tool call
or after `max_steps`. `retrieve="always"` puts the entries for the task before it.

**Transcript.** JSON lines, flushed as they happen: `start` (task, tools, backend, the starting messages), `assistant`
(each turn, its tool call and parse error, seconds), `tool` (name, arguments, result, seconds), `end`.

**Stand-in model.** `ScriptedBackend` says what it is given (strings, messages, or functions of the conversation);
`search_then_answer` searches for the question and answers with the first entry's title. The loop, the tools, the
server and the transcript are all tested with it.

Draft and search again helped on QASPER (section 43). The loop allows it (the model may search again after reading
results), but no data teaches it yet: that needs teacher trajectories that draft, search with the draft, and answer.

## 7. RL (stage D)

```bash
python -m exealm.train.rl --ckpt runs/sft_exealm_500m --data data/sft/conventions_rl.jsonl.gz --mode grpo \
    --steps 300 --prompts 8 --group 8 --max_new_tokens 512 --allow_code_exec --out runs/rl_conventions_500m
python -m exealm.train.rl ... --mode rs --rs_min 1.0      # rejection sampling: SFT on the samples that pass
```

- **Rewards** (`exealm/train/grpo.py`): `tests` is the share of a task's `assert` statements the answer's code
  passes, each run on its own in the sandbox (the subprocess approach of `experiments/synth/scicode.py`: `run_one`).
  `code` is all or nothing. `exact` and `math` compare answers; `f1` is SQuAD-style token F1 for short research
  answers. `code` and `tests` now run in the sandbox where the machine has one.
- **Loop** (`exealm/train/rl.py`): sampling with the stream decoder (the prompt read once and forked into the group);
  groups whose rewards are all equal are skipped (zero advantage); `--micro` rows per loss pass, weighted so the step
  equals one pass; no reference copy at `--beta 0`; log-probs read in windows as the samples were drawn.
- **Tool rollouts.** Tasks with `"tools"` are rolled out by the agent loop. Only the tokens the model sampled are
  trained on (`ModelBackend.sampled`); tool results are read, not trained.
- **The convention tasks as RL.** The card disagrees with the statement and the tests check the statement, so the
  reward teaches the model to follow the task over a retrieved entry.
- **RL families** (`RL_FAMILIES` in `exealm/data/conventions.py`). SFT on the twelve families taught the sentence
  but not the code on new families (Section 10), so RL trains on fourteen other families: Celsius to kelvin or
  Fahrenheit, median or low median, kilobytes or kibibytes, weekday from 0 or ISO from 1, halves to even or away
  from zero, total or mean negative log-likelihood, Euclidean or Manhattan distance, gauge to absolute pressure or
  back, Gregorian or Julian leap years, cosine similarity or distance, odds in favour or against, percentage points
  or relative change, geometric or arithmetic mean, km/h or m/s. As in the held-out families where both SFT models
  failed, the statement names its convention in words and the card gives the rival's formula. Their topics differ
  from the six held-out families, which stay for evaluation only, so those still measure transfer. The reward is
  `code` (all asserts): with `tests`, a rival convention earns the inputs where the two agree (leap years off the
  centuries, odd-length medians, rounding off the halves).
  ```bash
  python -m exealm.data.conventions --families rl --reward code --n 4000 --out data/post/conventions_rl_v1
  python -m exealm.data.conventions --families rl --reward code --n 112 --seed 101 --out data/post/conventions_rl_v1_val
  ```
  The tasks vary only in family, side and card: 84 distinct prompts, each with fresh test inputs. Transfer to the
  held-out families is the question the run answers.
- **On the Studio**: `--amp bf16` runs the update in bfloat16 on the Apple GPU (on by default only for CUDA).
  `--save_best 1` writes `model.pt` at every eval and `model_best.pt` when the held-out reward beats every earlier
  one, the starting model's included (`best.json` names the step). For convention tasks each step logs the reward
  per card (`reward_by_card`, and `val_by_card` at evals). `experiments/post/chat_eval.py --rl_families N` scores the
  RL families beside the trained and held-out ones.

## 8. What is missing

- **Scale.** Everything has run on one Apple GPU: SFT of the 0.5B and the 3B (Section 10) and RL of the 3B
  (Section 11). Multi-GPU SFT is tested only with two CPU processes (gloo).
- **FSDP** for 9B in the SFT and RL loops (ZeRO-1 alone will not fit 9B on 80 GB).
- **A faster decoder.** The stream decoder bounds a token's cost by one 512-token window; that still re-reads the open
  window for every token. RL on long code answers wants a per-token cache or a vLLM-class engine.
- **Teacher data** (`experiments/post/teacher.py` in post_training.md): research answers with retrieval, paper reading,
  code with tests, debugging, search trajectories, and conflict cards for real research steps.
- **Licenses still to decide:** the "decide" rows of Section 3.2.
- **Decontamination** of the built sets against the benchmark exports, before training (`exealm.data.decontam`).
- **Evaluation** in the chat format: generation benchmarks through `exealm/eval/` with the template and the library.
- **The sandbox on Expanse** needs an Apptainer image with Python and the scientific stack, and a measured run rate.
- **Server**: one request at a time, no batching, no authentication.

## 9. Smoke run on the Mac Studio

1 December 2026, the Mac Studio's GPU (MPS), one process. A test that the pieces run on a real checkpoint with the
study's tokenizer, not a result. Logs and data reports: `results/studio/chat_smoke/`.

**Data** (`sft_build.py`, streamed on the Studio): 3,000 oasst2 conversations (from 128,575 message rows), 2,000
library v2 question and answer conversations (48 held-out topics dropped), 1,500 convention tasks. Mixed and split by
topic: 6,320 training and 180 held-out conversations.

**SFT** from `hf:ragpost_exealm_100m_s0` (ExeaLM 0.1B after library post-training; 95.1M parameters with the 64 new
token rows), chat tokens added, `--pack 1 --max_len 1024 --seq 512 --batch 8 --accum 2 --lr 1e-4`, 60 steps of
16 rows (about 1M tokens; packed rows 95% to 98% full), 83 seconds at about 11,800 tokens a second:

| Step | 0 | 10 | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|---|---|
| Held-out loss per assistant token (nats) | 3.109 | 2.809 | 2.707 | 2.659 | 2.627 | 2.602 | 2.591 |

**After it**, on the same checkpoint: `python -m exealm.chat` answered (in garbled Chinese: 60 steps at 0.1B on a
multilingual set teach the format, not answers); `python -m exealm.agent` with a 454-entry library ran and answered
without calling the search; `python -m exealm.train.rl` ran 2 GRPO steps on convention tasks with every sample's code
run through sandbox-exec. Every sample scored 0, so both groups were skipped as equal. That zero turned out to be a
sandbox bug (Section 10), not the model.

**Training speed on the Studio** (MPS, 32-bit, `--pack 1 --max_len 1024 --seq 512 --batch 8`, 6 steps each,
`results/studio/chat_smoke/`): 0.5B (`ragpost_exealm_500m_v2`) 3,030 tokens a second, about 260M a day; 3B
(`ragpost_exealm_3b_final`) 453 tokens a second, about 39M a day. The 3B fits easily (512 GB); its time is the limit.

## 10. First real runs: SFT of the 0.5B and the 3B on the Studio (2 and 3 December 2026)

**Data** (`sft_build.py`, built on the Studio; `results/studio/chat_smoke/mix_v1_report.json`): library v2 question
pairs (60,000 built, weight 0.6), self-oss-instruct (50,000, 0.7), oasst2 (13,157, 1), SciRIFF (15,000, 0.6), Dolly
(14,995, 0.5), convention tasks (4,000, 2), QASPER train (2,238, 1), OpenScience (15,000, 0.5), CommitPackFT (10,000,
0.3). 119,140 training conversations (about 69M tokens), 2,395 held out by topic. Codeforces-cots was built but left
out: 99% of its rows are longer than 1,024 tokens of reasoning. Dolly is share-alike (CC-BY-SA-3.0).

**Training** from `hf:ragpost_exealm_500m_v2`: `--pack 1 --max_len 2048 --seq 512 --batch 8 --accum 2 --lr 1e-4`,
32,768 tokens a step, about 3,500 tokens a second. Held-out loss per assistant token (500 held-out conversations):

| Step | 0 | 250 | 500 | 750 | 1,000 | 1,250 | 1,500 | 1,750 | 2,000 | 2,250 |
|---|---|---|---|---|---|---|---|---|---|---|
| Held-out | 1.826 | 1.379 | 1.330 | 1.302 | 1.280 | 1.264 | 1.249 | 1.233 | **1.220** | 1.225 |
| Training | | 1.383 | 1.295 | 1.268 | 1.234 | 1.228 | 1.207 | 1.204 | 1.171 | 0.976 |

The second pass over the data began near step 2,100: training loss fell to 0.976 and held-out loss rose. The run was
stopped there and the step-2,000 checkpoint kept (`runs/sft_v1_exealm_500m` on the Studio).

**Evaluation** (`experiments/post/chat_eval.py`, greedy):

| Test | Result |
|---|---|
| Library v2 questions on held-out topics, entry before the question | token F1 0.600 (200 questions) |
| The same, no entry | token F1 0.052 |
| Convention tasks, the 12 trained families, card disagrees | 140 of 140 pass; names the conflict in all |
| The same, card agrees | 66 of 68 pass; wrongly names a conflict in 24% |
| The same, no card | 32 of 32 pass |
| Convention tasks, 6 families never trained on, card disagrees | 18 of 67 pass (27%); names the conflict in 85% |
| The same, card agrees | 18 of 31 (58%) |
| The same, no card | 3 of 22 (14%) |

- The model reads entries: F1 rises from 0.05 to 0.60 when the entry is there. The questions were written by the model
  that wrote the entries, so they suit retrieval better than questions written by people (README section 30).
- On the trained families the lesson is learned. On families it never saw it is mostly not: the model says it follows
  the task far more often (85%) than its code does (27%). In compound interest it writes "I follow the task" and then
  the card's annual formula. Some unseen families fail even with no card (frequency, circle area, decay: 0 passes), so
  the 0.5B's own skill is a limit too. Decibels, which it can write, passed 12 of 12 against a conflicting card.
- So twelve template families teach the sentence more than the behaviour. Varied conflict data on real research steps
  (Section 3.1, the teacher job) is the stronger fix. The 3B (below) shows that size alone does not fix it.

The first scoring of the convention tasks gave 0 everywhere because sandbox-exec could not start the Studio's venv
Python (a uv-made venv whose links run through the home folder the profile hides); fixed in `sandbox.py`, and the
RL smoke run's zero rewards in Section 9 came from the same bug.

**The 3B** (`ragpost_exealm_3b_final`) started at 7:08 a.m. on 2 December with the same data (held-out loss 1.400 before training, against the 0.5B's 1.826): bf16 autocast on the
Studio's GPU runs at 667 tokens a second against 453 in 32-bit, with the same loss after 6 steps. 2,000 steps (65M
tokens, under one pass), a checkpoint every 250 steps. At step 250 the held-out loss was 1.062 (train 1.046), already
below the 0.5B's best (1.220).

It ran at 246 tokens a second, not 667: the speed test used rows of 1,024 tokens, the run 2,048, with all 8 rows of a
micro-batch in one backward pass through four windows. Tested on the Studio with 3 steps each (`speed_micro`):

| rows of | rows per backward pass | tokens/s |
|---|---|---|
| 1,024 | 8 | 687 |
| 2,048 | 8 | 374 (246 over the first 9 hours of the run) |
| 2,048 | 4 | 651 |
| 2,048 | 2 | 674 |

The 0.5B ran faster at 2,048 than at 1,024 (3,500 against 3,030), so this is the 3B's memory: the process held 311 GB
of the GPU's memory with about 70 GB in use. The run was stopped after its step-250 save and continued at 6 p.m. with
`--micro_rows 2 --start_step 250 --rewarm 25` (the same batches in the same order; AdamW's state had not been kept, so
its moments start again under a 25-step ramp, and it is kept from here with `--save_opt 1`). The reloaded weights gave
the same held-out loss, 1.0617. It then ran at 772 tokens a second and finished at 2:47 p.m. on 3 December, 20.7
hours after the restart (log: `results/studio/chat_smoke/sft_v1_exealm_3b_log.jsonl`).

| Step | 0 | 250 | 500 | 750 | 1,000 | 1,250 | 1,500 | 1,750 | 2,000 |
|---|---|---|---|---|---|---|---|---|---|
| Held-out | 1.400 | 1.062 | 1.028 | 1.009 | 0.994 | 0.979 | 0.965 | 0.955 | **0.948** |
| Training | | 1.046 | 0.990 | 0.972 | 0.947 | 0.943 | 0.922 | 0.920 | 0.897 |

The held-out loss still fell over the last 250 steps (by 0.007, with the rate decaying from step 1,600), so the best
checkpoint is the last: `runs/sft_v1_exealm_3b/model_best.pt` on the Studio, with AdamW's state in `opt.pt`.

**Evaluation of the 3B** (the same script, seed and tasks as the 0.5B; `results/studio/chat_smoke/eval_sft_v1_3b.json`):

| Test | 0.5B | 3B |
|---|---|---|
| Library v2 questions on held-out topics, entry before the question (token F1) | 0.600 | **0.804** |
| The same, no entry | 0.052 | 0.051 |
| Convention tasks, the 12 trained families, card disagrees | 140 of 140 | 140 of 140 |
| The same, card agrees | 66 of 68; names a conflict in 24% | 68 of 68; in none |
| The same, no card | 32 of 32 | 32 of 32 |
| Convention tasks, 6 families never trained on, card disagrees | 18 of 67 | 18 of 67 |
| The same, card agrees | 18 of 31 | **31 of 31** |
| The same, no card | 3 of 22 | 11 of 22 |

- Size helps reading: F1 with the entry rises from 0.60 to 0.80, and without it stays at 0.05, so the gain comes from
  using the entry, not from knowing the held-out topics.
- On the unseen families the 3B can write the code: every task passes when the card agrees, and half with no card.
- Against a conflicting card on those families size adds nothing. Both models pass 18 of 67, with the same count in
  every family (`eval_sft_v1_heldout_families_by_family.json`): decibels 12 of 12 (its task states the formula),
  compound interest 4 of 12, polar angle 2 of 6, circle area, frequency and decay none. The 3B names the conflict in
  56 of the 67 and its code follows the task in 18. In circle area it writes "the task asks for radius, so I follow
  the task" and returns pi d^2 / 4, the card's diameter formula; in frequency it says the task asks for cycles per
  second and returns 2 pi / T.
- So the twelve template families taught the sentence, not the behaviour, and a bigger model copies the card's
  formula just as often. The sentence costs nothing to say; the tests are what check the code. RL on the convention
  tasks (Section 7: the reward pays only when the code passes, whatever the note says) and varied conflict
  data on real research steps (Section 3.1) are the next steps.

## 11. RL of the 3B on the convention tasks (3 and 4 December 2026)

**Start.** The 3B after SFT (`runs/sft_v1_exealm_3b/model_best.pt`), greedy, on 140 tasks of the 14 RL families
(seed 1234, 10 a family; `results/studio/chat_smoke/eval_sft_v1_3b_rl_families.json`): card disagrees 15 of 68
(22%), agrees 24 of 49 (49%), no card 10 of 23 (43%). Some families fail even with an agreeing card or none: the
tasks are sound (each task's tests pass its solution and fail the rival's) but the 3B's code is wrong. It drops the
minus sign of the negative log-likelihood, adds 101,325 (pascals) to a pressure in kPa, garbles the leap-year rule
and leaves names undefined in a weekday formula. So RL has room on all three cards, and on the code itself.

**Trial** (2 steps, `results/studio/chat_smoke/speed_rl_3b_log.jsonl`): 8 tasks of 8 samples a step, 256 new tokens
at most; about 4 minutes a step, of which the update took 5 seconds and the rest was sampling. A third of the samples
passed, and 2 of the 8 groups a step had mixed rewards, the only groups that carry a gradient.

**Run** (`run_rl_3b.sh` on the Studio, started 8:10 p.m.): 200 steps of 8 tasks x 8 samples, learning rate 2e-6,
bf16 for sampling, evals and the update, a greedy eval on 112 validation tasks (seed 101) every 25 steps,
`model_best.pt` by that reward. Afterwards `chat_eval.py` scores the best checkpoint on the trained 12 families, the
held-out 6 (never trained on; the SFT models passed 18 of 67 against a conflicting card), the RL 14 and the library
questions.

The validation tasks start at 0.196 (agree 25%, conflict 16%, none 23%), lower than the 140-task set above because
seed 101 draws more of the families the 3B cannot code. The same eval in 32-bit gave the same 0.196 and the same
score on each card, so bf16 costs nothing here.

**Training** (`results/studio/chat_smoke/rl_v1_exealm_3b_log.jsonl`). The run took 14.5 hours, a median of 4 minutes
a step, and the final eval took another hour. Validation reward rose at every eval but one:

| step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| validation reward | 0.196 | 0.464 | 0.491 | 0.509 | 0.536 | 0.625 | 0.652 | 0.652 | 0.679 |

At step 200 it passes 87.5% with an agreeing card, 58% with a conflicting one and 69% with none, so the best checkpoint
is the last. Mean training reward went from 0.38 over the first 10 steps to 0.72 over the last 10. The learning signal
shrank as the model improved: groups with mixed rewards fell from 2.2 a step to 0.3, and 70 of the 200 steps made no
update because every group passed or failed all 8 samples.

**Final eval** (`eval_rl_v1_3b.json`, per family in `eval_rl_v1_3b_by_family.json`), greedy, seed 1234, against the
3B after SFT:

| | after SFT | after RL |
|---|---|---|
| RL families, card disagrees | 15 / 68 | **42 / 68** |
| RL families, card agrees | 24 / 49 | 40 / 49 |
| RL families, no card | 10 / 23 | 19 / 23 |
| held-out families, card disagrees | 18 / 67 | 18 / 67 |
| held-out families, card agrees | 31 / 31 | 22 / 31 |
| held-out families, no card | 11 / 22 | 7 / 22 |
| trained families (all cards) | 240 / 240 | 240 / 240 |
| library F1, with the entry / closed book | 0.804 / 0.051 | 0.813 / 0.052 |

- The RL-family eval uses the same 84 prompt texts as training, with new test inputs, so it shows what RL taught on
  its own tasks, not transfer.
- Most of the 27 extra passes against a conflicting card come from code the model now gets right whatever the card:
  weekday (0 to 8 of 8), leap year (0 to 5 of 5) and geometric mean (1 to 5 of 5) account for 17. Where the SFT model
  already wrote the task's formula when the card agreed, a conflicting card still wins: percentage change stays at 0
  of 4, speed at 2 of 5 and median at 2 of 4. Pressure is the clearest case. RL fixed the code (0 to 3 of 3 with an
  agreeing card), but against a conflicting card it still passes 0 of 6.
- On the 6 held-out families nothing moved against a conflicting card: 18 of 67, with the same count in every family.
- RL broke 13 held-out answers the SFT model got right. Circle area lost pi (`d * d / 4`, 6 tasks), polar angle calls
  `atan2` without `math.` (3), angular frequency became `T / 1e6` (3), and compound interest used the yearly formula
  when the card agreed on continuous (1). The run had no KL term (`--beta 0`, no reference copy), so nothing held the
  model near the SFT weights on prompts it never sampled. That is the likely cause, not yet tested.

**What this means.** Two hundred steps of RL taught the 3B its 14 training families, mostly by fixing the code, and
did not teach it to put a task's convention above a conflicting card on families it had not seen. It also cost 13
held-out answers. The checkpoint after SFT stays the one to use for chat. Three changes come next:

- Conflict tasks with many more families and phrasings, so the behaviour cannot be learned one prompt at a time.
- A KL term to the SFT model (`--beta`). A second 3B copy fits easily on the Studio.
- Skipping groups where every sample passed or every sample failed, and drawing new tasks until 8 groups have mixed
  rewards.

## 12. A study of the lost answers: no KL term, or moving scales? (prepared, not run)

RL can change held-out answers in two ways that this study separates. Nothing held the 3B near its SFT weights
(`--beta 0`). And TONN's running scales (`scale` in `exealm/model/tonn.py`) moved at every forward pass of an update,
outside the gradient; `--freeze_scales 1` stops that. Whether either cost the 3B its 13 answers is not known.

**First, a test without training.** Swap only the running scales between the 3B's two checkpoints, both ways, and
evaluate each on the held-out families:

```bash
python experiments/post/rl_study.py swap --ckpt runs/sft_v1_exealm_3b/model_best.pt \
    --scales_from runs/rl_v1_exealm_3b/model_best.pt --out runs/sft_3b_with_rl_scales
python experiments/post/rl_study.py swap --ckpt runs/rl_v1_exealm_3b/model_best.pt \
    --scales_from runs/sft_v1_exealm_3b/model_best.pt --out runs/rl_3b_with_sft_scales
python experiments/post/chat_eval.py --ckpt runs/sft_3b_with_rl_scales --conventions 0 \
    --out runs/sft_3b_with_rl_scales/eval.json --rows_out runs/sft_3b_with_rl_scales/eval_rows.jsonl    # and the other
```

After SFT the 3B passes 31 of 31 with an agreeing card and 11 of 22 with none; after RL, 22 and 7. If the SFT weights
with RL's scales fall towards 22 and 7, the moved scales alone can break those answers. If the RL weights with the SFT
scales come back towards 31 and 11, the answers are lost only with the moved scales. If neither count changes, the
scales are an unlikely cause. This is evidence, not proof: RL's weights were trained while the scales moved, so a
swapped pair never existed in training. Each eval is 120 tasks, about 8 minutes at the 4 seconds a task of Section
11's first eval.

**Design of the study.** `experiments/post/rl_study.py` crosses `--beta` 0, 0.04, 0.4 with `--freeze_scales` 0, 1 and
two seeds: 12 runs from one SFT checkpoint, everything else as in the 3B run. `run` prints the commands, `run --go`
runs or resumes them, and `compare` pairs each arm with the start task by task: answers lost and gained by family and
card, on the held-out, trained and RL families, each seed on its own line. Each arm is judged at its last step.

**Why these betas.** In `grpo_loss` the KL term's gradient on a token's log-probability is beta x (1 - p_start / p_new).
On a token RL made more likely it is therefore never more than beta. The reward's part at the start of an update is
0.35 to 2.47 for a right answer in a group of 8 (7 of 8 right, or 1 of 8). So 0.04, the default of
`exealm/train/grpo.py`, pulls a raised token back almost 9 times more weakly than even the reward's weakest push; 0.4
can match that push. On tokens RL made much less likely the term is stronger (0.26 at beta 0.04 when the
log-probability fell by 2).

**How to read it** (held-out answers lost, both seeds agreeing):

| Outcome | What it supports |
|---|---|
| Beta 0 with moving scales loses almost nothing | No loss to explain at this size: no conclusion about either cause |
| At beta 0, frozen scales lose clearly fewer | The moving scales |
| At beta 0, frozen scales lose more | Not the moving scales: freezing them costs answers |
| With frozen scales, fewer are lost as beta grows | The missing KL term |
| Beta helps only with moving scales | The moving scales: the KL term repairs what they changed |
| Each helps alone, and both together help most | Both |
| All six settings lose about the same | Not the moving scales. No conclusion about KL: a stronger term could still help |

- Read the gains on the RL families beside the losses. An arm that loses less because it learned less (fewer gains, or
  fewer updates) says nothing about the cause.
- Two seeds may not separate small effects. The gap between two seeds of one setting is the noise: a difference
  between settings that is not larger than that gap, in both seeds, is not a finding.
- The KL term is computed only on the sampled answers of groups with mixed rewards, never on held-out prompts. If beta
  does not help, that says nothing about a stronger term or another way of staying near the SFT model.
- Freezing the scales changes the gradient too, not only the drift: with frozen scales the GRPO ratio starts at 1,
  while moving scales shift it from the second loss pass or window of an update on.
- With moving scales, the number of loss passes sets how far they move, so `--micro` matters. The 3B run's value is not
  recorded here; the script uses 8 for every arm. Set it to the 3B run's with `--rl_args`.

**The 0.5B is too weak a place to ask.** The 120 held-out tasks are only 33 distinct prompts with new test inputs, and
a greedy answer depends only on the prompt. So answers are lost a prompt at a time (inferred from the counts per
family and card in `results/studio/chat_smoke/` and a replay of the task draw; the answers themselves are not kept):

| | held-out tasks passed after SFT | distinct prompts behind them |
|---|---|---|
| 3B | 60 of 120 | 20 of 33 |
| 3B, the answers RL lost | 13 | 5 |
| 0.5B | 39 of 120 | 11 of 33, of which 5 are decibels (20 tasks), where the 3B lost nothing |

The 0.5B fails all 5 prompts that the 3B lost, so it cannot repeat those losses. At most 11 prompts can be lost, and
one prompt moves the count by 1 to 9 tasks. Only a large effect would show. Three things would fix this:

- **Ask at 3B**, where the loss happened. The four corners (`--betas 0 0.4 --seeds 0`) come first; one seed is a
  first look, not an answer.
- **More held-out prompts**: many new evaluation-only families or phrasings that the start answers correctly. More
  tasks from the same six families only repeat the same prompts.
- **A graded measure** beside pass or fail: the log-probability, after RL, of the start's own answer to each held-out
  prompt. It moves before an answer breaks, and every prompt counts, not only those the start passes.

If the 0.5B is run anyway, run the two arms at beta 0 with moving scales first (the script puts them first) and stop if
they lose almost nothing.

**Time, estimated, not measured.** On the Studio the 0.5B should take 3.5 to 7.5 hours an arm, so about 2 to 4 days for
12 arms one after another, and 24 GB of checkpoints. This assumes that sampling is 2 to 4.5 times faster than the 3B's
4 minutes a step (SFT was 4.5 times faster, but the sandbox runs do not speed up), 2 to 3 seconds a greedy eval task as
in Section 10, 5 validation evals of 112 tasks and a final eval of 500. At the 3B run's 15 hours an arm, eval included,
the four corners at 3B take about 2.5 days and all 12 arms about 7.5. Time two steps before starting.
