---
license: apache-2.0
language:
- en
- ja
tags:
- exealm
- tonn
- research
- code
- nairr
---

# ExeaLM: models from the NAIRR Pilot scaling study

Exea Labs trains ExeaLM, a language model for research and code, on H100 hours from the National AI Research Resource
(NAIRR) Pilot at the San Diego Supercomputer Center (Expanse). This repository holds the study's finished models:
ExeaLM and the baselines it is compared with, trained on the same data, the same tokens and the same recipe, so the
comparison is between designs. They are small research models (0.1B to 3B parameters, 0.4B to 11.2B training
tokens), base language models that continue text. They are not chat assistants and not tuned for safety.

Code, data recipe, every result and its caveats: [github.com/exea-labs/ExeaLM](https://github.com/exea-labs/ExeaLM/tree/nairr)
(`results/expanse/README.md`). Training data: [exea-labs/exealm-pretrain](https://huggingface.co/datasets/exea-labs/exealm-pretrain).
Research notes: [blog.exealabs.org](https://blog.exealabs.org).

## The designs

| Folder prefix | Model |
|---|---|
| `exealm_` | ExeaLM: attention layers with a gate, QK-norm, value residual and XSA, and one TONN layer (searched signal-processing circuits) at the middle layer; reads streams of four windows in the last 20% of training |
| `exealm_nostream_` | the same, trained without the stream phase |
| `exealm_mix20_`, `exealm_mix40_` | the stream phase mixing streams with windows alone, over the last 20% or 40% (the recipe from 26 November on) |
| `distill_` | 30% of the pretraining tokens written by Qwen3.5-9B-Base (a test: no gain at 0.1B) |
| `strongllama_` | the same attention everywhere and no TONN layer: what the TONN layer adds |
| `qwen_` | our build of the Qwen3.5 design: Gated DeltaNet in 3 of every 4 layers, gated attention with QK-norm in the 4th |
| `llama_` | a plain Llama |
| `libpost_`, `ragpost_`, `boardpost_` | post-training tests: a distilled library with retrieval, and agents sharing a board |
| `ragpost_*_v2` | 3,000 steps of post-training to read library v2 (an entry by DeepSeek-V4-Flash and a passage of real text, found by a keyword search, before each question). `ragpost_exealm_3b_v2` and `ragpost_qwen_3b_v2` start from the 3B pair a third of the way through pretraining, frozen at the same moment (4.3B and 4.1B tokens) |
| `*_3b_4.1x_s0`, `ragpost_*_3b_final` | the finished 3B pair (45,688 steps, 11.2B tokens each, one seed), and each after the same library v2 post-training (3,000 steps, 197M tokens) |

Names end in the size (`100m`, `250m`, `500m`, `3b`), the tokens per parameter (`4.1x`, `20x`, `111x`) and the seed
(`s0` to `s2`).

## Results so far (bits per byte on 18 held-out sets, lower is better, 3 seeds)

| | ExeaLM | Qwen3.5-style | Plain Llama |
|---|---|---|---|
| 0.1B, windows read alone | **1.157** | 1.190 | 1.200 |
| 0.25B, windows read alone | **1.014** | 1.026 | 1.041 |
| 0.1B, 4,096-token documents read as a stream | **1.096** | 1.157 | 1.584 |
| 0.25B, 4,096-token documents read as a stream | **0.955** | 0.997 | 1.185 |

ExeaLM is ahead of both baselines on all 54 set-and-seed pairs at each size. With a library written by a larger model
and a keyword search, the 0.1B ExeaLM's bits per byte on held-out research questions fall from 1.645 to 0.590. The
GitHub results page has the controls, the failures and what these numbers do not show (among them: the strong-attention
baseline, which matches ExeaLM closely on windows read alone).

Since then (one seed unless stated; the GitHub results page, sections 26 to 41, has every number and its caveats):

- The finished 3B pair (`exealm_3b_4.1x_s0`, `qwen_3b_4.1x_s0`; section 41), at equal steps: ExeaLM is lower on 17 of
  18 held-out sets read alone (0.773 against 0.778), and on all 18 read as long documents (windows 2 to 8: 0.711
  against 0.738, 3.7% lower). Given the document it finds a pass key 3.6 times as often (0.232 against 0.065), and on
  code written by people its bits per byte are 5.4% lower (BigCodeBench) and 4.6% lower (DS-1000). Its training took
  8% longer (91.7 against 84.8 hours on four H100s).

- On held-out documents read as a stream, ExeaLM recalls 14%, 12% and 12% more text last seen more than a window back
  than the Qwen3.5-style model at 0.1B, 0.25B and 0.5B (2 to 3 seeds, p below 1e-40 at each size).
- With library v2, the 0.5B ExeaLM scores 0.282 bits per byte on held-out research questions; the released
  Qwen3.5-9B-Base, shown three worked examples, scores 0.700 without the library and 0.171 with it. On research and
  code questions written by people (QASPER, PubMedQA, BigCodeBench, DS-1000), Qwen3.5-9B is well ahead of our 0.5B
  and 3B.
- At 3B with the same library post-training and equal compute, ExeaLM is ahead of the Qwen3.5-style model on the
  library's held-out questions (0.239 against 0.258) and on 11 of 12 rows of the questions written by people, most on
  code (BigCodeBench 6.5% to 8.5% lower bits per byte).
- At 0.5B trained on 10B tokens (20 per parameter; `*_500m_20x_s0`), ExeaLM is ahead of the Qwen3.5-style model on
  all 18 held-out sets, read alone (0.850 against 0.853) and as a stream (0.791 against 0.817). It recalls 10% more
  text from more than a window back, finds a pass key one window back 42% of the time against never, and is ahead on
  9 of 10 rows of the questions written by people (BigCodeBench 4.4% to 4.8%). The attention-only control
  (`strongllama_500m_20x_s0`) is even with ExeaLM on text and finds the pass key half as often.
- Library post-training lifts the 0.5B ExeaLM's closed-book SciQ from 0.685 to 0.818 and ARC-Easy from 0.396 to
  0.455; 9 of the 4,548 SciQ and ARC questions share any 13-token window with the post-training data.

## Try the 0.1B model with its library

`ragpost_exealm_100m_s0` is the 0.1B ExeaLM trained to read a library entry before a question. A keyword search (BM25)
picks the entry; the model reads it and answers. With the GitHub code:

```bash
git clone -b nairr https://github.com/exea-labs/ExeaLM && cd ExeaLM
pip install torch numpy safetensors tokenizers huggingface_hub
python experiments/library/ask.py                 # random held-out questions, answered with and without the library
python experiments/library/ask.py --question "What does gradient descent move the parameters along?"
python experiments/library/ask.py --interactive
python experiments/library/ask.py --score 0       # all 6,253 held-out questions, in bits per byte
```

It downloads this model (about 400 MB) and the library,
[exea-labs/exealm-library](https://huggingface.co/datasets/exea-labs/exealm-library) (18,545 entries on research, math
and code topics written by Qwen3-30B-A3B, about 100 MB). The held-out questions are on topics the model never trained
on; their entries are in the library. On all of them it scores 0.588 bits per byte with the library and 1.635 without.
The search picks the question's own entry for 86% of them. It is a 95M-parameter base model: answers are short, often
close rather than exact, and it can only use what the library holds. Every answer shows which entry it read.

## Loading

```python
import json
from safetensors.torch import load_file
from exealm.config import ModelConfig
from exealm.model import ExeaLM, Llama

c = json.load(open("exealm_250m_4.1x_s0/config.json"))
cfg = ModelConfig.from_dict(c["cfg"])
model = ExeaLM(cfg, c["specs"]) if c["kind"] == "tonn" else Llama(cfg)
model.load_state_dict(load_file("exealm_250m_4.1x_s0/model.safetensors"))
```

The tokenizer is in `tokenizer/`. `python -m exealm.chat --ckpt <model.pt> --raw` in the GitHub repo continues text.

## License

Apache 2.0, as the code.
