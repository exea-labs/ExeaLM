# ExeaLM 3B in Heliod: running the demo

The coding-agent fine-tune (`experiments/agentic`) runs on the Mac Studio and Heliod drives it from the laptop. Heliod
keeps its own tools, permissions and interface; the model behind it is ExeaLM 3B.

## 1. Start the model on the Studio

```bash
ssh avneh@bilbos-mac-studio.local
cd ~/exealm_work/tools_demo
~/exealm_work/venv/bin/python -m exealm.serve_heliod --ckpt ~/exealm_work/agentic2_exealm_3b --device mps --port 8008
```

It prints `serving ... on http://127.0.0.1:8008/v1` when the model is loaded (about a minute). The 3B chat fine-tune
also trains on the Studio's GPU; replies are faster while it is paused (`kill -STOP <pid>`, and `kill -CONT <pid>`
afterwards; `pgrep -f sft_v1_exealm_3b` gives the pid).

## 2. Connect the laptop

```bash
ssh -N -L 8008:127.0.0.1:8008 avneh@bilbos-mac-studio.local
```

Leave it open. `curl -s localhost:8008/v1/models` should list `exealm-3b-coder`.

## 3. Run Heliod with ExeaLM

`~/.heliod-exealm` is a separate Heliod home with one provider, so your usual Heliod setup is untouched.

```bash
cd <a project folder>
HELIOD_HOME=~/.heliod-exealm heliod --model exealm/exealm-3b-coder --tools read,bash,edit,write
```

`--tools read,bash,edit,write` gives the model the four tools it was trained on. Use `/mode auto` inside Heliod so
edits and commands run without a prompt each time, or approve them one by one.

## What the model sees

Heliod sends a 6,500-character system prompt and the tools' JSON schemas. The server does not pass those to the model:
`exealm.agent.coding.to_model_messages` gives it a short system prompt with the four tools, the task, its own steps,
and after each tool result a one-line reminder of the task, exactly as its training conversations were written. Tool
results are cut (the start of a file, the end of a command's output). One tool call per turn.

## What to say about it

- It was trained overnight on 2 December 2026: one fine-tune on runs of Qwen3-30B-A3B-Instruct-2507 (an open,
  Apache-2.0 model) solving small Python tasks it wrote, kept only where the tests passed.
- The same-size Qwen3.5-style 3B got the identical fine-tune; both were scored on held-out tasks
  (`results/agentic/`). Quote those numbers, with the number of tasks.
- The tasks are small, single-folder Python projects, not real repositories or SWE-bench.
