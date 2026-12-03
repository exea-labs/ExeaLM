# The ExeaLM demo server

One process serves the 3B coding and chat fine-tune (`experiments/agentic`, the second version) with its library:

- **a web page** at `/`: people type a research or coding question, read ExeaLM's answer and, under it, what it read:
  library entries, Wikipedia articles and arXiv abstracts, each with its link;
- **an OpenAI-compatible endpoint** at `/v1/chat/completions` for Heliod and other clients: with `tools` in the
  request it returns Heliod-style tool calls (read, bash, edit, write), without them an answer with the library.

The page says what the model is: "A 3B research model trained by Exea Labs on 12B tokens; answers may be wrong."

## What it needs

| | |
| --- | --- |
| Model folder | the fine-tune, `agentic2_exealm_3b`: `model.pt` (11.9 GB, 32-bit) and `tokenizer.json`; or the 6 GB bf16 folder `deploy/export.py` makes from it |
| Library file | `deploy/build_library.py` makes it from the public written tier (about 200,000 entries) |
| GPU | 12 GB or more for 32-bit weights (16 GB is comfortable), 6 GB or more with `--dtype bf16`. CPU works, slowly |
| RAM | 24 GB or more (the 3B checkpoint loads through memory; the library's word index takes a few GB) |
| Python | 3.10 or newer, PyTorch 2.3 or newer |

Where the model is now: on the Mac Studio at `~/exealm_work/agentic2_exealm_3b`, and on Expanse at
`/expanse/lustre/projects/fli100/abhatia7/agentic/runs/agentic2_exealm_3b`.

## 1. Make the model folder smaller (optional, recommended)

On the Studio (or any machine with about 24 GB of memory), not on a laptop:

```bash
cd ~/exealm_work/tools_demo
~/exealm_work/venv/bin/python deploy/export.py ~/exealm_work/agentic2_exealm_3b ~/exealm_work/exealm-3b-demo
```

This writes `config.json`, `model.safetensors` (bf16, about 6 GB), `tokenizer.json` and `log.jsonl`. The weights are
rounded to bf16; the answers can differ slightly from the 32-bit checkpoint's. To keep them exact, copy
`agentic2_exealm_3b` as it is instead.

Copy the folder to the server:

```bash
rsync -a --progress ~/exealm_work/exealm-3b-demo/ you@your-server:/models/exealm-3b-demo/
```

## 2. Set up the server (Linux, NVIDIA GPU)

```bash
git clone -b tool-sft https://github.com/exea-labs/ExeaLM.git ~/ExeaLM && cd ~/ExeaLM
python3 -m venv ~/exealm-venv && source ~/exealm-venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121      # or the wheel for your CUDA
pip install numpy tqdm tokenizers safetensors huggingface_hub
pip install --no-deps -e .
python deploy/build_library.py --out /data/exealm_library.jsonl.gz       # downloads the written tier once
```

`--max_entries 50000` makes a smaller library that loads faster. The download comes from the public dataset
`exea-labs/exealm-library` (v2/written and v1).

## 3. Run it

```bash
EXEALM_CKPT=/models/exealm-3b-demo EXEALM_LIBRARY=/data/exealm_library.jsonl.gz \
EXEALM_DTYPE=bf16 EXEALM_API_KEY=$(openssl rand -hex 16) bash deploy/run.sh
```

It prints `ExeaLM demo on http://127.0.0.1:8080/` when the model and the library are loaded (a minute or two). Check:

```bash
curl -s localhost:8080/health
curl -s localhost:8080/api/chat -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "How does BM25 rank documents?"}]}'
```

`EXEALM_DTYPE=bf16` keeps the weights in bf16 on the GPU. It was tested on a small model, not yet on the 3B on a GPU:
if answers look broken, run with `EXEALM_DTYPE=fp32`. Keep it running with systemd or `tmux`.

Or with Docker (the model folder and library mounted from the host):

```bash
docker build -f deploy/Dockerfile -t exealm-demo .
docker run -d --restart unless-stopped --gpus all -p 127.0.0.1:8080:8080 \
  -v /models:/models -v /data:/data -e EXEALM_DTYPE=bf16 -e EXEALM_API_KEY=... exealm-demo
```

## 4. Put it on a public URL with HTTPS

The server listens on 127.0.0.1 only. A reverse proxy gives it a name and HTTPS; with Caddy, which gets the
certificate itself, `/etc/caddy/Caddyfile`:

```
demo.exealabs.org {
    reverse_proxy 127.0.0.1:8080
}
```

then `sudo systemctl reload caddy`, and point the name's DNS A record at the server. The page's calls go to
`/api/chat` on the same name. One model answers one question at a time (a few seconds to a minute each); the server
refuses more than 12 questions a minute from one address (`--rate`) and more than 8 waiting at once (`--queue`).

On a RunPod pod, Caddy is not needed: run with `EXEALM_HOST=0.0.0.0`, expose HTTP port 8080 in the pod's settings,
and RunPod's proxy serves it with HTTPS at `https://POD_ID-8080.proxy.runpod.net`. That proxy ends requests that take
longer than about 100 s, so keep `--max_new_tokens` at its default of 200. Keep the model folder and the library on the
pod's volume (`/workspace`), which survives a restart.

## 5. Web search beside the library

Before each chat answer, one search step looks up the question in three places at once and keeps the best 3 results
of all of them for the model (our models answer better from 2 or 3 good paragraphs than from 5):

- **the library** file (`--library`);
- **Wikipedia**: the MediaWiki API's search for the question's content words, then the top pages' introductions
  (`en.wikipedia.org/w/api.php`, `list=search`, then `prop=extracts&exintro&explaintext`);
- **arXiv**: the export API's title and abstract of the best-matching papers (`export.arxiv.org/api/query`).

Wikipedia and arXiv need no key. A general web engine joins when its key is in the environment, and stays off
otherwise: `BRAVE_API_KEY` (Brave Search API) or `TAVILY_API_KEY` (Tavily), the first one set.

The results are ranked by how many of the question's content words they hold (title words count more), ties going to
Wikipedia, then the library, and given to the model in the retrieved-entry format it was trained to read. Each one
comes back in `sources` with `source` ("Wikipedia", "arXiv", "library" or "Web") and its `url`. Every request has a
3-second timeout (`--web_timeout`), results are cached in memory for six hours, and a source that fails or is slow is
skipped: the answer goes on with what came back, the library at least. The requests carry the User-Agent
`ExeaLM-demo/0.1 (+https://github.com/exea-labs/ExeaLM)`. `--no_web` turns web search off.

Visitors' questions (their content words) are sent to Wikipedia and arXiv, and to Brave or Tavily when a key is set;
say so on the page if that matters for your audience.

Answers: the model is told to answer directly in a few sentences grounded in what it read, decodes greedily
(`--temperature 0`), writes at most 200 tokens (`--max_new_tokens`), and the answer is cut after its last full
sentence.

On a 16 GB GPU (an RTX A4000, for example) run with `EXEALM_DTYPE=bf16`: the 3B's weights take about 6 GB.

## 6. Calling it from another site

A separate site (for example a static page on another domain) can call the API from visitors' browsers. Every
response carries CORS headers, and OPTIONS preflights are answered:

- `Access-Control-Allow-Origin`: `--cors_origin` (or `EXEALM_CORS_ORIGIN`), `*` by default; set it to the site's
  origin, such as `https://exealabs.org`, to allow only that site, or to `''` for no CORS headers;
- `Access-Control-Allow-Methods: GET, POST, OPTIONS` and `Access-Control-Allow-Headers: Content-Type, Authorization`.

A chat answer (no `tools` in the request) comes back as an OpenAI `chat.completion` with the library entries the model
read beside `choices`:

```json
{"object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": "..."},
  "finish_reason": "stop"}],
 "sources": [{"rank": 1, "title": "Okapi BM25", "text": "Okapi BM25 is a ranking function ...",
              "url": "https://en.wikipedia.org/wiki/Okapi_BM25", "source": "Wikipedia"}], "secs": 4.2}
```

`text` is a short snippet (about 280 characters) of each entry; `source` and `url` say where it came from (section 5). With `EXEALM_API_KEY` set, a browser call to `/v1`
needs the key in `Authorization: Bearer <key>`, which a public page would expose; a public site can call `/api/chat`
instead (no key; the same answer and sources, rate-limited), or the server can run without a key behind the rate
limits.

## 7. Heliod against the demo server

`/v1/chat/completions` speaks the OpenAI chat call with tool calls, as `exealm/serve_heliod.py` does
(`experiments/agentic/DEMO.md`). In a separate Heliod home, `~/.heliod-exealm/agent/models.json`:

```json
{"providers": {"exealm": {"baseUrl": "https://demo.exealabs.org/v1", "api": "openai-completions",
  "apiKey": "<EXEALM_API_KEY>", "compat": {"supportsDeveloperRole": false, "supportsReasoningEffort": false},
  "models": [{"id": "exealm-3b", "name": "ExeaLM 3B", "contextWindow": 32768, "maxTokens": 1024, "input": ["text"],
              "reasoning": false, "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}]}}}
```

```bash
HELIOD_HOME=~/.heliod-exealm heliod --model exealm/exealm-3b --tools read,bash,edit,write
```

## 8. On the Mac Studio

```bash
cd ~/exealm_work/tools_demo
~/exealm_work/venv/bin/python deploy/app.py --ckpt ~/exealm_work/agentic2_exealm_3b \
  --library ~/exealm_work/exealm_library.jsonl.gz --device mps --port 8010
```

From the laptop: `ssh -N -L 8010:127.0.0.1:8010 avneh@bilbos-mac-studio.local`, then open http://localhost:8010/.
The 3B chat fine-tune also trains on the Studio's GPU, so answers are slower while it runs.

## 9. What to say about it

- ExeaLM 3B: pretrained on 12.0B tokens, post-trained to read its library, then fine-tuned overnight on 2 December
  2026 as a coding agent and chat model (runs of an open model, Qwen3-30B-A3B-Instruct-2507, on small Python tasks).
- The library on this server is the written tier: about 200,000 entries on research and code topics, written by open
  models (DeepSeek-V4-Flash, Qwen3), searched together with Wikipedia and arXiv live. The full library the benchmarks
  search also holds 18.8B tokens of human text.
- On unseen coding tasks it passes 15%; quote that beside any demo.
