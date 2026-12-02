"""The chat format ExeaLM is post-trained on: turns, tool calls and tool results as token ids, with a loss mask.

One conversation, as the model reads it (library entries before the question, as in RAG post-training):

    <|im_start|><|system|>You answer research and coding questions...<|im_end|>
    <|im_start|><|tool|><|retrieved|>[1] Gated DeltaNet\n...<|retrieved|>[2] ...<|im_end|>
    <|im_start|><|user|>How does the gated delta rule decide what to forget?<|im_end|>
    <|im_start|><|assistant|>Let me check.<|tool_call|>{"name": "search", "arguments": {"query": "..."}}<|im_end|>
    <|im_start|><|tool|><|retrieved|>[1] ...<|im_end|>
    <|im_start|><|assistant|>It multiplies the state by a learned gate ...<|im_end|>

As messages: {"role": "system" | "user" | "assistant" | "tool", "content": str}, and on an assistant turn that calls a
tool, "tool_call": {"name": str, "arguments": {...}} (its "content" is whatever the model wrote before the call, often
""). One call per assistant turn: the turn ends with the call, the runtime answers it in the next tool turn, and the
assistant writes again. An assistant turn with "train": false is shown but not trained on.

Tokens. The study's 32k tokenizer (exealm/data/tokenizer.py) already holds <|im_start|>, <|im_end|>, the four role
tokens and <|retrieved|>, at ids 0 to 9, so turns and retrieved entries need nothing new. Tool calls need one token,
<|tool_call|>. It is appended after the last id the released checkpoints know (32,768 for the study's tokenizer),
followed by reserved tokens up to the next multiple of 64 (63 at 32,768: <|reserved_0|> ... <|reserved_62|>), so a
later token such as one for reasoning takes a reserved slot without another resize, and the embedding stays a multiple
of 64 rows. Nothing is renumbered: every released checkpoint loads and runs exactly as before with its own tokenizer.
`chat_tokenizer` adds the tokens to a tokenizer in memory; `extend_vocab` gives a model the rows for them.

How the new rows are initialized (`extend_vocab`): every new row of the embedding (and of the output head, when it is
not tied to the embedding) is the mean of the existing rows (Hewitt, 2021, "Initializing new word embeddings for
pretrained language models"). With that, the logit of a new token is the mean of the old tokens' logits, and by
Jensen's inequality exp(mean logit) <= mean exp(logit), so each new token gets probability at most 1/V. With n new
tokens the model's distribution over the old tokens moves by at most KL = log(1 + n/V): 0.0019 nats for 64 tokens at
V = 32,768. So the extended model, before any training, continues text as the released one does (tests check the bound
on a tiny model). The existing special tokens (<|im_start|>, the roles, <|tool|>) never appeared in pretraining text,
so their rows are still close to their random start; SFT trains them and <|tool_call|> together.

Content is encoded as literal text (`encode_text`): a user message, a file or a search result that contains the
string "<|im_end|>" gets the ordinary tokens of that string, never the control token, so text from outside cannot end a
turn or fake a tool call. <|retrieved|> is the one special token content may hold, since the library's tool turns use
it to mark entries.
"""
import json
import re

ROLE = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>", "tool": "<|tool|>"}
TOOL_CALL = "<|tool_call|>"
RETRIEVED = "<|retrieved|>"
RESERVED = "<|reserved_{}|>"
MULTIPLE = 64

# The same format as a Jinja template, for Hugging Face-style tooling. Pass messages through template_messages() first,
# so tool calls are serialized exactly as render() writes them. tests/test_chat_format.py checks that rendering it and
# tokenizing the result gives render()'s tokens, for content without control-token strings.
CHAT_TEMPLATE = ("{% for m in messages %}<|im_start|><|{{ m['role'] }}|>{{ m['content'] }}"
                 "{% if m.get('tool_call') %}<|tool_call|>{{ m['tool_call'] }}{% endif %}<|im_end|>{% endfor %}"
                 "{% if add_generation_prompt %}<|im_start|><|assistant|>{% endif %}")


# --------------------------------------------------------------------------------------------- the tokenizer
def new_tokens(base_size, multiple=MULTIPLE):
    """The tokens appended to a tokenizer of base_size entries: <|tool_call|>, then reserved tokens up to the next
    multiple of `multiple` above base_size (at least the one token)."""
    total = (base_size // multiple + 1) * multiple
    return [TOOL_CALL] + [RESERVED.format(i) for i in range(total - base_size - 1)]


def has_chat_tokens(tok):
    return tok.token_to_id(TOOL_CALL) is not None


def chat_tokenizer(tok, multiple=MULTIPLE):
    """A copy of `tok` with the chat tokens appended (the same object if it already has them). The ids of everything
    already in `tok` are unchanged."""
    if has_chat_tokens(tok):
        return tok
    from tokenizers import Tokenizer
    out = Tokenizer.from_str(tok.to_str())
    base = out.get_vocab_size()
    added = new_tokens(base, multiple)
    out.add_special_tokens(added)
    if out.token_to_id(TOOL_CALL) != base or out.get_vocab_size() != base + len(added):
        raise ValueError("the chat tokens did not land after the base vocabulary: is a token already taken?")
    return out


def tokenizer_for(tok, vocab_size):
    """The tokenizer that matches a model of vocab_size: `tok` itself, or `tok` with the chat tokens. Raises if
    neither fits (the tokenizer the checkpoint was not trained with)."""
    if tok.get_vocab_size() == vocab_size:
        return tok
    if not has_chat_tokens(tok) and len(new_tokens(tok.get_vocab_size())) + tok.get_vocab_size() == vocab_size:
        return chat_tokenizer(tok)
    raise ValueError(f"the tokenizer has {tok.get_vocab_size()} tokens but the checkpoint was trained with {vocab_size}: "
                     "pass the tokenizer it was trained with")


def extend_vocab(model, vocab_size):
    """Give `model` rows for tokens vocab_size > model.cfg.vocab_size, each the mean of the existing rows (see the module
    docstring for why). Works for ExeaLM and Llama, tied or untied output head. Returns the model, changed in place."""
    import torch
    from dataclasses import replace
    old = model.cfg.vocab_size
    if vocab_size == old:
        return model
    if vocab_size < old:
        raise ValueError(f"cannot shrink the vocabulary from {old} to {vocab_size}")
    tied = model.head.weight is model.emb.weight

    def grown(w):
        out = torch.empty(vocab_size, w.shape[1], dtype=w.dtype, device=w.device)
        out[:old] = w.detach()
        out[old:] = w.detach().float().mean(0).to(w.dtype)
        return out

    emb = torch.nn.Embedding(vocab_size, model.emb.weight.shape[1], device=model.emb.weight.device,
                             dtype=model.emb.weight.dtype)
    head = torch.nn.Linear(model.head.weight.shape[1], vocab_size, bias=False, device=model.head.weight.device,
                           dtype=model.head.weight.dtype)
    with torch.no_grad():
        emb.weight.copy_(grown(model.emb.weight))
        if not tied:
            head.weight.copy_(grown(model.head.weight))
    model.emb = emb
    model.head = head
    if tied:
        model.head.weight = model.emb.weight
    model.cfg = replace(model.cfg, vocab_size=vocab_size)
    return model


def _control_pattern(tok, allow):
    """A regex for every added token string of `tok` except those in `allow`; None if there are none."""
    key = (id(tok), tok.get_vocab_size(), allow)
    if _PATTERNS.get("key") != key:
        strings = sorted((t.content for t in tok.get_added_tokens_decoder().values() if t.content not in allow),
                         key=len, reverse=True)
        _PATTERNS.update(key=key, pat=re.compile("|".join(map(re.escape, strings))) if strings else None)
    return _PATTERNS["pat"]


_PATTERNS = {}


def encode_text(tok, text, allow=(RETRIEVED,)):
    """Token ids of `text` as literal text: a special token's string inside it (other than those in `allow`) is
    encoded as its two halves, which no special token matches. Text without such strings encodes as tok.encode."""
    pat = _control_pattern(tok, tuple(allow))
    if pat is None or not pat.search(text):
        return tok.encode(text).ids
    ids, at = [], 0
    for m in pat.finditer(text):
        if m.start() > at:
            ids += tok.encode(text[at:m.start()]).ids
        s = m.group(0)
        ids += tok.encode(s[:2]).ids + tok.encode(s[2:]).ids
        at = m.end()
    if at < len(text):
        ids += tok.encode(text[at:]).ids
    return ids


# --------------------------------------------------------------------------------------------- conversations
def tool_call_text(call):
    """The JSON a tool call is written as: {"name": ..., "arguments": {...}}, keys in that order."""
    return json.dumps(dict(name=call["name"], arguments=call.get("arguments", {})), ensure_ascii=False)


def check_messages(messages):
    """Raise ValueError for anything the format cannot hold."""
    if not messages:
        raise ValueError("empty conversation")
    for m in messages:
        if m.get("role") not in ROLE:
            raise ValueError(f"unknown role {m.get('role')!r}: use one of {sorted(ROLE)}")
        if not isinstance(m.get("content"), str):
            raise ValueError("every message needs string content")
        call = m.get("tool_call")
        if call is not None:
            if m["role"] != "assistant":
                raise ValueError("only an assistant turn may call a tool")
            if not isinstance(call, dict) or not isinstance(call.get("name"), str) or \
                    not isinstance(call.get("arguments", {}), dict):
                raise ValueError("a tool call is {\"name\": str, \"arguments\": dict}")


def render(messages, tok):
    """Token ids of a conversation and a loss mask: 1 on the tokens an assistant turn writes (its text, the tool call
    and the <|im_end|> that ends it), 0 on headers, system, user and tool turns, and on assistant turns marked
    "train": false."""
    check_messages(messages)
    start, end = tok.token_to_id("<|im_start|>"), tok.token_to_id("<|im_end|>")
    ids, mask = [], []
    for m in messages:
        head = [start, tok.token_to_id(ROLE[m["role"]])]
        body = encode_text(tok, m["content"])
        if m.get("tool_call") is not None:
            call = tok.token_to_id(TOOL_CALL)
            if call is None:
                raise ValueError("a tool call needs the chat tokens: use exealm.chat_format.chat_tokenizer(tok)")
            body = body + [call] + encode_text(tok, tool_call_text(m["tool_call"]), allow=())
        body = body + [end]
        trained = m["role"] == "assistant" and m.get("train", True)
        ids += head + body
        mask += [0] * len(head) + [int(trained)] * len(body)
    return ids, mask


def generation_prompt(tok):
    """The header that asks the assistant to write."""
    return [tok.token_to_id("<|im_start|>"), tok.token_to_id(ROLE["assistant"])]


def template_messages(messages):
    """Messages for CHAT_TEMPLATE: tool calls as the exact JSON render() writes."""
    return [dict(m, tool_call=tool_call_text(m["tool_call"])) if m.get("tool_call") else m for m in messages]


def parse_reply(ids, tok):
    """An assistant turn the model wrote (token ids, without its <|im_end|>) as a message dict, and an error string.
    A turn with <|tool_call|> becomes {"role": "assistant", "content": text before it, "tool_call": {...}}. A call
    whose JSON does not parse keeps "tool_call": None and returns the error, so the caller can tell the model."""
    call_id = tok.token_to_id(TOOL_CALL)
    ids = list(ids)
    if call_id is None or call_id not in ids:
        return dict(role="assistant", content=tok.decode(ids)), None
    k = ids.index(call_id)
    text, raw = tok.decode(ids[:k]), tok.decode(ids[k + 1:]).strip()
    msg = dict(role="assistant", content=text, tool_call=None)
    try:
        call, _ = json.JSONDecoder().raw_decode(raw)
    except ValueError:
        return msg, f"the tool call is not JSON: {raw[:200]!r}"
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
        return msg, "a tool call is {\"name\": str, \"arguments\": {...}}"
    args = call.get("arguments", {})
    if not isinstance(args, dict):
        return msg, "the tool call's arguments must be an object"
    msg["tool_call"] = dict(name=call["name"], arguments=args)
    return msg, None


def format_entries(entries, max_chars=6000):
    """A library search's results as the content of a tool turn: each entry after <|retrieved|> with its rank and
    title, the best first, cut to max_chars in all. entries: [{"title", "text", ...}]."""
    out, used = [], 0
    for i, e in enumerate(entries):
        head = f"{RETRIEVED}[{i + 1}] {e.get('title') or ''}".rstrip() + "\n"
        room = max_chars - used - len(head)
        if room <= 0:
            break
        body = e.get("text", "")[:room]
        out.append(head + body.rstrip() + "\n")
        used += len(head) + len(body) + 1
    return "".join(out) if out else "No results."
