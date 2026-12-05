"""Reading and writing a conversation as a stream of windows, the way ExeaLM reads long text (docs/brain.md).

A StreamSession keeps what the model has read so far. Every full window of `window` tokens goes into the stream state
once, for good (each TONN layer's recurrent state, each attention layer's keys and values of the last window, as in
training with --stream). The tokens after the last full window are the open window: to predict the next token the
model reads only the open window, with a copy of the state. So a new token costs at most one window, however long the
conversation is, and a new turn reads only its own tokens: the state is kept across turns.

    s = StreamSession(model, window=512)
    s.feed(prompt_ids)
    new = s.generate(256, temperature=0.7, top_k=40, stop=[im_end])     # the stop token is fed, not returned
    s.feed(next_turn_ids)                                                # the earlier turns are not read again

The windows fall at the same places whatever pieces the tokens arrive in, so the logits are those of reading the
whole sequence window by window (tests/test_infer.py checks this to the last bit). For a sequence shorter than one
window they are those of one plain pass, up to float rounding.

`fork(n)` copies a one-row session into n rows: GRPO's group of answers to one prompt reads the prompt once.

`window_loss` and `window_logprobs` read training rows the same way, with the gradient through the carried state (the
loop of exealm/train/pretrain.py's --stream), for SFT and RL on rows longer than one window.
"""
import torch
import torch.nn.functional as F

from .memory import MemoryContext


def map_state(state, fn):
    """Apply fn to every tensor inside a stream state (dicts, tuples and lists of tensors)."""
    if torch.is_tensor(state):
        return fn(state)
    if isinstance(state, dict):
        return {k: map_state(v, fn) for k, v in state.items()}
    if isinstance(state, (tuple, list)):
        return type(state)(map_state(v, fn) for v in state)
    return state


class StreamSession:
    def __init__(self, model, window=512, device=None):
        if window < 1:
            raise ValueError("window must be positive")
        self.model, self.window = model, window
        self.device = device or next(model.parameters()).device
        self.state = {}                                  # what the full windows left
        self.open = None                                 # (rows, n) the open window, 1 <= n <= window once fed
        self.ids = [[]]                                  # every token fed, per row
        self.read = 0                                    # tokens the model has read (full windows and open-window passes)

    @property
    def rows(self):
        return len(self.ids)

    def __len__(self):
        return len(self.ids[0])

    def _run(self, x, state):
        was = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                out = self.model(x, MemoryContext(stream=state))[0]
        finally:
            self.model.train(was)
        self.read += x.shape[1]
        return out

    def feed(self, ids):
        """Append tokens: a list of ids (the same for every row) or a (rows, n) tensor or list of lists."""
        if isinstance(ids, torch.Tensor):
            x = ids.to(self.device).long()
            if x.dim() == 1:
                x = x[None].expand(self.rows, -1)
        elif ids and isinstance(ids[0], (list, tuple)):
            x = torch.tensor(ids, dtype=torch.long, device=self.device)
        else:
            x = torch.tensor([list(ids)] * self.rows, dtype=torch.long, device=self.device)
        if x.shape[0] != self.rows:
            raise ValueError(f"expected {self.rows} rows, got {x.shape[0]}")
        if x.shape[1] == 0:
            return self
        for r in range(self.rows):
            self.ids[r] += x[r].tolist()
        self.open = x if self.open is None else torch.cat([self.open, x], 1)
        while self.open.shape[1] > self.window:          # a full window, with a token after it: into the state
            self._run(self.open[:, :self.window], self.state)
            self.open = self.open[:, self.window:]
        return self

    def logits(self):
        """(rows, V) logits for the next token."""
        if self.open is None:
            raise ValueError("feed some tokens first")
        return self._run(self.open, dict(self.state))[:, -1].float()

    def generate(self, max_new_tokens, temperature=1.0, top_k=None, stop=(), pad=None, generator=None):
        """Sample up to max_new_tokens per row; a row ends at its first token in `stop`, which is fed (it is part of
        the conversation) but not returned. A finished row is fed `pad` (default: that stop token) while others go
        on. Returns one list of new ids per row."""
        stop = set(int(s) for s in stop)
        out = [[] for _ in range(self.rows)]
        done = [False] * self.rows
        ended = [None] * self.rows
        for _ in range(max_new_tokens):
            logits = self.logits()
            if temperature == 0:
                nxt = logits.argmax(-1)
            else:
                logits = logits / temperature
                if top_k:
                    v, _ = logits.topk(min(top_k, logits.shape[-1]))
                    logits = logits.masked_fill(logits < v[:, -1:], float("-inf"))
                nxt = torch.multinomial(logits.softmax(-1), 1, generator=generator).squeeze(1)
            nxt = nxt.tolist()
            for r, t in enumerate(nxt):
                if done[r]:
                    nxt[r] = ended[r] if pad is None else pad
                elif t in stop:
                    done[r], ended[r] = True, t
                else:
                    out[r].append(t)
            self.feed([[t] for t in nxt] if self.rows > 1 else [nxt[0]])
            if all(done):
                break
        return out

    def fork(self, n):
        """A new session of n rows, each a copy of this one-row session (the state is copied, not re-read)."""
        if self.rows != 1:
            raise ValueError("fork a one-row session")
        s = StreamSession(self.model, self.window, self.device)
        s.state = map_state(self.state, lambda t: t.expand(n, *t.shape[1:]).clone() if t.shape[:1] == (1,) else t)
        s.open = None if self.open is None else self.open.expand(n, -1).clone()
        s.ids = [list(self.ids[0]) for _ in range(n)]
        return s


def window_loss(model, ids, mask, window=0, mem=None):
    """(sum of next-token losses on positions whose TARGET has mask 1, number of such targets) for rows ids, mask
    (B, T+1). window > 0 reads the T inputs in windows of that many tokens with the stream state carried and the
    gradient through it; 0 reads them in one pass."""
    x, y = ids[:, :-1], ids[:, 1:].masked_fill(mask[:, 1:] == 0, -100)
    n = int((y != -100).sum())
    T = x.shape[1]
    w = T if window <= 0 else window
    state = {} if w < T else None
    total = x.new_zeros((), dtype=torch.float32)
    for s in range(0, T, w):
        m = MemoryContext(stream=state) if state is not None else mem
        logits = model(x[:, s:s + w], m)[0]
        total = total + F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y[:, s:s + w].reshape(-1),
                                        ignore_index=-100, reduction="sum")
    return total, n


def window_logprobs(model, ids, window=0):
    """Log-prob of each token of ids (N, T) given the ones before it, (N, T-1), read in windows as window_loss does."""
    x, y = ids[:, :-1], ids[:, 1:]
    T = x.shape[1]
    w = T if window <= 0 else window
    state = {} if w < T else None
    parts = []
    for s in range(0, T, w):
        logits = model(x[:, s:s + w], MemoryContext(stream=state) if state is not None else None)[0].float()
        parts.append(torch.log_softmax(logits, -1).gather(-1, y[:, s:s + w].unsqueeze(-1)).squeeze(-1))
    return torch.cat(parts, 1)
