"""A released sentence-embedding model as a search: E5, BGE, Arctic or mxbai through transformers, pooled and prompted
as each model card says. Used by qasper_select.py and qasper_lib2_rank.py; it imports nothing from the repo, so it runs
in any environment with torch and transformers."""
import torch


BGE_Q = "Represent this sentence for searching relevant passages: "
# pooling, query prefix, passage prefix: each model's documented usage
STYLES = {"e5": ("mean", "query: ", "passage: "), "bge-m3": ("cls", "", ""), "arctic-embed": ("cls", "query: ", ""),
          "bge": ("cls", BGE_Q, ""), "mxbai": ("cls", BGE_Q, "")}


class Dense:
    """A released embedding model through transformers, pooled and prompted as its model card says (STYLES)."""

    def __init__(self, name, dev):
        from transformers import AutoModel, AutoTokenizer
        self.name, self.dev = name, dev
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, dtype=torch.float16 if dev.type != "cpu" else torch.float32)
        self.model.to(dev).eval()
        key = next(k for k in STYLES if k in name.lower())
        self.pool, self.qp, self.pp = STYLES[key]
        self.e5 = self.pool == "mean"

    @torch.no_grad()
    def embed(self, texts, query=False, bs=64):
        texts = [(self.qp if query else self.pp) + t for t in texts]
        out = []
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.dev)
            h = self.model(**enc).last_hidden_state.float()
            if self.e5:
                m = enc["attention_mask"][..., None].float()
                v = (h * m).sum(1) / m.sum(1)
            else:
                v = h[:, 0]
            out.append(torch.nn.functional.normalize(v, dim=-1).cpu())
        return torch.cat(out)

    def rank(self, query, paras):
        q = self.embed([query], query=True)
        p = self.embed(paras)
        return list(torch.argsort(-(p @ q[0]), stable=True).numpy())
