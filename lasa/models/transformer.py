"""Tabular-feature transformer used for both the BERT-base teacher and the
TinyBERT-4-shaped student.

Feature-token mapping (answers the reviewer's request to specify it):
  * features keep the dataset-native column order (after training-set preprocessing);
  * F features are grouped into n_tok = ceil(F / chunk) tokens with
    chunk = ceil(F / (max_seq_len - 1)), so that [CLS] + n_tok <= max_seq_len
    (=128) and truncation never happens;
  * the last chunk is zero-padded; pad slots have no learnable weight
    contribution (their value is 0 and they are masked in the projection);
  * token t embedding = sum_c W[t, c, :] * x[t, c] + b[t]   (per-token weights,
    FT-Transformer style), followed by BERT's position + LayerNorm embeddings;
  * a learned [CLS] vector is prepended; its final hidden state feeds the head
    and is also the embedding used by the novelty detector.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from transformers import BertConfig, BertModel


def token_layout(n_features: int, max_seq_len: int) -> dict:
    chunk = max(1, math.ceil(n_features / (max_seq_len - 1)))
    n_tok = math.ceil(n_features / chunk)
    return {"n_features": n_features, "chunk": chunk, "n_tokens": n_tok,
            "seq_len": n_tok + 1, "pad": n_tok * chunk - n_features,
            "max_seq_len": max_seq_len, "truncated": False}


class FeatureTokenizer(nn.Module):
    def __init__(self, layout: dict, hidden: int):
        super().__init__()
        self.layout = layout
        t, c = layout["n_tokens"], layout["chunk"]
        self.weight = nn.Parameter(torch.empty(t, c, hidden))
        self.bias = nn.Parameter(torch.zeros(t, hidden))
        nn.init.normal_(self.weight, std=1.0 / math.sqrt(c))
        mask = torch.ones(t * c)
        if layout["pad"]:
            mask[-layout["pad"]:] = 0
        self.register_buffer("pad_mask", mask.view(t, c, 1), persistent=False)
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, x):                       # x: (B, F)
        b = x.shape[0]
        if self.layout["pad"]:
            x = nn.functional.pad(x, (0, self.layout["pad"]))
        x = x.view(b, self.layout["n_tokens"], self.layout["chunk"])
        tok = torch.einsum("btc,tch->bth", x, self.weight * self.pad_mask) + self.bias
        return torch.cat([self.cls.expand(b, -1, -1), tok], dim=1)


class TabularTransformer(nn.Module):
    def __init__(self, n_features: int, mcfg: dict, max_seq_len: int, n_classes: int = 2):
        super().__init__()
        self.layout = token_layout(n_features, max_seq_len)
        self.mcfg = dict(mcfg)
        init = mcfg.get("init_from", "scratch")
        if init and init != "scratch":
            self.encoder = BertModel.from_pretrained(init, add_pooling_layer=False,
                                                     attn_implementation="sdpa")
            c = self.encoder.config
            assert c.hidden_size == mcfg["hidden_size"] and c.num_hidden_layers == mcfg["num_layers"], \
                "pretrained checkpoint does not match the configured architecture"
        else:
            conf = BertConfig(hidden_size=mcfg["hidden_size"], num_hidden_layers=mcfg["num_layers"],
                              num_attention_heads=mcfg["num_heads"],
                              intermediate_size=mcfg["intermediate_size"],
                              hidden_act=mcfg["activation"],
                              hidden_dropout_prob=mcfg["dropout"],
                              attention_probs_dropout_prob=mcfg["dropout"],
                              max_position_embeddings=max_seq_len, vocab_size=2,
                              type_vocab_size=1)
            conf._attn_implementation = "sdpa"
            self.encoder = BertModel(conf, add_pooling_layer=False)
        h = mcfg["hidden_size"]
        self.tokenizer = FeatureTokenizer(self.layout, h)
        self.head = nn.Sequential(nn.Dropout(mcfg["dropout"]), nn.Linear(h, n_classes))

    def forward(self, x, return_embedding: bool = False):
        emb = self.tokenizer(x)
        out = self.encoder(inputs_embeds=emb).last_hidden_state[:, 0]
        logits = self.head(out)
        return (logits, out) if return_embedding else logits

    def n_parameters(self, trainable_only=False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    # ------------------------------------------------------------ checkpoints
    def save(self, path):
        torch.save({"state_dict": self.state_dict(), "encoder_config": self.encoder.config.to_dict(),
                    "mcfg": self.mcfg, "layout": self.layout}, path)

    @classmethod
    def load(cls, path, map_location="cpu"):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.layout, obj.mcfg = ck["layout"], ck["mcfg"]
        conf = BertConfig.from_dict(ck["encoder_config"])
        conf._attn_implementation = "sdpa"
        obj.encoder = BertModel(conf, add_pooling_layer=False)
        obj.tokenizer = FeatureTokenizer(obj.layout, conf.hidden_size)
        obj.head = nn.Sequential(nn.Dropout(obj.mcfg["dropout"]), nn.Linear(conf.hidden_size, 2))
        obj.load_state_dict(ck["state_dict"])
        return obj.eval()
