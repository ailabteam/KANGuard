#!/usr/bin/env python
"""
code_Assassin.py – GNN + KAN cho bộ Assassin (spam-ham e-mail).

Ví dụ chạy:
    python code_Assassin.py \
        --csv_path Assassin.csv \
        --epochs 40 \
        --batch_size 256 \
        --k 8 \
        --class_weight 2
"""

# ────────────────────────────────── IMPORTS ───────────────────────────────── #
import argparse
import os
import random
from typing import List

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import SAGEConv

from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (accuracy_score, recall_score,
                             f1_score, roc_auc_score)
from sklearn.exceptions import UndefinedMetricWarning

# suppress almost all warnings
import warnings
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="torch_geometric")
warnings.filterwarnings("ignore", category=FutureWarning)

from transformers import (AutoTokenizer, AutoModel,
                          logging as hf_logging)
hf_logging.set_verbosity_error()

# ───────────────────────────── HELPER FUNCTIONS ───────────────────────────── #

def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def compute_embeddings(texts: List[str],
                       model_name="distilbert-base-uncased",
                       batch_size: int = 32,
                       device: str = "cpu") -> torch.Tensor:
    """
    CLS-embedding DistilBERT (N, 768)  – đủ nhanh + nhẹ GPU.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModel.from_pretrained(model_name).to(device).eval()

    outs = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
            sub = texts[i:i + batch_size]
            enc = tokenizer(sub, padding=True, truncation=True,
                            max_length=512, return_tensors="pt").to(device)
            last = model(**enc).last_hidden_state   # (B, L, 768)
            outs.append(last[:, 0, :].cpu())        # CLS
    return torch.cat(outs, 0)                       # (N, 768)

def build_knn_graph(x: torch.Tensor, k: int = 8) -> torch.Tensor:
    """
    K-NN (cosine) toàn bộ nút ➜ edge_index (2, E)  – có hướng.
    """
    nbrs = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(x)
    _, idx = nbrs.kneighbors(x)
    src, dst = [], []
    N = x.size(0)
    for i in range(N):
        for j in idx[i, 1:]:          # bỏ chính nó (cột 0)
            src.append(i); dst.append(j)
    return torch.tensor([src, dst], dtype=torch.long)

# ──────────────────────────────── MODEL ───────────────────────────────────── #

class KANGuard(nn.Module):
    """
    GraphSAGE → KAN-style MLP → 1 logit/node.
    """
    def __init__(self, in_dim: int, hidden: int = 128, layers: int = 2,
                 q: int = 4, dropout: float = 0.2):
        super().__init__()
        self.convs = nn.ModuleList([SAGEConv(in_dim, hidden)])
        for _ in range(layers - 1):
            self.convs.append(SAGEConv(hidden, hidden))

        self.kan = nn.Sequential(
            nn.Linear(hidden, hidden * q),
            nn.GELU(),
            nn.Linear(hidden * q, hidden),
            nn.GELU(),
        )
        self.cls = nn.Linear(hidden, 1)
        self.dp  = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        h = x
        for conv in self.convs:
            h = self.dp(torch.relu(conv(h, edge_index)))
        h = self.kan(h)
        return self.cls(h).squeeze(-1)    # (N,)

# ───────────────────────────── TRAIN & EVAL ──────────────────────────────── #

def make_loss(pos_w: float | None, device):
    if pos_w is None:
        return nn.BCEWithLogitsLoss()
    w = torch.tensor([pos_w], dtype=torch.float32, device=device)
    return nn.BCEWithLogitsLoss(pos_weight=w)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index)
        prob   = torch.sigmoid(logits)
        pred   = (prob > 0.5).long()
        y_true.append(batch.y.cpu())
        y_pred.append(pred.cpu())
        y_prob.append(prob.cpu())
    y_true = torch.cat(y_true).numpy()
    y_pred = torch.cat(y_pred).numpy()
    y_prob = torch.cat(y_prob).numpy()
    acc    = accuracy_score(y_true, y_pred)
    rec    = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1     = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    try:
        roc = roc_auc_score(y_true, y_prob)
    except ValueError:
        roc = 0.5
    return acc, rec, f1, roc

# ──────────────────────────────── MAIN ───────────────────────────────────── #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--k", type=int, default=8, help="K của đồ thị K-NN")
    parser.add_argument("--class_weight", type=float, default=None,
                        help="Trọng số spam (positive-class) cho BCE")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    set_seed()

    # 1) đọc CSV
    df = pd.read_csv(args.csv_path)
    assert {"subject", "body", "label"}.issubset(df.columns)

    # 2) ghép text & đặc trưng bổ sung
    df["text"] = df["subject"].fillna("") + " " + df["body"].fillna("")
    text_list  = df["text"].tolist()

    # numeric features: #url + length
    num_feat = torch.tensor(np.stack([
        df["urls"].fillna(0).values.astype(np.float32),
        df["text"].str.len().values.astype(np.float32) / 1000  # scale
    ], axis=1))

    # 3) embedding CLS
    embed = compute_embeddings(text_list, device=device)      # (N, 768)

    # 4) gộp embedding + numeric  → x
    x = torch.cat([embed.cpu(), num_feat], dim=1)             # (N, 770)

    # 5) build graph
    edge_index = build_knn_graph(x, k=args.k)

    data = Data(x=x, y=torch.tensor(df["label"].values, dtype=torch.long),
                edge_index=edge_index)

    idx = np.arange(data.num_nodes)
    train_idx, val_idx = train_test_split(idx, test_size=0.2,
                                          stratify=df["label"], random_state=42)
    data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    data.val_mask   = torch.zeros(data.num_nodes, dtype=torch.bool)
    data.train_mask[train_idx] = True
    data.val_mask[val_idx]     = True

    train_loader = NeighborLoader(data, num_neighbors=[12, 12],
                                  batch_size=args.batch_size, shuffle=True,
                                  input_nodes=data.train_mask)
    val_loader   = NeighborLoader(data, num_neighbors=[12, 12],
                                  batch_size=args.batch_size, shuffle=False,
                                  input_nodes=data.val_mask)

    # 6) model
    model = KANGuard(in_dim=x.size(1)).to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    loss_fn = make_loss(args.class_weight, device)

    best_f1, patience, PAT = 0.0, 0, 5
    os.makedirs("assassin_ckpt", exist_ok=True)

    # 7) training
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            opt.zero_grad()
            logits = model(batch.x, batch.edge_index)
            loss   = loss_fn(logits, batch.y.float())
            loss.backward(); opt.step()
            tot_loss += loss.item() * batch.num_nodes
        tot_loss /= len(train_idx)

        acc, rec, f1, roc = evaluate(model, val_loader, device)
        print(f"Epoch {ep:02d} | loss={tot_loss:.4f} | "
              f"acc={acc:.3f} | recall={rec:.3f} | f1={f1:.3f} | roc={roc:.3f}")

        if f1 > best_f1:
            best_f1, patience = f1, 0
            torch.save(model.state_dict(),
                       f"assassin_ckpt/best_ep{ep:02d}_f1{f1:.3f}.pt")
        else:
            patience += 1
            if patience >= PAT:
                print("Early stopping.") ; break

    print(f"Done.  Best F1 = {best_f1:.3f}")

# ─────────────────────────────────────────────────────────────────────────── #

if __name__ == "__main__":
    main()

