#!/usr/bin/env python
"""
code_Enron.py – KANGuard (GraphSAGE + KAN-MLP) cho bộ Enron
(≈ 35 000 ham, 1 500 spam  → tỷ lệ spam ~ 4 %).

Ví dụ chạy:
    python code_Enron.py \
        --csv_path Enron.csv \
        --epochs 40 \
        --batch_size 512 \
        --k 8 \
        --class_weight 12           # ≈ sqrt(ham/spam)
"""

# ────────────────────────────── IMPORTS ──────────────────────────────────── #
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

# suppress warnings clutter
import warnings
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="torch_geometric")
warnings.filterwarnings("ignore", category=FutureWarning)

from transformers import (AutoTokenizer, AutoModel,
                          logging as hf_logging)
hf_logging.set_verbosity_error()

# ───────────────────────────── HELPERS ───────────────────────────────────── #

def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def compute_embeddings(texts: List[str],
                       model_name: str,
                       batch_size: int,
                       device: str) -> torch.Tensor:
    """
    CLS-embedding từ model HuggingFace.
    """
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name).to(device).eval()
    outs = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
            sub = texts[i:i+batch_size]
            enc = tok(sub, padding=True, truncation=True,
                      max_length=512, return_tensors="pt").to(device)
            cls = mdl(**enc).last_hidden_state[:, 0, :].cpu()   # CLS
            outs.append(cls)
    return torch.cat(outs, 0)                                  # (N, d)

def build_knn_graph(x: torch.Tensor, k: int = 8) -> torch.Tensor:
    """
    edge_index (2, E) từ đồ thị K-NN cosine (có hướng).
    """
    nbrs = NearestNeighbors(n_neighbors=k+1, metric="cosine").fit(x)
    _, idx = nbrs.kneighbors(x)
    src, dst = [], []
    for i in range(x.size(0)):
        for j in idx[i, 1:]:
            src.append(i); dst.append(j)
    return torch.tensor([src, dst], dtype=torch.long)

# ────────────────────────────── MODEL ────────────────────────────────────── #

class KANGuard(nn.Module):
    """
    GraphSAGE encoder → KAN-style MLP → 1 logit / node (email).
    """
    def __init__(self, in_dim: int, hidden: int = 128,
                 layers: int = 2, q: int = 4, drop: float = 0.15):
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
        self.dp  = nn.Dropout(drop)

    def forward(self, x, edge_index):
        h = x
        for conv in self.convs:
            h = self.dp(torch.relu(conv(h, edge_index)))
        h = self.kan(h)
        return self.cls(h).squeeze(-1)        # (N,)

# ─────────────────────────── TRAIN / EVAL ────────────────────────────────── #

def make_loss(pos_w: float | None, device):
    if pos_w is None:
        return nn.BCEWithLogitsLoss()
    w = torch.tensor([pos_w], dtype=torch.float32, device=device)
    return nn.BCEWithLogitsLoss(pos_weight=w)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, yh, yp = [], [], []
    for batch in loader:
        batch = batch.to(device)
        prob  = torch.sigmoid(model(batch.x, batch.edge_index))
        pred  = (prob > 0.5).long()
        ys.append(batch.y.cpu()); yh.append(pred.cpu()); yp.append(prob.cpu())
    ys = torch.cat(ys).numpy(); yh = torch.cat(yh).numpy(); yp = torch.cat(yp).numpy()
    acc = accuracy_score(ys, yh)
    rec = recall_score(ys, yh, pos_label=1, zero_division=0)
    f1  = f1_score(ys, yh, pos_label=1, zero_division=0)
    try:
        roc = roc_auc_score(ys, yp)
    except ValueError:
        roc = 0.5
    return acc, rec, f1, roc

# ─────────────────────────────── MAIN ────────────────────────────────────── #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--k", type=int, default=8,
                        help="K của đồ thị K-NN")
    parser.add_argument("--emb_model", default="sentence-transformers/all-MiniLM-L6-v2",
                        help="Mô hình HF để lấy embedding")
    parser.add_argument("--class_weight", type=float, default=None,
                        help="Trọng số spam cho BCEWithLogits")
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    dev = torch.device(args.device)
    set_seed()

    # 1) Đọc CSV
    df = pd.read_csv(args.csv_path)
    assert {"subject", "body", "label"}.issubset(df.columns)

    # 2) Ghép text & numeric feat
    df["text"] = df["subject"].fillna("") + " " + df["body"].fillna("")
    texts = df["text"].tolist()

    # numeric: độ dài + #dòng
    numeric = torch.tensor(np.stack([
        df["text"].str.len().values.astype(np.float32) / 2000,
        df["body"].str.count("\n").values.astype(np.float32) / 50,
    ], axis=1))

    # 3) Embedding
    embed = compute_embeddings(texts,
                               model_name=args.emb_model,
                               batch_size=64,
                               device=dev)              # (N, d)
    x = torch.cat([embed.cpu(), numeric], dim=1)        # (N, d+2)

    # 4) K-NN graph
    edge_index = build_knn_graph(x, k=args.k)

    data = Data(x=x,
                y=torch.tensor(df["label"].values, dtype=torch.long),
                edge_index=edge_index)

    # 5) Split train/val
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

    # 6) Model
    model = KANGuard(in_dim=x.size(1)).to(dev)
    opt   = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    loss_fn = make_loss(args.class_weight, dev)

    best_f1, patience, PAT = 0.0, 0, 6
    os.makedirs("enron_ckpt", exist_ok=True)

    # 7) Train loop
    for ep in range(1, args.epochs + 1):
        model.train(); tot = 0.0
        for batch in train_loader:
            batch = batch.to(dev)
            opt.zero_grad()
            logit = model(batch.x, batch.edge_index)
            loss  = loss_fn(logit, batch.y.float())
            loss.backward(); opt.step()
            tot += loss.item() * batch.num_nodes
        tot /= len(train_idx)

        acc, rec, f1, roc = evaluate(model, val_loader, dev)
        print(f"Epoch {ep:02d} | loss={tot:.4f} | "
              f"acc={acc:.3f} | recall={rec:.3f} | f1={f1:.3f} | roc={roc:.3f}")

        if f1 > best_f1:
            best_f1, patience = f1, 0
            torch.save(model.state_dict(),
                       f"enron_ckpt/best_ep{ep:02d}_f1{f1:.3f}.pt")
        else:
            patience += 1
            if patience >= PAT:
                print("Early stopping."); break

    print(f"Done. Best F1 = {best_f1:.3f}")

# ─────────────────────────────────────────────────────────────────────────── #

if __name__ == "__main__":
    main()

