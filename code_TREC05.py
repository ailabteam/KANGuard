import os
import argparse
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from torch_geometric.data import Data, DataLoader
from sentence_transformers import SentenceTransformer
from kang_guard_model import KANGuard  # Giả định bạn đã lưu mô hình ở đây

# ========= Argument =========
parser = argparse.ArgumentParser()
parser.add_argument('--csv_path', type=str, required=True)
parser.add_argument('--epochs', type=int, default=20)
parser.add_argument('--batch_size', type=int, default=512)
parser.add_argument('--k', type=int, default=10)
args = parser.parse_args()

# ========= Config =========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_data(path):
    print("Loading data...")
    df = pd.read_csv(path, engine="python")
    if 'text' not in df.columns:
        df['text'] = df['subject'].fillna('') + ' ' + df['body'].fillna('')
    df = df.dropna(subset=['text', 'label'])
    df = df[df['label'].isin([0, 1])]
    return df

def build_graph(embeddings, labels, k=10):
    from sklearn.neighbors import NearestNeighbors
    from torch_geometric.data import Data
    data_list = []

    X = torch.tensor(embeddings, dtype=torch.float)
    y = torch.tensor(labels.values, dtype=torch.float)

    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm='auto').fit(X)
    distances, indices = nbrs.kneighbors(X)

    for idx, (x, label, neighbors) in enumerate(zip(X, y, indices)):
        edge_index = []
        center = idx
        for neighbor in neighbors[1:]:
            edge_index.append([center, neighbor])
            edge_index.append([neighbor, center])

        edge_index = torch.tensor(edge_index).T
        data = Data(x=x.unsqueeze(0), edge_index=edge_index, y=label.unsqueeze(0))
        data_list.append(data)
    return data_list

def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            y_true.append(batch.y.view(-1).cpu())
            y_pred.append(out.view(-1).cpu())
    
    y_true = torch.cat(y_true)
    y_pred = torch.cat(y_pred)
    pred_label = (torch.sigmoid(y_pred) > 0.5).int()

    acc = (pred_label == y_true.int()).float().mean().item()
    f1 = f1_score(y_true, pred_label)
    recall = recall_score(y_true, pred_label)
    roc = roc_auc_score(y_true, torch.sigmoid(y_pred))

    return acc, recall, f1, roc

# ========= MAIN =========
def main():
    df = load_data(args.csv_path)
    texts = df['text'].tolist()
    labels = df['label']

    model_embed = SentenceTransformer("all-MiniLM-L6-v2")
    print("Embedding...")
    embeddings = model_embed.encode(texts, batch_size=32, show_progress_bar=True)

    print("Building graph...")
    dataset = build_graph(embeddings, labels, k=args.k)

    train_len = int(0.8 * len(dataset))
    train_dataset = dataset[:train_len]
    val_dataset = dataset[train_len:]

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    model = KANGuard(input_dim=embeddings.shape[1], hidden_dim=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch).view(-1)
            loss = criterion(out, batch.y.view(-1).float())
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        acc, rec, f1, roc = evaluate(model, val_loader, device)
        print(f"[Epoch {epoch+1}] Loss: {total_loss:.4f} | Acc: {acc:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} | ROC: {roc:.4f}")

if __name__ == "__main__":
    main()

