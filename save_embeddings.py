import pandas as pd
import numpy as np
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModel
import argparse
import os
import csv

# Sửa lỗi: field quá dài khi đọc CSV
csv.field_size_limit(10**6)

# Argument parser
parser = argparse.ArgumentParser()
parser.add_argument('--csv_path', type=str, default='TREC-05.csv', help='Path to CSV file')
parser.add_argument('--output_embeddings', type=str, default='embeddings.pt', help='Output path for embeddings')
parser.add_argument('--output_labels', type=str, default='labels.pt', help='Output path for labels')
args = parser.parse_args()

# Load pre-trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModel.from_pretrained("distilbert-base-uncased").to(device)
model.eval()

# Load CSV safely
print("Loading CSV...")
df = pd.read_csv(args.csv_path, engine="python", on_bad_lines='skip')
df = df.dropna(subset=['body', 'label'])

# Filter valid labels
df = df[df['label'].isin(['0', '1', 0, 1])].copy()
df['label'] = df['label'].astype(int)
labels = df['label'].values

texts = df['body'].astype(str).tolist()

# Embed
print("Extracting embeddings...")
embeddings = []
batch_size = 32
for i in tqdm(range(0, len(texts), batch_size)):
    batch_texts = texts[i:i + batch_size]
    inputs = tokenizer(batch_texts, padding=True, truncation=True, return_tensors="pt", max_length=256)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs).last_hidden_state[:, 0, :]  # [CLS] token
        embeddings.append(outputs.cpu())

embeddings = torch.cat(embeddings, dim=0)

# Save
torch.save(embeddings, args.output_embeddings)
torch.save(torch.tensor(labels), args.output_labels)

print(f"Saved {len(embeddings)} embeddings to {args.output_embeddings}")
print(f"Saved {len(labels)} labels to {args.output_labels}")

