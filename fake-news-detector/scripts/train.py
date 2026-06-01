"""
Fake News Detection - Model Training Script
Fine-tunes DistilBERT on combined benchmark datasets (LIAR, ISOT, Kaggle Fake/Real)
"""

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME   = "distilbert-base-uncased"
MAX_LENGTH   = 512
BATCH_SIZE   = 16
EPOCHS       = 4
LR           = 2e-5
WARMUP_RATIO = 0.1
SEED         = 42
SAVE_DIR     = "../backend/model/saved_model"

torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {DEVICE}")


# ── Dataset helpers ───────────────────────────────────────────────────────────
def load_liar_dataset(path: str) -> pd.DataFrame:
    """Load LIAR dataset (TSV).  Labels collapsed to binary."""
    cols = ["id","label","statement","subjects","speaker","job","state",
            "party","barely_true","false","half_true","mostly_true","pants_fire","context"]
    df = pd.read_csv(path, sep="\t", header=None, names=cols)
    FAKE_LABELS = {"false", "barely-true", "pants-fire"}
    df["binary_label"] = df["label"].apply(lambda l: 1 if l in FAKE_LABELS else 0)
    return df[["statement", "binary_label"]].rename(columns={"statement":"text","binary_label":"label"})


def load_isot_dataset(fake_path: str, real_path: str) -> pd.DataFrame:
    """Load ISOT Fake/Real news CSVs."""
    fake = pd.read_csv(fake_path); fake["label"] = 1
    real = pd.read_csv(real_path); real["label"] = 0
    df   = pd.concat([fake, real], ignore_index=True)
    df["text"] = (df["title"].fillna("") + " " + df["text"].fillna("")).str.strip()
    return df[["text", "label"]]


def load_kaggle_dataset(path: str) -> pd.DataFrame:
    """Load Kaggle Fake-and-Real News dataset."""
    df = pd.read_csv(path)
    # Assumes columns: title, text, label  (FAKE / REAL)
    df["label"] = df["label"].map({"FAKE": 1, "REAL": 0})
    df["text"]  = (df["title"].fillna("") + " " + df["text"].fillna("")).str.strip()
    return df[["text", "label"]].dropna()


def combine_datasets(data_dir: str) -> pd.DataFrame:
    """
    Attempt to load all available datasets from data_dir.
    Falls back to a tiny synthetic sample so training can run end-to-end
    without downloaded data (useful for CI / demo runs).
    """
    dfs = []
    try:
        for split in ("train.tsv", "test.tsv", "valid.tsv"):
            p = os.path.join(data_dir, "liar", split)
            if os.path.exists(p):
                dfs.append(load_liar_dataset(p))
                logger.info(f"Loaded LIAR {split}")
    except Exception as e:
        logger.warning(f"LIAR load failed: {e}")

    try:
        fp = os.path.join(data_dir, "isot", "Fake.csv")
        rp = os.path.join(data_dir, "isot", "True.csv")
        if os.path.exists(fp) and os.path.exists(rp):
            dfs.append(load_isot_dataset(fp, rp))
            logger.info("Loaded ISOT dataset")
    except Exception as e:
        logger.warning(f"ISOT load failed: {e}")

    try:
        kp = os.path.join(data_dir, "kaggle", "news.csv")
        if os.path.exists(kp):
            dfs.append(load_kaggle_dataset(kp))
            logger.info("Loaded Kaggle dataset")
    except Exception as e:
        logger.warning(f"Kaggle load failed: {e}")

    if not dfs:
        logger.warning("No datasets found – using synthetic demo data")
        texts = (
            ["This breaking news confirms government cover-up!"] * 500 +
            ["Scientists publish peer-reviewed climate study."] * 500
        )
        labels = [1] * 500 + [0] * 500
        return pd.DataFrame({"text": texts, "label": labels})

    combined = pd.concat(dfs, ignore_index=True).dropna()
    combined = combined.sample(frac=1, random_state=SEED).reset_index(drop=True)
    logger.info(f"Combined dataset: {len(combined)} rows, label dist:\n{combined['label'].value_counts()}")
    return combined


# ── PyTorch Dataset ───────────────────────────────────────────────────────────
class NewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            list(texts), truncation=True, padding=True,
            max_length=MAX_LENGTH, return_tensors="pt"
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels":         self.labels[idx],
        }


# ── Training ──────────────────────────────────────────────────────────────────
def train():
    data_dir = os.environ.get("DATA_DIR", "../data")
    df = combine_datasets(data_dir)

    train_df, val_df = train_test_split(df, test_size=0.15, random_state=SEED, stratify=df["label"])
    logger.info(f"Train: {len(train_df)}  Val: {len(val_df)}")

    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
    model     = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.to(DEVICE)

    train_ds = NewsDataset(train_df["text"], train_df["label"], tokenizer)
    val_ds   = NewsDataset(val_df["text"],   val_df["label"],   tokenizer)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_dl) * EPOCHS
    scheduler   = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps,
    )

    best_val_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        # ── train ──
        model.train()
        total_loss = 0
        for batch in tqdm(train_dl, desc=f"Epoch {epoch} [train]"):
            optimizer.zero_grad()
            out  = model(input_ids=batch["input_ids"].to(DEVICE),
                         attention_mask=batch["attention_mask"].to(DEVICE),
                         labels=batch["labels"].to(DEVICE))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
            total_loss += out.loss.item()

        avg_loss = total_loss / len(train_dl)

        # ── validate ──
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in tqdm(val_dl, desc=f"Epoch {epoch} [val]"):
                out = model(input_ids=batch["input_ids"].to(DEVICE),
                            attention_mask=batch["attention_mask"].to(DEVICE))
                preds = torch.argmax(out.logits, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(batch["labels"].numpy())

        val_acc = accuracy_score(all_labels, all_preds)
        logger.info(f"Epoch {epoch} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f}")
        logger.info("\n" + classification_report(all_labels, all_preds, target_names=["Real","Fake"]))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(SAVE_DIR, exist_ok=True)
            model.save_pretrained(SAVE_DIR)
            tokenizer.save_pretrained(SAVE_DIR)
            logger.info(f"✅ Saved best model (acc={best_val_acc:.4f}) → {SAVE_DIR}")

    logger.info(f"\n🎉 Training complete. Best Val Accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    train()
