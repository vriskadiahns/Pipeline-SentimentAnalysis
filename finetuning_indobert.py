"""
STAGE 5 - Fine-tuning IndoBERT untuk klasifikasi sentimen.
SENGAJA dibuat sebagai script terpisah (bukan notebook) karena training
butuh waktu lama - lebih aman dijalankan dari terminal daripada notebook
yang bisa terputus kalau browser/kernel crash.

Jalankan: python finetuning_indobert.py
Input   : data/03_data_labeled_latest.csv, fallback ke data/03_data_labeled.csv
Output  : model tersimpan di ./indobert_finetuned/, evaluasi dicetak ke terminal
"""
import os
from math import ceil

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer
)

import config

LABEL2ID = {"negatif": 0, "netral": 1, "positif": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

TEXT_COLUMN = getattr(config, "INDOBERT_TEXT_COLUMN", "text_clean")
LABEL_COLUMN = getattr(config, "INDOBERT_LABEL_COLUMN", "label_final")
MODEL_NAME = getattr(config, "INDOBERT_MODEL_NAME", "indobenchmark/indobert-base-p2")
OUTPUT_DIR = getattr(config, "INDOBERT_OUTPUT_DIR", "./indobert_finetuned")
TEST_SIZE = getattr(config, "INDOBERT_TEST_SIZE", 0.2)
RANDOM_STATE = getattr(config, "INDOBERT_RANDOM_STATE", 42)
MAX_LEN = getattr(config, "INDOBERT_MAX_LEN", 128)
EPOCHS = getattr(config, "INDOBERT_EPOCHS", 3)
TRAIN_BATCH_SIZE = getattr(config, "INDOBERT_TRAIN_BATCH_SIZE", 8)
EVAL_BATCH_SIZE = getattr(config, "INDOBERT_EVAL_BATCH_SIZE", 8)
LOGGING_STEPS = getattr(config, "INDOBERT_LOGGING_STEPS", 10)

LABELED_DIR = os.path.dirname(config.PATH_LABELED) or "."
LABELED_NAME = os.path.splitext(os.path.basename(config.PATH_LABELED))[0]
LABELED_EXT = os.path.splitext(config.PATH_LABELED)[1] or ".csv"
PATH_LABELED_LATEST = os.path.join(LABELED_DIR, f"{LABELED_NAME}_latest{LABELED_EXT}")


class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = list(texts)
        self.labels = [LABEL2ID[str(label).strip().lower()] for label in labels]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx], truncation=True, padding="max_length",
            max_length=self.max_len, return_tensors="pt"
        )
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def input_path():
    if os.path.exists(PATH_LABELED_LATEST):
        return PATH_LABELED_LATEST
    if os.path.exists(config.PATH_LABELED):
        print(f"File latest tidak ditemukan, fallback ke {config.PATH_LABELED}.")
        return config.PATH_LABELED
    raise FileNotFoundError(
        f"File input tidak ditemukan: {PATH_LABELED_LATEST} atau {config.PATH_LABELED}"
    )


def resolve_text_column(df):
    if TEXT_COLUMN in df.columns:
        return TEXT_COLUMN
    if "text" in df.columns:
        print(f"Kolom {TEXT_COLUMN} tidak ada, fallback ke kolom text.")
        return "text"
    raise ValueError(f"Kolom teks tidak ditemukan. Butuh {TEXT_COLUMN} atau text.")


def validate_dataset(df, text_column):
    missing_columns = [
        column for column in [text_column, LABEL_COLUMN] if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak ada: {', '.join(missing_columns)}")

    df = df.dropna(subset=[text_column, LABEL_COLUMN]).copy()
    df[text_column] = df[text_column].astype(str)
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(str).str.strip().str.lower()
    df = df[(df[text_column].str.strip() != "") & (df[LABEL_COLUMN].str.strip() != "")]

    unknown_labels = sorted(set(df[LABEL_COLUMN]) - set(LABEL2ID))
    if unknown_labels:
        raise ValueError(
            "Label tidak dikenali: "
            + ", ".join(unknown_labels)
            + ". Label valid: "
            + ", ".join(LABEL2ID)
        )

    if len(df) < 2:
        raise ValueError("Data berlabel terlalu sedikit untuk train/test split.")
    if df[LABEL_COLUMN].nunique() < 2:
        raise ValueError("Fine-tuning butuh minimal 2 kelas label berbeda.")

    class_counts = df[LABEL_COLUMN].value_counts()
    rare_labels = class_counts[class_counts < 2].index
    if len(rare_labels) > 0:
        print(
            "Label dengan kurang dari 2 data dihapus untuk fine-tuning: "
            + ", ".join(rare_labels)
        )
        df = df[~df[LABEL_COLUMN].isin(rare_labels)].copy()

    if len(df) < 2 or df[LABEL_COLUMN].nunique() < 2:
        raise ValueError("Data tidak cukup setelah membuang label yang terlalu sedikit.")

    return df


def effective_test_size(labels):
    n_classes = labels.nunique()
    configured_test_count = ceil(len(labels) * TEST_SIZE)

    if configured_test_count >= n_classes:
        return TEST_SIZE

    adjusted = n_classes / len(labels)
    print(f"Test size disesuaikan dari {TEST_SIZE} ke {adjusted:.3f} agar semua kelas terwakili.")
    return adjusted


def main():
    print("Cek ketersediaan GPU...")
    print("GPU tersedia:", torch.cuda.is_available())

    print("Load data berlabel...")
    df = pd.read_csv(input_path(), dtype={"tweet_id": str})
    text_column = resolve_text_column(df)
    df = validate_dataset(df, text_column)

    print(f"Jumlah data: {len(df)}")
    print(df[LABEL_COLUMN].value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        df[text_column],
        df[LABEL_COLUMN],
        test_size=effective_test_size(df[LABEL_COLUMN]),
        random_state=RANDOM_STATE,
        stratify=df[LABEL_COLUMN],
    )

    print("Load tokenizer & model dasar IndoBERT...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    train_dataset = SentimentDataset(X_train, y_train, tokenizer, max_len=MAX_LEN)
    test_dataset = SentimentDataset(X_test, y_test, tokenizer, max_len=MAX_LEN)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=LOGGING_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    print("Mulai training...")
    trainer.train()

    print("\nEvaluasi akhir:")
    eval_result = trainer.evaluate()
    print(eval_result)
    predictions = np.argmax(trainer.predict(test_dataset).predictions, axis=1)
    y_test_ids = [LABEL2ID[label] for label in y_test]
    print("\nClassification report:")
    print(
        classification_report(
            y_test_ids,
            predictions,
            labels=list(ID2LABEL),
            target_names=[ID2LABEL[label_id] for label_id in ID2LABEL],
            zero_division=0,
        )
    )

    print("\nMenyimpan model final...")
    final_dir = os.path.join(OUTPUT_DIR, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print("Selesai.")


if __name__ == "__main__":
    main()
