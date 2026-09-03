"""
STAGE 4 - Model baseline: TF-IDF + SVM, TF-IDF + Logistic Regression
Jalankan: python baseline_model.py
Input   : data/03_data_labeled_latest.csv (hasil terakhir dari Stage 3)
Output  : cetak hasil evaluasi ke terminal (tidak menyimpan model, hanya sanity-check)
"""
import os
from math import ceil

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

import config

TEXT_COLUMN = getattr(config, "BASELINE_TEXT_COLUMN", "text_clean")
LABEL_COLUMN = getattr(config, "BASELINE_LABEL_COLUMN", "label_final")
TEST_SIZE = getattr(config, "BASELINE_TEST_SIZE", 0.2)
RANDOM_STATE = getattr(config, "BASELINE_RANDOM_STATE", 42)
TFIDF_MAX_FEATURES = getattr(config, "BASELINE_TFIDF_MAX_FEATURES", 5000)
SVM_KERNEL = getattr(config, "BASELINE_SVM_KERNEL", "linear")
LOGREG_MAX_ITER = getattr(config, "BASELINE_LOGREG_MAX_ITER", 1000)

LABELED_DIR = os.path.dirname(config.PATH_LABELED) or "."
LABELED_NAME = os.path.splitext(os.path.basename(config.PATH_LABELED))[0]
LABELED_EXT = os.path.splitext(config.PATH_LABELED)[1] or ".csv"
PATH_LABELED_LATEST = os.path.join(LABELED_DIR, f"{LABELED_NAME}_latest{LABELED_EXT}")


def input_path():
    if os.path.exists(PATH_LABELED_LATEST):
        return PATH_LABELED_LATEST
    if os.path.exists(config.PATH_LABELED):
        print(f"File latest tidak ditemukan, fallback ke {config.PATH_LABELED}.")
        return config.PATH_LABELED
    raise FileNotFoundError(
        f"File input tidak ditemukan: {PATH_LABELED_LATEST} atau {config.PATH_LABELED}"
    )


def evaluate(y_true, y_pred, name):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    print(f"\n--- {name} ---")
    print(f"Accuracy : {acc:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall   : {recall:.3f}")
    print(f"F1-score : {f1:.3f}")
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, zero_division=0))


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
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(str)
    df = df[(df[text_column].str.strip() != "") & (df[LABEL_COLUMN].str.strip() != "")]

    if len(df) < 2:
        raise ValueError("Data berlabel terlalu sedikit untuk train/test split.")
    if df[LABEL_COLUMN].nunique() < 2:
        raise ValueError("Baseline butuh minimal 2 kelas label berbeda.")

    class_counts = df[LABEL_COLUMN].value_counts()
    rare_labels = class_counts[class_counts < 2].index
    if len(rare_labels) > 0:
        print(
            "Label dengan kurang dari 2 data dihapus untuk baseline: "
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

    vectorizer = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    svm = SVC(kernel=SVM_KERNEL)
    svm.fit(X_train_tfidf, y_train)
    evaluate(y_test, svm.predict(X_test_tfidf), "TF-IDF + SVM")

    logreg = LogisticRegression(max_iter=LOGREG_MAX_ITER)
    logreg.fit(X_train_tfidf, y_train)
    evaluate(y_test, logreg.predict(X_test_tfidf), "TF-IDF + Logistic Regression")


if __name__ == "__main__":
    main()
