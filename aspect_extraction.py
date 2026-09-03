"""
STAGE 6 - Ekstraksi aspek (menggantikan BERTopic) berdasarkan Teori
Implementasi Kebijakan George C. Edward III (1980): Komunikasi, Sumber
Daya, Disposisi, Struktur Birokrasi + Transparansi tambahan.

Jalankan: python aspect_extraction.py
Input   : data/03_data_labeled_latest.csv, fallback ke data/03_data_labeled.csv
Output  : data/06_hasil_akhir.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

import config

TEXT_COLUMN = getattr(config, "ASPECT_TEXT_COLUMN", "text_clean")
LABEL_COLUMN = getattr(config, "ASPECT_LABEL_COLUMN", "label_final")
MODEL_NAME = getattr(config, "ASPECT_EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
ASPECT_THRESHOLD = getattr(config, "ASPECT_THRESHOLD", 0.3)
BATCH_SIZE = getattr(config, "ASPECT_BATCH_SIZE", 32)

LABELED_DIR = os.path.dirname(config.PATH_LABELED) or "."
LABELED_NAME = os.path.splitext(os.path.basename(config.PATH_LABELED))[0]
LABELED_EXT = os.path.splitext(config.PATH_LABELED)[1] or ".csv"
PATH_LABELED_LATEST = os.path.join(LABELED_DIR, f"{LABELED_NAME}_latest{LABELED_EXT}")

ASPECT_DEFINITIONS = {
    "Komunikasi": [
        "sosialisasi program tidak jelas",
        "informasi program sulit diakses masyarakat",
        "kurang komunikasi ke publik",
        "masyarakat tidak paham cara mendaftar program",
    ],
    "Sumber Daya": [
        "anggaran program tidak mencukupi",
        "kualitas fasilitas kurang baik",
        "keterlambatan distribusi bantuan",
        "sumber daya manusia pelaksana kurang",
    ],
    "Disposisi": [
        "petugas pelaksana tidak profesional",
        "kurang komitmen dari pelaksana program",
        "sikap pelaksana lapangan kurang baik",
    ],
    "Struktur Birokrasi": [
        "proses birokrasi berbelit-belit",
        "koordinasi antar instansi buruk",
        "prosedur pengajuan rumit",
    ],
    "Transparansi": [
        "data penerima tidak transparan",
        "dugaan korupsi dalam program",
        "laporan penggunaan anggaran tidak jelas",
    ],
}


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

    if df.empty:
        raise ValueError("Data kosong setelah membuang teks/label yang kosong.")

    return df


def build_aspect_matrix(aspect_definitions, model):
    aspect_names = list(aspect_definitions.keys())
    aspect_vectors = [
        np.mean(model.encode(examples, batch_size=BATCH_SIZE, show_progress_bar=False), axis=0)
        for examples in aspect_definitions.values()
    ]
    return aspect_names, np.array(aspect_vectors)


def main():
    print("Load data berlabel...")
    df = pd.read_csv(input_path(), dtype={"tweet_id": str})
    text_column = resolve_text_column(df)
    df = validate_dataset(df, text_column)
    print(f"Jumlah data: {len(df)}")

    print("Load model embedding...")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)

    aspect_names, aspect_matrix = build_aspect_matrix(ASPECT_DEFINITIONS, model)

    print("Menghitung embedding tweet...")
    text_embeddings = model.encode(
        df[text_column].tolist(),
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
    )

    print("Menghitung cosine similarity ke tiap aspek...")
    similarities = cosine_similarity(text_embeddings, aspect_matrix)

    df["aspect"] = [aspect_names[i] for i in similarities.argmax(axis=1)]
    df["aspect_score"] = similarities.max(axis=1)
    df.loc[df["aspect_score"] < ASPECT_THRESHOLD, "aspect"] = "Tidak Teridentifikasi"

    print("\n=== Distribusi Aspek ===")
    print(df["aspect"].value_counts())
    print("\n=== Sentimen per Aspek ===")
    print(pd.crosstab(df["aspect"], df[LABEL_COLUMN]))

    df.to_csv(config.PATH_FINAL, index=False, encoding="utf-8-sig")
    print(f"\nSelesai. Tersimpan di {config.PATH_FINAL}")


if __name__ == "__main__":
    main()
