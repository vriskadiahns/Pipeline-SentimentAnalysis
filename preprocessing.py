"""
STAGE 2 - Pra-pemrosesan teks: case folding, cleaning, normalization, tokenization
Jalankan: python 02_preprocessing.py
Input   : data/01_data_mentah_latest.csv (hasil terakhir dari Stage 1)
Output  : data/02_data_clean_YYYY-MM-DD_HHMMSS.csv  -> arsip per-run
          data/02_data_clean_latest.csv             -> selalu data run terakhir
"""

import os
import re
import glob
import pandas as pd
from datetime import datetime, timezone, timedelta
from transformers import AutoTokenizer

from config import PATH_RAW, PATH_CLEAN, PROTECTED_TERMS, COLLECTION_WINDOW_DAYS

ALAY_URL = "https://raw.githubusercontent.com/nasalsabila/kamus-alay/master/colloquial-indonesian-lexicon.csv"

# Stage 1 menyimpan data terbaru sebagai <nama>_latest.csv, bukan PATH_RAW langsung
_RAW_DIR = os.path.dirname(PATH_RAW) or "."
_RAW_NAME = os.path.splitext(os.path.basename(PATH_RAW))[0]
_RAW_EXT = os.path.splitext(PATH_RAW)[1] or ".csv"
PATH_RAW_LATEST = os.path.join(_RAW_DIR, f"{_RAW_NAME}_latest{_RAW_EXT}")

# Output Stage 2 juga diarsipkan per-run, umurnya ikut rolling window yang sama
CLEAN_DIR = os.path.dirname(PATH_CLEAN) or "."
CLEAN_NAME = os.path.splitext(os.path.basename(PATH_CLEAN))[0]
CLEAN_EXT = os.path.splitext(PATH_CLEAN)[1] or ".csv"
CLEAN_RETENTION_DAYS = max(7, COLLECTION_WINDOW_DAYS)

N_SAMPLES = 3  # jumlah contoh yang ditampilkan tiap step untuk sanity-check


def load_normalization_dict():
    try:
        alay_df = pd.read_csv(ALAY_URL)
    except Exception as e:
        print(f"  Gagal download kamus normalisasi: {e}")
        print("  Lanjut tanpa normalisasi kamus alay.")
        return {}
    normalization_dict = dict(zip(alay_df["slang"], alay_df["formal"]))
    for term in PROTECTED_TERMS:
        normalization_dict.pop(term, None)
    return normalization_dict


def case_folding(text):
    if pd.isna(text):
        return ""
    return str(text).lower()


def cleaning(text):
    text = re.sub(r"http\S+|www\S+", "", text)
    # tanda baca dibuang di sini (bukan cuma di-spasi-in) supaya kata yang
    # nempel tanda baca, mis. "bgt," atau "gaje!", tetap bisa dikenali
    # kamus normalisasi setelah di-split jadi token.
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def make_normalization_fn(normalization_dict):
    def normalization(text):
        words = text.split()
        return " ".join(normalization_dict.get(w, w) for w in words)
    return normalization


def show_before_after(step_name, before_series, after_series, n=N_SAMPLES):
    print(f"\n--- {step_name} ---")
    for i in range(min(n, len(before_series))):
        print(f"SEBELUM: {str(before_series.iloc[i])[:100]}")
        print(f"SESUDAH: {str(after_series.iloc[i])[:100]}")
        print()


def run_path_for(run_time):
    stamp = run_time.strftime("%Y-%m-%d_%H%M%S")
    return os.path.join(CLEAN_DIR, f"{CLEAN_NAME}_{stamp}{CLEAN_EXT}")


def latest_path():
    return os.path.join(CLEAN_DIR, f"{CLEAN_NAME}_latest{CLEAN_EXT}")


def cleanup_old_archives():
    cutoff = datetime.now(timezone.utc) - timedelta(days=CLEAN_RETENTION_DAYS)
    pattern = re.compile(rf"^{re.escape(CLEAN_NAME)}_(\d{{4}}-\d{{2}}-\d{{2}})_(\d{{6}}){re.escape(CLEAN_EXT)}$")

    for path in glob.glob(os.path.join(CLEAN_DIR, f"{CLEAN_NAME}_*{CLEAN_EXT}")):
        fname = os.path.basename(path)
        match = pattern.match(fname)
        if not match:
            continue

        file_time = datetime.strptime(
            f"{match.group(1)}_{match.group(2)}", "%Y-%m-%d_%H%M%S"
        ).replace(tzinfo=timezone.utc)

        if file_time < cutoff:
            os.remove(path)
            print(f"  Hapus arsip lama: {fname}")


def main():
    run_time = datetime.now(timezone.utc)

    print("Load data mentah...")
    df = pd.read_csv(PATH_RAW_LATEST, dtype={"tweet_id": str})
    print(f"Jumlah data: {len(df)}")

    print("Load kamus normalisasi...")
    normalization_dict = load_normalization_dict()
    normalization = make_normalization_fn(normalization_dict)

    print("Load IndoBERT tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("indobenchmark/indobert-base-p2")

    # setiap step disimpan di kolom terpisah, semua ikut disimpan ke output
    df["text_case_folded"] = df["text"].apply(case_folding)
    show_before_after("CASE FOLDING", df["text"], df["text_case_folded"])

    df["text_cleaned"] = df["text_case_folded"].apply(cleaning)
    show_before_after("CLEANING", df["text_case_folded"], df["text_cleaned"])

    df["text_clean"] = df["text_cleaned"].apply(normalization)
    show_before_after("NORMALIZATION", df["text_cleaned"], df["text_clean"])

    df["tokens"] = df["text_clean"].apply(tokenizer.tokenize)
    show_before_after("TOKENIZATION", df["text_clean"], df["tokens"])

    os.makedirs(CLEAN_DIR, exist_ok=True)
    df.to_csv(run_path_for(run_time), index=False, encoding="utf-8-sig")
    df.to_csv(latest_path(), index=False, encoding="utf-8-sig")
    cleanup_old_archives()

    print(f"\nSelesai. Arsip: {run_path_for(run_time)}")
    print(f"Latest: {latest_path()}")


if __name__ == "__main__":
    main()