"""
STAGE 3 - Anotasi sentimen pakai 2 model AI berbeda (Gemini + Groq) sebagai
2 "anotator" independen, lalu hitung Cohen's Kappa.

FITUR CHECKPOINT/RESUME:
- Progress disimpan per-tweet ke file checkpoint (data/03_checkpoint.csv)
  segera setelah tiap tweet selesai dianotasi.
- Kalau script berhenti di tengah jalan (Ctrl+C, error, kena rate limit
  harian, laptop mati), tinggal jalankan lagi - otomatis lanjut dari
  tweet yang belum diproses, TIDAK mengulang dari awal.
- Tweet yang gagal (label "error") akan DICOBA LAGI di run berikutnya,
  bukan dianggap selesai.

Jalankan: python 03_annotation.py
Input   : data/02_data_clean.csv
Output  : data/03_data_labeled.csv (hanya baris yang 2 anotator sepakat)
"""
import os
import csv
import time
import pandas as pd
import google.generativeai as genai
from groq import Groq
from sklearn.metrics import cohen_kappa_score

from config import GEMINI_API_KEY, GROQ_API_KEY, PATH_CLEAN, PATH_LABELED, DATA_DIR

genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel("gemini-2.5-flash-lite")

groq_client = Groq(api_key=GROQ_API_KEY)
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"

CHECKPOINT_PATH = os.path.join(DATA_DIR, "03_checkpoint.csv")

ANNOTATION_PROMPT = """Anda adalah anotator sentimen. Klasifikasikan sentimen tweet berikut
terhadap kebijakan pemerintah menjadi salah satu dari: positif, negatif, netral.
Jawab HANYA dengan satu kata label tersebut, tanpa penjelasan tambahan.

Tweet: "{text}" """


def call_gemini(text):
    prompt = ANNOTATION_PROMPT.format(text=text[:400])
    try:
        response = gemini_model.generate_content(
            prompt, generation_config={"temperature": 0, "max_output_tokens": 10}
        )
        label = response.text.strip().lower()
        return label if label in ["positif", "negatif", "netral"] else "netral"
    except Exception as e:
        print(f"    Error Gemini: {e}")
        return "error"


def call_groq(text):
    prompt = ANNOTATION_PROMPT.format(text=text[:400])
    try:
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=10,
        )
        label = response.choices[0].message.content.strip().lower()
        return label if label in ["positif", "negatif", "netral"] else "netral"
    except Exception as e:
        print(f"    Error Groq: {e}")
        return "error"


def load_checkpoint():
    """Baca checkpoint kalau ada. Tweet dengan label 'error' dianggap
    BELUM selesai, supaya dicoba ulang otomatis di run berikutnya."""
    if not os.path.exists(CHECKPOINT_PATH):
        return set()

    checkpoint_df = pd.read_csv(CHECKPOINT_PATH, dtype={"tweet_id": str})
    checkpoint_df = checkpoint_df.drop_duplicates(subset="tweet_id", keep="last")

    success_ids = checkpoint_df[
        (checkpoint_df["label_gemini"] != "error") & (checkpoint_df["label_groq"] != "error")
    ]["tweet_id"]

    return set(success_ids)


def append_checkpoint(tweet_id, label_gemini, label_groq):
    file_exists = os.path.exists(CHECKPOINT_PATH)
    with open(CHECKPOINT_PATH, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["tweet_id", "label_gemini", "label_groq"])
        writer.writerow([tweet_id, label_gemini, label_groq])


def compute_kappa(df, col1="label_gemini", col2="label_groq"):
    valid = df[(df[col1] != "error") & (df[col2] != "error")]
    kappa = cohen_kappa_score(valid[col1], valid[col2])
    agreement = (valid[col1] == valid[col2]).mean()
    print(f"\nCohen's Kappa    : {kappa:.3f}")
    print(f"Percent Agreement: {agreement:.3f}")
    print(f"Data valid       : {len(valid)} dari {len(df)}")
    return kappa, agreement


def main():
    print("Load data bersih...")
    df = pd.read_csv(PATH_CLEAN, dtype={"tweet_id": str})
    total = len(df)
    print(f"Jumlah data: {total}")

    done_ids = load_checkpoint()
    remaining = df[~df["tweet_id"].isin(done_ids)]

    if done_ids:
        print(f"Checkpoint ditemukan: {len(done_ids)} tweet sudah selesai dianotasi sebelumnya.")
    print(f"Sisa yang perlu diproses: {len(remaining)}")

    if len(remaining) == 0:
        print("Semua data sudah selesai dianotasi sebelumnya, lanjut ke penggabungan hasil.")
    else:
        print("Menjalankan anotasi (bisa berhenti kapan saja dengan Ctrl+C, tinggal jalankan ulang untuk lanjut)...")
        processed_in_this_run = 0
        try:
            for _, row in remaining.iterrows():
                label_gemini = call_gemini(row["text"])
                time.sleep(4)
                label_groq = call_groq(row["text"])
                time.sleep(2)

                append_checkpoint(row["tweet_id"], label_gemini, label_groq)

                processed_in_this_run += 1
                total_done = len(done_ids) + processed_in_this_run
                if processed_in_this_run % 10 == 0:
                    print(f"  Progress: {total_done}/{total}")
        except KeyboardInterrupt:
            total_done = len(done_ids) + processed_in_this_run
            print(f"\nDihentikan manual. Progress tersimpan: {total_done}/{total}.")
            print("Jalankan ulang 'python 03_annotation.py' kapan saja untuk melanjutkan.")
            return

    print("\nMenggabungkan seluruh hasil checkpoint...")
    checkpoint_df = pd.read_csv(CHECKPOINT_PATH, dtype={"tweet_id": str})
    checkpoint_df = checkpoint_df.drop_duplicates(subset="tweet_id", keep="last")

    df = df.merge(checkpoint_df, on="tweet_id", how="left")

    n_missing = df["label_gemini"].isna().sum()
    if n_missing > 0:
        print(f"PERINGATAN: {n_missing} tweet belum punya label sama sekali. Jalankan ulang script ini.")

    kappa, agreement = compute_kappa(df.dropna(subset=["label_gemini", "label_groq"]))

    df_agreed = df[df["label_gemini"] == df["label_groq"]].copy()
    df_agreed["label_final"] = df_agreed["label_gemini"]
    print(f"\nData dengan kesepakatan (dipakai sebagai label final): {len(df_agreed)} dari {len(df)}")

    df_agreed.to_csv(PATH_LABELED, index=False, encoding="utf-8-sig")
    print(f"Selesai. Tersimpan di {PATH_LABELED}")


if __name__ == "__main__":
    main()