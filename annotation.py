"""
STAGE 3 - Anotasi sentimen pakai 2 model AI berbeda (Gemini + Groq) sebagai
2 "anotator" independen, lalu hitung Cohen's Kappa.
Jalankan: python 03_annotation.py
Input   : data/02_data_clean.csv
Output  : data/03_data_labeled.csv (hanya baris yang 2 anotator sepakat)
"""
import time
import pandas as pd
import google.generativeai as genai
from groq import Groq
from sklearn.metrics import cohen_kappa_score

from config import GEMINI_API_KEY, GROQ_API_KEY, PATH_CLEAN, PATH_LABELED

genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel("gemini-2.5-flash-lite")

groq_client = Groq(api_key=GROQ_API_KEY)
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"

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
        print("  Error Gemini:", e)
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
        print("  Error Groq:", e)
        return "error"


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
    print(f"Jumlah data: {len(df)}")

    print("Menjalankan anotasi (ini bisa makan waktu, ada jeda rate-limit)...")
    labels_gemini, labels_groq = [], []
    for i, text in enumerate(df["text"]):
        labels_gemini.append(call_gemini(text))
        time.sleep(4)
        labels_groq.append(call_groq(text))
        time.sleep(2)
        if (i + 1) % 10 == 0:
            print(f"  Progress: {i + 1}/{len(df)}")

    df["label_gemini"] = labels_gemini
    df["label_groq"] = labels_groq

    kappa, agreement = compute_kappa(df)

    # ambil hanya baris yang 2 anotator sepakat, sebagai label final
    df_agreed = df[df["label_gemini"] == df["label_groq"]].copy()
    df_agreed["label_final"] = df_agreed["label_gemini"]
    print(f"\nData dengan kesepakatan (dipakai sebagai label final): {len(df_agreed)} dari {len(df)}")

    df_agreed.to_csv(PATH_LABELED, index=False, encoding="utf-8-sig")
    print(f"Selesai. Tersimpan di {PATH_LABELED}")


if __name__ == "__main__":
    main()  