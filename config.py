import os
from dotenv import load_dotenv

load_dotenv()

# API CONFIG

# For paid search, set X_SEARCH_PROVIDER=blipbird and BLIPBIRD_API_KEY in .env.
# Results are billed before MAX_TWEETS_PER_POLICY and local deduplication.
X_SEARCH_PROVIDER = os.getenv("X_SEARCH_PROVIDER", "twitterapi")
X_KEY_NAME = "BLIPBIRD_API_KEY" if X_SEARCH_PROVIDER == "blipbird" else "TWITTERAPI_KEY"
TWITTERAPI_KEY = os.getenv(X_KEY_NAME, "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

TWITTER_BASE_URL = {
    "twitterapi": "https://api.twitterapi.io/twitter/tweet/advanced_search",
    "blipbird": "https://api.blipbird.com/twitter/tweet/advanced_search",
}.get(X_SEARCH_PROVIDER)

POLICY_KEYWORDS = {
    "MBG": [
        "Makan Bergizi Gratis",
        "MBG",
        "program MBG",
        "makan bergizi",
    ],

    "Kopdes Merah Putih": [
        "Kopdes Merah Putih",
        "Koperasi Desa Merah Putih",
    ],

    "RUU Perampasan Aset": [
        "RUU Perampasan Aset",
        "perampasan aset",
        "RUU perampasan harta",
    ],

    "Karhutla": [
        "karhutla",
        "kebakaran hutan dan lahan",
        "kebakaran hutan",
        "kebakaran lahan",
    ],

    "BPJS": [
        "BPJS",
        "BPJS Kesehatan",
        "iuran BPJS",
        "peserta BPJS",
        "layanan BPJS",
    ],

    "Energi dan Swasembada Pangan": [
        "swasembada pangan",
        "ketahanan pangan",
        "swasembada energi",
        "kebijakan energi",
        "kedaulatan energi",
    ],

    "Polemik Desil": [
        "desil",
        "data desil",
        "polemik desil",
        "desil kemiskinan",
        "desil DTSEN",
    ],

    "Pelarangan Kuota Internet Hangus": [
        "kuota hangus",
        "kuota internet hangus",
        "pelarangan kuota hangus",
        "kuota tidak hangus",
        "masa berlaku kuota",
    ],

    "Coretax": [
        "Coretax",
        "Coretax DJP",
        "sistem Coretax",
        "Coretax pajak",
        "Coretax Indonesia",
    ],

    "UMP/UMK": [
        "UMP",
        "UMK",
        "upah minimum",
        "upah minimum provinsi",
        "upah minimum kabupaten",
        "upah minimum kota",
    ],
}

KEYWORDS = [
    keyword
    for keyword_list in POLICY_KEYWORDS.values()
    for keyword in keyword_list
]

MAX_TWEETS_PER_POLICY = 100
COLLECTION_WINDOW_DAYS = 1
ROLLING_WINDOW_DAYS = 7
MIN_TWEETS_FOR_ANALYSIS = 100
DEDUPLICATE_BY = "tweet_id"

DATA_DIR = os.path.join(os.path.dirname(__file__),"data")

os.makedirs(DATA_DIR, exist_ok=True)

PATH_RAW = os.path.join(DATA_DIR,"01_data_mentah.csv")
PATH_CLEAN = os.path.join(DATA_DIR,"02_data_clean.csv")
PATH_LABELED = os.path.join(DATA_DIR,"03_data_labeled.csv")
PATH_FINAL = os.path.join(DATA_DIR, "06_hasil_akhir.csv")

# Preprocessing terms that should not be changed by slang normalization.
PROTECTED_TERMS = {
    "mbg",
    "bpjs",
    "ump",
    "umk",
    "coretax",
    "karhutla",
    "dtsen",
}

# Annotation config
ANNOTATION_TEXT_COLUMN = "text_clean"
ANNOTATION_LABELS = ["positif", "negatif", "netral"]
ANNOTATION_MAX_CHARS = 400
ANNOTATION_MAX_OUTPUT_TOKENS = 10
ANNOTATION_GEMINI_MODEL = "gemini-2.5-flash-lite"
ANNOTATION_GROQ_MODEL = "llama-3.3-70b-versatile"
ANNOTATION_GEMINI_SLEEP = 4
ANNOTATION_GROQ_SLEEP = 2

# Baseline model config
BASELINE_TEXT_COLUMN = "text_clean"
BASELINE_LABEL_COLUMN = "label_final"
BASELINE_TEST_SIZE = 0.2
BASELINE_RANDOM_STATE = 42
BASELINE_TFIDF_MAX_FEATURES = 5000
BASELINE_SVM_KERNEL = "linear"
BASELINE_LOGREG_MAX_ITER = 1000

# IndoBERT fine-tuning config
INDOBERT_MODEL_NAME = "indobenchmark/indobert-base-p2"
INDOBERT_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "indobert_finetuned")
INDOBERT_TEXT_COLUMN = BASELINE_TEXT_COLUMN
INDOBERT_LABEL_COLUMN = BASELINE_LABEL_COLUMN
INDOBERT_TEST_SIZE = BASELINE_TEST_SIZE
INDOBERT_RANDOM_STATE = BASELINE_RANDOM_STATE
INDOBERT_MAX_LEN = 128
INDOBERT_EPOCHS = 3
INDOBERT_TRAIN_BATCH_SIZE = 8
INDOBERT_EVAL_BATCH_SIZE = 8
INDOBERT_LOGGING_STEPS = 10

# Aspect extraction config
ASPECT_TEXT_COLUMN = BASELINE_TEXT_COLUMN
ASPECT_LABEL_COLUMN = BASELINE_LABEL_COLUMN
ASPECT_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
ASPECT_THRESHOLD = 0.3
ASPECT_BATCH_SIZE = 32
