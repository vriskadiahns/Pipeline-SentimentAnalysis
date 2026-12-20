import os
import re
import time
import glob
from datetime import datetime, timezone, timedelta

import requests
import pandas as pd

from config import (
    TWITTERAPI_KEY,
    X_KEY_NAME,
    TWITTER_BASE_URL,
    POLICY_KEYWORDS,
    MAX_TWEETS_PER_POLICY,
    COLLECTION_WINDOW_DAYS,
    PATH_RAW,
)

RAW_DIR = os.path.dirname(PATH_RAW) or "."
RAW_NAME = os.path.splitext(os.path.basename(PATH_RAW))[0]
RAW_EXT = os.path.splitext(PATH_RAW)[1] or ".csv"
PARTIAL_DIR = os.path.join(RAW_DIR, "_partial")

RATE_LIMIT_SLEEP = 6
MAX_RATE_LIMIT_RETRIES = 10
REQUEST_TIMEOUT = 30
BETWEEN_KEYWORD_SLEEP = 6
RAW_RETENTION_DAYS = max(7, COLLECTION_WINDOW_DAYS)



def fetch_tweets_for_keyword(policy, keyword, max_tweets, day_start, day_end):
    if not TWITTER_BASE_URL:
        raise ValueError("X_SEARCH_PROVIDER harus twitterapi atau blipbird")
    if not TWITTERAPI_KEY:
        raise ValueError(f"{X_KEY_NAME} belum diatur")
    query = (
        f'"{keyword}" lang:in -filter:retweets '
        f"since_time:{day_start} until_time:{day_end}"
    )
    params = {"query": query, "queryType": "Latest"}
    cursor = None
    seen_cursors = set()
    collected = []
    rate_limit_hits = 0

    while len(collected) < max_tweets:
        if cursor:
            params["cursor"] = cursor

        try:
            response = requests.get(
                TWITTER_BASE_URL, headers={"X-API-Key": TWITTERAPI_KEY},
                params=params, timeout=REQUEST_TIMEOUT, allow_redirects=False,
            )
        except requests.RequestException as e:
            print(f"  Request gagal: {e}")
            break

        if response.status_code == 410:
            raise RuntimeError("Layanan pencarian X sudah dihentikan (410 Gone)")

        if response.status_code == 429:
            rate_limit_hits += 1
            if rate_limit_hits > MAX_RATE_LIMIT_RETRIES:
                print("  Rate limit terus terjadi, lewati keyword ini.")
                break
            print(f"  Rate limit, tunggu {RATE_LIMIT_SLEEP} detik...")
            time.sleep(RATE_LIMIT_SLEEP)
            continue

        if response.status_code != 200:
            print(f"  Error API: {response.status_code} {response.text}")
            break

        data = response.json()
        tweets = data.get("tweets", [])
        if not tweets:
            break

        for t in tweets:
            author = t.get("author") or {}
            collected.append({
                "policy": policy,
                "keyword": keyword,
                "tweet_id": str(t.get("id")),
                "tweet_url": t.get("url"),
                "text": t.get("text"),
                "lang": t.get("lang"),
                "created_at": t.get("createdAt"),
                "author_username": author.get("userName"),
                "like_count": t.get("likeCount"),
                "retweet_count": t.get("retweetCount"),
                "reply_count": t.get("replyCount"),
                "quote_count": t.get("quoteCount"),
                "view_count": t.get("viewCount"),
                "bookmark_count": t.get("bookmarkCount"),
                "is_reply": t.get("isReply"),
            })
            if len(collected) >= max_tweets:
                break

        cursor = data.get("next_cursor")
        if not cursor or cursor in seen_cursors or not data.get("has_next_page", True):
            break
        seen_cursors.add(cursor)

        time.sleep(RATE_LIMIT_SLEEP)

    return collected


def save_partial(policy, tweets):
    if not tweets:
        return
    os.makedirs(PARTIAL_DIR, exist_ok=True)
    safe_name = "".join(c if c.isalnum() else "_" for c in policy)
    path = os.path.join(PARTIAL_DIR, f"{safe_name}.csv")
    pd.DataFrame(tweets).to_csv(path, index=False, encoding="utf-8-sig")


def run_path_for(run_time):
    stamp = run_time.strftime("%Y-%m-%d_%H%M%S")
    return os.path.join(RAW_DIR, f"{RAW_NAME}_{stamp}{RAW_EXT}")


def latest_path():
    return os.path.join(RAW_DIR, f"{RAW_NAME}_latest{RAW_EXT}")


def cleanup_old_archives():
    cutoff = datetime.now(timezone.utc) - timedelta(days=RAW_RETENTION_DAYS)
    pattern = re.compile(rf"^{re.escape(RAW_NAME)}_(\d{{4}}-\d{{2}}-\d{{2}})_(\d{{6}}){re.escape(RAW_EXT)}$")

    for path in glob.glob(os.path.join(RAW_DIR, f"{RAW_NAME}_*{RAW_EXT}")):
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
    if not POLICY_KEYWORDS:
        print("POLICY_KEYWORDS kosong, tidak ada yang bisa di-scrape.")
        return

    run_time = datetime.now(timezone.utc)
    day_end = int(run_time.timestamp())
    day_start = day_end - (COLLECTION_WINDOW_DAYS * 24 * 60 * 60)

    print("=" * 60)
    print("STAGE 1 - SCRAPING DATA X")
    print(f"Periode: {COLLECTION_WINDOW_DAYS} hari terakhir")
    print(f"Maksimal tweet per kebijakan: {MAX_TWEETS_PER_POLICY}")
    print("=" * 60)

    all_tweets = []

    for policy, keywords in POLICY_KEYWORDS.items():
        print(f"\nPOLICY: {policy}")
        policy_tweets = []

        for keyword in keywords:
            remaining = MAX_TWEETS_PER_POLICY - len(policy_tweets)
            if remaining <= 0:
                break

            print(f"  Keyword: {keyword}")
            result = fetch_tweets_for_keyword(policy, keyword, remaining, day_start, day_end)
            policy_tweets.extend(result)
            print(f"    Terkumpul: {len(result)} ({len(policy_tweets)}/{MAX_TWEETS_PER_POLICY})")

            time.sleep(BETWEEN_KEYWORD_SLEEP)

        all_tweets.extend(policy_tweets)
        save_partial(policy, policy_tweets)
        print(f"  Total {policy}: {len(policy_tweets)} tweet")

    df = pd.DataFrame(all_tweets)
    if df.empty:
        print("\nTidak ada tweet yang berhasil dikumpulkan.")
        return

    os.makedirs(RAW_DIR, exist_ok=True)
    df.to_csv(run_path_for(run_time), index=False, encoding="utf-8-sig")
    df.to_csv(latest_path(), index=False, encoding="utf-8-sig")
    cleanup_old_archives()

    print("\n" + "=" * 60)
    print("SCRAPING SELESAI")
    print(f"Total baris: {len(df)}")
    print(f"File: {run_path_for(run_time)}")
    print(f"Latest: {latest_path()}")
    print("\nJumlah data per policy:")
    print(df["policy"].value_counts().to_string())


if __name__ == "__main__":
    main()