import importlib
import os
import unittest
from unittest.mock import Mock, patch

import config
import scraping


def sample():
    return scraping.fetch_tweets_for_keyword("MBG", "makan", 3, 100, 200)


class KeywordTests(unittest.TestCase):
    def configure(self, **env):
        self.addCleanup(importlib.reload, scraping)
        self.addCleanup(importlib.reload, config)
        with patch.dict(os.environ, env, clear=True), patch("dotenv.load_dotenv"):
            importlib.reload(config)
            importlib.reload(scraping)

    @patch("time.sleep")
    @patch("requests.get")
    def test_policy_window_survives_pagination(self, get, sleep):
        self.configure(X_SEARCH_PROVIDER="blipbird", BLIPBIRD_API_KEY="reader", TWITTERAPI_KEY="old")
        get.return_value = Mock(status_code=200)
        get.return_value.json.side_effect = [
            {"tweets": [{"id": i, "author": {"userName": "demo"}}],
             "next_cursor": "opaque", "has_next_page": True}
            for i in (7, 8)
        ]
        rows = sample()
        self.assertEqual([row["tweet_id"] for row in rows], ["7", "8"])
        self.assertEqual(rows[0]["policy"], "MBG")
        self.assertEqual(get.call_count, 2)
        self.assertEqual(get.call_args.args[0], "https://api.blipbird.com/twitter/tweet/advanced_search")
        request = get.call_args.kwargs
        self.assertIn("since_time:100 until_time:200", request["params"]["query"])
        self.assertEqual(request["params"]["cursor"], "opaque")
        self.assertEqual(request["headers"]["X-API-Key"], "reader")
        self.assertFalse(request["allow_redirects"])

    @patch("requests.get")
    def test_missing_selected_key(self, get):
        self.configure(X_SEARCH_PROVIDER="blipbird", TWITTERAPI_KEY="old")
        with self.assertRaisesRegex(ValueError, "BLIPBIRD_API_KEY"):
            sample()
        get.assert_not_called()

    @patch("requests.get")
    def test_stop_the_run_on_discontinuation(self, get):
        self.configure(TWITTERAPI_KEY="old", BLIPBIRD_API_KEY="unused")
        get.return_value = Mock(status_code=410)
        with self.assertRaisesRegex(RuntimeError, "410 Gone"):
            sample()
        get.assert_called_once()
        self.assertEqual(get.call_args.kwargs["headers"]["X-API-Key"], "old")
