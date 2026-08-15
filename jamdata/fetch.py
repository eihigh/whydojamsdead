"""Polite, resumable HTTP fetching with an on-disk cache.

Every network read in this project goes through `get`. Responses are cached
under CACHE_DIR keyed by URL, so re-running any scraper is free and the
remote host is hit exactly once per resource.
"""

import gzip
import hashlib
import os
import random
import time
import urllib.error
import urllib.request

CACHE_DIR = os.environ.get(
    "JAMDATA_CACHE", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache")
)
CONTACT = os.environ.get("JAMDATA_CONTACT", "eihigh.contact@gmail.com")
USER_AGENT = f"whydojamsdead-research/0.1 (research on game jam lifecycles; +{CONTACT})"

MIN_INTERVAL = float(os.environ.get("JAMDATA_INTERVAL", "1.0"))  # seconds between requests
_last_request = [0.0]


def _throttle():
    wait = MIN_INTERVAL - (time.monotonic() - _last_request[0])
    if wait > 0:
        time.sleep(wait)
    _last_request[0] = time.monotonic()


def _cache_path(url):
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return os.path.join(CACHE_DIR, h[:2], h + ".gz")


def get(url, max_retries=4):
    """Return the body of `url` as text, from cache when available.

    Raises urllib.error.HTTPError for 4xx that are not worth retrying, so
    callers can distinguish "no such jam" (404) from transient failure.
    """
    path = _cache_path(url)
    if os.path.exists(path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return f.read()

    body = None
    for attempt in range(max_retries):
        _throttle()
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                body = raw.decode("utf-8", errors="replace")
            break
        except urllib.error.HTTPError as e:
            if e.code in (404, 403, 410):
                raise
            if attempt == max_retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == max_retries - 1:
                raise
        time.sleep((2**attempt) * 2 + random.random())

    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        f.write(body)
    os.replace(tmp, path)
    return body
