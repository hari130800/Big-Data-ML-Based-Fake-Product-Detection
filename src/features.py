"""Shared feature engineering, NLP extraction, universal brand lookup, and URL helpers."""

from __future__ import annotations

import math
import re
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from src.catalog import (
    BRAND_CATALOG,
    CATEGORY_DEFAULT_MSRP,
    CATEGORY_RISK,
    KNOWN_BRANDS,
    detect_brand_in_text,
    infer_category_from_text,
)

URGENCY_WORDS = [
    "limited time", "hurry", "act now", "last chance", "clearance blow",
    "99% off", "90% off", "85% off", "80% off", "75% off", "70% off",
    "replica", "mirror quality", "1:1", "aaa+", "factory direct",
    "original style", "super clone", "inspired by", "like original",
    "same factory", "oem", "unbelievable price", "guaranteed authentic",
    "no box", "bulk wholesale", "fast sell", "hot deal", "must buy",
    "flash sale", "direct from warehouse", "top grade", "high copy",
    "unauthorized import", "without box", "rep batch", "dupe",
]

WARRANTY_TERMS = [
    "official warranty", "manufacturer warranty", "1-year warranty",
    "2-year warranty", "serialized", "authorized dealer", "genuine invoice",
    "factory sealed", "money-back guarantee", "receipt included",
    "proof of authenticity", "care card", "original packaging",
    "batch code verified", "authentic retail", "sealed box", "tax invoice",
]

SUSPICIOUS_TLD = {
    ".xyz", ".top", ".shop", ".buzz", ".click", ".vip", ".loan",
    ".work", ".club", ".icu", ".site", ".store", ".rest", ".monster",
}

TRUSTED_DOMAINS = {
    "amazon.com", "amazon.in", "amazon.co.uk", "bestbuy.com", "apple.com",
    "nike.com", "adidas.com", "sony.com", "target.com", "walmart.com",
    "sephora.com", "flipkart.com", "nordstrom.com", "ebay.com", "rei.com",
    "samsung.com", "myntra.com", "bhphotovideo.com", "homedepot.com",
    "lowes.com", "ulta.com", "lego.com", "canon.com", "costco.com",
}

HIGH_RISK_ORIGINS = {"Unknown / Unlisted", "Drop-ship Hub", "Unverified Warehouse"}

NUMERIC_FEATURES = [
    "price_to_msrp_ratio",
    "discount_pct",
    "seller_age_days",
    "seller_rating",
    "seller_total_sales",
    "is_authorized_seller",
    "return_policy_days",
    "has_verified_badge",
    "cancellation_rate",
    "review_count",
    "avg_rating",
    "five_star_ratio",
    "one_star_ratio",
    "verified_purchase_ratio",
    "avg_review_length",
    "review_burst_score",
    "duplicate_review_ratio",
    "sentiment_rating_gap",
    "image_count",
    "has_stock_photo_only",
    "shipping_origin_match",
    "brand_mismatch_flag",
    "suspicious_url_score",
    "category_risk_score",
    "typo_brand_distance",
    "urgency_buzzword_count",
    "warranty_mention_count",
    "all_caps_ratio",
    "exclamation_count",
    "description_length",
    "price_log",
    "review_velocity_proxy",
]

FEATURE_LABELS: dict[str, str] = {
    "price_to_msrp_ratio": "Price / MSRP Ratio",
    "discount_pct": "Discount Percentage",
    "seller_age_days": "Seller Account Age (days)",
    "seller_rating": "Seller Rating (1-5)",
    "seller_total_sales": "Seller Total Sales",
    "is_authorized_seller": "Authorized Seller",
    "return_policy_days": "Return Policy (days)",
    "has_verified_badge": "Verified Store Badge",
    "cancellation_rate": "Order Cancellation Rate",
    "review_count": "Total Review Count",
    "avg_rating": "Average Product Rating",
    "five_star_ratio": "5-Star Review Ratio",
    "one_star_ratio": "1-Star Review Ratio",
    "verified_purchase_ratio": "Verified Purchase Ratio",
    "avg_review_length": "Avg Review Length (words)",
    "review_burst_score": "Review Burst Score",
    "duplicate_review_ratio": "Duplicate Review Ratio",
    "sentiment_rating_gap": "Rating-Sentiment Gap",
    "image_count": "Listing Image Count",
    "has_stock_photo_only": "Stock Photos Only",
    "shipping_origin_match": "Origin Matches Brand",
    "brand_mismatch_flag": "Brand Mismatch Flag",
    "suspicious_url_score": "Suspicious URL Score",
    "category_risk_score": "Category Fraud Risk",
    "typo_brand_distance": "Brand Spelling Anomaly",
    "urgency_buzzword_count": "Suspicious/Urgency Buzzwords",
    "warranty_mention_count": "Warranty & Proof Signals",
    "all_caps_ratio": "ALL-CAPS Title Ratio",
    "exclamation_count": "Exclamation Marks",
    "description_length": "Description Length (chars)",
    "price_log": "Log Listed Price",
    "review_velocity_proxy": "Reviews per Seller Day",
}

FEATURE_RISK_DIRECTION: dict[str, int] = {
    "price_to_msrp_ratio": -1,
    "discount_pct": 1,
    "seller_age_days": -1,
    "seller_rating": -1,
    "seller_total_sales": -1,
    "is_authorized_seller": -1,
    "return_policy_days": -1,
    "has_verified_badge": -1,
    "cancellation_rate": 1,
    "review_count": 0,
    "avg_rating": 0,
    "five_star_ratio": 1,
    "one_star_ratio": 1,
    "verified_purchase_ratio": -1,
    "avg_review_length": -1,
    "review_burst_score": 1,
    "duplicate_review_ratio": 1,
    "sentiment_rating_gap": 1,
    "image_count": -1,
    "has_stock_photo_only": 1,
    "shipping_origin_match": -1,
    "brand_mismatch_flag": 1,
    "suspicious_url_score": 1,
    "category_risk_score": 1,
    "typo_brand_distance": 1,
    "urgency_buzzword_count": 1,
    "warranty_mention_count": -1,
    "all_caps_ratio": 1,
    "exclamation_count": 1,
    "description_length": -1,
    "price_log": 0,
    "review_velocity_proxy": 1,
}


def levenshtein_distance(a: str, b: str) -> int:
    a, b = a.lower(), b.lower()
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def detect_brand_typo_distance(title: str, declared_brand: str) -> tuple[int, str | None]:
    title_low = (title or "").lower()
    target_brand = (declared_brand or "").strip()
    if not target_brand or target_brand.lower() in {"other / custom", "unknown"}:
        # Still check ALL known brands for typos inside title (universal mode!)
        tokens = re.findall(r"[a-zA-Z0-9]+", title_low)
        for kb in KNOWN_BRANDS:
            first_tok = kb.lower().split()[0]
            if len(first_tok) < 4 or first_tok in title_low:
                continue
            for tok in tokens:
                if abs(len(tok) - len(first_tok)) <= 2 and len(tok) >= 4:
                    d = levenshtein_distance(tok, first_tok)
                    if d == 1:
                        return 1, f"{tok} (similar to {kb})"
        return 0, None

    if target_brand.lower() in title_low:
        return 0, None

    tokens = re.findall(r"[a-zA-Z0-9]+", title_low)
    first_token = target_brand.lower().split()[0]
    if len(first_token) < 4:
        return 0, None

    best_dist = 99
    best_tok = None
    for tok in tokens:
        if abs(len(tok) - len(first_token)) <= 2 and len(tok) >= 3:
            d = levenshtein_distance(tok, first_token)
            if 1 <= d <= 2 and d < best_dist:
                best_dist = d
                best_tok = tok

    if best_tok is not None:
        return best_dist, best_tok
    return 0, None


def compute_suspicious_url_score(url: str) -> float:
    if not url or not str(url).strip():
        return 0.16
    raw = str(url).strip().lower()
    if not raw.startswith(("http://", "https://")):
        raw = "http://" + raw
    try:
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower()
        path = (parsed.path or "").lower()
    except Exception:
        return 0.75
    if not host:
        return 0.7

    score = 0.0
    if raw.startswith("http://"):
        score += 0.22

    if any(host == d or host.endswith("." + d) for d in TRUSTED_DOMAINS):
        score = max(0.0, score - 0.1)
        if any(k in path for k in ("replica", "clone", "copy", "aaa", "1-1", "dupe")):
            score += 0.45
        return round(min(1.0, score), 3)

    for tld in SUSPICIOUS_TLD:
        if host.endswith(tld):
            score += 0.42
            break

    hyphen_count = host.count("-")
    if hyphen_count >= 2:
        score += min(0.28, hyphen_count * 0.09)
    digit_count = sum(ch.isdigit() for ch in host)
    if digit_count >= 3:
        score += 0.18

    bad_domain_words = [
        "outlet", "cheap", "replica", "discount", "clearance", "dealz",
        "luxury-sale", "factory", "direct", "clone", "copy", "vip", "promo", "dupe", "rep",
    ]
    hits = sum(1 for w in bad_domain_words if w in host or w in path)
    score += min(0.42, hits * 0.18)

    if len(host) > 28:
        score += 0.12

    return round(min(1.0, max(0.05, score)), 3)


def count_phrase_hits(text: str, phrases: list[str]) -> int:
    low = (text or "").lower()
    return sum(1 for p in phrases if p in low)


def extract_text_metrics(title: str, description: str, review_sample: str = "", brand: str = "") -> dict[str, Any]:
    title_str = str(title or "")
    desc_str = str(description or "")
    rev_str = str(review_sample or "")
    combined = f"{title_str} {desc_str} {rev_str}"

    letters = [c for c in title_str if c.isalpha()]
    upper_letters = [c for c in letters if c.isupper()]
    all_caps_ratio = (len(upper_letters) / len(letters)) if letters else 0.0

    typo_dist, typo_tok = detect_brand_typo_distance(title_str, brand)
    urgency_hits = count_phrase_hits(combined, URGENCY_WORDS)
    warranty_hits = count_phrase_hits(combined, WARRANTY_TERMS)
    exclamation_count = title_str.count("!") + desc_str.count("!")

    pos_words = {"amazing", "perfect", "awesome", "love", "authentic", "genuine", "great", "best", "excellent", "fast", "solid"}
    neg_words = {"fake", "counterfeit", "cheap", "broken", "scam", "horrible", "terrible", "knockoff", "plastic", "smell", "peeling", "bad", "worst", "refund", "crooked"}
    words = re.findall(r"[a-z]+", rev_str.lower())
    pos_c = sum(1 for w in words if w in pos_words)
    neg_c = sum(1 for w in words if w in neg_words)
    review_sentiment = ((pos_c - neg_c) / max(1, pos_c + neg_c)) if words else 0.0

    return {
        "typo_brand_distance": int(typo_dist),
        "typo_token": typo_tok,
        "urgency_buzzword_count": int(urgency_hits),
        "warranty_mention_count": int(warranty_hits),
        "all_caps_ratio": round(all_caps_ratio, 4),
        "exclamation_count": int(min(20, exclamation_count)),
        "description_length": int(len(desc_str)),
        "review_sentiment": round(review_sentiment, 3),
    }


def enrich_listing_features(record: dict[str, Any]) -> dict[str, Any]:
    title = str(record.get("title") or "")
    description = str(record.get("description") or "")
    review_sample = str(record.get("review_sample") or "")
    url = str(record.get("url") or "")

    # Universal brand & category auto-resolution
    brand = str(record.get("brand") or "").strip()
    if not brand or brand.lower() in {"auto", "auto-detect", "other / custom"}:
        detected = detect_brand_in_text(title)
        if detected:
            brand = detected
        elif brand.lower() in {"auto", "auto-detect"}:
            brand = "Other / Custom"

    category = str(record.get("category") or "").strip()
    if brand in BRAND_CATALOG and not category:
        category = BRAND_CATALOG[brand]["category"]
    if not category or category == "Auto-Detect":
        category = infer_category_from_text(title, description)

    brand_info = BRAND_CATALOG.get(brand, {})
    fallback_msrp = CATEGORY_DEFAULT_MSRP.get(category, max(1.0, float(record.get("price") or 120.0)))
    msrp = float(record.get("msrp") or brand_info.get("msrp") or fallback_msrp)
    price = max(0.5, float(record.get("price") or msrp))
    price_ratio = price / max(1.0, msrp)
    discount_pct = max(0.0, min(99.0, (1.0 - price_ratio) * 100.0))

    text_m = extract_text_metrics(title, description, review_sample, brand)

    seller_age_days = max(1.0, float(record.get("seller_age_days", 180)))
    seller_rating = float(np.clip(float(record.get("seller_rating", 4.2)), 1.0, 5.0))
    seller_total_sales = max(0.0, float(record.get("seller_total_sales", 500)))
    is_authorized = int(bool(record.get("is_authorized_seller", 0)))
    return_policy_days = max(0.0, float(record.get("return_policy_days", 14)))
    has_verified_badge = int(bool(record.get("has_verified_badge", 0)))
    cancellation_rate = float(np.clip(float(record.get("cancellation_rate", 0.03)), 0.0, 1.0))

    review_count = max(0.0, float(record.get("review_count", 25)))
    avg_rating = float(np.clip(float(record.get("avg_rating", 4.3)), 1.0, 5.0))
    five_star_ratio = float(np.clip(float(record.get("five_star_ratio", 0.6)), 0.0, 1.0))
    one_star_ratio = float(np.clip(float(record.get("one_star_ratio", 0.08)), 0.0, 1.0))
    verified_ratio = float(np.clip(float(record.get("verified_purchase_ratio", 0.72)), 0.0, 1.0))
    avg_review_length = max(1.0, float(record.get("avg_review_length", 24)))
    review_burst_score = float(np.clip(float(record.get("review_burst_score", 0.18)), 0.0, 1.0))
    dup_review_ratio = float(np.clip(float(record.get("duplicate_review_ratio", 0.05)), 0.0, 1.0))

    if "sentiment_rating_gap" in record and record["sentiment_rating_gap"] is not None:
        sentiment_gap = float(np.clip(float(record["sentiment_rating_gap"]), 0.0, 1.0))
    else:
        norm_rating = (avg_rating - 1.0) / 4.0
        norm_sent = (text_m["review_sentiment"] + 1.0) / 2.0
        sentiment_gap = abs(norm_rating - norm_sent) if review_sample.strip() else 0.12

    image_count = max(0.0, float(record.get("image_count", 4)))
    has_stock_photo_only = int(bool(record.get("has_stock_photo_only", 0)))

    if "shipping_origin_match" in record and record["shipping_origin_match"] is not None:
        origin_match = int(bool(record["shipping_origin_match"]))
    else:
        origin = str(record.get("shipping_origin") or "")
        expected = brand_info.get("origin", "")
        if origin in HIGH_RISK_ORIGINS:
            origin_match = 0
        elif expected and origin and origin.lower() == expected.lower():
            origin_match = 1
        elif origin in {"USA", "UK", "Germany", "Japan", "Canada", "France", "Italy", "Authorized Regional Hub"}:
            origin_match = 1
        else:
            origin_match = 0

    brand_mismatch_flag = int(bool(record.get("brand_mismatch_flag", 0)))
    if not brand_mismatch_flag and text_m["typo_brand_distance"] > 0:
        brand_mismatch_flag = 1

    url_score = (
        float(record["suspicious_url_score"])
        if record.get("suspicious_url_score") is not None
        else compute_suspicious_url_score(url)
    )
    cat_risk = float(CATEGORY_RISK.get(category, 0.70))
    review_velocity = min(20.0, review_count / max(1.0, seller_age_days))

    combined_text = f"{title} {description} {review_sample}".strip()

    return {
        "resolved_brand": brand or "Other / Custom",
        "resolved_category": category,
        "resolved_msrp": round(msrp, 2),
        "combined_text": combined_text,
        "typo_token": text_m["typo_token"],
        "price_to_msrp_ratio": round(price_ratio, 4),
        "discount_pct": round(discount_pct, 2),
        "seller_age_days": round(seller_age_days, 1),
        "seller_rating": round(seller_rating, 2),
        "seller_total_sales": round(seller_total_sales, 0),
        "is_authorized_seller": is_authorized,
        "return_policy_days": round(return_policy_days, 0),
        "has_verified_badge": has_verified_badge,
        "cancellation_rate": round(cancellation_rate, 4),
        "review_count": round(review_count, 0),
        "avg_rating": round(avg_rating, 2),
        "five_star_ratio": round(five_star_ratio, 4),
        "one_star_ratio": round(one_star_ratio, 4),
        "verified_purchase_ratio": round(verified_ratio, 4),
        "avg_review_length": round(avg_review_length, 1),
        "review_burst_score": round(review_burst_score, 4),
        "duplicate_review_ratio": round(dup_review_ratio, 4),
        "sentiment_rating_gap": round(sentiment_gap, 4),
        "image_count": round(image_count, 0),
        "has_stock_photo_only": has_stock_photo_only,
        "shipping_origin_match": origin_match,
        "brand_mismatch_flag": brand_mismatch_flag,
        "suspicious_url_score": round(url_score, 4),
        "category_risk_score": round(cat_risk, 4),
        "typo_brand_distance": int(text_m["typo_brand_distance"]),
        "urgency_buzzword_count": int(text_m["urgency_buzzword_count"]),
        "warranty_mention_count": int(text_m["warranty_mention_count"]),
        "all_caps_ratio": float(text_m["all_caps_ratio"]),
        "exclamation_count": int(text_m["exclamation_count"]),
        "description_length": int(text_m["description_length"]),
        "price_log": round(math.log1p(price), 4),
        "review_velocity_proxy": round(review_velocity, 4),
    }


def build_combined_text_series(df: pd.DataFrame) -> pd.Series:
    if "combined_text" in df.columns:
        return df["combined_text"].fillna("").astype(str)
    title = df.get("title", pd.Series([""] * len(df))).fillna("").astype(str)
    desc = df.get("description", pd.Series([""] * len(df))).fillna("").astype(str)
    rev = df.get("review_sample", pd.Series([""] * len(df))).fillna("").astype(str)
    return (title + " " + desc + " " + rev).str.strip()


def fetch_url_metadata(url: str, timeout: int = 8) -> dict[str, Any]:
    """Safely fetch public HTML metadata (OpenGraph / JSON-LD) without bypassing anti-bot checks."""
    import json
    import requests
    from bs4 import BeautifulSoup

    raw = str(url or "").strip()
    if not raw.startswith(("http://", "https://")):
        return {"ok": False, "error": "Please provide a valid http:// or https:// URL."}

    parsed = urlparse(raw)
    if not parsed.hostname or parsed.hostname in {"localhost", "127.0.0.1", "0.0.0.0"}:
        return {"ok": False, "error": "Local/internal URLs are not allowed for security reasons."}

    headers = {
        "User-Agent": "BigDataMLFakeProductDetector/2.0 (+https://example.local/research)",
        "Accept": "text/html,application/xhtml+xml",
    }
    try:
        resp = requests.get(raw, headers=headers, timeout=timeout, allow_redirects=True)
    except requests.RequestException as exc:
        return {
            "ok": False,
            "blocked": True,
            "error": f"Could not reach URL directly ({type(exc).__name__}). Paste the listing details manually below.",
        }

    if resp.status_code in (401, 403, 429, 503):
        return {
            "ok": False,
            "blocked": True,
            "status_code": resp.status_code,
            "error": f"Target site returned HTTP {resp.status_code} (bot protection or login required). Paste listing details manually to analyze.",
        }

    body_lower = resp.text[:40000].lower()
    bot_markers = ["captcha", "cf-turnstile", "verify you are human", "robot check", "access denied"]
    if any(m in body_lower for m in bot_markers) and len(resp.text) < 25000:
        return {
            "ok": False,
            "blocked": True,
            "error": "Site showed a CAPTCHA or bot check. This tool never bypasses verification gates — paste listing details manually instead.",
        }

    soup = BeautifulSoup(resp.text, "html.parser")
    title, description, brand = "", "", ""
    price = None
    image_count = len(soup.find_all("img"))

    og_title = soup.find("meta", property="og:title")
    if og_title and og_title.get("content"):
        title = og_title["content"].strip()
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()

    og_desc = soup.find("meta", property="og:description") or soup.find("meta", attrs={"name": "description"})
    if og_desc and og_desc.get("content"):
        description = og_desc["content"].strip()

    og_price = soup.find("meta", property="product:price:amount")
    if og_price and og_price.get("content"):
        try:
            price = float(re.sub(r"[^0-9.]", "", og_price["content"]))
        except ValueError:
            price = None

    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "{}")
            items = data if isinstance(data, list) else [data]
            for item in items:
                if isinstance(item, dict) and item.get("@type") == "Product":
                    title = title or str(item.get("name") or "")
                    description = description or str(item.get("description") or "")
                    b = item.get("brand")
                    if isinstance(b, dict):
                        brand = brand or str(b.get("name") or "")
                    elif isinstance(b, str):
                        brand = brand or b
                    offers = item.get("offers")
                    if isinstance(offers, dict) and price is None and offers.get("price"):
                        try:
                            price = float(re.sub(r"[^0-9.]", "", str(offers["price"])))
                        except ValueError:
                            pass
        except Exception:
            continue

    if not brand and title:
        detected = detect_brand_in_text(title)
        if detected:
            brand = detected

    category = infer_category_from_text(title, description)

    return {
        "ok": True,
        "status_code": resp.status_code,
        "extracted": {
            "url": raw,
            "title": title[:220],
            "description": description[:1200],
            "price": price,
            "brand": brand,
            "category": category,
            "image_count": min(25, image_count),
            "suspicious_url_score": compute_suspicious_url_score(raw),
        },
    }
