"""Generate a universal 10,000-listing e-commerce counterfeit detection dataset.

Covers 18 product categories, 75+ global brands, and 220+ real product models,
plus realistic fraud archetypes & borderline gray-market overlap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.catalog import BRAND_CATALOG
from src.features import enrich_listing_features

TRUSTED_HOSTS = [
    "https://www.amazon.com/dp/",
    "https://www.amazon.in/dp/",
    "https://www.bestbuy.com/site/",
    "https://www.target.com/p/",
    "https://www.nordstrom.com/s/",
    "https://www.sephora.com/product/",
    "https://www.walmart.com/ip/",
    "https://www.flipkart.com/p/",
    "https://www.bhphotovideo.com/c/",
    "https://www.homedepot.com/p/",
    "https://www.costco.com/p/",
]

SUSP_HOSTS = [
    "http://luxury-outlet-dealz.xyz/item/",
    "http://brand-clearance-vip.shop/p/",
    "http://factory-direct-99off.top/deal/",
    "http://mega-replica-store.click/prod/",
    "http://flash-warehouse-sale.buzz/buy/",
    "http://super-promo-dropship.icu/listing/",
    "http://global-rep-batch.store/item/",
    "http://vip-dupe-warehouse.site/prod/",
]

GENUINE_DESCS = [
    "Brand new in factory sealed retail packaging. Includes official manufacturer warranty, serialized authentication label, and full 30-day return policy from an authorized dealer.",
    "Ships directly from our verified regional distribution center with genuine invoice and original packaging. Backed by a 2-year warranty and dedicated customer support.",
    "Authentic retail unit inspected prior to dispatch. Care card, manual, and proof of authenticity included inside the sealed box. Easy returns within 30 days.",
    "Official seasonal inventory sold by an authorized partner. Factory sealed with intact barcode, batch code verified, and manufacturer support coverage.",
]

CLEARANCE_DESCS = [
    "Open-box certified clearance unit from authorized liquidator. Tested by technicians, original serial verified, includes 1-year warranty and 30-day money-back guarantee.",
    "End-of-season authorized outlet clearance. Minor outer box wear, product is 100% genuine and inspected with tax invoice and return coverage.",
]

NEUTRAL_DESCS = [
    "Popular item ready for fast dispatch. Ships securely in protective packaging. Message our support team with any sizing or compatibility questions.",
    "In stock and ready to ship within two business days. Please review product specifications carefully before ordering. Standard marketplace protection applies.",
    "Latest model available while supplies last. Tracked shipping provided on every order. Feel free to contact us regarding stock availability.",
    "New stock just arrived. Carefully packed for delivery with tracking number sent after fulfillment.",
]

FAKE_DESCS = [
    "HURRY!! Limited time flash sale 80% off! Same factory direct from warehouse, mirror quality 1:1 original style. No box included, fast sell, unbelievable price!",
    "Top grade AAA+ inspired by the original! Bulk wholesale stock, guaranteed authentic look and feel. Limited time only, act now before gone!",
    "Direct from warehouse hot deal! Like original OEM high copy version without retail packaging. Must buy today, no returns on clearance blow out!",
    "Super clone 1:1 top quality!! Unbelievable price, factory direct no box, guaranteed authentic style. Hurry last chance!",
    "Rep batch mirror quality dupe! Direct from warehouse flash sale, limited time act now, fast sell 85% off!",
]

SUBTLE_FAKE_DESCS = [
    "Brand new imported stock available at great savings. Ships directly from overseas partner warehouse. Packaging may vary slightly from local retail.",
    "Great everyday alternative with original style design and fast dispatch. Contact seller for warranty details. Limited stock left.",
    "Unauthorized import surplus offered at discount price without original retail box. Ships tracked.",
]

GENUINE_REVIEWS = [
    "Verified serial number on the brand website. Packaging was crisp, stitching and weight feel solid, works exactly as expected.",
    "Bought this as a gift and compared side-by-side with my store-bought unit. Completely authentic and arrived with official warranty card.",
    "Great build quality. Fast delivery from the authorized seller and the tax invoice was included inside the sealed box.",
    "Solid purchase, minor delay in shipping by one day, otherwise genuine product matching the official specifications.",
]

NEUTRAL_REVIEWS = [
    "Item arrived on time and looks decent for the price paid. Packaging was simple.",
    "Ordered for a friend. Delivery took four days, everything appears to function normally so far.",
    "Okay quality overall, will update this review after using it for a couple of weeks.",
    "Received as pictured. Will test durability over the next month.",
]

FAKE_REVIEWS = [
    "AMAZING PERFECT BEST EVER!! Fast shipping love it five stars!",
    "Total scam! Cheap plastic feel, logo is slightly crooked, serial number does not exist on the official site. Asking for a refund.",
    "Awesome best deal ever! Perfect product 10/10 must buy!",
    "Looks fake right out of the box, strong chemical smell and terrible performance. Definitely a knockoff, avoid this seller.",
]


def _make_typo(brand: str, rng: np.random.Generator) -> str:
    """Algorithmically mutate a brand name for realistic typosquatting."""
    subs = {"a": "4", "e": "3", "o": "0", "i": "1", "l": "1", "s": "5"}
    words = brand.split()
    w = words[0]
    if len(w) < 4:
        return brand + "x"
    mode = int(rng.integers(0, 3))
    chars = list(w)
    if mode == 0:
        # Leet substitute
        for idx in range(1, len(chars)):
            if chars[idx].lower() in subs:
                chars[idx] = subs[chars[idx].lower()]
                words[0] = "".join(chars)
                return " ".join(words)
    if mode == 1 and len(chars) >= 5:
        # Swap adjacent letters
        i = int(rng.integers(1, len(chars) - 2))
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
        words[0] = "".join(chars)
        return " ".join(words)
    # Duplicate a middle letter
    i = int(rng.integers(1, len(chars) - 1))
    chars.insert(i, chars[i])
    words[0] = "".join(chars)
    return " ".join(words)


def generate_dataset(n_samples: int = 10000, seed: int = 42, output_dir: Path | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    brands = list(BRAND_CATALOG.keys())
    records: list[dict[str, Any]] = []

    for idx in range(n_samples):
        brand = str(rng.choice(brands))
        info = BRAND_CATALOG[brand]
        category = info["category"]
        msrp = float(info["msrp"])
        model = str(rng.choice(info["models"]))

        is_fake = int(rng.random() < 0.46)
        archetype = "standard"

        if not is_fake:
            is_clearance = rng.random() < 0.25
            archetype = "genuine_clearance" if is_clearance else "genuine_standard"
            price_ratio = float(np.clip(rng.normal(0.60 if is_clearance else 0.90, 0.16), 0.28, 1.24))
            price = round(msrp * price_ratio, 2)

            prefix = "Certified Open-Box " if is_clearance else ""
            title = f"{prefix}{brand} {model}" + (" - Authentic Retail" if rng.random() < 0.42 else "")
            if rng.random() < 0.48:
                description = str(rng.choice(NEUTRAL_DESCS))
            else:
                description = str(rng.choice(CLEARANCE_DESCS if is_clearance else GENUINE_DESCS))
            review_sample = str(rng.choice(NEUTRAL_REVIEWS if rng.random() < 0.46 else GENUINE_REVIEWS))
            url = f"{rng.choice(TRUSTED_HOSTS)}{100000 + idx}" if rng.random() < 0.84 else f"{rng.choice(SUSP_HOSTS)}{idx}"

            seller_age = int(np.clip(rng.gamma(2.2, 200 if is_clearance else 245), 12, 3400))
            seller_rating = float(np.clip(rng.normal(4.40, 0.44), 2.5, 5.0))
            seller_sales = int(np.clip(rng.lognormal(6.9 if is_clearance else 7.6, 1.65), 10, 150000))
            is_authorized = int(rng.random() < (0.45 if is_clearance else 0.72))
            return_days = int(rng.choice([7, 14, 14, 30, 30, 45, 60]))
            verified_badge = int(rng.random() < (0.50 if is_clearance else 0.75))
            cancel_rate = float(np.clip(rng.beta(1.8, 22), 0.002, 0.28))

            review_count = int(np.clip(rng.lognormal(4.3, 1.45), 2, 5000))
            avg_rating = float(np.clip(rng.normal(4.32, 0.48), 2.3, 5.0))
            five_star = float(np.clip(rng.normal(0.60, 0.17), 0.18, 0.96))
            one_star = float(np.clip(rng.normal(0.09, 0.08), 0.0, 0.45))
            verified_ratio = float(np.clip(rng.normal(0.73 if is_clearance else 0.79, 0.16), 0.22, 0.99))
            avg_rev_len = float(np.clip(rng.normal(27, 12), 5, 85))
            burst_score = float(np.clip(rng.beta(2.0, 5.2), 0.02, 0.85))
            dup_ratio = float(np.clip(rng.beta(1.6, 9.5), 0.0, 0.52))
            sent_gap = float(np.clip(rng.beta(1.9, 6.2), 0.01, 0.75))

            image_count = int(np.clip(rng.normal(5.6, 2.1), 1, 14))
            stock_only = int(rng.random() < (0.36 if is_clearance else 0.24))
            origin_match = int(rng.random() < (0.68 if is_clearance else 0.78))
            shipping_origin = info["origin"] if origin_match else ("Authorized Regional Hub" if rng.random() < 0.5 else "Drop-ship Hub")
            brand_mismatch = int(rng.random() < 0.08)
        else:
            is_subtle = rng.random() < 0.40
            archetype = "super_fake" if is_subtle else "obvious_fake"
            price_ratio = float(np.clip(rng.normal(0.75 if is_subtle else 0.36, 0.17), 0.07, 1.08))
            price = round(msrp * price_ratio, 2)

            use_typo = rng.random() < (0.14 if is_subtle else 0.35)
            shown_brand = _make_typo(brand, rng) if use_typo else brand
            if is_subtle:
                title = f"{shown_brand} {model}" + (" New Imported Stock" if rng.random() < 0.45 else "")
                description = str(rng.choice(NEUTRAL_DESCS if rng.random() < 0.54 else SUBTLE_FAKE_DESCS))
                url = f"{rng.choice(TRUSTED_HOSTS)}{900000 + idx}" if rng.random() < 0.62 else f"{rng.choice(SUSP_HOSTS)}{idx}"
            else:
                hype = rng.choice(["LIMITED TIME 80% OFF!!", "HOT DEAL 1:1!!", "FLASH SALE!!", "FACTORY DIRECT!", "90% OFF CLEARANCE!!"])
                title = f"{shown_brand} {model} {hype}"
                description = str(rng.choice(NEUTRAL_DESCS if rng.random() < 0.24 else FAKE_DESCS))
                url = f"{rng.choice(SUSP_HOSTS)}{idx}" if rng.random() < 0.68 else f"{rng.choice(TRUSTED_HOSTS)}{900000 + idx}"

            review_sample = str(rng.choice(NEUTRAL_REVIEWS if rng.random() < (0.52 if is_subtle else 0.28) else FAKE_REVIEWS))

            hijacked = rng.random() < (0.42 if is_subtle else 0.16)
            seller_age = int(np.clip(rng.gamma(2.5, 190) if hijacked else rng.gamma(1.6, 52), 3, 2400))
            seller_rating = float(np.clip(rng.normal(4.10 if is_subtle else 3.55, 0.62), 1.4, 4.98))
            seller_sales = int(np.clip(rng.lognormal(6.5 if hijacked else 4.2, 1.65), 1, 38000))
            is_authorized = int(rng.random() < (0.24 if is_subtle else 0.08))
            return_days = int(rng.choice([0, 0, 7, 14, 30]) if not is_subtle else rng.choice([0, 7, 14, 30, 30]))
            verified_badge = int(rng.random() < (0.36 if is_subtle else 0.14))
            cancel_rate = float(np.clip(rng.beta(2.2, 15 if not is_subtle else 22), 0.01, 0.55))

            is_astroturfed = rng.random() < 0.52
            review_count = int(np.clip(rng.lognormal(4.0 if is_astroturfed else 3.1, 1.45), 1, 2000))
            if is_astroturfed:
                avg_rating = float(np.clip(rng.normal(4.72, 0.28), 3.6, 5.0))
                five_star = float(np.clip(rng.normal(0.81, 0.12), 0.45, 1.0))
                one_star = float(np.clip(rng.normal(0.09, 0.07), 0.0, 0.35))
                burst_score = float(np.clip(rng.beta(3.8, 2.8), 0.15, 0.99))
                dup_ratio = float(np.clip(rng.beta(2.9, 5.8), 0.04, 0.85))
            else:
                avg_rating = float(np.clip(rng.normal(3.48, 0.78), 1.2, 4.9))
                five_star = float(np.clip(rng.normal(0.42, 0.20), 0.05, 0.88))
                one_star = float(np.clip(rng.normal(0.28, 0.16), 0.04, 0.78))
                burst_score = float(np.clip(rng.beta(2.6, 4.2), 0.04, 0.88))
                dup_ratio = float(np.clip(rng.beta(2.2, 7.2), 0.02, 0.75))

            verified_ratio = float(np.clip(rng.normal(0.45 if not is_subtle else 0.58, 0.19), 0.06, 0.95))
            avg_rev_len = float(np.clip(rng.normal(16 if is_astroturfed else 20, 8.5), 3, 56))
            sent_gap = float(np.clip(rng.beta(2.8, 4.2), 0.04, 0.95))

            image_count = int(np.clip(rng.normal(3.2 if not is_subtle else 4.3, 1.6), 1, 10))
            stock_only = int(rng.random() < (0.68 if not is_subtle else 0.48))
            origin_match = int(rng.random() < (0.42 if is_subtle else 0.22))
            shipping_origin = info["origin"] if origin_match else str(rng.choice(["Drop-ship Hub", "Unknown / Unlisted", "Unverified Warehouse"]))
            brand_mismatch = int(use_typo or (rng.random() < (0.20 if is_subtle else 0.36)))

        raw_record = {
            "listing_id": f"VC-{100000 + idx}",
            "title": title,
            "brand": brand,
            "category": category,
            "price": price,
            "msrp": msrp,
            "url": url,
            "description": description,
            "review_sample": review_sample,
            "seller_age_days": seller_age,
            "seller_rating": round(seller_rating, 2),
            "seller_total_sales": seller_sales,
            "is_authorized_seller": is_authorized,
            "return_policy_days": return_days,
            "has_verified_badge": verified_badge,
            "cancellation_rate": round(cancel_rate, 4),
            "review_count": review_count,
            "avg_rating": round(avg_rating, 2),
            "five_star_ratio": round(five_star, 4),
            "one_star_ratio": round(one_star, 4),
            "verified_purchase_ratio": round(verified_ratio, 4),
            "avg_review_length": round(avg_rev_len, 1),
            "review_burst_score": round(burst_score, 4),
            "duplicate_review_ratio": round(dup_ratio, 4),
            "sentiment_rating_gap": round(sent_gap, 4),
            "image_count": image_count,
            "has_stock_photo_only": stock_only,
            "shipping_origin": shipping_origin,
            "shipping_origin_match": origin_match,
            "brand_mismatch_flag": brand_mismatch,
            "archetype": archetype,
            "is_fake": is_fake,
        }
        feats = enrich_listing_features(raw_record)
        row = {**raw_record, **feats}
        records.append(row)

    df = pd.DataFrame(records)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / "ecommerce_products.csv"
        df.to_csv(csv_path, index=False)

        # Curated 24-item multi-category unlabeled sample batch
        sample_fake = df[df["is_fake"] == 1].sample(12, random_state=seed + 7)
        sample_real = df[df["is_fake"] == 0].sample(12, random_state=seed + 13)
        batch_df = (
            pd.concat([sample_fake, sample_real])
            .sample(frac=1, random_state=seed)
            .drop(columns=["is_fake", "archetype", "combined_text", "typo_token", "resolved_brand", "resolved_category", "resolved_msrp"], errors="ignore")
        )
        batch_df.to_csv(output_dir / "sample_batch_listings.csv", index=False)

    return df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    dataset = generate_dataset(n_samples=10000, seed=42, output_dir=data_dir)
    fake_pct = dataset["is_fake"].mean() * 100
    print(f"Generated {len(dataset):,} universal listings -> {data_dir / 'ecommerce_products.csv'}")
    print(f"Categories: {dataset['category'].nunique()} | Brands: {dataset['brand'].nunique()}")
    print(f"Class balance: {fake_pct:.1f}% counterfeit, {100 - fake_pct:.1f}% genuine")
