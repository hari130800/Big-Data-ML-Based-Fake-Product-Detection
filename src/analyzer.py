"""Explainable inference engine supporting 8 ML detectors and universal product brands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.catalog import BRAND_CATALOG
from src.features import (
    FEATURE_LABELS,
    FEATURE_RISK_DIRECTION,
    NUMERIC_FEATURES,
    enrich_listing_features,
)

DEMO_PRESETS: list[dict[str, Any]] = [
    {
        "id": "fake_iphone",
        "label": "Fake iPhone 16 Pro ($199)",
        "tag": "Obvious Counterfeit",
        "category_badge": "Smartphones",
        "data": {
            "title": "App1e iPhone 16 Pro 256GB LIMITED TIME 80% OFF!!",
            "brand": "Apple",
            "category": "Smartphones & Tablets",
            "price": 199.0,
            "msrp": 999.0,
            "url": "http://luxury-outlet-dealz.xyz/item/iphone-16-pro-cheap",
            "description": "HURRY!! Same factory direct from warehouse, mirror quality 1:1 original style. No box included, fast sell, unbelievable price!",
            "review_sample": "AMAZING PERFECT BEST EVER!! Fast shipping love it five stars! Looks fake right out of the box though, cheap plastic feel.",
            "seller_age_days": 9,
            "seller_rating": 3.1,
            "seller_total_sales": 14,
            "is_authorized_seller": 0,
            "return_policy_days": 0,
            "has_verified_badge": 0,
            "cancellation_rate": 0.25,
            "review_count": 152,
            "avg_rating": 4.9,
            "five_star_ratio": 0.91,
            "one_star_ratio": 0.06,
            "verified_purchase_ratio": 0.14,
            "avg_review_length": 7,
            "review_burst_score": 0.89,
            "duplicate_review_ratio": 0.62,
            "image_count": 2,
            "has_stock_photo_only": 1,
            "shipping_origin": "Drop-ship Hub",
            "shipping_origin_match": 0,
        },
    },
    {
        "id": "super_fake_rolex",
        "label": "Super-Fake Rolex ($6,800)",
        "tag": "Sophisticated Fake",
        "category_badge": "Watches",
        "data": {
            "title": "Rolex Submariner Date 41mm New Imported Stock",
            "brand": "Rolex",
            "category": "Luxury Watches",
            "price": 6800.0,
            "msrp": 9500.0,
            "url": "https://www.amazon.com/dp/9988123",
            "description": "Brand new imported stock available at great savings. Ships directly from overseas partner warehouse. Packaging may vary slightly from local retail.",
            "review_sample": "Looks good overall but serial number check came back weird and bezel action feels slightly stiff.",
            "seller_age_days": 420,
            "seller_rating": 4.0,
            "seller_total_sales": 210,
            "is_authorized_seller": 0,
            "return_policy_days": 7,
            "has_verified_badge": 0,
            "cancellation_rate": 0.11,
            "review_count": 29,
            "avg_rating": 4.6,
            "five_star_ratio": 0.78,
            "one_star_ratio": 0.12,
            "verified_purchase_ratio": 0.42,
            "avg_review_length": 16,
            "review_burst_score": 0.64,
            "duplicate_review_ratio": 0.34,
            "image_count": 3,
            "has_stock_photo_only": 1,
            "shipping_origin": "Unverified Warehouse",
            "shipping_origin_match": 0,
        },
    },
    {
        "id": "fake_perfume",
        "label": "Dupe Creed Aventus ($68)",
        "tag": "Fragrance Counterfeit",
        "category_badge": "Perfumes",
        "data": {
            "title": "Cr3ed Aventus 100ml EDP FLASH SALE!!",
            "brand": "Creed",
            "category": "Fragrances & Perfumes",
            "price": 68.0,
            "msrp": 365.0,
            "url": "http://vip-dupe-warehouse.site/prod/aventus-100ml",
            "description": "Rep batch mirror quality dupe! Direct from warehouse flash sale, limited time act now, no box included, guaranteed authentic style!",
            "review_sample": "Strong alcohol smell and fades in 20 minutes. Definitely a knockoff, asking for a refund.",
            "seller_age_days": 22,
            "seller_rating": 3.4,
            "seller_total_sales": 38,
            "is_authorized_seller": 0,
            "return_policy_days": 0,
            "has_verified_badge": 0,
            "cancellation_rate": 0.19,
            "review_count": 64,
            "avg_rating": 3.5,
            "five_star_ratio": 0.44,
            "one_star_ratio": 0.34,
            "verified_purchase_ratio": 0.28,
            "avg_review_length": 14,
            "review_burst_score": 0.72,
            "duplicate_review_ratio": 0.41,
            "image_count": 2,
            "has_stock_photo_only": 1,
            "shipping_origin": "Unknown / Unlisted",
            "shipping_origin_match": 0,
        },
    },
    {
        "id": "genuine_sony",
        "label": "Genuine Sony XM5 ($349)",
        "tag": "Authentic Retail",
        "category_badge": "Audio",
        "data": {
            "title": "Sony WH-1000XM5 Wireless Noise-Canceling Headphones - Authentic Retail",
            "brand": "Sony",
            "category": "Audio & Headphones",
            "price": 349.0,
            "msrp": 399.0,
            "url": "https://www.bestbuy.com/site/sony-wh1000xm5",
            "description": "Brand new in factory sealed retail packaging. Includes official manufacturer warranty, serialized authentication label, and full 30-day return policy from an authorized dealer.",
            "review_sample": "Verified serial number on Sony app. Packaging was crisp, ANC and sound quality are phenomenal. Receipt included inside the sealed box.",
            "seller_age_days": 1850,
            "seller_rating": 4.82,
            "seller_total_sales": 48500,
            "is_authorized_seller": 1,
            "return_policy_days": 30,
            "has_verified_badge": 1,
            "cancellation_rate": 0.01,
            "review_count": 1240,
            "avg_rating": 4.62,
            "five_star_ratio": 0.69,
            "one_star_ratio": 0.04,
            "verified_purchase_ratio": 0.91,
            "avg_review_length": 34,
            "review_burst_score": 0.09,
            "duplicate_review_ratio": 0.02,
            "image_count": 8,
            "has_stock_photo_only": 0,
            "shipping_origin": "Japan",
            "shipping_origin_match": 1,
        },
    },
    {
        "id": "clearance_nike",
        "label": "Clearance Nike Dunk ($74)",
        "tag": "Legit Sale Edge Case",
        "category_badge": "Sneakers",
        "data": {
            "title": "Certified Open-Box Nike Dunk Low Panda - Authentic Retail",
            "brand": "Nike",
            "category": "Sneakers & Footwear",
            "price": 74.0,
            "msrp": 140.0,
            "url": "https://www.nordstrom.com/s/nike-dunk-low-openbox",
            "description": "Open-box certified clearance unit from authorized liquidator. Tested by technicians, original serial verified, includes 1-year warranty and 30-day money-back guarantee.",
            "review_sample": "Box had minor shelf wear but shoes are completely genuine and stitch quality matches my retail pair. Tax invoice included.",
            "seller_age_days": 980,
            "seller_rating": 4.65,
            "seller_total_sales": 12400,
            "is_authorized_seller": 1,
            "return_policy_days": 30,
            "has_verified_badge": 1,
            "cancellation_rate": 0.02,
            "review_count": 310,
            "avg_rating": 4.41,
            "five_star_ratio": 0.61,
            "one_star_ratio": 0.06,
            "verified_purchase_ratio": 0.87,
            "avg_review_length": 29,
            "review_burst_score": 0.14,
            "duplicate_review_ratio": 0.03,
            "image_count": 6,
            "has_stock_photo_only": 0,
            "shipping_origin": "USA",
            "shipping_origin_match": 1,
        },
    },
    {
        "id": "custom_espresso",
        "label": "Unknown Brand Espresso ($219)",
        "tag": "Universal Auto-Detect",
        "category_badge": "Kitchen",
        "data": {
            "title": "AuraBrew Pro Stainless Espresso Machine - 15 Bar Boiler",
            "brand": "Auto-Detect",
            "category": "Auto-Detect",
            "price": 219.0,
            "msrp": 249.0,
            "url": "https://www.amazon.com/dp/B09AURABREW",
            "description": "Brand new in factory sealed retail packaging with 1-year warranty, tax invoice, and easy 30-day money-back guarantee. Ships tracked from regional hub.",
            "review_sample": "Solid stainless construction, heats fast, pulls consistent crema. Great value and arrived well-packed.",
            "seller_age_days": 620,
            "seller_rating": 4.6,
            "seller_total_sales": 3400,
            "is_authorized_seller": 1,
            "return_policy_days": 30,
            "has_verified_badge": 1,
            "cancellation_rate": 0.02,
            "review_count": 184,
            "avg_rating": 4.5,
            "five_star_ratio": 0.64,
            "one_star_ratio": 0.05,
            "verified_purchase_ratio": 0.86,
            "avg_review_length": 27,
            "review_burst_score": 0.12,
            "duplicate_review_ratio": 0.04,
            "image_count": 6,
            "has_stock_photo_only": 0,
            "shipping_origin": "Authorized Regional Hub",
            "shipping_origin_match": 1,
        },
    },
]

MODEL_NAME_MAP = {
    "logistic_regression": "Logistic Regression",
    "svm_linear": "Calibrated Linear SVM",
    "random_forest": "Random Forest",
    "extra_trees": "Extra Trees",
    "gradient_boosting": "Gradient Boosting",
    "neural_net_mlp": "Neural Network (MLP)",
    "ensemble": "Soft-Voting Ensemble",
    "isolation_forest": "Isolation Forest (Anomaly)",
}


class FakeProductAnalyzer:
    def __init__(self, bundle_path: Path | None = None) -> None:
        root = Path(__file__).resolve().parent.parent
        self.bundle_path = bundle_path or (root / "models" / "detector_bundle.joblib")
        self.bundle = joblib.load(self.bundle_path)
        self.models: dict[str, Any] = self.bundle["models"]
        self.iso_bundle: dict[str, Any] = self.bundle["isolation_forest"]
        self.baselines: dict[str, dict[str, float]] = self.bundle["feature_baselines"]
        self.imp_map: dict[str, dict[str, Any]] = self.bundle["feature_importance_map"]
        self.report: dict[str, Any] = self.bundle["report"]

    def _compute_local_contributions(self, enriched: dict[str, Any]) -> list[dict[str, Any]]:
        contributions: list[dict[str, Any]] = []
        for col in NUMERIC_FEATURES:
            val = float(enriched[col])
            base = self.baselines[col]
            imp = float(self.imp_map.get(col, {}).get("importance", 0.01))
            lr_coef = float(self.imp_map.get(col, {}).get("lr_coef", 0.0))

            z = (val - base["mean"]) / max(1e-6, base["std"])
            z_clamped = float(np.clip(z, -3.5, 3.5))
            direction = FEATURE_RISK_DIRECTION.get(col, 0)
            if direction != 0:
                score = z_clamped * abs(lr_coef * 0.55 + direction * imp * 12.0) * direction
            else:
                score = z_clamped * lr_coef * 0.35

            contributions.append({
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "value": val,
                "genuine_mean": round(base["genuine_mean"], 2),
                "fake_mean": round(base["fake_mean"], 2),
                "contribution": round(float(score), 4),
                "impact": "risk" if score > 0.05 else ("trust" if score < -0.05 else "neutral"),
            })
        contributions.sort(key=lambda x: abs(x["contribution"]), reverse=True)
        return contributions

    def _build_flags(self, raw: dict[str, Any], enriched: dict[str, Any]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        red_flags: list[dict[str, str]] = []
        green_flags: list[dict[str, str]] = []
        brand = enriched["resolved_brand"]
        price_ratio = enriched["price_to_msrp_ratio"]
        discount = enriched["discount_pct"]

        if price_ratio < 0.45:
            red_flags.append({"title": "Extreme Discount vs. MSRP", "detail": f"Priced {discount:.0f}% below typical MSRP ({price_ratio*100:.0f}% of retail). Major counterfeit indicator."})
        elif price_ratio < 0.68:
            red_flags.append({"title": "Steep Below-Retail Discount", "detail": f"Listed {discount:.0f}% below MSRP. Verify authorized liquidation proof."})
        elif price_ratio >= 0.80:
            green_flags.append({"title": "Realistic Retail Pricing", "detail": f"Price is {price_ratio*100:.0f}% of expected MSRP for {enriched['resolved_category']}."})

        if enriched["typo_brand_distance"] > 0 and enriched.get("typo_token"):
            red_flags.append({"title": "Brand Typosquatting Detected", "detail": f"Title contains \"{enriched['typo_token']}\", a near-miss misspelling of \"{brand}\"."})

        if enriched["urgency_buzzword_count"] >= 2:
            red_flags.append({"title": "Replica / Urgency Language", "detail": f"Detected {enriched['urgency_buzzword_count']} suspicious or high-pressure sales phrases in listing copy."})
        elif enriched["warranty_mention_count"] >= 2:
            green_flags.append({"title": "Warranty & Proof Signals", "detail": f"Listing cites {enriched['warranty_mention_count']} authenticity markers (warranty, sealed box, invoice)."})

        if enriched["seller_age_days"] < 45:
            red_flags.append({"title": "Brand-New Seller Account", "detail": f"Account is only {int(enriched['seller_age_days'])} days old with {int(enriched['seller_total_sales'])} total sales."})
        elif enriched["seller_age_days"] >= 365 and enriched["is_authorized_seller"]:
            green_flags.append({"title": "Established Authorized Seller", "detail": f"Active for {int(enriched['seller_age_days'])} days with verified authorization and {int(enriched['seller_total_sales']):,} sales."})

        if enriched["verified_purchase_ratio"] < 0.48:
            red_flags.append({"title": "Low Verified Purchase Rate", "detail": f"Only {enriched['verified_purchase_ratio']*100:.0f}% of reviews are verified purchases — possible review manipulation."})
        elif enriched["verified_purchase_ratio"] >= 0.78:
            green_flags.append({"title": "High Verified Purchase Rate", "detail": f"{enriched['verified_purchase_ratio']*100:.0f}% of reviewers have confirmed purchases."})

        if enriched["review_burst_score"] > 0.55:
            red_flags.append({"title": "Suspicious Review Burst", "detail": f"Burst score of {enriched['review_burst_score']:.2f} suggests sudden coordinated/astroturfed reviews."})

        if enriched["duplicate_review_ratio"] > 0.28:
            red_flags.append({"title": "Duplicate / Template Reviews", "detail": f"{enriched['duplicate_review_ratio']*100:.0f}% of review text appears duplicated or recycled."})

        if enriched["suspicious_url_score"] >= 0.50:
            red_flags.append({"title": "High-Risk Storefront Domain", "detail": f"URL scored {enriched['suspicious_url_score']:.2f}/1.0 due to suspicious TLD, protocol, or promo keywords."})
        elif enriched["suspicious_url_score"] <= 0.15 and raw.get("url"):
            green_flags.append({"title": "Trusted Storefront Domain", "detail": "URL belongs to a recognized marketplace or HTTPS retail domain."})

        if enriched["return_policy_days"] == 0:
            red_flags.append({"title": "No Return Policy", "detail": "Seller offers 0-day returns, preventing buyers from recovering funds."})
        elif enriched["return_policy_days"] >= 30:
            green_flags.append({"title": "Strong Return Protection", "detail": f"Includes a {int(enriched['return_policy_days'])}-day buyer return policy."})

        if enriched["has_stock_photo_only"] and enriched["image_count"] <= 3:
            red_flags.append({"title": "Sparse Stock-Only Imagery", "detail": f"Only {int(enriched['image_count'])} stock image(s) with no real product photos."})

        if not enriched["shipping_origin_match"]:
            red_flags.append({"title": "Shipping Origin Mismatch", "detail": f"Ships from an unverified hub rather than expected {brand} regional distribution."})

        if enriched["sentiment_rating_gap"] > 0.45:
            red_flags.append({"title": "Rating vs. Review Text Mismatch", "detail": "Star rating diverges strongly from warning words found inside review text."})

        return red_flags, green_flags

    def analyze(self, raw_listing: dict[str, Any], threshold: float = 0.5) -> dict[str, Any]:
        listing = dict(raw_listing)
        brand = str(listing.get("brand") or "").strip()
        if brand in BRAND_CATALOG and not listing.get("msrp"):
            listing["msrp"] = BRAND_CATALOG[brand]["msrp"]
        if brand in BRAND_CATALOG and (not listing.get("category") or listing.get("category") == "Auto-Detect"):
            listing["category"] = BRAND_CATALOG[brand]["category"]

        enriched = enrich_listing_features(listing)
        frame = pd.DataFrame([{k: enriched[k] for k in NUMERIC_FEATURES} | {"combined_text": enriched["combined_text"]}])

        model_votes: list[dict[str, Any]] = []
        ordered_keys = [
            "logistic_regression",
            "svm_linear",
            "random_forest",
            "extra_trees",
            "gradient_boosting",
            "neural_net_mlp",
            "ensemble",
        ]
        for key in ordered_keys:
            if key not in self.models:
                continue
            prob = float(self.models[key].predict_proba(frame)[0, 1])
            model_votes.append({
                "key": key,
                "name": MODEL_NAME_MAP.get(key, key),
                "fake_probability": round(prob, 4),
                "risk_score": round(prob * 100, 1),
                "prediction": "Counterfeit" if prob >= threshold else "Genuine",
            })

        iso_x = self.iso_bundle["scaler"].transform(self.iso_bundle["imputer"].transform(frame[NUMERIC_FEATURES]))
        raw_iso = float(-self.iso_bundle["model"].decision_function(iso_x)[0])
        iso_prob = float(np.clip(
            (raw_iso - self.iso_bundle["score_min"]) / max(1e-6, self.iso_bundle["score_max"] - self.iso_bundle["score_min"]),
            0.0, 1.0
        ))
        model_votes.append({
            "key": "isolation_forest",
            "name": MODEL_NAME_MAP["isolation_forest"],
            "fake_probability": round(iso_prob, 4),
            "risk_score": round(iso_prob * 100, 1),
            "prediction": "Counterfeit" if iso_prob >= 0.5 else "Genuine",
        })

        ensemble_prob = next(m["fake_probability"] for m in model_votes if m["key"] == "ensemble")
        risk_score = round(ensemble_prob * 100, 1)

        if ensemble_prob >= max(0.65, threshold + 0.12):
            verdict = "Likely Counterfeit"
            verdict_level = "high"
            recommendation = "Avoid purchasing from this listing. Too many independent pricing, seller, and review manipulation signals point to a counterfeit or scam."
        elif ensemble_prob >= max(0.35, threshold - 0.12):
            verdict = "Suspicious — Manual Review"
            verdict_level = "medium"
            recommendation = "Proceed with caution. Verify the seller's authorized dealer status, demand serialized photos/invoice, and pay only with buyer-protected methods."
        else:
            verdict = "Likely Authentic"
            verdict_level = "low"
            recommendation = "Signals align closely with authentic retail listings. Keep your receipt and confirm the serial number or batch code on the manufacturer's site upon arrival."

        sup_votes = [m for m in model_votes if m["key"] != "isolation_forest"]
        fake_vote_count = sum(1 for m in sup_votes if m["prediction"] == "Counterfeit")
        consensus_pct = round(max(fake_vote_count, len(sup_votes) - fake_vote_count) / len(sup_votes) * 100)

        contributions = self._compute_local_contributions(enriched)
        red_flags, green_flags = self._build_flags(listing, enriched)

        return {
            "listing_summary": {
                "title": str(listing.get("title") or "Untitled Listing"),
                "brand": enriched["resolved_brand"],
                "category": enriched["resolved_category"],
                "price": float(listing.get("price") or 0),
                "msrp": float(enriched["resolved_msrp"]),
                "url": str(listing.get("url") or ""),
                "auto_detected": str(raw_listing.get("brand") or "").lower() in {"", "auto", "auto-detect", "other / custom"},
            },
            "verdict": verdict,
            "verdict_level": verdict_level,
            "fake_probability": round(ensemble_prob, 4),
            "risk_score": risk_score,
            "threshold_used": threshold,
            "consensus": {
                "counterfeit_votes": fake_vote_count,
                "genuine_votes": len(sup_votes) - fake_vote_count,
                "total_models": len(sup_votes),
                "agreement_pct": consensus_pct,
            },
            "model_votes": model_votes,
            "feature_contributions": contributions[:12],
            "red_flags": red_flags,
            "green_flags": green_flags,
            "recommendation": recommendation,
            "engineered_features": {k: enriched[k] for k in NUMERIC_FEATURES},
        }

    def analyze_batch(self, records: list[dict[str, Any]], threshold: float = 0.5) -> dict[str, Any]:
        results = []
        for idx, rec in enumerate(records):
            out = self.analyze(rec, threshold=threshold)
            results.append({
                "index": idx + 1,
                "listing_id": str(rec.get("listing_id") or f"ROW-{idx+1:03d}"),
                "title": out["listing_summary"]["title"],
                "brand": out["listing_summary"]["brand"],
                "category": out["listing_summary"]["category"],
                "price": out["listing_summary"]["price"],
                "msrp": out["listing_summary"]["msrp"],
                "risk_score": out["risk_score"],
                "fake_probability": out["fake_probability"],
                "verdict": out["verdict"],
                "verdict_level": out["verdict_level"],
                "consensus": f"{out['consensus']['counterfeit_votes']}/{out['consensus']['total_models']} fake",
                "top_flag": out["red_flags"][0]["title"] if out["red_flags"] else (out["green_flags"][0]["title"] if out["green_flags"] else "No major flags"),
                "red_flag_count": len(out["red_flags"]),
                "details": out,
            })
        return {
            "total": len(results),
            "high_risk": sum(1 for r in results if r["verdict_level"] == "high"),
            "medium_risk": sum(1 for r in results if r["verdict_level"] == "medium"),
            "low_risk": sum(1 for r in results if r["verdict_level"] == "low"),
            "avg_risk_score": round(float(np.mean([r["risk_score"] for r in results])), 1) if results else 0.0,
            "results": sorted(results, key=lambda r: r["risk_score"], reverse=True),
        }
