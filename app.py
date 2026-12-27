"""Flask API & web server for Big Data ML-Based Fake Product Detection."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

from src.analyzer import DEMO_PRESETS, FakeProductAnalyzer
from src.catalog import BRAND_CATALOG, CATEGORY_DEFAULT_MSRP, CATEGORY_RISK, get_catalog_stats
from src.features import fetch_url_metadata
from src.train_models import train_and_evaluate

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

_analyzer: FakeProductAnalyzer | None = None


def get_analyzer() -> FakeProductAnalyzer:
    global _analyzer
    bundle_path = MODELS_DIR / "detector_bundle.joblib"
    if not bundle_path.exists():
        train_and_evaluate(project_root=ROOT, force_regen=True)
    if _analyzer is None:
        _analyzer = FakeProductAnalyzer(bundle_path)
    return _analyzer


@app.route("/")
def index() -> Any:
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/api/health")
def health() -> Any:
    return jsonify({"ok": True, "service": "Big Data ML-Based Fake Product Detection", "version": "2.0.0"})


@app.route("/api/metadata")
def metadata() -> Any:
    brands = [
        {
            "name": name,
            "category": info["category"],
            "msrp": info["msrp"],
            "origin": info["origin"],
            "models": info["models"],
        }
        for name, info in sorted(BRAND_CATALOG.items())
    ]
    cat_stats = get_catalog_stats()
    return jsonify({
        "brands": brands,
        "categories": sorted(CATEGORY_RISK.keys()),
        "category_default_msrp": CATEGORY_DEFAULT_MSRP,
        "presets": DEMO_PRESETS,
        "catalog_summary": {
            "brand_count": cat_stats["brand_count"],
            "category_count": cat_stats["category_count"],
            "model_count": cat_stats["model_count"],
        },
    })


@app.route("/api/catalog")
def catalog() -> Any:
    return jsonify(get_catalog_stats())


@app.route("/api/metrics")
def metrics() -> Any:
    return jsonify(get_analyzer().report)


@app.route("/api/dataset/samples")
def dataset_samples() -> Any:
    csv_path = DATA_DIR / "ecommerce_products.csv"
    if not csv_path.exists():
        return jsonify({"rows": [], "total_matched": 0})
    df = pd.read_csv(csv_path)

    label_filter = request.args.get("label", "all")
    category_filter = request.args.get("category", "all")
    query = (request.args.get("q") or "").strip().lower()
    limit = min(80, max(5, int(request.args.get("limit", 30))))

    if label_filter == "fake":
        df = df[df["is_fake"] == 1]
    elif label_filter == "genuine":
        df = df[df["is_fake"] == 0]
    if category_filter and category_filter != "all":
        df = df[df["category"] == category_filter]
    if query:
        mask = (
            df["title"].astype(str).str.lower().str.contains(query, na=False)
            | df["brand"].astype(str).str.lower().str.contains(query, na=False)
            | df["listing_id"].astype(str).str.lower().str.contains(query, na=False)
        )
        df = df[mask]

    cols = [
        "listing_id", "title", "brand", "category", "price", "msrp",
        "price_to_msrp_ratio", "seller_age_days", "verified_purchase_ratio",
        "review_burst_score", "is_authorized_seller", "archetype", "is_fake",
    ]
    available = [c for c in cols if c in df.columns]
    sample_df = df[available].head(limit).copy()
    return jsonify({
        "total_matched": int(len(df)),
        "rows": json.loads(sample_df.to_json(orient="records")),
    })


@app.route("/api/analyze", methods=["POST"])
def analyze_listing() -> Any:
    payload = request.get_json(silent=True) or {}
    threshold = max(0.1, min(0.9, float(payload.pop("threshold", 0.5))))
    if not payload.get("title") and not payload.get("brand"):
        return jsonify({"error": "Please provide at least a product title or brand."}), 400
    return jsonify(get_analyzer().analyze(payload, threshold=threshold))


@app.route("/api/fetch-url", methods=["POST"])
def fetch_url() -> Any:
    payload = request.get_json(silent=True) or {}
    url = str(payload.get("url") or "").strip()
    if not url:
        return jsonify({"ok": False, "error": "URL is required."}), 400
    return jsonify(fetch_url_metadata(url))


@app.route("/api/batch/sample", methods=["GET", "POST"])
def batch_sample() -> Any:
    threshold = float(request.args.get("threshold", 0.5))
    if request.is_json:
        threshold = float((request.get_json(silent=True) or {}).get("threshold", threshold))
    sample_csv = DATA_DIR / "sample_batch_listings.csv"
    if not sample_csv.exists():
        return jsonify({"error": "Sample batch dataset not found."}), 404
    df = pd.read_csv(sample_csv)
    return jsonify(get_analyzer().analyze_batch(df.to_dict(orient="records"), threshold=threshold))


@app.route("/api/batch/upload", methods=["POST"])
def batch_upload() -> Any:
    threshold = float(request.form.get("threshold", 0.5))
    if "file" not in request.files:
        return jsonify({"error": "No CSV file uploaded."}), 400
    f = request.files["file"]
    if not f.filename or not f.filename.lower().endswith(".csv"):
        return jsonify({"error": "Please upload a valid .csv file."}), 400
    try:
        raw = f.read().decode("utf-8", errors="replace")
        df = pd.read_csv(io.StringIO(raw))
    except Exception as exc:
        return jsonify({"error": f"Could not parse CSV: {exc}"}), 400
    if df.empty:
        return jsonify({"error": "Uploaded CSV is empty."}), 400
    df = df.head(200)
    return jsonify(get_analyzer().analyze_batch(df.where(pd.notnull(df), None).to_dict(orient="records"), threshold=threshold))


@app.route("/api/retrain", methods=["POST"])
def retrain() -> Any:
    global _analyzer
    report = train_and_evaluate(project_root=ROOT, force_regen=True)
    _analyzer = FakeProductAnalyzer(MODELS_DIR / "detector_bundle.joblib")
    return jsonify({"ok": True, "report": report})


if __name__ == "__main__":
    import os

    get_analyzer()
    port = int(os.environ.get("PORT", "5050"))
    print(f"Big Data ML-Based Fake Product Detection dashboard running at http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
