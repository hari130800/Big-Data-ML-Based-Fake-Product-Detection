# Big Data ML-Based Fake Product Detection

A full-stack Machine Learning project that detects counterfeit / fake products across **any e-commerce brand or category** using **8 ML detectors** (including a **Neural Network MLP**), **32 engineered signals + TF-IDF NLP**, a **10,000-listing database** covering **18 categories, 75 global brands, and 228 flagship SKUs**, and an **animated aurora glassmorphic dashboard**.

---

## What's New in v2.0

- **Redesigned Aurora Glassmorphism UI**: Drifting violet/cyan/emerald aurora background, cyber dot-grid overlay, mouse-tracking spotlight glass cards, sliding liquid-pill navigation bar, animated radar logo beacon, laser scan sweep during analysis, smooth SVG gauge arc & number count-ups, staggered card entrances, animated ROC line-draw, and toast notifications (respects `prefers-reduced-motion`).
- **Universal Product Database (4× Larger)**:
  - **10,000 labeled listings** (`data/ecommerce_products.csv`) across **18 categories**, **75 major global brands**, and **228 product SKUs** (`src/catalog.py`)
  - **Auto-Detect Mode**: Paste *any* unknown/custom brand or product — the system infers the closest category, reference MSRP, and detects lookalike typos against all 75 known brands.
  - **Universal Catalog Tab**: Search and browse every brand, MSRP, origin, and SKU — click any product chip to load it directly into the Scanner.
- **8 ML Detectors** (`src/train_models.py`):
  1. Logistic Regression
  2. Calibrated Linear SVM
  3. Random Forest (180 trees)
  4. Extra Trees (180 randomized trees)
  5. Gradient Boosting (130 boosted trees)
  6. **Neural Network — MLP** (`64×32`, early stopping)
  7. Soft-Voting Ensemble (weighted 6-model meta-classifier)
  8. Isolation Forest (unsupervised anomaly detector)

---

## Quick Start

```powershell
# 1. Regenerate 10,000 universal listings & train all 8 ML detectors
d:\portfolio\fake-product-detector\.venv\Scripts\python.exe -m src.train_models

# 2. Run the CLI walkthrough demo
d:\portfolio\fake-product-detector\.venv\Scripts\python.exe d:\portfolio\fake-product-detector\demo.py

# 3. Launch the animated web dashboard (http://127.0.0.1:5050)
d:\portfolio\fake-product-detector\.venv\Scripts\python.exe d:\portfolio\fake-product-detector\app.py
```

---

## Key Files

- [app.py](app.py) — Flask REST API (`/api/metadata`, `/api/catalog`, `/api/metrics`, `/api/analyze`, `/api/fetch-url`, `/api/batch/sample`, `/api/batch/upload`, `/api/retrain`)
- [src/catalog.py](src/catalog.py) — Universal 18-category, 75-brand, 228-SKU catalog + auto-detection
- [src/features.py](src/features.py) — 32 numeric signals, algorithmic typo detection, URL risk & safe OpenGraph/JSON-LD fetcher
- [src/generate_dataset.py](src/generate_dataset.py) — 10,000-listing universal generator with clearance & super-fake edge cases
- [src/train_models.py](src/train_models.py) — 8-detector training, cross-validation & evaluation pipeline
- [src/analyzer.py](src/analyzer.py) — Explainable inference engine + 6 cross-category presets
- [static/index.html](static/index.html), [static/styles.css](static/styles.css), [static/app.js](static/app.js) — Animated dashboard frontend
