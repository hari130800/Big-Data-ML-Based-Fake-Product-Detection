"""End-to-end CLI demo for Big Data ML-Based Fake Product Detection."""

from __future__ import annotations

import json
from pathlib import Path

from src.analyzer import DEMO_PRESETS, FakeProductAnalyzer
from src.train_models import train_and_evaluate


def print_line(char: str = "=", width: int = 84) -> None:
    print(char * width)


def run_demo() -> None:
    root = Path(__file__).resolve().parent
    bundle_path = root / "models" / "detector_bundle.joblib"
    if not bundle_path.exists():
        report = train_and_evaluate(project_root=root, force_regen=True)
    else:
        report = json.loads((root / "reports" / "model_evaluation.json").read_text(encoding="utf-8"))

    print_line("=")
    print("  BIG DATA ML-BASED FAKE PRODUCT DETECTION — DEMO")
    print_line("=")

    ds = report["dataset_summary"]
    print(
        f"\nDatabase: {ds['total_listings']:,} listings | "
        f"{ds.get('category_count', 18)} categories | "
        f"{ds.get('brand_count', 75)} global brands | "
        f"{ds.get('model_sku_count', 220)} product SKUs"
    )
    print(f"Split:    {report['train_size']:,} train / {report['test_size']:,} stratified test | 32 numeric + TF-IDF NLP")

    print("\n--- 8-MODEL ML BENCHMARK COMPARISON ---")
    print(f"{'Algorithm':24s} {'Accuracy':>9s} {'Precision':>10s} {'Recall':>8s} {'F1':>8s} {'ROC-AUC':>9s} {'CV-F1':>8s}")
    print_line("-", 84)
    for m in report["models"]:
        cv_str = f"{m['cv_f1_mean']:.3f}" if m["cv_f1_mean"] is not None else "  N/A "
        print(
            f"{m['name']:24s} {m['accuracy']*100:8.2f}% {m['precision']*100:9.2f}% "
            f"{m['recall']*100:7.2f}% {m['f1']*100:7.2f}% {m['roc_auc']:9.4f} {cv_str:>8s}"
        )

    analyzer = FakeProductAnalyzer(bundle_path)
    demo_outputs = []
    print("\n--- LIVE UNIVERSAL INFERENCE DEMO (6 CATEGORIES + CUSTOM BRAND) ---")
    for preset in DEMO_PRESETS:
        res = analyzer.analyze(preset["data"])
        demo_outputs.append({"preset": preset["label"], "analysis": res})
        print_line("-", 84)
        s = res["listing_summary"]
        print(f"[{s['category']}] {s['title']}")
        print(f"  Price: ${s['price']:.2f} vs MSRP ${s['msrp']:.2f} | Auto-Detected Brand: {s['brand']}")
        print(f"  VERDICT: {res['verdict'].upper()} | Risk: {res['risk_score']:.1f}/100 | Consensus: {res['consensus']['counterfeit_votes']}/{res['consensus']['total_models']} fake")

    out_path = root / "reports" / "demo_report.json"
    out_path.write_text(json.dumps(demo_outputs, indent=2), encoding="utf-8")
    print_line("=")
    print(f"Saved report -> {out_path}")
    print_line("=")


if __name__ == "__main__":
    run_demo()
