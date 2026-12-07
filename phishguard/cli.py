"""Command-line demo.

    python -m phishguard.cli https://paypal-login.secure-check.xyz https://www.wikipedia.org
    python -m phishguard.cli --file urls.txt
    python -m phishguard.cli --samples 5            # random held-out test rows, robust model
    python -m phishguard.cli --samples 5 --feature-set full
"""
from __future__ import annotations

import argparse
import sys

from .inference import get_predictor, load_demo_samples


def _print(res: dict, truth: str | None = None) -> None:
    mark = "PHISHING" if res["verdict"] == "phishing" else "legit   "
    extra = f"  [true: {truth}]" if truth else ""
    print(f"{mark}  score={res['phishing_score']:.4f} (thr {res['threshold']:.4f}, "
          f"{res['model']})  {res.get('url', '')}{extra}")
    for r in res["top_reasons"]:
        arrow = "↑phish" if r["pushes_to"] == "phishing" else "↓legit"
        print(f"      {arrow} {r['shap']:+.3f}  {r['feature']} = {r['value']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("urls", nargs="*")
    ap.add_argument("--file", help="text file, one URL per line")
    ap.add_argument("--samples", type=int, default=0, help="score N held-out dataset rows")
    ap.add_argument("--feature-set", default="robust", choices=["robust", "robust_no_size", "full"])
    ap.add_argument("--top-k", type=int, default=4)
    a = ap.parse_args(argv)

    p = get_predictor()
    urls = list(a.urls)
    if a.file:
        with open(a.file, encoding="utf-8") as fh:
            urls += [line.strip() for line in fh if line.strip()]
    for res in p.predict_urls(urls, top_k=a.top_k):
        _print(res)
    if a.samples:
        demo = load_demo_samples()
        if demo.empty:
            print("models/demo_samples.csv not found; train first", file=sys.stderr)
            return 1
        rows = demo.sample(a.samples)
        truth = ["phishing" if t else "legitimate" for t in rows["is_phishing"]]
        for res, t in zip(p.predict_features(rows, a.feature_set, top_k=a.top_k), truth):
            _print(res, t)
    if not urls and not a.samples:
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
