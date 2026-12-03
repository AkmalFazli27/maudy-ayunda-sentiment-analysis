# verify the demo reproduces the frozen model outputs.

# run: uv run python dashboard/check_inference.py

# the four sentences below were measured from the exported checkpoint. a drift
# above TOLERANCE means the demo is not the model the evaluation reports on
# usually clean_text not applied, labels mapped by position, or max_length taken
# from tokenizer.model_max_length instead of 256.

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "dashboard"))

from sklearn.metrics import f1_score

from lib.inference import (
    LABELS,
    load_tfidf,
    predict_indobert,
    predict_tfidf
)
from modeling.common import get_train_test, load_dataset

TOLERANCE = 0.01
FROZEN_TEST_F1 = 0.5318

CASES = [
    {
        "name": "tone deaf",
        "text": "maudy ayunda benar-benar tone deaf, ngomongin mindfulness di tengah orang susah",
        "tfidf": {"negative": 0.5873, "netral": 0.2718, "positive": 0.1410},
        "indobert": {"negative": 0.9667, "netral": 0.0191, "positive": 0.0142}
    },
    {
        "name": "news style",
        "text": "Maudy Ayunda membahas pentingnya mindfulness dalam menghadapi berita buruk di podcast",
        "tfidf": {"negative": 0.2343, "netral": 0.6015, "positive": 0.1643},
        "indobert": {"negative": 0.0072, "netral": 0.9885, "positive": 0.0043}
    },
    {
        "name": "apology",
        "text": "akhirnya ada yang mau minta maaf, terima kasih maudy ayunda",
        "tfidf": {"negative": 0.2050, "netral": 0.5536, "positive": 0.2414},
        "indobert": {"negative": 0.1251, "netral": 0.8132, "positive": 0.0618}
    },
    {
        "name": "sarcasm",
        "text": "iya nih mindfulness, sementara rakyat napak tanah ya bagus banget",
        "tfidf": {"negative": 0.8374, "netral": 0.1121, "positive": 0.0505},
        "indobert": {"negative": 0.9847, "netral": 0.0070, "positive": 0.0083}
    }
]

def compare(name: str, got: dict[str, float], want: dict[str, float]) -> list[str]:
    problems = []
    for label in LABELS:
        actual = got.get(label)
        expected = want[label]
        if actual is None:
            problems.append(f"{name}: label {label!r} missing from prediction")
        elif abs(actual - expected) > TOLERANCE:
            problems.append(
                f"{name}: {label} {actual:.4f} != {expected:.4f} "
                f"(delta {actual - expected:+.4f})"
            )
    return problems

def row(name: str, probs: dict[str, float], want: dict[str, float]) -> str:
    top = max(probs, key=probs.get)
    gap = max(abs(probs[label] - want[label]) for label in LABELS)
    flag = "ok" if gap <= TOLERANCE else f"MISMATCH {gap:.3f}"
    cells = "  ".join(f"{probs[label]:.4f}" for label in LABELS)
    return f"  {name:<9} {cells}  -> {top:<8} {flag}"

def main() -> None:
    failures: list[str] = []

    for case in CASES:
        print(f"\n{case['name']}")
        tfidf = predict_tfidf(case["text"])
        indobert = predict_indobert(case["text"])
        print(row("TF-IDF", tfidf, case["tfidf"]))
        print(row("IndoBERT", indobert, case["indobert"]))
        failures += compare("TF-IDF", tfidf, case["tfidf"])
        failures += compare("IndoBERT", indobert, case["indobert"])

    print("\nTF-IDF refit on train")
    frame = load_dataset()
    _, test = get_train_test(frame)
    predictions = load_tfidf().predict(test["text_clean"])
    score = f1_score(test["sentiment_label"], predictions, average="macro")
    print(f"  test macro-F1 {score:.4f} (frozen {FROZEN_TEST_F1:.4f})")
    if abs(score - FROZEN_TEST_F1) > 0.001:
        failures.append(f"TF-IDF test macro-F1 {score:.4f} != {FROZEN_TEST_F1:.4f}")

    if failures:
        print(f"\nFAILED ({len(failures)})")
        for problem in failures:
            print("  -", problem)
        raise SystemExit(1)

    print(f"\nok: {len(CASES)} cases within {TOLERANCE}")

if __name__ == "__main__":
    main()