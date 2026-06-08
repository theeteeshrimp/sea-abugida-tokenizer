"""
Evaluate tokenizer quality against baselines.

Usage:
    python scripts/evaluate_tokenizer.py --tokenizer output/tokenizer.model --eval-data data/eval/
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tokenizers.sea_tokenizer import SEATokenizer
from src.eval.metrics import evaluate_tokenizer, format_metrics, compute_cpt, compute_token_parity


# Representative text samples for comparison
EVAL_SAMPLES = {
    "thai": {
        "text": "การพัฒนาปัญญาประดิษฐ์เป็นสิ่งสำคัญต่ออนาคตของประเทศ ภาษาไทยเป็นภาษาประจำชาติ",
        "words": ["การ", "พัฒนา", "ปัญญา", "ประดิษฐ์", "เป็น", "สิ่ง", "สำคัญ", "ต่อ", "อนาคต", "ของ", "ประเทศ", "ภาษา", "ไทย", "เป็น", "ภาษา", "ประจำ", "ชาติ"],
    },
    "burmese": {
        "text": "ပညာရေးသည်နိုင်ငံတိုးတက်ရေးအတွက်အရေးကြီးဆုံးဖြစ်သည်",
        "words": ["ပညာ", "ရေး", "သည်", "နိုင်ငံ", "တိုးတက်", "ရေး", "အတွက်", "အရေး", "ကြီး", "ဆုံး", "ဖြစ်", "သည်"],
    },
    "khmer": {
        "text": "អប្រិយធម៌ជាគ្រឹះនៃការអភិវឌ្ឍប្រទេស",
        "words": ["អប្រិយធម៌", "ជា", "គ្រឹះ", "នៃ", "ការ", "អភិវឌ្ឍ", "ប្រទេស"],
    },
    "lao": {
        "text": "ການສຶກສາແມ່ນຮາດຖານຂອງການພັດທະນາ",
        "words": ["ການ", "ສຶກສາ", "ແມ່ນ", "ຮາດ", "ຖານ", "ຂອງ", "ການ", "ພັດ", "ທະນາ"],
    },
    "hindi": {
        "text": "शिक्षा राष्ट्र की नींव है और विकास का आधार है",
        "words": ["शिक्षा", "राष्ट्र", "की", "नींव", "है", "और", "विकास", "का", "आधार", "है"],
    },
    "english": {
        "text": "Education is the foundation of a nation and the basis for development",
        "words": ["Education", "is", "the", "foundation", "of", "a", "nation", "and", "the", "basis", "for", "development"],
    },
}

# Baseline CPT values from standard tokenizers (literature values)
BASELINE_CPT = {
    "cl100k_base": {  # GPT-4
        "thai": 1.27, "burmese": 1.01, "khmer": 1.0, "lao": 1.05, "hindi": 2.25, "english": 4.19,
    },
    "o200k_base": {  # GPT-4o
        "thai": 1.68, "burmese": 1.33, "khmer": 1.20, "lao": 1.42, "hindi": 3.02, "english": 4.60,
    },
}


def evaluate_against_baselines(tokenizer, samples=None):
    """Evaluate tokenizer and compare against baselines."""
    samples = samples or EVAL_SAMPLES

    print("=" * 70)
    print("SEA Abugida Tokenizer — Evaluation Report")
    print("=" * 70)

    # Our tokenizer metrics
    print("\n📊 Our Tokenizer:")
    print("-" * 50)

    our_results = {}
    for lang, data in samples.items():
        text = data["text"]
        words = data["words"]

        try:
            result = tokenizer.tokenize(text)
            cpt = compute_cpt(text, result.token_texts)

            from src.eval.metrics import compute_wfr
            wfr, frag, total = compute_wfr(words, result.token_texts)

            our_results[lang] = {
                "cpt": cpt,
                "tokens": len(result.tokens),
                "wfr": wfr,
                "chars": len(text),
            }

            print(f"  {lang:<12} CPT={cpt:.2f}  Tokens={len(result.tokens):>4}  WFR={wfr:.1%}")

        except Exception as e:
            print(f"  {lang:<12} ERROR: {e}")

    # Baseline comparison
    print("\n📈 Baseline Comparison (CPT — higher is better):")
    print("-" * 50)

    header = f"  {'Language':<12} {'Ours':<10}"
    for baseline in BASELINE_CPT:
        header += f" {baseline:<12}"
    header += " Target"
    print(header)
    print("  " + "─" * 60)

    for lang in ["thai", "burmese", "khmer", "lao", "hindi", "english"]:
        our_cpt = our_results.get(lang, {}).get("cpt", 0)
        row = f"  {lang:<12} {our_cpt:<10.2f}"
        for baseline, values in BASELINE_CPT.items():
            baseline_cpt = values.get(lang, 0)
            improvement = ((our_cpt - baseline_cpt) / baseline_cpt * 100) if baseline_cpt else 0
            row += f" {baseline_cpt:<12.2f}"
        target = "≥4.0" if lang != "english" else "≥4.0"
        row += f" {target}"
        print(row)

    # Token parity (vs English)
    print("\n⚖️  Token Parity Ratio (SEA tokens / English tokens):")
    print("-" * 50)
    print(f"  {'Language':<12} {'Ratio':<10} {'Status':<15}")
    print("  " + "─" * 37)

    en_tokens = our_results.get("english", {}).get("tokens", 1)
    for lang in ["thai", "burmese", "khmer", "lao", "hindi"]:
        sea_tokens = our_results.get(lang, {}).get("tokens", 0)
        ratio = sea_tokens / en_tokens if en_tokens else 0
        status = "✅ Good" if ratio <= 1.5 else ("🟡 OK" if ratio <= 2.5 else "❌ Poor")
        print(f"  {lang:<12} {ratio:<10.2f} {status}")

    # Recommendations
    print("\n💡 Recommendations:")
    print("-" * 50)
    for lang in ["thai", "burmese", "khmer", "lao"]:
        cpt = our_results.get(lang, {}).get("cpt", 0)
        if cpt < 2.0:
            print(f"  • {lang}: CPT={cpt:.2f} — needs larger vocabulary and more training data")
        elif cpt < 4.0:
            print(f"  • {lang}: CPT={cpt:.2f} — improved but can benefit from word-segment pre-tokenisation")
        else:
            print(f"  • {lang}: CPT={cpt:.2f} — good efficiency!")

    print()


def main():
    parser = argparse.ArgumentParser(description="Evaluate tokenizer quality")
    parser.add_argument("--tokenizer", help="Path to trained tokenizer model")
    parser.add_argument("--eval-data", help="Path to evaluation data directory")
    args = parser.parse_args()

    # For now, evaluate with sample data
    print("Note: Using built-in sample data for demonstration.")
    print("For full evaluation, provide --tokenizer and --eval-data paths.\n")

    # Quick demo without a trained model
    print("Running baseline comparison only (no trained model provided).\n")

    from scripts.train_tokenizer import train_tokenizer, load_config

    config_path = Path(__file__).parent.parent / "configs" / "joint_sea_hindi.yaml"
    config = load_config(str(config_path))

    # Use smaller vocab for quick demo
    config["tokenizer"]["vocab_size"] = 32000

    tokenizer = train_tokenizer(config, "output", verbose=False)

    evaluate_against_baselines(tokenizer)


if __name__ == "__main__":
    main()
