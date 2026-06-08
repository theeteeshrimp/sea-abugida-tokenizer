"""
Train a joint SEA + Hindi tokenizer.

Usage:
    python scripts/train_tokenizer.py --config configs/joint_sea_hindi.yaml
"""

import argparse
import os
import sys
import yaml
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tokenizers.sea_tokenizer import SEATokenizer
from src.pretokenizers.script_router import route_by_script, is_abugida, ScriptType


SAMPLE_DATA = {
    "thai": [
        "สวัสดีครับ ยินดีต้อนรับสู่ประเทศไทย",
        "การพัฒนาปัญญาประดิษฐ์เป็นสิ่งสำคัญต่ออนาคต",
        "ภาษาไทยเป็นภาษาประจำชาติของประเทศไทย",
        "เทคโนโลยีสมัยใหม่ช่วยให้การสื่อสารสะดวกขึ้น",
        "การศึกษาเป็นรากฐานของการพัฒนาประเทศ",
    ],
    "myanmar": [
        "မင်္ဂလာပါ ကြိုဆိုပါတယ်",
        "ပညာရေးသည် နိုင်ငံတိုးတက်ရေးအတွက် အရေးကြီးဆုံးဖြစ်သည်",
        "နည်းပညာသစ်များသည် ဆက်သွယ်ရေးကို အလွယ်တကူပြုလုပ်ပေးသည်",
        "မြန်မာဘာသာသည် မြန်မာနိုင်ငံ၏ ရုံးသုံးဘာသာဖြစ်သည်",
    ],
    "khmer": [
        "សួស្តី សូមស្វាគមន៍",
        "អប្រិយធម៌ជាគ្រឹះនៃការអភិវឌ្ឍប្រទេស",
        "បច្ចេកវិទ្យាថ្មីជួយធ្វើឲ្យការទាកទងងាយស្រួល",
        "ភាសាខ្មែរជាភាសាផុំនៃប្រទេសកម្ពុជា",
    ],
    "lao": [
        "ສະບາດີ ຍິນດີຕ້ອນຮັບ",
        "ການສຶກສາແມ່ນຮາດຖານຂອງການພັດທະນາ",
        "ເຕັກໂນໂລຊີໃໝ່ຊ່ວຍໃຫ້ການສື່ສານ່າຍສະດວກ",
    ],
    "devanagari": [
        "नमस्ते भारत में आपका स्वागत है",
        "शिक्षा राष्ट्र की नींव है और विकास का आधार है",
        "नई तकनीक ने संचार को सरल बना दिया है",
        "हिन्दी भारत की राजभाषा है",
        "कृत्रिम बुद्धिमत्ता भविष्य की तकनीक है",
        "प्राकृतिक भाषा प्रसंस्करण मशीन लर्निंग का एक महत्वपूर्ण क्षेत्र है",
    ],
}


def load_config(config_path: str) -> dict:
    """Load training configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def train_tokenizer(config: dict, output_dir: str, verbose: bool = True) -> SEATokenizer:
    """Train a joint SEA + Hindi tokenizer from config."""

    vocab_size = config.get("tokenizer", {}).get("vocab_size", 128000)
    char_coverage = config.get("tokenizer", {}).get("character_coverage", 0.9995)
    keep_vowel = config.get("tokenizer", {}).get("constrained", {}).get("keep_vowel_with_consonant", True)

    tokenizer = SEATokenizer(
        vocab_size=vocab_size,
        character_coverage=char_coverage,
        keep_vowel_with_consonant=keep_vowel,
    )

    if verbose:
        print(f"Training joint SEA + Hindi tokenizer")
        print(f"  Vocab size: {vocab_size:,}")
        print(f"  Character coverage: {char_coverage}")
        print(f"  Keep vowel with consonant: {keep_vowel}")
        print()

    # Use sample data (in production, load from files specified in config)
    tokenizer.train(SAMPLE_DATA, verbose=verbose)

    if verbose:
        print(f"\nTraining complete!")
        print(f"  Global vocab size: {tokenizer.vocab_size:,}")

        # Test tokenization
        print(f"\n--- Sample Tokenisation ---")
        for script, texts in SAMPLE_DATA.items():
            for text in texts[:1]:  # First text per script
                result = tokenizer.tokenize(text)
                stats = tokenizer.stats(text)
                print(f"\n  [{script}] {text}")
                print(f"    Tokens: {len(result.tokens)} | Avg CPT: {stats['avg_chars_per_token']:.2f}")
                print(f"    Token texts: {result.token_texts[:10]}...")

    return tokenizer


def main():
    parser = argparse.ArgumentParser(description="Train joint SEA + Hindi tokenizer")
    parser.add_argument("--config", default="configs/joint_sea_hindi.yaml", help="Config file path")
    parser.add_argument("--vocab-size", type=int, default=None, help="Override vocab size")
    parser.add_argument("--output", default="output", help="Output directory")
    parser.add_argument("--quiet", action="store_true", help="Reduce verbosity")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.vocab_size:
        config["tokenizer"]["vocab_size"] = args.vocab_size

    os.makedirs(args.output, exist_ok=True)

    tokenizer = train_tokenizer(config, args.output, verbose=not args.quiet)


if __name__ == "__main__":
    main()
