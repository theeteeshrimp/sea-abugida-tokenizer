#!/usr/bin/env python3
"""
Quick demo: show how the prototype tokenizes text in each language.

Usage:
    python demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.pretokenizers.script_router import route_by_script, ScriptType
from src.pretokenizers.syllable_segmenter import segment_syllables, segment_with_constraints, segment_syllables_detailed


SEAR = "\033[0m"
BOLD = "\033[1m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"


def demo_script_routing():
    print(f"\n{BOLD}{CYAN}═══ 1. Script Routing ═══{SEAR}")
    print("Partitioning multilingual text by Unicode script:\n")

    text = "สวัสดีครับ nàasté မင်္ဂလာပါ សួស្តី ສະບາດີ नमस्ते Hello"
    print(f"  Input: {text}\n")

    segments = route_by_script(text)
    for seg in segments:
        script_type = f"{YELLOW}ABUGIDA{SEAR}" if seg.script_type == ScriptType.ABUGIDA else f"{GREEN}{seg.script_type.name}{SEAR}"
        print(f"  [{script_type}] {seg.script:<12} → {seg.text}")


def demo_syllable_segmentation():
    print(f"\n{BOLD}{CYAN}═══ 2. Syllable Segmentation ═══{SEAR}")
    print("Segmenting Abugida text into atomic orthographic syllables:\n")

    examples = {
        "thai":      "สวัสดี",
        "burmese":   "မင်္ဂလာ",
        "khmer":     "សួស្តី",
        "lao":       "ສະບາດີ",
        "hindi":     "नमस्ते",
    }

    for lang, text in examples.items():
        script_map = {"thai": "thai", "burmese": "myanmar", "khmer": "khmer", "lao": "lao", "hindi": "devanagari"}
        script = script_map[lang]
        syllables = segment_syllables(text, script)
        constrained = segment_with_constraints(text, script)

        print(f"  [{lang}] {text}")
        print(f"    Syllables:    {' | '.join(syllables)}")
        print(f"    Constrained:   {' | '.join(constrained)}")
        print(f"    Syllable count: {len(syllables)} (vs {len(text)} characters)")
        print()


def demo_cbpe_concept():
    print(f"{BOLD}{CYAN}═══ 3. How CBPE Improves Over Standard BPE ═══{SEAR}")
    print()

    thai = "ภาษา"
    syllables = segment_syllables(thai, "thai")
    constrained = segment_with_constraints(thai, "thai")

    print(f"  Thai word: {thai} (meaning: 'language')")
    print(f"  Standard BPE (byte-level): {' | '.join(list(thai))}  ← 6 tokens (1 char = 1 token)")
    print(f"  CBPE (syllable-level):     {' | '.join(constrained)}  ← {len(constrained)} tokens (syllable = unit)")
    print()

    hindi = "भाषा"
    syllables_h = segment_syllables(hindi, "devanagari")
    constrained_h = segment_with_constraints(hindi, "devanagari")

    print(f"  Hindi word: {hindi} (meaning: 'language')")
    print(f"  Standard BPE (byte-level): {' | '.join(list(hindi))}  ← {len(list(hindi))} tokens")
    print(f"  CBPE (syllable-level):     {' | '.join(constrained_h)}  ← {len(constrained_h)} tokens")
    print()


def demo_cognate_overlap():
    print(f"{BOLD}{CYAN}═══ 4. Cross-lingual Cognate Overlap ═══{SEAR}")
    print("Sanskrit-derived words across SEA languages + Hindi:\n")

    cognates = {
        "Sanskrit": "nārī",
        "Thai":     "นารี",
        "Khmer":    "នារី",
        "Hindi":    "नारी",
    }

    for lang, word in cognates.items():
        script_map = {"Thai": "thai", "Khmer": "khmer", "Hindi": "devanagari"}
        if lang in script_map:
            syllables = segment_syllables(word, script_map[lang])
            syllable_str = " | ".join(syllables)
        else:
            syllable_str = word
        print(f"  {lang:<10} {word:<10} syllables: {syllable_str}")

    print(f"\n  💡 These cognates share enough structure for joint vocabulary training")
    print(f"     to create shared or aligned token representations.")


if __name__ == "__main__":
    print(f"\n{BOLD}SEA Abugida Tokenizer — Prototype Demo{SEAR}")
    print("=" * 50)

    demo_script_routing()
    demo_syllable_segmentation()
    demo_cbpe_concept()
    demo_cognate_overlap()

    print(f"\n{BOLD}Next steps:{SEAR}")
    print("  1. python scripts/train_tokenizer.py --config configs/joint_sea_hindi.yaml")
    print("  2. python scripts/evaluate_tokenizer.py")
    print("  3. Explore notebooks/exploration.ipynb for interactive analysis")
    print()
