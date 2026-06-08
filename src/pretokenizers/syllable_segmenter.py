"""
Abugida Syllable Segmenter — Segments Abugida text into atomic orthographic syllables.

Each Abugida script has its own syllable structure, but the pattern is shared:
    syllable ≈ [consonant] [virama consonant]* [dependent_vowel]* [diacritic]*

Based on WWHO's LinguisTrie layer (arXiv 2603.25309) and MorphTok's CBPE
initialisation (arXiv 2504.10335).
"""

import regex
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Syllable:
    """An atomic orthographic syllable in an Abugida script."""
    text: str
    consonant: str
    medial: str       # Virama + consonant conjuncts
    vowel: str        # Dependent vowel diacritics
    diacritic: str    # Tone marks, anusvara, visarga, etc.
    script: str


# ─── Thai Syllable Patterns ────────────────────────────────────────────
# Thai: U+0E00–U+0E7F
THAI_CONSONANTS = regex.compile(r'[\u0E01-\u0E2E]')  # ก-ฯ (44 consonants)
THAI_VOWELS = regex.compile(r'[\u0E30-\u0E3A\u0E40-\u0E4E]')  # Sara vowels + diacritics
THAI_TONE_MARKS = regex.compile(r'[\u0E34-\u0E3A\u0E47-\u0E4E]')

# Thai syllable: leading consonant + (optional vowel signs above/below) + (optional following vowel) + (optional tone mark)
THAI_SYLLABLE_RE = regex.compile(
    r'[\u0E01-\u0E2E]'          # Leading consonant
    r'(?:[\u0E31\u0E34-\u0E3A])*'  # Above/below vowels (Sara ai, ii, ue, etc.)
    r'(?:[\u0E40-\u0E44])?'    # Following vowels (Sara e, ae, o, ai muan/mai)
    r'(?:[\u0E47-\u0E4E])*'    # Tone marks + diacritics
)

# Special: Thai has preposed vowels (เ แ โ ใ) that come before the consonant
THAI_PREPOSED_VOWEL_RE = regex.compile(r'[\u0E40-\u0E44]')
THAI_FULL_SYLLABLE_RE = regex.compile(
    r'(?:[\u0E40-\u0E44])?'    # Optional preposed vowel
    r'[\u0E01-\u0E2E]'          # Leading consonant
    r'(?:[\u0E31\u0E34-\u0E3A])*'  # Above/below vowels
    r'(?:[\u0E40-\u0E44])?'    # Optional following vowel (rare with preposed)
    r'(?:[\u0E47-\u0E4E])*'    # Tone marks + diacritics
)


# ─── Burmese Syllable Patterns ─────────────────────────────────────────
# Burmese/Myanmar: U+1000–U+109F
MYANMAR_CONSONANTS = regex.compile(r'[\u1000-\u1021]')
MYANMAR_VOWELS = regex.compile(r'[\u1023-\u103A]')
MYANMAR_VIRAMA = regex.compile(r'[\u1039]')  # Kinzi (stacking)

MYANMAR_SYLLABLE_RE = regex.compile(
    r'(?:\u1039)?'              # Optional kinzi (conjunct marker)
    r'[\u1000-\u1021]'          # Consonant
    r'(?:[\u1023-\u103A])*'    # Vowel signs + medial consonants
    r'(?:[\u103B-\u103E])*'    # Medial ya, ra, wa, ha
    r'(?:[\u1040-\u1049])*'    # Digits (if part of syllable)
    r'(?:[\u104A-\u104F])?'    # Punctuation / tone marks
)


# ─── Khmer Syllable Patterns ───────────────────────────────────────────
# Khmer: U+1780–U+17FF
KHMER_CONSONANTS = regex.compile(r'[\u1780-\u17A2]')
KHMER_VOWELS = regex.compile(r'[\u17B0-\u17B9\u17BB-\u17C5]')
KHMER_COENG = regex.compile(r'[\u17D2]')  # Coeng (conjunct foot)

KHMER_SYLLABLE_RE = regex.compile(
    r'[\u1780-\u17A2]'          # Base consonant
    r'(?:\u17D2[\u1780-\u17A2])*'  # Optional coeng + consonant (conjunct)
    r'(?:[\u17B0-\u17B9\u17BB-\u17C5])*'  # Dependent vowels
    r'(?:[\u17C6-\u17D1])*'    # Diacritics
    r'(?:[\u17D3-\u17DD])*'    # Additional marks
)


# ─── Lao Syllable Patterns ─────────────────────────────────────────────
# Lao: U+0E80–U+0EFF
LAO_CONSONANTS = regex.compile(r'[\u0E81-\u0EAE\u0ED0-\u0ED9]')
LAO_VOWELS = regex.compile(r'[\u0EB0-\u0EB9\u0EBB-\u0EBD\u0EC0-\u0EC4]')

LAO_SYLLABLE_RE = regex.compile(
    r'(?:[\u0EC0-\u0EC4])?'    # Optional preposed vowel
    r'[\u0E81-\u0EAE]'          # Consonant
    r'(?:[\u0EB0-\u0EB9\u0EBB-\u0EBD])*'  # Vowel signs
    r'(?:[\u0EC6-\u0EC8])*'    # Tone marks + diacritics
)


# ─── Devanagari Syllable Patterns ──────────────────────────────────────
# Devanagari: U+0900–U+097F
DEVANAGARI_CONSONANTS = regex.compile(r'[\u0915-\u0939\u0958-\u095F]')
DEVANAGARI_VOWELS = regex.compile(r'[\u093E-\u094C\u0951-\u0954]')
DEVANAGARI_VIRAMA = regex.compile(r'[\u094D]')  # Halant/virama

DEVANAGARI_SYLLABLE_RE = regex.compile(
    r'[\u0915-\u0939\u0958-\u095F]'  # Consonant
    r'(?:\u094D[\u0915-\u0939\u0958-\u095F])*'  # Optional halant + consonant (conjunct)
    r'(?:[\u093E-\u094C\u0951-\u0954])*'  # Dependent vowel signs
    r'(?:[\u0900-\u0903\u093A-\u093C])*'  # Modifiers, anusvara, visarga
)


# ─── Script → Pattern Mapping ──────────────────────────────────────────
SYLLABLE_PATTERNS = {
    "thai":      THAI_FULL_SYLLABLE_RE,
    "myanmar":   MYANMAR_SYLLABLE_RE,
    "khmer":     KHMER_SYLLABLE_RE,
    "lao":       LAO_SYLLABLE_RE,
    "devanagari": DEVANAGARI_SYLLABLE_RE,
}


def segment_syllables(text: str, script: str) -> List[str]:
    """
    Segment Abugida text into atomic orthographic syllables.

    Args:
        text: Input text (must be in a single Abugida script)
        script: Script name (thai, myanmar, khmer, lao, devanagari)

    Returns:
        List of syllable strings in document order

    Example:
        >>> segment_syllables("สวัสดี", "thai")
        ['ส', 'วั', 'ส', 'ดี']
    """
    pattern = SYLLABLE_PATTERNS.get(script)
    if pattern is None:
        # Fallback: character-level segmentation
        return list(text)

    syllables = []
    pos = 0
    while pos < len(text):
        match = pattern.match(text, pos)
        if match:
            syllables.append(match.group())
            pos = match.end()
        else:
            # Skip unrecognised character (punctuation, space, etc.)
            syllables.append(text[pos])
            pos += 1

    return syllables


def segment_syllables_detailed(text: str, script: str) -> List[Syllable]:
    """
    Segment Abugida text into Syllable objects with internal structure.

    Returns detailed syllable decomposition for analysis.
    """
    syllable_texts = segment_syllables(text, script)
    result = []

    for syl_text in syllable_texts:
        consonant = ""
        medial = ""
        vowel = ""
        diacritic = ""

        for char in syl_text:
            cp = ord(char)
            if script == "thai":
                if THAI_CONSONANTS.match(char):
                    consonant += char
                elif THAI_VOWELS.match(char):
                    vowel += char
                elif THAI_TONE_MARKS.match(char):
                    diacritic += char
                else:
                    diacritic += char
            elif script == "devanagari":
                if DEVANAGARI_CONSONANTS.match(char):
                    consonant += char
                elif DEVANAGARI_VIRAMA.match(char):
                    medial += char
                elif DEVANAGARI_VOWELS.match(char):
                    vowel += char
                else:
                    diacritic += char
            else:
                # Simplified for other scripts
                consonant += char

        result.append(Syllable(
            text=syl_text,
            consonant=consonant,
            medial=medial,
            vowel=vowel,
            diacritic=diacritic,
            script=script,
        ))

    return result


def segment_with_constraints(text: str, script: str) -> List[str]:
    """
    Segment with CBPE constraints: dependent vowels stay with consonant.

    This produces the initial units for Constrained BPE. Each unit is
    guaranteed to be a consonant + its dependent vowel(s), so BPE
    will never split a vowel from its consonant.
    """
    detailed = segment_syllables_detailed(text, script)
    return [
        syl.consonant + syl.medial + syl.vowel + syl.diacritic
        for syl in detailed
        if syl.text.strip()  # skip whitespace
    ]
