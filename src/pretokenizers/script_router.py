"""
Script Router — Partitions text by Unicode script property.

Routes Abugida scripts (Thai, Myanmar, Khmer, Lao, Devanagari) to
Abugida-specific processing and everything else to standard BPE.

Based on WWHO Layer 1 (arXiv 2603.25309) and SCRIPT-BPE (arXiv 2505.24689).
"""

import regex
from dataclasses import dataclass
from enum import Enum
from typing import List


class ScriptType(Enum):
    ABUGIDA = "abugida"
    LATIN = "latin"
    CJK = "cjk"
    OTHER = "other"


# Unicode script ranges for our target languages
SCRIPT_RANGES = {
    "thai":     (0x0E00, 0x0E7F),
    "lao":      (0x0E80, 0x0EFF),
    "myanmar":  (0x1000, 0x109F),
    "khmer":    (0x1780, 0x17FF),
    "khmer_symbols": (0x19E0, 0x19FF),
    "devanagari": (0x0900, 0x097F),
}

# Abugida scripts in our focus set
ABUGIDA_SCRIPTS = {"thai", "lao", "myanmar", "khmer", "khmer_symbols", "devanagari"}

# CJK ranges (simplified)
CJK_RANGES = {
    "cjk_unified": (0x4E00, 0x9FFF),
    "hiragana":    (0x3040, 0x309F),
    "katakana":    (0x30A0, 0x30FF),
}

# Regex to capture runs of same script type
# Using \p{Script=...} from Unicode regex
SCRIPT_PATTERNS = {
    "thai":      regex.compile(r'[\p{Script=Thai}]+'),
    "lao":       regex.compile(r'[\p{Script=Lao}]+'),
    "myanmar":   regex.compile(r'[\p{Script=Myanmar}]+'),
    "khmer":     regex.compile(r'[\p{Script=Khmer}]+'),
    "devanagari": regex.compile(r'[\p{Script=Devanagari}]+'),
    "latin":     regex.compile(r'[\p{Script=Latin}\p{Script=Common}]+'),
    "cjk":       regex.compile(r'[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]+'),
}


@dataclass
class ScriptSegment:
    """A contiguous run of text in a single script."""
    text: str
    script: str
    script_type: ScriptType
    start: int
    end: int


def detect_script(char: str) -> str:
    """Detect the script of a single character."""
    cp = ord(char)
    for name, (lo, hi) in SCRIPT_RANGES.items():
        if lo <= cp <= hi:
            return name
    for name, (lo, hi) in CJK_RANGES.items():
        if lo <= cp <= hi:
            return "cjk"
    return "latin"


def get_script_type(script: str) -> ScriptType:
    """Map a script name to its processing type."""
    if script in ABUGIDA_SCRIPTS:
        return ScriptType.ABUGIDA
    if script == "cjk":
        return ScriptType.CJK
    if script in ("latin", "common"):
        return ScriptType.LATIN
    return ScriptType.OTHER


def route_by_script(text: str) -> List[ScriptSegment]:
    """
    Partition text into segments by Unicode script.

    Each segment is a maximal contiguous run of characters from the same
    script family. Abugida segments are grouped together even when
    switching between e.g. Thai and Khmer mid-sentence (code-switching).

    Returns a list of ScriptSegment in document order.
    """
    if not text:
        return []

    segments = []
    # Use regex to find all script runs
    for script_name, pattern in SCRIPT_PATTERNS.items():
        # Find overlapping matches across all patterns
        pass

    # Fallback: character-by-character routing
    current_script = detect_script(text[0])
    current_type = get_script_type(current_script)
    start = 0

    for i, char in enumerate(text[1:], start=1):
        char_script = detect_script(char)
        char_type = get_script_type(char_script)

        # Abugida scripts are grouped together (code-switching support)
        same_group = (
            (char_type == current_type) or
            (char_type == ScriptType.ABUGIDA and current_type == ScriptType.ABUGIDA)
        )

        if not same_group:
            segments.append(ScriptSegment(
                text=text[start:i],
                script=current_script,
                script_type=current_type,
                start=start,
                end=i,
            ))
            current_script = char_script
            current_type = char_type
            start = i

    # Final segment
    segments.append(ScriptSegment(
        text=text[start:],
        script=current_script,
        script_type=current_type,
        start=start,
        end=len(text),
    ))

    return segments


def is_abugida(script: str) -> bool:
    """Check if a script is an Abugida in our focus set."""
    return script in ABUGIDA_SCRIPTS


def get_abugida_segments(text: str) -> List[str]:
    """Extract only Abugida segments from text (for pre-tokenisation)."""
    segments = route_by_script(text)
    return [s.text for s in segments if s.script_type == ScriptType.ABUGIDA]


def get_non_abugida_segments(text: str) -> List[str]:
    """Extract only non-Abugida segments from text."""
    segments = route_by_script(text)
    return [s.text for s in segments if s.script_type != ScriptType.ABUGIDA]
