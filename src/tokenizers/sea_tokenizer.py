"""
SEA Tokenizer — Main tokenizer combining script routing, syllable segmentation,
and constrained BPE for joint Southeast Asian + Hindi tokenization.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..pretokenizers.script_router import (
    ScriptSegment, ScriptType, route_by_script, is_abugida,
)
from ..pretokenizers.syllable_segmenter import segment_syllables, segment_with_constraints
from .constrained_bpe import ConstrainedBPE, CBPEConfig


@dataclass
class TokenizationResult:
    """Result of tokenizing a multilingual string."""
    tokens: List[int]
    token_texts: List[str]
    scripts: List[str]
    # How many characters each token covers
    chars_per_token: List[int]


class SEATokenizer:
    """
    Joint Southeast Asian + Hindi tokenizer.

    Pipeline:
    1. Script routing → partition by Unicode script
    2. Abugida segments → syllable segmentation → CBPE
    3. Non-Abugida segments → standard BPE fallback
    4. Combine token streams

    Usage:
        tokenizer = SEATokenizer()
        tokenizer.train(training_data)
        result = tokenizer.tokenize("สวัสดี नमस्ते မင်္ဂလာ")
    """

    def __init__(
        self,
        vocab_size: int = 128000,
        character_coverage: float = 0.9995,
        keep_vowel_with_consonant: bool = True,
        languages: Optional[Dict[str, str]] = None,
    ):
        self.vocab_size = vocab_size
        self.character_coverage = character_coverage
        self.keep_vowel_with_consonant = keep_vowel_with_consonant

        self.languages = languages or {
            "thai": "thai",
            "burmese": "myanmar",
            "khmer": "khmer",
            "lao": "lao",
            "hindi": "devanagari",
        }

        # Per-script CBPE models
        self.script_models: Dict[str, ConstrainedBPE] = {}

        # Global vocabulary (merged from all script models)
        self.global_vocab: Dict[str, int] = {}
        self.global_inverse_vocab: Dict[int, str] = {}

        self._is_trained = False

    def train(
        self,
        data: Dict[str, List[str]],
        verbose: bool = False,
    ) -> None:
        """
        Train joint tokenizer on multilingual data.

        Args:
            data: Dict mapping script name → list of text strings
                  e.g., {"thai": ["สวัสดี", ...], "devanagari": ["नमस्ते", ...]}
        """
        # Allocate vocabulary proportionally (weighted by data size)
        total_chars = sum(
            sum(len(t) for t in texts)
            for texts in data.values()
        )

        for script, texts in data.items():
            script_chars = sum(len(t) for t in texts)
            proportion = script_chars / total_chars if total_chars > 0 else 1 / len(data)
            script_vocab_size = max(
                8000,  # minimum per script
                int(self.vocab_size * proportion * 1.5),  # slight over-allocation for coverage
            )

            config = CBPEConfig(
                vocab_size=script_vocab_size,
                character_coverage=self.character_coverage,
                keep_vowel_with_consonant=self.keep_vowel_with_consonant,
            )

            cbpe = ConstrainedBPE(config)
            cbpe.train(texts, script, verbose=verbose)
            self.script_models[script] = cbpe

            if verbose:
                print(f"Trained {script}: vocab_size={cbpe.vocab_size}")

        # Build global vocabulary by merging script vocabularies
        self._build_global_vocab()
        self._is_trained = True

    def _build_global_vocab(self) -> None:
        """Merge per-script vocabularies into a single global vocabulary."""
        vocab = {}
        idx = 0

        # Special tokens first
        for special in ["<unk>", "<s>", "</s>", "<pad>"]:
            vocab[special] = idx
            idx += 1

        # Merge all script vocabularies
        # Deduplicate tokens that appear across scripts (shared cognates)
        seen_tokens = set(vocab.keys())

        for script, model in sorted(self.script_models.items()):
            for token, _ in sorted(model.vocab.items(), key=lambda x: x[1]):
                if token not in seen_tokens:
                    vocab[token] = idx
                    seen_tokens.add(token)
                    idx += 1

        self.global_vocab = vocab
        self.global_inverse_vocab = {v: k for k, v in vocab.items()}

    def tokenize(self, text: str) -> TokenizationResult:
        """
        Tokenize multilingual text.

        Routes by script, applies Abugida-specific processing, and combines.
        """
        if not self._is_trained:
            raise RuntimeError("Tokenizer not trained. Call train() first.")

        segments = route_by_script(text)

        all_tokens = []
        all_token_texts = []
        all_scripts = []
        all_cpts = []

        for segment in segments:
            if segment.script_type == ScriptType.ABUGIDA:
                script = self._detect_specific_script(segment.text)
                model = self.script_models.get(script)

                if model:
                    ids = model.tokenize(segment.text, script)
                    token_texts = [model.inverse_vocab.get(i, "<unk>") for i in ids]
                else:
                    # Fallback: character-level
                    ids = [self.global_vocab.get(c, 0) for c in segment.text]
                    token_texts = list(segment.text)

                scripts = [script] * len(ids)
            else:
                # Non-Abugida: character/byte-level fallback
                ids = [self.global_vocab.get(c, 0) for c in segment.text]
                token_texts = list(segment.text)
                scripts = ["other"] * len(ids)

            cpts = [len(t) for t in token_texts]

            all_tokens.extend(ids)
            all_token_texts.extend(token_texts)
            all_scripts.extend(scripts)
            all_cpts.extend(cpts)

        return TokenizationResult(
            tokens=all_tokens,
            token_texts=all_token_texts,
            scripts=all_scripts,
            chars_per_token=all_cpts,
        )

    def decode(self, ids: List[int]) -> str:
        """Decode token IDs back to text."""
        return "".join(self.global_inverse_vocab.get(i, "<unk>") for i in ids)

    def _detect_specific_script(self, text: str) -> str:
        """Detect which specific Abugida script this text is in."""
        cp = ord(text[0]) if text else 0

        if 0x0E00 <= cp <= 0x0E7F:
            return "thai"
        elif 0x0E80 <= cp <= 0x0EFF:
            return "lao"
        elif 0x1000 <= cp <= 0x109F:
            return "myanmar"
        elif 0x1780 <= cp <= 0x17FF:
            return "khmer"
        elif 0x0900 <= cp <= 0x097F:
            return "devanagari"
        else:
            return "unknown"

    @property
    def vocab_size(self) -> int:
        return len(self.global_vocab)

    def stats(self, text: str) -> Dict:
        """Compute tokenization statistics for a given text."""
        result = self.tokenize(text)

        if not result.chars_per_token:
            return {
                "num_tokens": 0,
                "avg_chars_per_token": 0,
                "script_distribution": {},
            }

        avg_cpt = sum(result.chars_per_token) / len(result.chars_per_token)
        script_dist = {}
        for s in result.scripts:
            script_dist[s] = script_dist.get(s, 0) + 1

        return {
            "num_tokens": len(result.tokens),
            "avg_chars_per_token": avg_cpt,
            "script_distribution": script_dist,
            "total_chars": len(text),
        }
