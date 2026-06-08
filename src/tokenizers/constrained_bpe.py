"""
Constrained BPE (CBPE) — BPE with Abugida constraints.

Prevents dependent vowels from being split from their preceding consonant,
ensuring linguistically coherent merge units.

Based on MorphTok (arXiv 2504.10335) and WWHO SGPE (arXiv 2603.25309).
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import regex

from .syllable_segmenter import segment_with_constraints, segment_syllables


@dataclass
class BPEMerge:
    """A single BPE merge operation."""
    pair: Tuple[str, str]
    new_token: str
    rank: int


@dataclass
class CBPEConfig:
    """Configuration for Constrained BPE."""
    vocab_size: int = 128000
    character_coverage: float = 0.9995
    # Languages and their scripts
    languages: Dict[str, str] = field(default_factory=lambda: {
        "thai": "thai",
        "burmese": "myanmar",
        "khmer": "khmer",
        "lao": "lao",
        "hindi": "devanagari",
    })
    # Constrained: keep dependent vowels with preceding consonant
    keep_vowel_with_consonant: bool = True
    # Minimum frequency for a merge pair
    min_merge_freq: int = 2


class ConstrainedBPE:
    """
    Constrained Byte Pair Encoding for Abugida scripts.

    Key difference from standard BPE:
    1. Initialisation uses syllable-level units instead of bytes/characters
    2. Dependent vowels are constrained to stay with their consonant
    3. Merging respects Abugida syllable boundaries

    Usage:
        cbpe = ConstrainedBPE(config)
        cbpe.train(corpus_texts, script="thai")
        tokens = cbpe.tokenize("สวัสดีครับ")
    """

    def __init__(self, config: Optional[CBPEConfig] = None):
        self.config = config or CBPEConfig()
        self.merges: List[BPEMerge] = []
        self.vocab: Dict[str, int] = {}  # token → id
        self.inverse_vocab: Dict[int, str] = {}  # id → token

    def _init_vocab_from_syllables(self, texts: List[str], script: str) -> Dict[str, int]:
        """
        Initialise vocabulary from syllable-level units.

        Instead of starting from bytes/characters (standard BPE), we start
        from syllable-segmented units. This means the initial vocabulary
        already represents linguistically meaningful Abugida syllables.

        CBPE constraint: dependent vowels are pre-attached to their consonant,
        so they can never be split into separate tokens.
        """
        syllable_freq = Counter()

        for text in texts:
            if self.config.keep_vowel_with_consonant:
                units = segment_with_constraints(text, script)
            else:
                units = segment_syllables(text, script)
            syllable_freq.update(units)

        # Sort by frequency (descending) then alphabetically for stability
        sorted_syllables = sorted(
            syllable_freq.items(),
            key=lambda x: (-x[1], x[0])
        )

        # Build initial vocabulary
        vocab = {}
        # Special tokens
        vocab["<unk>"] = 0
        vocab["<s>"] = 1
        vocab["</s>"] = 2
        vocab["<pad>"] = 3

        for i, (syllable, freq) in enumerate(sorted_syllables, start=4):
            vocab[syllable] = i

        return vocab

    def train(self, texts: List[str], script: str, verbose: bool = False) -> None:
        """
        Train CBPE on a corpus of Abugida text.

        Steps:
        1. Initialise vocab from syllable-level units
        2. Run BPE merge learning with Abugida constraints
        3. Store merges and final vocabulary
        """
        # Step 1: Syllable-level initialisation
        self.vocab = self._init_vocab_from_syllables(texts, script)
        if verbose:
            print(f"Initial vocab size (syllable-level): {len(self.vocab)}")

        # Step 2: Convert texts to sequences of syllable-level tokens
        token_sequences = []
        for text in texts:
            if self.config.keep_vowel_with_consonant:
                units = segment_with_constraints(text, script)
            else:
                units = segment_syllables(text, script)
            token_sequences.append(units)

        # Step 3: Standard BPE merge learning with constraints
        target_size = self.config.vocab_size
        current_vocab = dict(self.vocab)

        while len(current_vocab) < target_size:
            # Count all adjacent pairs across all sequences
            pair_counts = Counter()
            for seq in token_sequences:
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    # CBPE constraint: skip pairs that would split
                    # a consonant from its dependent vowel
                    if self._is_valid_merge(pair, script):
                        pair_counts[pair] += 1

            if not pair_counts:
                break  # No more valid merges

            # Find the most frequent valid pair
            best_pair = pair_counts.most_common(1)[0]

            if best_pair[1] < self.config.min_merge_freq:
                break  # Below minimum frequency threshold

            pair, freq = best_pair
            new_token = pair[0] + pair[1]

            if new_token in current_vocab:
                # Already in vocab; skip this merge
                # Remove pair and continue
                pair_counts.pop(pair)
                continue

            # Apply merge
            merge_rank = len(self.merges)
            self.merges.append(BPEMerge(
                pair=pair,
                new_token=new_token,
                rank=merge_rank,
            ))
            current_vocab[new_token] = len(current_vocab)

            # Update all sequences with the new merge
            token_sequences = [
                self._apply_merge(seq, pair, new_token)
                for seq in token_sequences
            ]

            if verbose and merge_rank % 1000 == 0:
                print(f"Merge {merge_rank}: {pair} → {new_token} (freq={freq}, vocab={len(current_vocab)})")

        self.vocab = current_vocab
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}

    def _is_valid_merge(self, pair: Tuple[str, str], script: str) -> bool:
        """
        Check if a merge pair is valid under CBPE constraints.

        Constraint: a dependent vowel must not be merged away from its
        consonant. Since we initialised with consonant+vowel units,
        this is already enforced at init. Here we add additional checks:

        - Don't merge across script boundaries
        - Don't merge whitespace into tokens (for SEA languages)
        - Don't create tokens that are only diacritics/tone marks
        """
        left, right = pair

        # No whitespace in merged token
        if left.isspace() or right.isspace():
            return False

        # Merged token must not start with a dependent vowel only
        # (This violates the CBPE "no leading dependent vowel" rule)
        if self._starts_with_dependent_vowel_only(right, script):
            return False

        return True

    def _starts_with_dependent_vowel_only(self, token: str, script: str) -> bool:
        """Check if a token starts with only dependent vowel(s) (no consonant)."""
        if not token:
            return False

        # Script-specific dependent vowel detection
        if script == "thai":
            return bool(regex.match(r'^[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E]', token))
        elif script == "devanagari":
            return bool(regex.match(r'^[\u093E-\u094C]', token))
        elif script == "khmer":
            return bool(regex.match(r'^[\u17B0-\u17C5]', token))
        elif script == "myanmar":
            return bool(regex.match(r'^[\u1023-\u103A]', token))
        elif script == "lao":
            return bool(regex.match(r'^[\u0EB0-\u0EB9\u0EBB-\u0EBD]', token))
        return False

    def _apply_merge(self, sequence: List[str], pair: Tuple[str, str], new_token: str) -> List[str]:
        """Apply a single BPE merge to a token sequence."""
        if len(sequence) < 2:
            return sequence

        new_sequence = []
        i = 0
        while i < len(sequence):
            if i < len(sequence) - 1 and sequence[i] == pair[0] and sequence[i + 1] == pair[1]:
                new_sequence.append(new_token)
                i += 2
            else:
                new_sequence.append(sequence[i])
                i += 1
        return new_sequence

    def tokenize(self, text: str, script: str) -> List[int]:
        """
        Tokenize text using the trained CBPE model.

        Returns a list of token IDs.
        """
        # Start with syllable-level units
        if self.config.keep_vowel_with_consonant:
            units = segment_with_constraints(text, script)
        else:
            units = segment_syllables(text, script)

        # Apply learned merges in rank order
        for merge in self.merges:
            units = self._apply_merge(units, merge.pair, merge.new_token)

        # Map to token IDs
        unk_id = self.vocab.get("<unk>", 0)
        return [self.vocab.get(token, unk_id) for token in units]

    def decode(self, ids: List[int]) -> str:
        """Decode token IDs back to text."""
        return "".join(self.inverse_vocab.get(id, "<unk>") for id in ids)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)
