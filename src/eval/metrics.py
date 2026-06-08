"""
Evaluation metrics for tokenizer quality assessment.

Measures Characters Per Token (CPT), Token Parity Ratio, and
Word Fragmentation Rate (WFR) across languages.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import statistics


@dataclass
class TokenizerMetrics:
    """Metrics for a single language."""
    language: str
    script: str
    avg_cpt: float              # Average characters per token
    median_cpt: float           # Median CPT
    token_count: int            # Total tokens
    char_count: int             # Total characters
    wfr: float                  # Word Fragmentation Rate (0–1)
    word_count: int             # Number of words evaluated
    fragmented_words: int       # Words split into > 1 token


@dataclass
class ParityMetrics:
    """Token parity between SEA languages and English."""
    language: str
    parity_ratio: float         # SEA tokens / English tokens for equivalent content
    ideal_ratio: float = 1.0    # Target ratio


def compute_cpt(text: str, token_texts: List[str]) -> float:
    """Compute average characters per token."""
    if not token_texts:
        return 0.0
    return len(text) / len(token_texts)


def compute_cpt_per_token(token_texts: List[str]) -> List[float]:
    """Compute CPT for each individual token."""
    return [len(t) for t in token_texts if t]


def compute_wfr(
    words: List[str],
    token_texts: List[str],
) -> Tuple[float, int, int]:
    """
    Compute Word Fragmentation Rate.

    WFR = (number of words split into > 1 token) / (total words)

    Returns (wfr, fragmented_count, total_words).
    """
    if not words:
        return 0.0, 0, 0

    # Map each word to how many tokens it spans
    # This is approximate — assumes tokens maintain word order
    word_to_tokens = {}
    token_idx = 0

    for word in words:
        # Count how many tokens this word spans
        word_tokens = 0
        remaining = word
        while remaining and token_idx < len(token_texts):
            token = token_texts[token_idx]
            if remaining.startswith(token):
                remaining = remaining[len(token):]
                token_idx += 1
                word_tokens += 1
            else:
                break

        if word_tokens == 0:
            word_tokens = 1  # Fallback

        word_to_tokens[word] = word_tokens

    fragmented = sum(1 for w, t in word_to_tokens.items() if t > 1)
    total = len(words)
    wfr = fragmented / total if total > 0 else 0.0

    return wfr, fragmented, total


def compute_token_parity(
    sea_tokens: int,
    english_tokens: int,
) -> float:
    """
    Compute token parity ratio.

    Ratio of SEA tokens to English tokens for equivalent semantic content.
    Ideal = 1.0 (same number of tokens).
    Current state for Thai/Khmer ≈ 4.3 with standard tokenizers.
    """
    if english_tokens == 0:
        return float('inf')
    return sea_tokens / english_tokens


def evaluate_tokenizer(
    tokenizer,
    eval_data: Dict[str, List[Tuple[str, List[str]]]],
    baseline_data: Optional[Dict[str, int]] = None,
) -> Dict[str, TokenizerMetrics]:
    """
    Evaluate a tokenizer across multiple languages.

    Args:
        tokenizer: A SEATokenizer instance
        eval_data: Dict mapping language → list of (text, words) tuples
        baseline_data: Optional baseline token counts for parity calculation

    Returns:
        Dict mapping language → TokenizerMetrics
    """
    results = {}

    for language, samples in eval_data.items():
        all_cpts = []
        total_tokens = 0
        total_chars = 0
        total_words = 0
        total_fragmented = 0

        for text, words in samples:
            result = tokenizer.tokenize(text)

            # CPT
            sample_cpts = compute_cpt_per_token(result.token_texts)
            all_cpts.extend(sample_cpts)

            total_tokens += len(result.tokens)
            total_chars += len(text)

            # WFR
            wfr, frag, word_count = compute_wfr(words, result.token_texts)
            total_words += word_count
            total_fragmented += frag

        avg_cpt = statistics.mean(all_cpts) if all_cpts else 0.0
        median_cpt = statistics.median(all_cpts) if all_cpts else 0.0
        overall_wfr = total_fragmented / total_words if total_words > 0 else 0.0

        results[language] = TokenizerMetrics(
            language=language,
            script=language,  # simplified
            avg_cpt=avg_cpt,
            median_cpt=median_cpt,
            token_count=total_tokens,
            char_count=total_chars,
            wfr=overall_wfr,
            word_count=total_words,
            fragmented_words=total_fragmented,
        )

    return results


def format_metrics(metrics: Dict[str, TokenizerMetrics]) -> str:
    """Format metrics as a readable table."""
    lines = []
    lines.append(f"{'Language':<12} {'Avg CPT':<10} {'Med CPT':<10} {'WFR':<8} {'Tokens':<10} {'Words':<10}")
    lines.append("─" * 60)

    for lang, m in sorted(metrics.items()):
        lines.append(
            f"{lang:<12} {m.avg_cpt:<10.2f} {m.median_cpt:<10.2f} "
            f"{m.wfr:<8.2%} {m.token_count:<10} {m.word_count:<10}"
        )

    return "\n".join(lines)
