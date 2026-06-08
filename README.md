# SEA Abugida Tokenizer

A prototype toolkit for training and evaluating **joint tokenizers** for Southeast Asian Abugida scripts (Thai, Burmese, Khmer, Lao) alongside Hindi (Devanagari), with the goal of moving from **1 letter = 1 token** toward **1 word = 1 token**.

## Why This Exists

Standard BPE tokenizers (Llama, GPT-4) produce ~4.3× more tokens for Thai and Khmer than English for equivalent content. This project implements research-backed techniques to fix that:

- **Script-aware pre-tokenisation** — route text by Unicode script before tokenising
- **Constrained BPE (CBPE)** — prevent Abugida dependent vowels from being split from their consonants
- **Syllable-first vocabulary training** — use atomic syllables as BPE base units instead of bytes
- **Joint multilingual training** — train a single vocabulary on Thai + Burmese + Khmer + Lao + Hindi to exploit shared Brahmic structure
- **Vocabulary expansion** — merge in tokens from NLLB's 256K vocabulary (SeaLLMs technique)

## Architecture

```
Input Text
    │
    ▼
┌──────────────────┐
│  Script Router    │  Detect Unicode script boundaries
└──────┬───────────┘
       │
   ┌───┴────┐
   │        │
Abugida   Non-Abugida
   │        │
   ▼        ▼
┌──────────────┐  ┌──────────────┐
│ CBPE         │  │ Standard BPE │
│ Initialiser  │  │              │
└──────┬───────┘  └──────────────┘
       │
       ▼
┌──────────────┐
│ Joint BPE /  │  Syllable-aware merging across all languages
│ Unigram LM   │
└──────┬───────┘
       │
   Tokenised Output
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train a joint tokenizer on sample data
python scripts/train_tokenizer.py \
  --config configs/joint_sea_hindi.yaml \
  --vocab-size 128000

# Evaluate tokenization quality
python scripts/evaluate_tokenizer.py \
  --tokenizer output/tokenizer.model \
  --eval-data data/eval/ \
  --baseline cl100k_base

# Tokenize text
python -m src.tokenizers.sea_tokenizer \
  --model output/tokenizer.model \
  --text "สวัสดีครับ ខ្ញុំចង់បាន မင်္ဂလာပါ"
```

## Project Structure

```
sea-abugida-tokenizer/
├── src/
│   ├── tokenizers/
│   │   ├── sea_tokenizer.py      # Main tokenizer class
│   │   └── constrained_bpe.py    # CBPE implementation
│   ├── pretokenizers/
│   │   ├── script_router.py      # Unicode script detection
│   │   ├── syllable_segmenter.py # Abugida syllable segmentation
│   │   └── word_segmenter.py     # Word segmentation (UnifiedCut-style)
│   └── eval/
│       └── metrics.py            # CPT, token parity, WFR metrics
├── data/
│   ├── sample/                   # Sample text for each language
│   └── configs/                  # Training configs
├── scripts/
│   ├── train_tokenizer.py        # Main training script
│   └── evaluate_tokenizer.py     # Evaluation script
├── configs/
│   └── joint_sea_hindi.yaml      # Default training config
├── notebooks/
│   └── exploration.ipynb         # Interactive exploration
└── requirements.txt
```

## Supported Languages

| Language | Script | Unicode Range | Word Boundaries |
|----------|--------|---------------|-----------------|
| Thai | Thai | U+0E00–U+0E7F | No (space between phrases) |
| Burmese | Myanmar | U+1000–U+109F | No |
| Khmer | Khmer | U+1780–U+17FF | No (space between phrases) |
| Lao | Lao | U+0E80–U+0EFF | No |
| Hindi | Devanagari | U+0900–U+097F | Yes (whitespace) |

## Key Metrics

We evaluate tokenizers on:

- **Characters Per Token (CPT):** Target ≥ 4.0 for SEA languages (vs ~1.0 with standard tokenizers)
- **Token Parity Ratio:** SEA tokens / English tokens for equivalent content. Target ≤ 1.5
- **Word Fragmentation Rate (WFR):** % of words split into > 1 token. Target ≤ 20%

## Research Sources

This project implements techniques from:

- **WWHO** — Abugida-aware 3-layer tokenization ([arXiv 2603.25309](https://arxiv.org/html/2603.25309))
- **MorphTok** — Constrained BPE for Abugida scripts ([arXiv 2504.10335](https://arxiv.org/pdf/2504.10335))
- **SeaLLMs** — Vocabulary expansion via NLLB ([arXiv 2312.00738](https://arxiv.org/pdf/2312.00738))
- **SCRIPT-BPE** — Unicode script-aware pretokenization ([arXiv 2505.24689](https://arxiv.org/pdf/2505.24689))
- **UnifiedCut** — Cross-lingual word segmentation ([MDPI](https://www.mdpi.com/2076-3417/14/23/11435))
- **CAT** — Cognate-Aware Transliteration for Thai–Lao–Khmer ([ACL 2025](https://aclanthology.org/2025.mrl-main.22.pdf))

## License

MIT
