from __future__ import annotations

import re
import os
from functools import lru_cache

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


MODEL_NAME = "facebook/bart-large-cnn"
MAX_INPUT_TOKENS = 900  # BART supports 1,024 tokens; leave space for special tokens.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Avoid excessive CPU thread scheduling overhead while still using available cores.
torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
if DEVICE == "cuda":
    torch.backends.cudnn.benchmark = True


@lru_cache(maxsize=1)
def get_summarizer():
    """Download BART once (if needed), then keep its tokenizer and model in memory."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(DEVICE)
    # The RTX 3050 benefits from half precision and uses much less VRAM.
    if DEVICE == "cuda":
        model.half()
    model.eval()
    return tokenizer, model


def split_into_chunks(text: str, tokenizer, max_tokens: int = MAX_INPUT_TOKENS) -> list[str]:
    """Split at sentence boundaries where possible while respecting BART's context window."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: list[str] = []
    current: list[str] = []

    for sentence in sentences:
        if not sentence:
            continue
        proposed = " ".join([*current, sentence])
        if current and len(tokenizer.encode(proposed, add_special_tokens=False)) > max_tokens:
            chunks.append(" ".join(current))
            current = []

        # A single unusually long sentence is split by token IDs as a safe fallback.
        sentence_ids = tokenizer.encode(sentence, add_special_tokens=False)
        if len(sentence_ids) > max_tokens:
            if current:
                chunks.append(" ".join(current))
                current = []
            for start in range(0, len(sentence_ids), max_tokens):
                chunks.append(tokenizer.decode(sentence_ids[start : start + max_tokens], skip_special_tokens=True))
        else:
            current.append(sentence)

    if current:
        chunks.append(" ".join(current))
    return chunks or [text]


def _generate_summary(text: str, tokenizer, model) -> str:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS).to(DEVICE)
    input_length = inputs["input_ids"].shape[1]
    # Keep bounds sensible for very short transcripts as well as typical meeting notes.
    # A fuller summary makes the result more useful than a single sentence.
    max_length = min(200, max(50, int(input_length * 0.65)))
    min_length = min(70, max(15, int(max_length * 0.45)))
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            # Two beams offer noticeably better meeting summaries while the
            # RTX 3050 keeps the small increase in processing time practical.
            num_beams=2,
            max_length=max_length,
            min_length=min_length,
            early_stopping=True,
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def summarize_transcript(transcript: str) -> str:
    tokenizer, model = get_summarizer()
    chunks = split_into_chunks(transcript, tokenizer)
    partial_summaries = [_generate_summary(chunk, tokenizer, model) for chunk in chunks]

    # Recursively reduce summaries. This keeps every BART call under the input
    # limit even when an unusually long transcript created many first-pass chunks.
    while len(partial_summaries) > 1:
        batches = split_into_chunks(" ".join(partial_summaries), tokenizer)
        partial_summaries = [_generate_summary(batch, tokenizer, model) for batch in batches]

    return partial_summaries[0]
