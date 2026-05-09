from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any


DEFAULT_CORPUS = """
The market opened higher after investors welcomed the new economic report.
The company said the market for personal computers remained strong.
Investors expected the company to report higher sales this quarter.
The report said the new product would help the company grow.
""".strip()


RNN_DEFAULT_CORPUS = "hello world hello world hello world hello world\n"


@dataclass
class NgramModel:
    n: int
    vocab: set[str]
    ngram_counts: Counter[tuple[str, ...]]
    context_counts: Counter[tuple[str, ...]]


@dataclass
class NgramStep:
    context: tuple[str, ...]
    token: str
    count_ngram: int
    count_context: int
    probability: float
    smoothed: bool


def word_tokenize(text: str) -> list[str]:
    """Small tokenizer backed by NLTK when available, with a regex fallback."""
    try:
        from nltk.tokenize import wordpunct_tokenize

        return [token.lower() for token in wordpunct_tokenize(text) if re.search(r"\w", token)]
    except Exception:
        return re.findall(r"[A-Za-z0-9']+", text.lower())


def sentence_tokenize(text: str) -> list[list[str]]:
    chunks = [chunk.strip() for chunk in re.split(r"[.!?;\n]+", text) if chunk.strip()]
    return [word_tokenize(chunk) for chunk in chunks if word_tokenize(chunk)]


def build_ngram_model(corpus: str, n: int = 3) -> NgramModel:
    try:
        from nltk import FreqDist
        from nltk.util import ngrams

        ngram_counts: Counter[tuple[str, ...]] = Counter()
        context_counts: Counter[tuple[str, ...]] = Counter()
        vocab: set[str] = set()
        for sent in sentence_tokenize(corpus):
            padded = ["<s>"] * (n - 1) + sent + ["</s>"]
            vocab.update(sent)
            vocab.add("</s>")
            ngram_counts.update(FreqDist(ngrams(padded, n)))
            context_counts.update(FreqDist(ngrams(padded, n - 1)))
    except Exception:
        ngram_counts = Counter()
        context_counts = Counter()
        vocab = set()
        for sent in sentence_tokenize(corpus):
            padded = ["<s>"] * (n - 1) + sent + ["</s>"]
            vocab.update(sent)
            vocab.add("</s>")
            for idx in range(len(padded) - n + 1):
                item = tuple(padded[idx : idx + n])
                ngram_counts[item] += 1
                context_counts[item[:-1]] += 1

    return NgramModel(n=n, vocab=vocab, ngram_counts=ngram_counts, context_counts=context_counts)


def sentence_probability(model: NgramModel, sentence: str, add_one: bool = False) -> tuple[float, list[NgramStep]]:
    tokens = word_tokenize(sentence)
    padded = ["<s>"] * (model.n - 1) + tokens + ["</s>"]
    vocab_size = max(len(model.vocab), 1)
    probability = 1.0
    steps: list[NgramStep] = []

    for idx in range(len(padded) - model.n + 1):
        ngram = tuple(padded[idx : idx + model.n])
        context = ngram[:-1]
        token = ngram[-1]
        count_ngram = model.ngram_counts[ngram]
        count_context = model.context_counts[context]

        if add_one:
            step_probability = (count_ngram + 1) / (count_context + vocab_size)
        elif count_context == 0:
            step_probability = 0.0
        else:
            step_probability = count_ngram / count_context

        probability *= step_probability
        steps.append(
            NgramStep(
                context=context,
                token=token,
                count_ngram=count_ngram,
                count_context=count_context,
                probability=step_probability,
                smoothed=add_one,
            )
        )

    return probability, steps


def top_ngram_rows(model: NgramModel, limit: int = 15) -> list[dict[str, Any]]:
    rows = []
    for ngram, count in model.ngram_counts.most_common(limit):
        context = ngram[:-1]
        rows.append(
            {
                "Context": " ".join(context),
                "Next word": ngram[-1],
                "Count": count,
                "P(next|context)": count / max(model.context_counts[context], 1),
            }
        )
    return rows


def ensure_torch():
    try:
        import torch
        import torch.nn as nn

        return torch, nn, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def build_char_vocab(text: str) -> tuple[list[str], dict[str, int], dict[int, str]]:
    chars = sorted(set(text))
    stoi = {char: idx for idx, char in enumerate(chars)}
    itos = {idx: char for char, idx in stoi.items()}
    return chars, stoi, itos


def make_char_rnn_model(vocab_size: int, hidden_size: int, cell_type: str = "RNN"):
    torch, nn, error = ensure_torch()
    if error:
        raise RuntimeError(error)

    class CharLanguageModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, hidden_size)
            if cell_type == "LSTM":
                self.rnn = nn.LSTM(hidden_size, hidden_size, batch_first=True)
            else:
                self.rnn = nn.RNN(hidden_size, hidden_size, batch_first=True)
            self.output = nn.Linear(hidden_size, vocab_size)

        def forward(self, x, hidden=None):
            embedded = self.embedding(x)
            out, hidden = self.rnn(embedded, hidden)
            return self.output(out), hidden

    return CharLanguageModel()


def train_char_lm(
    text: str,
    hidden_size: int,
    epochs: int,
    learning_rate: float,
    cell_type: str = "RNN",
    progress_callback=None,
):
    torch, nn, error = ensure_torch()
    if error:
        raise RuntimeError(error)

    if len(set(text)) < 2 or len(text) < 8:
        raise ValueError("训练语料太短，至少需要 8 个字符并包含 2 种以上字符。")

    chars, stoi, itos = build_char_vocab(text)
    encoded = torch.tensor([stoi[char] for char in text], dtype=torch.long)
    x = encoded[:-1].unsqueeze(0)
    y = encoded[1:].unsqueeze(0)

    model = make_char_rnn_model(len(chars), hidden_size, cell_type=cell_type)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    losses: list[float] = []

    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        logits, _ = model(x)
        loss = criterion(logits.reshape(-1, len(chars)), y.reshape(-1))
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))
        if progress_callback and (epoch == 1 or epoch % max(1, epochs // 50) == 0 or epoch == epochs):
            progress_callback(epoch, losses)

    return {
        "model": model,
        "chars": chars,
        "stoi": stoi,
        "itos": itos,
        "losses": losses,
        "cell_type": cell_type,
        "hidden_size": hidden_size,
    }


def generate_chars(bundle: dict[str, Any], seed: str, length: int = 50, temperature: float = 0.8) -> str:
    torch, _, error = ensure_torch()
    if error:
        raise RuntimeError(error)

    model = bundle["model"]
    stoi = bundle["stoi"]
    itos = bundle["itos"]
    seed = seed or next(iter(stoi))
    current = seed[-1] if seed[-1] in stoi else next(iter(stoi))
    generated = seed

    model.eval()
    hidden = None
    with torch.no_grad():
        for char in seed[:-1]:
            if char in stoi:
                idx = torch.tensor([[stoi[char]]], dtype=torch.long)
                _, hidden = model(idx, hidden)
        for _ in range(length):
            idx = torch.tensor([[stoi[current]]], dtype=torch.long)
            logits, hidden = model(idx, hidden)
            logits = logits[:, -1, :] / max(temperature, 1e-4)
            probs = torch.softmax(logits, dim=-1)
            next_idx = int(torch.multinomial(probs, num_samples=1).item())
            current = itos[next_idx]
            generated += current
    return generated


def load_mlm_pipeline(model_name: str = "bert-base-uncased"):
    from transformers import pipeline

    return pipeline("fill-mask", model=model_name)


def load_text_generation_pipeline(model_name: str = "gpt2"):
    from transformers import pipeline

    return pipeline("text-generation", model=model_name)


def load_gpt2_for_ppl(model_name: str = "gpt2"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    return tokenizer, model, torch


def compute_gpt2_perplexity(text: str, tokenizer: Any, model: Any, torch: Any) -> tuple[float, float, int]:
    encoded = tokenizer(text, return_tensors="pt")
    input_ids = encoded["input_ids"]
    if input_ids.numel() < 2:
        return math.nan, math.nan, int(input_ids.numel())
    with torch.no_grad():
        outputs = model(input_ids=input_ids, labels=input_ids)
    loss = float(outputs.loss.detach().cpu().item())
    return loss, math.exp(loss), int(input_ids.numel())
