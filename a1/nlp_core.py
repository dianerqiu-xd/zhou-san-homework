"""Core NLP helpers for the Chinese lexical analysis Streamlit app."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
import unicodedata

import jieba
import jieba.posseg as pseg
from opencc import OpenCC


SPECIAL_SYMBOL_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9\s，。！？；：、“”‘’（）《》,.!?;:()<>-]")
SPACE_RE = re.compile(r"\s+")

AMBIGUITY_LEXICON = {
    "南京",
    "南京市",
    "市长",
    "长江",
    "长江大桥",
    "江大桥",
    "大桥",
    "欢迎",
    "游客",
    "研究",
    "生命",
    "起源",
    "大学生",
    "活动",
    "中心",
}

POS_GROUPS = {
    "名词": {
        "prefixes": ("n", "nr", "ns", "nt", "nz"),
        "color": "#ef4444",
    },
    "动词": {
        "prefixes": ("v",),
        "color": "#2563eb",
    },
    "形容词": {
        "prefixes": ("a", "an"),
        "color": "#16a34a",
    },
    "副词": {
        "prefixes": ("d",),
        "color": "#7c3aed",
    },
    "数词/量词": {
        "prefixes": ("m", "q"),
        "color": "#ea580c",
    },
    "其他": {
        "prefixes": (),
        "color": "#64748b",
    },
}

STOPWORDS = {
    "的",
    "了",
    "和",
    "是",
    "在",
    "对",
    "中",
    "与",
    "及",
    "等",
    "将",
    "为",
    "也",
}


@dataclass(frozen=True)
class NormalizationResult:
    original: str
    width_normalized: str
    simplified: str
    cleaned: str
    final: str


def normalize_text(text: str) -> NormalizationResult:
    """Normalize width, convert Traditional Chinese to Simplified, and clean symbols."""
    width_normalized = unicodedata.normalize("NFKC", text)
    simplified = OpenCC("t2s").convert(width_normalized)
    cleaned = SPECIAL_SYMBOL_RE.sub(" ", simplified)
    final = SPACE_RE.sub(" ", cleaned).strip()
    return NormalizationResult(
        original=text,
        width_normalized=width_normalized,
        simplified=simplified,
        cleaned=cleaned,
        final=final,
    )


def jieba_accurate(text: str) -> list[str]:
    return [word for word in jieba.cut(text, cut_all=False) if word.strip()]


def jieba_full(text: str) -> list[str]:
    return [word for word in jieba.cut(text, cut_all=True) if word.strip()]


def jieba_search(text: str) -> list[str]:
    return [word for word in jieba.cut_for_search(text) if word.strip()]


def max_forward_match(text: str, max_word_len: int = 6) -> list[str]:
    """A tiny forward maximum matching tokenizer for algorithm comparison."""
    lexicon = set(AMBIGUITY_LEXICON)
    lexicon.update(word for word in jieba.dt.FREQ.keys() if 1 < len(word) <= max_word_len)

    tokens: list[str] = []
    i = 0
    while i < len(text):
        char = text[i]
        if char.isspace():
            i += 1
            continue
        if not re.match(r"[\u4e00-\u9fffA-Za-z0-9]", char):
            tokens.append(char)
            i += 1
            continue

        matched = ""
        upper = min(max_word_len, len(text) - i)
        for size in range(upper, 0, -1):
            candidate = text[i : i + size]
            if candidate in lexicon or size == 1:
                matched = candidate
                break
        tokens.append(matched)
        i += len(matched)
    return tokens


def segment_with_algorithms(text: str) -> dict[str, list[str]]:
    return {
        "jieba 精确模式": jieba_accurate(text),
        "jieba 全模式": jieba_full(text),
        "jieba 搜索引擎模式": jieba_search(text),
        "正向最大匹配": max_forward_match(text),
    }


def count_words(tokens: list[str], top_n: int = 5) -> list[dict[str, int | str]]:
    counter = Counter(
        token
        for token in tokens
        if token.strip()
        and token not in STOPWORDS
        and not re.fullmatch(r"[，。！？；：,.!?;:()（）<>《》“”‘’-]", token)
    )
    return [{"词语": word, "频次": count} for word, count in counter.most_common(top_n)]


def summarize_tokens(name: str, tokens: list[str]) -> dict[str, int | float | str]:
    lengths = [len(token) for token in tokens if token.strip()]
    return {
        "算法": name,
        "分词结果": " / ".join(tokens),
        "词数": len(tokens),
        "平均词长": round(sum(lengths) / len(lengths), 2) if lengths else 0,
        "单字词数量": sum(1 for token in tokens if len(token) == 1),
    }


def pos_tag(text: str) -> list[dict[str, str]]:
    return [{"word": word, "flag": flag, "group": pos_group(flag)} for word, flag in pseg.cut(text)]


def pos_group(flag: str) -> str:
    for group, config in POS_GROUPS.items():
        if group == "其他":
            continue
        if any(flag.startswith(prefix) for prefix in config["prefixes"]):
            return group
    return "其他"
