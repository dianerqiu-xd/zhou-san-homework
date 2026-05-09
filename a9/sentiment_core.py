from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable


MODEL_NAME = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"

LABEL_MAP = {
    "positive": "Positive",
    "negative": "Negative",
    "neutral": "Neutral",
    "pos": "Positive",
    "neg": "Negative",
    "neu": "Neutral",
    "label_0": "Negative",
    "label_1": "Neutral",
    "label_2": "Positive",
}

POSITIVE_WORDS = {
    "好",
    "棒",
    "赞",
    "满意",
    "喜欢",
    "优秀",
    "清晰",
    "流畅",
    "惊喜",
    "舒服",
    "推荐",
    "漂亮",
    "耐用",
    "划算",
    "值得",
    "稳定",
    "精致",
    "快",
    "香",
    "强",
    "高",
}

NEGATIVE_WORDS = {
    "差",
    "烂",
    "垃圾",
    "失望",
    "难用",
    "卡",
    "慢",
    "糊",
    "贵",
    "坏",
    "退货",
    "刺眼",
    "发烫",
    "掉漆",
    "异响",
    "裂",
    "假",
    "坑",
    "不值",
    "不推荐",
    "看不清",
    "没电",
    "耗电",
    "漏",
}

NEUTRAL_MARKERS = {"一般", "还行", "普通", "中规中矩", "正常", "可以", "凑合", "尚可"}

IMPLICIT_NEGATIVE_PATTERNS = [
    r"半小时.*没电",
    r"太阳.*看不清",
    r"一天.*充\d*次",
    r"刚.*坏",
    r"不到.*就",
    r"客服.*不回",
    r"声音.*很大",
    r"屏幕.*发灰",
    r"物流.*三天",
    r"用了.*掉",
    r"玩游戏.*没电",
]

IMPLICIT_POSITIVE_PATTERNS = [
    r"一天.*不用充",
    r"太阳.*看得清",
    r"拍照.*细节",
    r"开机.*很快",
    r"用了.*没问题",
    r"包装.*完整",
]

ASPECT_KEYWORDS = {
    "屏幕/显示": ["屏幕", "画质", "亮度", "显示", "分辨率", "看不清", "刺眼"],
    "续航/电池": ["电池", "续航", "充电", "没电", "耗电", "电量"],
    "性能/流畅度": ["卡", "流畅", "发热", "发烫", "游戏", "速度", "运行"],
    "物流/包装": ["物流", "快递", "包装", "配送", "发货"],
    "价格/性价比": ["价格", "划算", "贵", "性价比", "不值", "值得"],
    "服务/售后": ["客服", "售后", "退货", "换货", "回复"],
    "外观/做工": ["外观", "颜色", "质感", "做工", "掉漆", "精致"],
}


@dataclass(frozen=True)
class SentimentResult:
    label: str
    confidence: float
    source: str
    raw_label: str = ""
    note: str = ""


def normalize_label(label: str) -> str:
    return LABEL_MAP.get(label.strip().lower(), label.strip().title())


@lru_cache(maxsize=1)
def load_hf_pipeline():
    from transformers import pipeline

    return pipeline("sentiment-analysis", model=MODEL_NAME, truncation=True)


def hf_predict(text: str) -> SentimentResult:
    model = load_hf_pipeline()
    prediction = model(text)[0]
    raw_label = str(prediction.get("label", "neutral"))
    label = normalize_label(raw_label)
    score = float(prediction.get("score", 0.0))
    if label not in {"Positive", "Negative", "Neutral"}:
        label = "Neutral"
    return SentimentResult(label=label, confidence=score, source="Hugging Face", raw_label=raw_label)


def _count_matches(text: str, words: set[str]) -> int:
    return sum(1 for word in words if word in text)


def fallback_predict(text: str) -> SentimentResult:
    clean = text.strip()
    if not clean:
        return SentimentResult("Neutral", 0.5, "本地规则兜底", note="请输入文本后再分析。")

    pos_hits = _count_matches(clean, POSITIVE_WORDS)
    neg_hits = _count_matches(clean, NEGATIVE_WORDS)
    neutral_hits = _count_matches(clean, NEUTRAL_MARKERS)

    implicit_neg = sum(1 for pattern in IMPLICIT_NEGATIVE_PATTERNS if re.search(pattern, clean))
    implicit_pos = sum(1 for pattern in IMPLICIT_POSITIVE_PATTERNS if re.search(pattern, clean))

    score = pos_hits * 1.15 + implicit_pos * 1.5 - neg_hits * 1.15 - implicit_neg * 1.5
    if neutral_hits and abs(score) < 1.3:
        label = "Neutral"
    elif score > 0.35:
        label = "Positive"
    elif score < -0.35:
        label = "Negative"
    else:
        label = "Neutral"

    distance = abs(score)
    confidence = 0.56 + 0.39 * (1 - math.exp(-distance / 2.2))
    if label == "Neutral":
        confidence = 0.62 if neutral_hits else 0.52

    note = "本地规则包含少量显式词和隐式场景模板，适合离线课堂演示。"
    return SentimentResult(label=label, confidence=min(confidence, 0.96), source="本地规则兜底", note=note)


def predict_sentiment(text: str) -> SentimentResult:
    try:
        return hf_predict(text)
    except Exception as exc:
        result = fallback_predict(text)
        return SentimentResult(
            label=result.label,
            confidence=result.confidence,
            source=result.source,
            raw_label=result.raw_label,
            note=f"{result.note} Hugging Face 模型暂不可用：{type(exc).__name__}",
        )


def classify_expression_type(text: str) -> str:
    if not text.strip():
        return "待输入"
    explicit_hits = _count_matches(text, POSITIVE_WORDS | NEGATIVE_WORDS | NEUTRAL_MARKERS)
    implicit_hits = sum(1 for pattern in IMPLICIT_NEGATIVE_PATTERNS + IMPLICIT_POSITIVE_PATTERNS if re.search(pattern, text))
    if explicit_hits >= 1:
        return "显式情感"
    if implicit_hits >= 1:
        return "隐式情感"
    return "可能是隐式或中性表达"


def extract_aspects(text: str) -> list[str]:
    aspects: list[str] = []
    for aspect, keywords in ASPECT_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            aspects.append(aspect)
    return aspects or ["其他"]


def sentiment_color(label: str) -> str:
    return {"Positive": "#16a34a", "Negative": "#dc2626", "Neutral": "#64748b"}.get(label, "#64748b")


def sentiment_emoji(label: str) -> str:
    return {"Positive": "POS", "Negative": "NEG", "Neutral": "NEU"}.get(label, "NEU")


def run_batch(texts: list[str], predictor: Callable[[str], SentimentResult] = predict_sentiment) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for idx, text in enumerate(texts, start=1):
        result = predictor(text)
        rows.append(
            {
                "ID": idx,
                "评论文本": text,
                "情感极性": result.label,
                "置信度": round(result.confidence, 4),
                "表达类型": classify_expression_type(text),
                "关注维度": "、".join(extract_aspects(text)),
                "模型来源": result.source,
            }
        )
    return rows

