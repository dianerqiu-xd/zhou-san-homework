from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from typing import Any, Iterable

import requests


NEURAL_EDU_BASE_URL = (
    "https://raw.githubusercontent.com/PKU-TANGENT/NeuralEDUSeg/"
    "master/data/rst/preprocessed/train"
)

SAMPLE_FILES = {
    "wsj_0605.out.preprocessed": f"{NEURAL_EDU_BASE_URL}/wsj_0605.out.preprocessed",
    "wsj_1104.out.preprocessed": f"{NEURAL_EDU_BASE_URL}/wsj_1104.out.preprocessed",
    "wsj_1106.out.preprocessed": f"{NEURAL_EDU_BASE_URL}/wsj_1106.out.preprocessed",
}

FALLBACK_NEURAL_SAMPLE = """
{"raw_text": "UNDER A PROPOSAL by Democrats", "words": ["UNDER", "A", "PROPOSAL", "by", "Democrats"], "lemmas": ["under", "a", "proposal", "by", "democrat"], "postags": ["ADP", "DET", "NOUN", "ADP", "NOUN"], "sent_idx": 0}
{"raw_text": "to expand Individual Retirement Accounts,", "words": ["to", "expand", "Individual", "Retirement", "Accounts", ","], "lemmas": ["to", "expand", "individual", "retirement", "accounts", ","], "postags": ["PART", "VERB", "PROPN", "PROPN", "PROPN", "PUNCT"], "sent_idx": 0}
{"raw_text": "a $2,000 contribution by a taxpayer in the 33% bracket would save $330 on his taxes.", "words": ["a", "$", "2,000", "contribution", "by", "a", "taxpayer", "in", "the", "33", "%", "bracket", "would", "save", "$", "330", "on", "his", "taxes", "."], "lemmas": ["a", "$", "2,000", "contribution", "by", "a", "taxpayer", "in", "the", "33", "%", "bracket", "would", "save", "$", "330", "on", "-PRON-", "tax", "."], "postags": ["DET", "SYM", "NUM", "NOUN", "ADP", "DET", "NOUN", "ADP", "DET", "NUM", "NOUN", "NOUN", "VERB", "VERB", "SYM", "NUM", "ADP", "ADJ", "NOUN", "PUNCT"], "sent_idx": 0}
{"raw_text": "The savings was given incorrectly in Friday's edition.", "words": ["The", "savings", "was", "given", "incorrectly", "in", "Friday", "'s", "edition", "."], "lemmas": ["the", "saving", "be", "give", "incorrectly", "in", "friday", "'s", "edition", "."], "postags": ["DET", "NOUN", "VERB", "VERB", "ADV", "ADP", "PROPN", "PART", "NOUN", "PUNCT"], "sent_idx": 1}
""".strip()


@dataclass
class EDU:
    text: str
    words: list[str]
    sent_idx: int
    source: str = "ground_truth"


@dataclass
class Segment:
    text: str
    boundary_token: str
    reason: str
    token_count: int


@dataclass
class ConnectiveMatch:
    connective: str
    sense: str
    start: int
    end: int
    arg1: str
    arg2: str
    note: str


class SimpleToken:
    def __init__(self, text: str, whitespace: str = "") -> None:
        self.text = text
        self.text_with_ws = text + whitespace
        self.dep_ = ""
        self.pos_ = self._guess_pos(text)

    @staticmethod
    def _guess_pos(text: str) -> str:
        lower = text.lower()
        if re.fullmatch(r"[.,;:!?—-]+", text):
            return "PUNCT"
        if lower in {"although", "because", "since", "when", "after", "before", "while", "if"}:
            return "SCONJ"
        if lower in {"and", "or", "but"}:
            return "CCONJ"
        if lower.endswith("ed") or lower.endswith("ing"):
            return "VERB"
        return ""


class SimpleDoc(list):
    def __getitem__(self, item: Any) -> Any:
        result = super().__getitem__(item)
        if isinstance(item, slice):
            return SimpleDoc(result)
        return result


class SimpleNLP:
    token_pattern = re.compile(r"\S+?|\S")

    def __call__(self, text: str) -> SimpleDoc:
        matches = list(re.finditer(r"\S+", text))
        tokens = SimpleDoc()
        for idx, match in enumerate(matches):
            raw = match.group(0)
            split_parts = re.findall(r"[A-Za-z0-9$%']+|--|[^\w\s]", raw)
            for part_idx, part in enumerate(split_parts):
                whitespace = ""
                if part_idx == len(split_parts) - 1:
                    next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
                    whitespace = text[match.end() : next_start]
                tokens.append(SimpleToken(part, whitespace))
        return tokens


CONNECTIVES: dict[str, str] = {
    "after": "TEMPORAL",
    "before": "TEMPORAL",
    "when": "TEMPORAL",
    "while": "TEMPORAL",
    "since": "AMBIGUOUS",
    "because": "CONTINGENCY",
    "so that": "CONTINGENCY",
    "if": "CONTINGENCY",
    "therefore": "CONTINGENCY",
    "although": "COMPARISON",
    "though": "COMPARISON",
    "however": "COMPARISON",
    "but": "COMPARISON",
    "whereas": "COMPARISON",
    "and": "EXPANSION",
    "or": "EXPANSION",
    "also": "EXPANSION",
    "for example": "EXPANSION",
}

TEMPORAL_HINTS = {
    "year",
    "years",
    "month",
    "months",
    "week",
    "weeks",
    "day",
    "days",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "then",
    "childhood",
    "yesterday",
    "today",
    "morning",
    "evening",
}

PRONOUN_GROUPS = {
    "male": {"he", "him", "his", "himself"},
    "female": {"she", "her", "hers", "herself"},
    "neutral": {"it", "its", "itself"},
    "plural": {"they", "them", "their", "theirs", "themselves"},
}

COLORS = [
    "#fde68a",
    "#bfdbfe",
    "#bbf7d0",
    "#fecaca",
    "#ddd6fe",
    "#fed7aa",
    "#c7d2fe",
    "#a7f3d0",
]


def fetch_neural_edu_sample(url: str, timeout: int = 8) -> tuple[list[EDU], str]:
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        return parse_neural_edu_jsonl(response.text), "已从 NeuralEDUSeg GitHub 原始数据读取。"
    except Exception as exc:
        return parse_neural_edu_jsonl(FALLBACK_NEURAL_SAMPLE), (
            f"网络数据读取失败，已使用内置样本。原因：{type(exc).__name__}: {exc}"
        )


def parse_neural_edu_jsonl(text: str) -> list[EDU]:
    edus: list[EDU] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        edus.append(
            EDU(
                text=item.get("raw_text", ""),
                words=list(item.get("words", [])),
                sent_idx=int(item.get("sent_idx", 0)),
            )
        )
    return edus


def reconstruct_plain_text(edus: Iterable[EDU], max_sentences: int | None = None) -> str:
    chunks: list[str] = []
    current_sent = None
    count_sentences = 0
    for edu in edus:
        if current_sent is None:
            current_sent = edu.sent_idx
        if edu.sent_idx != current_sent:
            count_sentences += 1
            if max_sentences is not None and count_sentences >= max_sentences:
                break
            chunks.append("\n")
            current_sent = edu.sent_idx
        chunks.append(edu.text)
    return " ".join(chunks).replace(" \n ", "\n").strip()


def load_spacy_pipeline(model_name: str = "en_core_web_sm") -> tuple[Any, str]:
    try:
        import spacy

        return spacy.load(model_name), f"已加载 spaCy 模型：{model_name}"
    except Exception as exc:
        try:
            import spacy

            nlp = spacy.blank("en")
            nlp.add_pipe("sentencizer")
            fallback_note = "blank English + sentencizer"
        except Exception:
            nlp = SimpleNLP()
            fallback_note = "内置轻量 tokenizer"
        return nlp, (
            f"未能加载 {model_name}，已启用 {fallback_note} 降级。"
            f"原因：{type(exc).__name__}: {exc}"
        )


def rule_based_edu_segment(text: str, nlp: Any) -> list[Segment]:
    doc = nlp(text)
    boundaries: list[tuple[int, str]] = []
    min_gap = 3
    last_boundary = -1
    connective_words = {
        "although",
        "though",
        "because",
        "since",
        "when",
        "after",
        "before",
        "while",
        "if",
        "whereas",
        "but",
        "however",
    }
    subordinate_deps = {"advcl", "ccomp", "xcomp", "relcl", "acl"}

    for i, token in enumerate(doc):
        lower = token.text.lower()
        dep = getattr(token, "dep_", "")
        pos = getattr(token, "pos_", "")
        punct_break = token.text in {".", "?", "!", ";", ":"}
        comma_clause_break = token.text in {",", "-", "--", "—"} and i - last_boundary >= 5
        connective_break = lower in connective_words and i - last_boundary >= min_gap
        dep_break = dep in subordinate_deps and pos in {"VERB", "AUX"} and i - last_boundary >= 6

        if connective_break:
            boundary_at = max(i - 1, last_boundary + 1)
            boundaries.append((boundary_at, f"连接词 {token.text} 前切分"))
            last_boundary = boundary_at
        elif punct_break or comma_clause_break or dep_break:
            reason = "句末/强标点" if punct_break else "逗号/破折号弱边界"
            if dep_break:
                reason = f"从属依存关系 {dep}"
            boundaries.append((i, reason))
            last_boundary = i

    if not boundaries or boundaries[-1][0] != len(doc) - 1:
        boundaries.append((len(doc) - 1, "文本结束"))

    segments: list[Segment] = []
    start = 0
    for boundary_idx, reason in boundaries:
        if boundary_idx < start:
            continue
        tokens = [token.text_with_ws for token in doc[start : boundary_idx + 1]]
        segment_text = "".join(tokens).strip()
        if segment_text:
            boundary_token = doc[boundary_idx].text
            segments.append(
                Segment(
                    text=segment_text,
                    boundary_token=boundary_token,
                    reason=reason,
                    token_count=boundary_idx - start + 1,
                )
            )
        start = boundary_idx + 1
    return segments


def render_segment_card(text: str, boundary_token: str | None = None, note: str = "") -> str:
    safe_text = html.escape(text)
    if boundary_token:
        pattern = re.compile(rf"({re.escape(boundary_token)})(?!.*{re.escape(boundary_token)})")
        safe_text = pattern.sub(r'<mark class="boundary">\1</mark>', safe_text, count=1)
    return (
        '<div class="edu-card">'
        f'<div class="edu-text">{safe_text}</div>'
        f'<div class="edu-note">{html.escape(note)}</div>'
        "</div>"
    )


def disambiguate_since(text_after: str) -> tuple[str, str]:
    tail = text_after.strip().lower()
    words = set(re.findall(r"[a-zA-Z]+", tail[:80]))
    has_year = bool(re.search(r"\b(18|19|20)\d{2}\b", tail[:80]))
    if has_year or words & TEMPORAL_HINTS:
        return "TEMPORAL", "since 后出现年份或时间词，规则判断为时间起点。"
    return "CONTINGENCY", "since 后接完整原因从句，规则判断为因果关系。"


def find_explicit_connectives(text: str) -> list[ConnectiveMatch]:
    matches: list[ConnectiveMatch] = []
    for connective, raw_sense in sorted(CONNECTIVES.items(), key=lambda x: -len(x[0])):
        pattern = re.compile(rf"\b{re.escape(connective)}\b", flags=re.IGNORECASE)
        for match in pattern.finditer(text):
            before = text[: match.start()].strip(" ,;-")
            after = text[match.end() :].strip(" ,;-")
            sense = raw_sense
            note = "按显式连接词词表匹配。"
            if connective == "since":
                sense, note = disambiguate_since(after)
            matches.append(
                ConnectiveMatch(
                    connective=text[match.start() : match.end()],
                    sense=sense,
                    start=match.start(),
                    end=match.end(),
                    arg1=before,
                    arg2=after,
                    note=note,
                )
            )
    return sorted(matches, key=lambda item: item.start)


def render_pdtb_html(text: str, matches: list[ConnectiveMatch]) -> str:
    if not matches:
        return f'<div class="pdtb-text">{html.escape(text)}</div>'
    pieces: list[str] = []
    cursor = 0
    for match in matches:
        pieces.append(html.escape(text[cursor : match.start]))
        label = f"{match.connective} [{match.sense}]"
        pieces.append(
            f'<span class="conn conn-{match.sense.lower()}">{html.escape(label)}</span>'
        )
        cursor = match.end
    pieces.append(html.escape(text[cursor:]))
    return f'<div class="pdtb-text">{"".join(pieces)}</div>'


def _span_text(text: str, start: int, end: int) -> str:
    return text[start:end].strip()


def _normalize_cluster_spans(raw_cluster: Iterable[Any], text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    search_from = 0
    for mention in raw_cluster:
        start: int | None = None
        end: int | None = None
        if isinstance(mention, (list, tuple)) and len(mention) >= 2:
            if isinstance(mention[0], int) and isinstance(mention[1], int):
                start, end = int(mention[0]), int(mention[1])
            elif len(mention) >= 3 and isinstance(mention[1], int) and isinstance(mention[2], int):
                start, end = int(mention[1]), int(mention[2])
        elif hasattr(mention, "start") and hasattr(mention, "end"):
            start, end = int(mention.start), int(mention.end)
        elif isinstance(mention, str):
            idx = text.lower().find(mention.lower(), search_from)
            if idx == -1:
                idx = text.lower().find(mention.lower())
            if idx != -1:
                start, end = idx, idx + len(mention)
                search_from = end
        if start is not None and end is not None and 0 <= start < end <= len(text):
            spans.append((start, end, _span_text(text, start, end)))
    return spans


def fastcoref_clusters(text: str) -> tuple[list[list[tuple[int, int, str]]], str]:
    try:
        from fastcoref import FCoref

        model = FCoref()
        prediction = model.predict(texts=[text])[0]
        try:
            raw_clusters = prediction.get_clusters(as_strings=False)
        except TypeError:
            raw_clusters = prediction.get_clusters()
        clusters = [_normalize_cluster_spans(cluster, text) for cluster in raw_clusters]
        clusters = [cluster for cluster in clusters if len(cluster) > 1]
        return clusters, "已使用 fastcoref 神经网络模型完成指代消解。"
    except Exception as exc:
        return heuristic_coref_clusters(text), (
            f"fastcoref 暂不可用，已使用 spaCy/规则降级演示。"
            f"原因：{type(exc).__name__}: {exc}"
        )


def heuristic_coref_clusters(text: str) -> list[list[tuple[int, int, str]]]:
    clusters: list[list[tuple[int, int, str]]] = []
    named_entities: list[tuple[int, int, str]] = []

    for match in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", text):
        mention = match.group(1)
        if mention.lower() in {"he", "she", "it", "they"}:
            continue
        named_entities.append((match.start(1), match.end(1), mention))

    if named_entities:
        clusters.append([named_entities[0]])
    if len(named_entities) > 1:
        clusters.append([named_entities[1]])

    for match in re.finditer(r"\b(he|him|his|she|her|hers|it|its|they|them|their|theirs)\b", text, re.I):
        pronoun = match.group(1)
        lower = pronoun.lower()
        target = 0
        if lower in PRONOUN_GROUPS["female"] and len(clusters) > 1:
            target = 1
        elif lower in PRONOUN_GROUPS["plural"] and len(clusters) > 1:
            target = 1
        if clusters:
            clusters[target].append((match.start(1), match.end(1), pronoun))

    return [cluster for cluster in clusters if len(cluster) > 1]


def render_coref_html(text: str, clusters: list[list[tuple[int, int, str]]]) -> str:
    labelled_spans: list[tuple[int, int, str, int]] = []
    for cluster_idx, cluster in enumerate(clusters):
        for start, end, mention in cluster:
            labelled_spans.append((start, end, mention, cluster_idx))
    labelled_spans.sort(key=lambda item: (item[0], -(item[1] - item[0])))

    filtered: list[tuple[int, int, str, int]] = []
    occupied_until = -1
    for span in labelled_spans:
        if span[0] >= occupied_until:
            filtered.append(span)
            occupied_until = span[1]

    pieces: list[str] = []
    cursor = 0
    for start, end, _mention, cluster_idx in filtered:
        pieces.append(html.escape(text[cursor:start]))
        color = COLORS[cluster_idx % len(COLORS)]
        pieces.append(
            f'<span class="mention" style="background:{color}" title="Cluster {cluster_idx + 1}">'
            f"{html.escape(text[start:end])}</span>"
        )
        cursor = end
    pieces.append(html.escape(text[cursor:]))
    return f'<div class="coref-text">{"".join(pieces)}</div>'


def cluster_table_rows(clusters: list[list[tuple[int, int, str]]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for idx, cluster in enumerate(clusters, start=1):
        mentions = []
        seen = set()
        for _start, _end, mention in cluster:
            clean = mention.strip()
            key = clean.lower()
            if clean and key not in seen:
                seen.add(key)
                mentions.append(clean)
        rows.append({"Cluster": f"Cluster {idx}", "Mentions": ", ".join(mentions)})
    return rows
