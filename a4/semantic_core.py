from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")


@dataclass(frozen=True)
class LeskResult:
    target_word: str
    synset: str
    definition: str
    examples: str
    lemmas: str
    status: str


@dataclass(frozen=True)
class BertEmbeddingResult:
    sentence: str
    target_word: str
    vector: np.ndarray
    matched_tokens: list[str]
    token_indices: list[int]


@dataclass(frozen=True)
class SrlFrame:
    predicate: str
    a0_agent: str
    a1_patient: str
    am_loc: str
    am_tmp: str
    method_note: str


def simple_word_tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text or "")


def ensure_nltk_wordnet() -> None:
    import nltk

    for resource_name, download_name in [
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]:
        try:
            nltk.data.find(resource_name)
        except LookupError:
            nltk.download(download_name, quiet=True)


def _fallback_lesk(sentence: str, target_word: str, reason: str) -> LeskResult:
    """Small offline fallback so the demo remains usable without NLTK data."""
    target = (target_word or "").strip().lower()
    sentence_terms = {token.lower() for token in simple_word_tokenize(sentence)}
    mini_senses = {
        "bank": [
            {
                "synset": "bank.n.09",
                "definition": "a financial institution that accepts deposits and channels money into lending activities",
                "examples": "I deposited money in the bank.",
                "lemmas": "bank, depository financial institution",
                "keywords": {"deposit", "money", "loan", "financial", "cash", "account", "credit"},
            },
            {
                "synset": "bank.n.01",
                "definition": "sloping land beside a body of water",
                "examples": "They sat on the river bank.",
                "lemmas": "bank",
                "keywords": {"river", "water", "shore", "slope", "stream", "lake"},
            },
        ]
    }
    candidates = mini_senses.get(target, [])
    if not candidates:
        return LeskResult(
            target,
            "-",
            "-",
            "-",
            "-",
            f"NLTK WordNet 不可用，且离线回退词典未包含 {target}：{reason}",
        )

    best = max(candidates, key=lambda sense: len(sentence_terms & sense["keywords"]))
    return LeskResult(
        target_word=target,
        synset=str(best["synset"]),
        definition=str(best["definition"]),
        examples=str(best["examples"]),
        lemmas=str(best["lemmas"]),
        status=f"离线演示回退结果；主路径仍为 nltk.wsd.lesk。原因：{reason}",
    )


def run_lesk(sentence: str, target_word: str) -> LeskResult:
    """Run NLTK Lesk WSD and return a display-friendly result."""
    target = (target_word or "").strip().lower()
    if not sentence.strip() or not target:
        return LeskResult(target, "-", "-", "-", "-", "请输入英文句子和目标多义词。")

    try:
        ensure_nltk_wordnet()
        from nltk.wsd import lesk

        tokens = [token.lower() for token in simple_word_tokenize(sentence)]
        synset = lesk(tokens, target)
    except Exception as exc:
        return _fallback_lesk(sentence, target, f"{type(exc).__name__}: WordNet resource unavailable or Lesk failed.")

    if synset is None:
        return LeskResult(target, "-", "-", "-", "-", "未找到匹配的 WordNet 词义。")

    examples = " | ".join(synset.examples()) if synset.examples() else "(no examples)"
    lemmas = ", ".join(lemma.name().replace("_", " ") for lemma in synset.lemmas())
    return LeskResult(
        target_word=target,
        synset=synset.name(),
        definition=synset.definition(),
        examples=examples,
        lemmas=lemmas,
        status="OK",
    )


def load_bert_components(model_name: str = "bert-base-uncased") -> tuple[Any, Any]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def _target_span(sentence: str, target_word: str) -> tuple[int, int] | None:
    pattern = re.compile(rf"\b{re.escape(target_word)}\b", flags=re.IGNORECASE)
    match = pattern.search(sentence or "")
    if match:
        return match.start(), match.end()
    return None


def bert_contextual_embedding(
    sentence: str,
    target_word: str,
    tokenizer: Any,
    model: Any,
) -> BertEmbeddingResult:
    """Average BERT hidden states for the target word pieces in one sentence."""
    import torch

    target = (target_word or "").strip()
    if not sentence.strip() or not target:
        raise ValueError("Sentence and target word are required.")

    span = _target_span(sentence, target)
    if span is None:
        raise ValueError(f"Target word '{target}' was not found as a whole word in the sentence.")

    encoded = tokenizer(
        sentence,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=128,
    )
    offsets = encoded.pop("offset_mapping")[0].tolist()
    start, end = span
    token_indices = [
        idx
        for idx, (tok_start, tok_end) in enumerate(offsets)
        if tok_end > start and tok_start < end and not (tok_start == tok_end == 0)
    ]
    if not token_indices:
        raise ValueError("BERT tokenizer did not align any token pieces to the target word.")

    with torch.no_grad():
        hidden = model(**encoded).last_hidden_state[0]
    vector = hidden[token_indices].mean(dim=0).detach().cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0][token_indices])
    return BertEmbeddingResult(sentence, target, vector, list(tokens), token_indices)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def compare_bert_contexts(
    sentence_a: str,
    sentence_b: str,
    target_word: str,
    tokenizer: Any,
    model: Any,
) -> tuple[BertEmbeddingResult, BertEmbeddingResult, float]:
    result_a = bert_contextual_embedding(sentence_a, target_word, tokenizer, model)
    result_b = bert_contextual_embedding(sentence_b, target_word, tokenizer, model)
    score = cosine_similarity(result_a.vector, result_b.vector)
    return result_a, result_b, score


def load_spacy_pipeline(model_name: str = "en_core_web_sm") -> tuple[Any, str]:
    import spacy

    try:
        return spacy.load(model_name), f"spaCy 模型：{model_name}"
    except Exception as exc:
        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
        return nlp, f"未能加载 {model_name}，已切换为轻量规则回退：{type(exc).__name__}"


def _subtree_text(token: Any) -> str:
    children = list(token.subtree)
    if not children:
        return token.text
    children = sorted(children, key=lambda item: item.i)
    return " ".join(child.text for child in children)


def _first_child_text(predicate: Any, dep_labels: set[str]) -> str:
    for child in predicate.children:
        if child.dep_ in dep_labels:
            return _subtree_text(child)
    return ""


def _entity_text(doc: Any, labels: set[str]) -> str:
    values = []
    for ent in getattr(doc, "ents", []):
        if ent.label_ in labels:
            values.append(ent.text)
    return "; ".join(dict.fromkeys(values))


def _append_unique(existing: str, value: str) -> str:
    parts = [item.strip() for item in existing.split(";") if item.strip()]
    if value and value not in parts:
        parts.append(value)
    return "; ".join(parts)


def _prep_modifier(predicate: Any, prep_words: set[str]) -> str:
    values = []
    for child in predicate.children:
        if child.dep_ == "prep" and child.text.lower() in prep_words:
            values.append(_subtree_text(child))
    return "; ".join(values)


def _doc_has_dependency_parse(doc: Any) -> bool:
    return any(token.dep_ for token in doc)


def _fallback_srl(sentence: str) -> SrlFrame:
    tokens = simple_word_tokenize(sentence)
    text = " ".join(tokens)
    predicate = ""
    for idx, token in enumerate(tokens):
        lower = token.lower()
        if lower.endswith("ing") or lower.endswith("ed"):
            predicate = token
            break
        if lower in {"make", "makes", "made", "manufacture", "manufactures", "build", "builds", "built"}:
            predicate = token
            break
    if not predicate and len(tokens) >= 2:
        predicate = tokens[1]

    lower_text = text.lower()
    loc = ""
    tmp = ""
    loc_match = re.search(r"\b(in|at|near|from|to)\s+([A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*)*)", sentence)
    if loc_match:
        loc = loc_match.group(0)
    tmp_match = re.search(r"\b(this year|today|yesterday|tomorrow|last year|next year|in \d{4})\b", lower_text)
    if tmp_match:
        tmp = tmp_match.group(0)

    pieces = re.split(r"\b(?:is|are|was|were|will|can|may|must|manufactures?|manufacturing|builds?|building)\b", text, maxsplit=1)
    a0 = pieces[0].strip() if pieces else ""
    a1 = ""
    if len(pieces) > 1:
        a1 = re.sub(r"\b(in|at|near|from|to)\b.*$", "", pieces[1], flags=re.IGNORECASE).strip()
        a1 = re.sub(r"\b(this year|today|yesterday|tomorrow|last year|next year|in \d{4})\b", "", a1, flags=re.IGNORECASE).strip()

    return SrlFrame(
        predicate=predicate,
        a0_agent=a0,
        a1_patient=a1,
        am_loc=loc,
        am_tmp=tmp,
        method_note="spaCy 依存模型不可用，使用正则启发式回退。",
    )


def extract_srl_frame(sentence: str, nlp: Any) -> tuple[SrlFrame, Any]:
    doc = nlp(sentence)
    if not _doc_has_dependency_parse(doc):
        return _fallback_srl(sentence), doc

    predicate = None
    for token in doc:
        if token.dep_ == "ROOT" and token.pos_ in {"VERB", "AUX"}:
            predicate = token
            break
    if predicate is None:
        for token in doc:
            if token.pos_ in {"VERB", "AUX"}:
                predicate = token
                break
    if predicate is None:
        return _fallback_srl(sentence), doc

    a0 = _first_child_text(predicate, {"nsubj", "nsubjpass", "agent"})
    a1 = _first_child_text(predicate, {"dobj", "obj", "attr", "oprd", "dative"})
    loc_from_entity = _entity_text(doc, {"GPE", "LOC", "FAC"})
    tmp_from_entity = _entity_text(doc, {"DATE", "TIME"})
    loc_from_prep = _prep_modifier(predicate, {"in", "at", "near", "from", "to", "inside", "within"})
    tmp_from_prep = _prep_modifier(predicate, {"during", "before", "after", "since", "until"})

    for child in predicate.children:
        if child.dep_ in {"npadvmod", "advmod"} and child.ent_type_ in {"DATE", "TIME"}:
            tmp_from_entity = _append_unique(tmp_from_entity, _subtree_text(child))

    frame = SrlFrame(
        predicate=predicate.lemma_ if predicate.lemma_ != "-PRON-" else predicate.text,
        a0_agent=a0,
        a1_patient=a1,
        am_loc=loc_from_entity or loc_from_prep,
        am_tmp=tmp_from_entity or tmp_from_prep,
        method_note="spaCy dependency parsing + heuristic role mapping.",
    )
    return frame, doc


def srl_frame_to_dataframe(frame: SrlFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"语义角色": "A0", "含义": "施事者 / Agent", "抽取结果": frame.a0_agent or "-"},
            {"语义角色": "Predicate", "含义": "谓词 / Main verb", "抽取结果": frame.predicate or "-"},
            {"语义角色": "A1", "含义": "受事者 / Patient", "抽取结果": frame.a1_patient or "-"},
            {"语义角色": "AM-LOC", "含义": "地点修饰语", "抽取结果": frame.am_loc or "-"},
            {"语义角色": "AM-TMP", "含义": "时间修饰语", "抽取结果": frame.am_tmp or "-"},
        ]
    )


def render_dependency_svg(doc: Any) -> str:
    if not _doc_has_dependency_parse(doc):
        return ""
    from spacy import displacy

    return displacy.render(
        doc,
        style="dep",
        jupyter=False,
        options={
            "compact": True,
            "distance": 95,
            "bg": "#ffffff",
            "color": "#0f172a",
            "font": "Inter, Arial, sans-serif",
        },
    )
