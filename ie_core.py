import re
from typing import Dict, List, Tuple

Entity = Dict[str, object]
Relation = Dict[str, str]


PERSON_LEXICON = {
    "Steve Jobs",
    "Tim Cook",
    "Elon Musk",
    "马云",
    "任正非",
    "雷军",
    "张一鸣",
}

ORG_LEXICON = {
    "Apple",
    "OpenAI",
    "Microsoft",
    "Google",
    "Tesla",
    "阿里巴巴",
    "华为",
    "小米",
    "字节跳动",
    "University of California, Los Angeles",
}

LOC_LEXICON = {
    "Los Angeles",
    "California",
    "Beijing",
    "Shanghai",
    "北京",
    "上海",
    "杭州",
    "深圳",
    "美国",
    "中国",
}


def _find_all(text: str, phrase: str) -> List[Tuple[int, int]]:
    spans = []
    start = 0
    while True:
        idx = text.find(phrase, start)
        if idx == -1:
            break
        spans.append((idx, idx + len(phrase)))
        start = idx + 1
    return spans


def _add_candidate(candidates: List[Dict[str, object]], text: str, start: int, end: int, ent_type: str, score: int) -> None:
    value = text[start:end].strip()
    if not value:
        return
    candidates.append(
        {
            "start": start,
            "end": end,
            "text": value,
            "type": ent_type,
            "score": score,
        }
    )


def _select_non_overlapping(candidates: List[Dict[str, object]]) -> List[Entity]:
    # 单层 BIO 展示采用非重叠实体，优先保留高置信和长跨度实体。
    ordered = sorted(
        candidates,
        key=lambda x: (-(x["score"]), -(x["end"] - x["start"]), x["start"]),
    )

    selected = []
    for cand in ordered:
        overlap = False
        for picked in selected:
            if not (cand["end"] <= picked["start"] or cand["start"] >= picked["end"]):
                overlap = True
                break
        if not overlap:
            selected.append(cand)

    selected = sorted(selected, key=lambda x: x["start"])
    return [
        {
            "start": int(item["start"]),
            "end": int(item["end"]),
            "text": str(item["text"]),
            "type": str(item["type"]),
        }
        for item in selected
    ]


def extract_entities(text: str) -> List[Entity]:
    candidates: List[Dict[str, object]] = []

    for name in PERSON_LEXICON:
        for start, end in _find_all(text, name):
            _add_candidate(candidates, text, start, end, "PERSON", 100)

    for org in ORG_LEXICON:
        for start, end in _find_all(text, org):
            _add_candidate(candidates, text, start, end, "ORG", 100)

    for loc in LOC_LEXICON:
        for start, end in _find_all(text, loc):
            _add_candidate(candidates, text, start, end, "LOC", 95)

    english_person_pattern = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")
    english_org_pattern = re.compile(
        r"\b(?:[A-Z][A-Za-z0-9&.-]*\s+)*(?:Inc|Corp|Corporation|Company|University|Institute|Ltd)\b"
    )
    chinese_org_pattern = re.compile(r"[\u4e00-\u9fff]{2,}(?:公司|集团|大学|学院|研究院)")
    chinese_person_pattern = re.compile(r"(?:[\u4e00-\u9fff]{2,3})(?=在|于|说|表示|创立|创办|加入)")
    location_pattern = re.compile(
        r"\b(?:[A-Z][a-z]+\s+){0,2}(?:City|Province|State|Country)\b|[\u4e00-\u9fff]{2,}(?:市|省|国)"
    )

    for m in english_person_pattern.finditer(text):
        _add_candidate(candidates, text, m.start(), m.end(), "PERSON", 70)

    for m in english_org_pattern.finditer(text):
        _add_candidate(candidates, text, m.start(), m.end(), "ORG", 75)

    for m in chinese_org_pattern.finditer(text):
        _add_candidate(candidates, text, m.start(), m.end(), "ORG", 80)

    for m in chinese_person_pattern.finditer(text):
        _add_candidate(candidates, text, m.start(), m.end(), "PERSON", 60)

    for m in location_pattern.finditer(text):
        _add_candidate(candidates, text, m.start(), m.end(), "LOC", 65)

    return _select_non_overlapping(candidates)


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return 0x4E00 <= code <= 0x9FFF


def tokenize_with_spans(text: str) -> List[Dict[str, object]]:
    tokens: List[Dict[str, object]] = []
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue

        if _is_cjk(ch):
            tokens.append({"token": ch, "start": i, "end": i + 1})
            i += 1
            continue

        if ch.isalnum() or ch in {"_", "'"}:
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] in {"_", "'"}):
                j += 1
            tokens.append({"token": text[i:j], "start": i, "end": j})
            i = j
            continue

        tokens.append({"token": ch, "start": i, "end": i + 1})
        i += 1

    return tokens


def build_bio_tags(text: str, entities: List[Entity]) -> List[Dict[str, str]]:
    tokens = tokenize_with_spans(text)

    bio = []
    for token in tokens:
        label = "O"
        for ent in entities:
            if token["start"] >= ent["start"] and token["end"] <= ent["end"]:
                prefix = "B" if token["start"] == ent["start"] else "I"
                label = f"{prefix}-{ent['type']}"
                break

        bio.append({"token": str(token["token"]), "tag": label})

    return bio


def _infer_relation(e1: Entity, e2: Entity, between: str) -> Relation | None:
    low = between.lower()

    if e1["type"] == "PERSON" and e2["type"] == "ORG":
        if any(k in low for k in ["founded", "co-founded", "founder", "创立", "创办", "创建"]):
            return {"source": e1["text"], "target": e2["text"], "relation": "FOUNDER_OF"}
        if any(k in low for k in ["ceo", "chief executive", "首席执行官", "担任"]):
            return {"source": e1["text"], "target": e2["text"], "relation": "CEO_OF"}
        if any(k in low for k in ["works at", "works for", "joined", "任职", "就职"]):
            return {"source": e1["text"], "target": e2["text"], "relation": "WORKS_FOR"}

    if e1["type"] == "ORG" and e2["type"] == "PERSON":
        if any(k in low for k in ["founded by", "由", "创立", "创办"]):
            return {"source": e2["text"], "target": e1["text"], "relation": "FOUNDER_OF"}

    if e1["type"] == "ORG" and e2["type"] == "LOC":
        if any(k in low for k in ["located in", "based in", "headquartered", "位于", "总部在"]):
            return {"source": e1["text"], "target": e2["text"], "relation": "LOCATED_IN"}

    if e1["type"] == "PERSON" and e2["type"] == "LOC":
        if any(k in low for k in ["born in", "from", "来自", "出生于"]):
            return {"source": e1["text"], "target": e2["text"], "relation": "BORN_IN"}

    if e1["type"] == "ORG" and e2["type"] == "ORG":
        if any(k in low for k in ["acquired", "bought", "收购", "并购"]):
            return {"source": e1["text"], "target": e2["text"], "relation": "ACQUIRED"}

    return None


def extract_relations(text: str, entities: List[Entity]) -> List[Relation]:
    sorted_entities = sorted(entities, key=lambda x: x["start"])
    relations: List[Relation] = []

    for i in range(len(sorted_entities)):
        for j in range(i + 1, len(sorted_entities)):
            e1 = sorted_entities[i]
            e2 = sorted_entities[j]

            if e2["start"] - e1["end"] > 60:
                break

            between = text[e1["end"] : e2["start"]]
            rel = _infer_relation(e1, e2, between)
            if rel:
                relations.append(rel)

    dedup = []
    seen = set()
    for r in relations:
        key = (r["source"], r["target"], r["relation"])
        if key not in seen:
            dedup.append(r)
            seen.add(key)

    return dedup


def extract_pipeline(text: str) -> Dict[str, object]:
    entities = extract_entities(text)
    relations = extract_relations(text, entities)
    bio_tags = build_bio_tags(text, entities)
    return {
        "text": text,
        "entities": entities,
        "relations": relations,
        "bio": bio_tags,
    }
