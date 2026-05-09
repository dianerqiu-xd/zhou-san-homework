from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
A7_DIR = ROOT / "a7"
if str(A7_DIR) not in sys.path:
    sys.path.insert(0, str(A7_DIR))

from ie_core import extract_pipeline


TYPE_COLOR = {
    "PERSON": "#ee6c4d",
    "ORG": "#3d5a80",
    "LOC": "#2a9d8f",
}

SAMPLES = {
    "英文示例": "Steve Jobs founded Apple in California. Tim Cook works for Apple and serves as CEO of Apple. Apple is located in California.",
    "中文示例": "马云创立了阿里巴巴。阿里巴巴位于杭州。任正非创办华为，华为总部在深圳。",
}


def render_highlighted_text(text: str, entities: list[dict[str, object]]) -> str:
    chunks: list[str] = []
    cursor = 0
    for ent in sorted(entities, key=lambda item: int(item["start"])):
        start = int(ent["start"])
        end = int(ent["end"])
        if start < cursor:
            continue
        ent_type = str(ent["type"])
        color = TYPE_COLOR.get(ent_type, "#64748b")
        chunks.append(html.escape(text[cursor:start]))
        chunks.append(
            '<mark class="entity" style="--ent-color:'
            + color
            + '">'
            + html.escape(str(ent["text"]))
            + "<small>"
            + html.escape(ent_type)
            + "</small></mark>"
        )
        cursor = end
    chunks.append(html.escape(text[cursor:]))
    return "".join(chunks)


def render_bio(bio: list[dict[str, str]]) -> str:
    return "\n".join(f"{item['token']}\t{item['tag']}" for item in bio)


def render_graph(relations: list[dict[str, str]]) -> None:
    if not relations:
        st.info("暂未抽取到关系，知识图谱为空。")
        return

    for rel in relations:
        st.markdown(
            f"""
            <div class="kg-row">
              <span>{html.escape(rel["source"])}</span>
              <strong>{html.escape(rel["relation"])}</strong>
              <span>{html.escape(rel["target"])}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


st.set_page_config(page_title="A7 信息抽取与知识图谱", page_icon="NLP", layout="wide")
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.3rem; max-width: 1180px; }
    .soft-note { color:#475569; line-height:1.65; }
    .result-box {
        border:1px solid #dbe3ef;
        border-radius:8px;
        padding:1rem;
        background:#ffffff;
        min-height:150px;
        line-height:1.75;
        color:#111827;
    }
    .result-box pre {
        white-space:pre-wrap;
        margin:0;
        font-size:0.9rem;
    }
    .entity {
        display:inline-block;
        margin:0 2px;
        padding:1px 6px;
        border-radius:6px;
        border:1px solid var(--ent-color);
        background:color-mix(in srgb, var(--ent-color) 18%, white);
    }
    .entity small {
        margin-left:5px;
        color:#334155;
        font-size:0.72em;
        font-weight:700;
    }
    .legend-chip {
        display:inline-block;
        margin:0.2rem 0.35rem 0.2rem 0;
        padding:0.15rem 0.55rem;
        border-radius:999px;
        color:white;
        font-size:0.78rem;
        font-weight:700;
    }
    .kg-row {
        display:grid;
        grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);
        gap:0.65rem;
        align-items:center;
        border:1px solid #dbe3ef;
        border-radius:8px;
        padding:0.72rem 0.85rem;
        margin-bottom:0.55rem;
        background:#ffffff;
    }
    .kg-row span {
        color:#111827;
        font-weight:650;
        overflow-wrap:anywhere;
    }
    .kg-row strong {
        color:#0f766e;
        font-size:0.82rem;
        white-space:nowrap;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("A7 信息抽取与知识图谱构建系统")
st.markdown(
    '<div class="soft-note">原作业是 Flask 应用；这里改成 Streamlit 云端页面，复用同一个 `ie_core.py` 抽取流程，便于并入 A1-A9 总入口。</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("输入样例")
    sample_name = st.radio("选择示例", list(SAMPLES), label_visibility="collapsed")
    show_bio = st.checkbox("查看 BIO 标注", value=False)
    st.caption("实体类型：PERSON / ORG / LOC")

text = st.text_area(
    "文本输入",
    value=SAMPLES[sample_name],
    height=150,
    placeholder="请输入新闻段落、企业介绍或人物关系文本...",
)

if st.button("抽取并构建图谱", type="primary"):
    st.session_state["a7_result"] = extract_pipeline(text.strip())

result = st.session_state.get("a7_result")
if result is None:
    result = extract_pipeline(text.strip())

entities = list(result["entities"])
relations = list(result["relations"])

metric_left, metric_mid, metric_right = st.columns(3)
metric_left.metric("实体数", len(entities))
metric_mid.metric("关系数", len(relations))
metric_right.metric("BIO token", len(result["bio"]))

left_col, right_col = st.columns([1.1, 0.9])
with left_col:
    st.subheader("NER 高亮 / BIO 序列")
    if show_bio:
        st.markdown(
            f'<div class="result-box"><pre>{html.escape(render_bio(result["bio"]))}</pre></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="result-box">{render_highlighted_text(result["text"], entities)}</div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        "".join(
            f'<span class="legend-chip" style="background:{color}">{label}</span>'
            for label, color in TYPE_COLOR.items()
        ),
        unsafe_allow_html=True,
    )

with right_col:
    st.subheader("知识图谱关系")
    render_graph(relations)

table_left, table_right = st.columns(2)
with table_left:
    st.subheader("实体清单")
    if entities:
        st.dataframe(pd.DataFrame(entities), use_container_width=True, hide_index=True)
    else:
        st.info("未识别到实体。")

with table_right:
    st.subheader("实体关系列表")
    if relations:
        st.dataframe(pd.DataFrame(relations), use_container_width=True, hide_index=True)
    else:
        st.info("未抽取到关系。")
