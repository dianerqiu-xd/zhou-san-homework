from __future__ import annotations

import html

import streamlit as st

from nlp_core import (
    POS_GROUPS,
    count_words,
    normalize_text,
    pos_tag,
    segment_with_algorithms,
    summarize_tokens,
)


SAMPLE_TEXT = (
    "ＡＩ正在改变中文ＮＬＰ的学习方式！南京市长江大桥欢迎游客，"
    "繁體中文也可以轉成简体中文。大学生活动中心正在研究生命起源。"
)

AMBIGUOUS_TEXT = "南京市长江大桥欢迎游客。研究生命起源。大学生活动中心很热闹。"


st.set_page_config(
    page_title="多面手中文词法分析 Web 应用",
    page_icon="🔎",
    layout="wide",
)


st.markdown(
    """
    <style>
      :root {
        --ink: #132033;
        --muted: #5d6f86;
        --line: #d7e2ee;
        --panel: #ffffff;
        --paper: #eef6f7;
        --brand: #0f766e;
        --accent: #f97316;
      }
      .stApp {
        background: linear-gradient(180deg, #e7f5f4 0%, #f7f9fc 42%, #f7f9fc 100%) !important;
        color: var(--ink) !important;
      }
      .main .block-container {
        padding-top: 1.25rem;
        max-width: 1280px;
      }
      .hero-panel {
        border: 1px solid var(--line);
        border-left: 7px solid var(--brand);
        background: rgba(255, 255, 255, .94);
        border-radius: 8px;
        padding: 1.25rem 1.35rem 1.15rem;
        margin-bottom: 1rem;
        box-shadow: 0 10px 28px rgba(15, 23, 42, .07);
      }
      .hero-kicker {
        color: var(--brand);
        font-size: .82rem;
        font-weight: 800;
        letter-spacing: .08em;
        text-transform: uppercase;
        margin-bottom: .35rem;
      }
      .app-title {
        color: var(--ink) !important;
        font-size: 2.15rem;
        font-weight: 800;
        line-height: 1.12;
        margin: 0 0 .45rem 0;
      }
      .app-subtitle {
        color: var(--muted) !important;
        font-size: 1rem;
        margin: 0;
      }
      h1, h2, h3, h4, h5, h6, p, label, span, div {
        color: inherit;
      }
      div[data-testid="stTextArea"] label,
      div[data-testid="stTextInput"] label {
        color: var(--ink) !important;
        font-weight: 700 !important;
      }
      div[data-testid="stTextArea"] textarea {
        background: #ffffff !important;
        color: var(--ink) !important;
        border: 1px solid var(--line) !important;
        border-radius: 8px !important;
        box-shadow: inset 0 1px 2px rgba(15, 23, 42, .04) !important;
        line-height: 1.75 !important;
      }
      div[data-testid="stTextArea"] textarea:focus {
        border-color: var(--brand) !important;
        box-shadow: 0 0 0 3px rgba(15, 118, 110, .16) !important;
      }
      div[data-testid="stButton"] button {
        background: #ffffff !important;
        color: var(--ink) !important;
        border: 1px solid #bdcad8 !important;
        border-radius: 8px !important;
        font-weight: 800 !important;
        min-height: 2.75rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, .06) !important;
      }
      div[data-testid="stButton"] button:hover {
        border-color: var(--brand) !important;
        color: var(--brand) !important;
        background: #f8fffd !important;
      }
      button[data-baseweb="tab"] {
        color: var(--muted) !important;
        font-weight: 800 !important;
      }
      button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--brand) !important;
      }
      div[data-testid="stMarkdownContainer"] p,
      div[data-testid="stMarkdownContainer"] li {
        color: var(--ink);
      }
      .metric-strip {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: .75rem;
        margin: 1rem 0 1.15rem;
      }
      .metric-card {
        border: 1px solid var(--line);
        background: #ffffff;
        border-radius: 8px;
        padding: .78rem .9rem;
        box-shadow: 0 5px 16px rgba(15, 23, 42, .045);
      }
      .metric-card small {
        color: var(--muted) !important;
        font-weight: 700;
      }
      .metric-card strong {
        color: var(--ink) !important;
        display: block;
        font-size: 1.35rem;
      }
      .text-panel {
        border: 1px solid var(--line);
        background: #ffffff;
        border-radius: 8px;
        padding: .85rem;
        min-height: 112px;
        line-height: 1.9;
        color: var(--ink) !important;
        word-break: break-word;
        box-shadow: 0 5px 16px rgba(15, 23, 42, .04);
      }
      .tag-token {
        display: inline-flex;
        align-items: center;
        gap: .3rem;
        margin: .18rem .22rem .18rem 0;
        padding: .18rem .48rem;
        border-radius: 7px;
        border: 1px solid var(--tag-color);
        background: color-mix(in srgb, var(--tag-color) 14%, white);
      }
      .tag-token small {
        color: var(--tag-color) !important;
        font-weight: 700;
      }
      .legend-chip {
        display: inline-block;
        margin: .16rem .32rem .16rem 0;
        padding: .16rem .5rem;
        border-radius: 999px;
        color: white;
        font-size: .78rem;
      }
      .bar-list {
        display: grid;
        gap: .62rem;
        margin-top: .35rem;
      }
      .bar-row {
        display: grid;
        grid-template-columns: 5.5rem 1fr 2.5rem;
        gap: .65rem;
        align-items: center;
      }
      .bar-label {
        color: var(--ink);
        font-weight: 700;
        overflow-wrap: anywhere;
      }
      .bar-track {
        height: 1.35rem;
        border-radius: 999px;
        background: #e8eef6;
        overflow: hidden;
      }
      .bar-fill {
        height: 100%;
        border-radius: inherit;
        background: linear-gradient(90deg, var(--brand), var(--accent));
      }
      .bar-value {
        color: var(--muted) !important;
        text-align: right;
        font-variant-numeric: tabular-nums;
      }
      .simple-table {
        width: 100%;
        border-collapse: collapse;
        background: rgba(255,255,255,.88);
        border: 1px solid var(--line);
        border-radius: 8px;
        overflow: hidden;
        display: table;
      }
      .simple-table th,
      .simple-table td {
        border-bottom: 1px solid var(--line);
        padding: .58rem .65rem;
        text-align: left;
        vertical-align: top;
      }
      .simple-table th {
        color: var(--muted) !important;
        background: #f8fafc;
        font-size: .86rem;
      }
      .simple-table td {
        color: var(--ink) !important;
      }
      .simple-table tr:last-child td {
        border-bottom: 0;
      }
      @media (max-width: 760px) {
        .metric-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .app-title { font-size: 1.7rem; }
        .hero-panel { padding: 1rem; }
        .bar-row { grid-template-columns: 4.5rem 1fr 2rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_metrics(original: str, normalized: str, tokens: list[str], pos_items: list[dict[str, str]]) -> None:
    unique_pos = len({item["group"] for item in pos_items})
    st.markdown(
        f"""
        <div class="metric-strip">
          <div class="metric-card"><small>原文字符数</small><strong>{len(original)}</strong></div>
          <div class="metric-card"><small>规范化字符数</small><strong>{len(normalized)}</strong></div>
          <div class="metric-card"><small>精确模式词数</small><strong>{len(tokens)}</strong></div>
          <div class="metric-card"><small>词性类别数</small><strong>{unique_pos}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pos_html(pos_items: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for item in pos_items:
        group = item["group"]
        color = POS_GROUPS[group]["color"]
        parts.append(
            f'<span class="tag-token" style="--tag-color:{color}">'
            f'{html.escape(item["word"])} <small>{html.escape(item["flag"])}</small>'
            f"</span>"
        )
    return "".join(parts)


def render_table(rows: list[dict[str, object]]) -> None:
    if not rows:
        st.info("暂无数据。")
        return
    headers = list(rows[0].keys())
    header_html = "".join(f"<th>{html.escape(str(header))}</th>" for header in headers)
    body_html = ""
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(row.get(header, '')))}</td>" for header in headers)
        body_html += f"<tr>{cells}</tr>"
    st.markdown(
        f'<table class="simple-table"><thead><tr>{header_html}</tr></thead><tbody>{body_html}</tbody></table>',
        unsafe_allow_html=True,
    )


def render_bar_chart(freq_rows: list[dict[str, int | str]]) -> None:
    if not freq_rows:
        st.info("没有可统计的词频。")
        return
    max_count = max(int(row["频次"]) for row in freq_rows)
    bars = []
    for row in freq_rows:
        word = html.escape(str(row["词语"]))
        count = int(row["频次"])
        width = max(8, round(count / max_count * 100))
        bars.append(
            f"""
            <div class="bar-row">
              <div class="bar-label">{word}</div>
              <div class="bar-track"><div class="bar-fill" style="width:{width}%"></div></div>
              <div class="bar-value">{count}</div>
            </div>
            """
        )
    st.markdown(
        f'<div class="text-panel"><div class="bar-list">{"".join(bars)}</div></div>',
        unsafe_allow_html=True,
    )


def render_compare_chart(rows: list[dict[str, object]]) -> None:
    chart_rows: list[dict[str, object]] = []
    for row in rows:
        chart_rows.append({"算法": row["算法"], "指标": "词数", "数量": row["词数"]})
        chart_rows.append({"算法": row["算法"], "指标": "单字词数量", "数量": row["单字词数量"]})

    max_count = max(int(row["数量"]) for row in chart_rows) if chart_rows else 1
    bars = []
    for row in chart_rows:
        label = html.escape(f"{row['算法']} - {row['指标']}")
        count = int(row["数量"])
        width = max(5, round(count / max_count * 100))
        bars.append(
            f"""
            <div class="bar-row">
              <div class="bar-label">{label}</div>
              <div class="bar-track"><div class="bar-fill" style="width:{width}%"></div></div>
              <div class="bar-value">{count}</div>
            </div>
            """
        )
    st.markdown(
        f'<div class="text-panel"><div class="bar-list">{"".join(bars)}</div></div>',
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <section class="hero-panel">
      <div class="hero-kicker">A1 NLP Interactive Lab</div>
      <h1 class="app-title">多面手中文词法分析 Web 应用</h1>
      <p class="app-subtitle">把文本规范化、中文分词、词频统计与词性标注串联起来，直观看见计算机如何拆解中文。</p>
    </section>
    """,
    unsafe_allow_html=True,
)

if "input_text" not in st.session_state:
    st.session_state.input_text = SAMPLE_TEXT

button_col1, button_col2, button_col3 = st.columns([1, 1, 4])
with button_col1:
    if st.button("课堂示例", use_container_width=True):
        st.session_state.input_text = SAMPLE_TEXT
with button_col2:
    if st.button("歧义示例", use_container_width=True):
        st.session_state.input_text = AMBIGUOUS_TEXT

text = st.text_area(
    "输入中文长文本",
    key="input_text",
    height=155,
    placeholder="请输入一段中文文本，例如：南京市长江大桥欢迎游客。",
)

norm = normalize_text(text)
segments = segment_with_algorithms(norm.final)
accurate_tokens = segments["jieba 精确模式"]
pos_items = pos_tag(norm.final)

render_metrics(norm.original, norm.final, accurate_tokens, pos_items)

tab1, tab2, tab3, tab4 = st.tabs(["文本规范化", "分词与词频", "算法对比", "词性标注"])

with tab1:
    left, right = st.columns(2)
    with left:
        st.subheader("原始输入")
        st.markdown(f'<div class="text-panel">{html.escape(norm.original)}</div>', unsafe_allow_html=True)
        st.subheader("全角转半角 / Unicode 规范化")
        st.markdown(f'<div class="text-panel">{html.escape(norm.width_normalized)}</div>', unsafe_allow_html=True)
    with right:
        st.subheader("简繁转换")
        st.markdown(f'<div class="text-panel">{html.escape(norm.simplified)}</div>', unsafe_allow_html=True)
        st.subheader("清洗特殊符号后的结果")
        st.markdown(f'<div class="text-panel">{html.escape(norm.final)}</div>', unsafe_allow_html=True)

with tab2:
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("jieba 精确模式分词")
        st.markdown(
            f'<div class="text-panel">{" ".join(html.escape(token) for token in accurate_tokens)}</div>',
            unsafe_allow_html=True,
        )
        render_table(count_words(accurate_tokens, top_n=12))
    with right:
        st.subheader("高频词 Top 5")
        render_bar_chart(count_words(accurate_tokens, top_n=5))

with tab3:
    st.subheader("多种分词算法效果对比")
    compare_rows = [summarize_tokens(name, tokens) for name, tokens in segments.items()]
    render_table(compare_rows)
    render_compare_chart(compare_rows)

with tab4:
    st.subheader("词性标注高亮")
    st.markdown(f'<div class="text-panel">{render_pos_html(pos_items)}</div>', unsafe_allow_html=True)
    legend = "".join(
        f'<span class="legend-chip" style="background:{config["color"]}">{group}</span>'
        for group, config in POS_GROUPS.items()
    )
    st.markdown(legend, unsafe_allow_html=True)
    render_table(pos_items)
