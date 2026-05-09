from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Iterable

import nltk
import pandas as pd
import spacy
import streamlit as st
from nltk import CFG, ChartParser, Tree
from spacy import displacy


# 默认句子来自课堂讨论的经典介词短语附着歧义。
DEFAULT_SENTENCE = "The boy saw the man with the telescope."
FRUIT_SENTENCE = "Fruit flies like a banana."
CHINESE_SENTENCE = "咬死了猎人的狗"

# 课堂要求关注的依存关系。spaCy v3 常用 obj 表示直接宾语，因此一起抽取。
TARGET_DEPS = {"nsubj", "dobj", "obj", "pobj", "ROOT"}
DEP_LABEL_CN = {
    "nsubj": "主语",
    "dobj": "直接宾语",
    "obj": "宾语",
    "pobj": "介词宾语",
    "ROOT": "根节点",
}


st.set_page_config(
    page_title="A2 句法双引擎透视仪",
    page_icon="🔭",
    layout="wide",
)


st.markdown(
    """
    <style>
      :root {
        --ink: #172033;
        --muted: #607087;
        --line: #d8e1ed;
        --paper: #f7f9fc;
        --panel: #ffffff;
        --teal: #0f766e;
        --amber: #b45309;
      }
      html, body, .stApp, [data-testid="stAppViewContainer"] {
        color: var(--ink) !important;
        background:
          linear-gradient(125deg, rgba(15, 118, 110, .10), transparent 36%),
          linear-gradient(245deg, rgba(180, 83, 9, .10), transparent 34%),
          var(--paper) !important;
      }
      .main .block-container {
        max-width: 1180px;
        padding-top: 1.35rem;
        padding-bottom: 2rem;
      }
      .hero-shell {
        border: 1px solid rgba(15, 118, 110, .18);
        border-left: 6px solid var(--teal);
        background: rgba(255, 255, 255, .92);
        border-radius: 8px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 12px 30px rgba(23, 32, 51, .08);
      }
      .app-title {
        color: var(--ink) !important;
        font-size: 2.05rem;
        line-height: 1.15;
        font-weight: 850;
        letter-spacing: 0;
        margin: 0 0 .35rem;
      }
      .app-subtitle {
        color: var(--muted) !important;
        font-size: 1rem;
        margin: 0;
      }
      label, p, .stMarkdown, [data-testid="stMarkdownContainer"] {
        color: var(--ink) !important;
      }
      [data-testid="stMarkdownContainer"] p {
        color: var(--ink) !important;
      }
      .stCaptionContainer, [data-testid="stCaptionContainer"], small {
        color: var(--muted) !important;
      }
      .stButton > button {
        color: var(--ink) !important;
        background: #ffffff !important;
        border: 1px solid #bccbdb !important;
        border-radius: 8px !important;
        min-height: 3rem;
        font-weight: 750 !important;
        box-shadow: 0 4px 12px rgba(23, 32, 51, .06);
      }
      .stButton > button:hover {
        color: #0f766e !important;
        border-color: #0f766e !important;
        background: #f3fbf9 !important;
      }
      .stTextInput input {
        color: var(--ink) !important;
        background: #ffffff !important;
        border: 1px solid #bccbdb !important;
        border-radius: 8px !important;
      }
      div[data-baseweb="select"] > div {
        color: var(--ink) !important;
        background: #ffffff !important;
        border-color: #bccbdb !important;
        border-radius: 8px !important;
      }
      div[data-baseweb="select"] span, div[data-baseweb="select"] svg {
        color: var(--ink) !important;
        fill: var(--ink) !important;
      }
      .insight-strip {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: .75rem;
        margin: .7rem 0 1.1rem;
      }
      .insight-card {
        border: 1px solid var(--line);
        background: #ffffff;
        border-radius: 8px;
        padding: .78rem .9rem;
      }
      .insight-card small {
        display: block;
        color: var(--muted);
        margin-bottom: .2rem;
      }
      .insight-card strong {
        color: var(--ink);
        font-size: 1.08rem;
      }
      .tree-wrap {
        border: 1px solid var(--line);
        background: white;
        border-radius: 8px;
        padding: .6rem;
        overflow: auto;
        max-height: 430px;
      }
      .parse-caption {
        color: var(--muted);
        font-size: .92rem;
        margin: .15rem 0 .5rem;
      }
      .token-chip {
        display: inline-flex;
        gap: .25rem;
        align-items: center;
        margin: .16rem .2rem .16rem 0;
        padding: .2rem .48rem;
        border-radius: 7px;
        border: 1px solid #c8d6e8;
        background: #fff;
        color: var(--ink);
      }
      .token-chip small {
        color: var(--teal);
        font-weight: 750;
      }
      @media (max-width: 760px) {
        .insight-strip { grid-template-columns: 1fr; }
        .app-title { font-size: 1.62rem; }
        .hero-shell { padding: .95rem 1rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@dataclass
class ParseView:
    """保存一棵成分树及其课堂解释。"""

    title: str
    note: str
    tree: Tree


@st.cache_resource(show_spinner="正在加载 spaCy 模型...")
def load_spacy_model(model_name: str):
    """加载 spaCy 模型，并在缺失时给出可见兜底。

    Streamlit Cloud 运行时下载模型可能会长时间卡住，所以英文模型放在
    requirements.txt 里预安装；这里不再静默下载，避免页面只显示半截。
    """

    try:
        return spacy.load(model_name), None
    except OSError:
        lang_code = "zh" if model_name.startswith("zh") else "en"
        fallback = spacy.blank(lang_code)
        fallback.add_pipe("sentencizer")
        message = (
            f"没有加载到 `{model_name}`。页面已切换到基础分词兜底模式，"
            "依存弧和词性可能不完整；请在 requirements.txt 中预安装对应 spaCy 模型。"
        )
        return fallback, message


def normalize_words(text: str) -> list[str]:
    """把英文句子转成 CFG 能处理的小写词序列，去掉句尾标点。"""

    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())


def quote_terminal(word: str) -> str:
    """安全地生成 NLTK CFG 终结符。"""

    return "'" + word.replace("\\", "\\\\").replace("'", "\\'") + "'"


def build_cfg(words: Iterable[str]) -> CFG:
    """构造一个小型课堂 CFG。

    固定规则覆盖两组课堂歧义句；动态词汇规则让其它简单英文句也能退化解析。
    """

    grammar_lines = [
        "S -> NP VP",
        "NP -> Det N",
        "NP -> Det Adj N",
        "NP -> N",
        "NP -> Adj N",
        "NP -> N N",
        "NP -> NP PP",
        "VP -> V",
        "VP -> V NP",
        "VP -> V PP",
        "VP -> V NP PP",
        "PP -> P NP",
        "Det -> 'the' | 'a' | 'an'",
        "N -> 'boy' | 'man' | 'telescope' | 'banana' | 'fruit' | 'flies'",
        "V -> 'saw' | 'flies' | 'like' | 'likes'",
        "P -> 'with' | 'like'",
        "Adj -> 'fruit'",
    ]

    # 为用户输入的未知词补充若干词类候选，保证页面不会轻易空白。
    known = {"the", "a", "an", "boy", "man", "telescope", "banana", "fruit", "flies", "saw", "like", "likes", "with"}
    for word in sorted(set(words) - known):
        token = quote_terminal(word)
        grammar_lines.extend(
            [
                f"N -> {token}",
                f"V -> {token}",
                f"Adj -> {token}",
            ]
        )
    return CFG.fromstring("\n".join(grammar_lines))


def parse_constituency(text: str) -> list[ParseView]:
    """用 NLTK ChartParser 生成候选成分树。"""

    words = normalize_words(text)
    if not words:
        return []

    parser = ChartParser(build_cfg(words))
    trees = list(parser.parse(words))
    views: list[ParseView] = []

    for tree in trees[:6]:
        tree_text = " ".join(str(tree).split())
        if "with" in words and "(NP (NP (Det the) (N man)) (PP" in tree_text:
            title = "候选解释：NP 附着"
            note = "with the telescope 被合并进 the man：更像“拿着望远镜的男人”。"
        elif "with" in words and "(VP (V saw) (NP (Det the) (N man)) (PP" in tree_text:
            title = "候选解释：VP 附着"
            note = "with the telescope 修饰 saw：更像“用望远镜看”。"
        elif words[:2] == ["fruit", "flies"] and "(NP (N fruit)) (VP (V flies)" in tree_text:
            title = "候选解释：fruit 作名词，flies 作动词"
            note = "句子被读成“水果像香蕉一样飞”。这是被 garden path 诱导的读法。"
        elif words[:2] == ["fruit", "flies"] and "(NP (Adj fruit) (N flies))" in tree_text:
            title = "候选解释：fruit flies 作名词短语"
            note = "Fruit flies 被读成果蝇，like 是动词：更符合常识。"
        else:
            title = "候选成分结构"
            note = "由课堂 CFG 规则生成的一个可能短语嵌套。"
        views.append(ParseView(title=title, note=note, tree=tree))
    return views


def tree_depth(tree: Tree | str) -> int:
    """计算树高，用于决定 SVG 画布高度。"""

    if isinstance(tree, str):
        return 1
    return 1 + max((tree_depth(child) for child in tree), default=0)


def tree_leaves(tree: Tree | str) -> list[str]:
    """返回树的叶子节点。"""

    if isinstance(tree, str):
        return [tree]
    leaves: list[str] = []
    for child in tree:
        leaves.extend(tree_leaves(child))
    return leaves


def render_tree_svg(tree: Tree) -> str:
    """把 NLTK Tree 画成轻量 SVG，避免依赖 Graphviz。"""

    leaves = tree_leaves(tree)
    width = max(760, len(leaves) * 128)
    level_gap = 86
    height = max(250, tree_depth(tree) * level_gap + 40)
    leaf_gap = width / (len(leaves) + 1)
    leaf_index = 0
    node_id = 0
    # 用字典按节点 id 存放坐标；递归绘制时内部节点会先分配 id、后计算坐标。
    nodes: dict[int, dict[str, float | str | bool]] = {}
    edges: list[tuple[int, int]] = []

    def visit(node: Tree | str, depth: int) -> int:
        nonlocal leaf_index, node_id
        current = node_id
        node_id += 1

        if isinstance(node, str):
            leaf_index += 1
            x = leaf_gap * leaf_index
            label = node
            is_leaf = True
        else:
            child_ids = [visit(child, depth + 1) for child in node]
            for child_id in child_ids:
                edges.append((current, child_id))
            x = sum(float(nodes[child_id]["x"]) for child_id in child_ids) / len(child_ids)
            label = node.label()
            is_leaf = False

        nodes[current] = {
            "x": x,
            "y": 24 + depth * level_gap,
            "label": label,
            "leaf": is_leaf,
        }
        return current

    visit(tree, 0)

    edge_svg = []
    for parent_id, child_id in edges:
        parent = nodes[parent_id]
        child = nodes[child_id]
        edge_svg.append(
            f'<line x1="{parent["x"]:.1f}" y1="{float(parent["y"]) + 16:.1f}" '
            f'x2="{child["x"]:.1f}" y2="{float(child["y"]) - 18:.1f}" '
            'stroke="#9fb0c6" stroke-width="1.5" />'
        )

    node_svg = []
    for node in nodes.values():
        label = html.escape(str(node["label"]))
        x = float(node["x"])
        y = float(node["y"])
        if node["leaf"]:
            node_svg.append(
                f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="middle" '
                'font-family="Inter, Arial, sans-serif" font-size="15" fill="#172033">'
                f"{label}</text>"
            )
        else:
            node_svg.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="19" fill="#0f766e" />'
                f'<text x="{x:.1f}" y="{y + 5:.1f}" text-anchor="middle" '
                'font-family="Inter, Arial, sans-serif" font-size="13" font-weight="750" fill="white">'
                f"{label}</text>"
            )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img">'
        '<rect width="100%" height="100%" fill="white" />'
        + "".join(edge_svg)
        + "".join(node_svg)
        + "</svg>"
    )


def dependency_svg(doc) -> str:
    """使用 displaCy 生成依存弧 SVG。"""

    return displacy.render(
        doc,
        style="dep",
        jupyter=False,
        options={
            "compact": False,
            "bg": "#ffffff",
            "color": "#172033",
            "font": "Inter, Arial, sans-serif",
            "arrow_stroke": 2,
            "distance": 108,
        },
    )


def dependency_decision(doc) -> tuple[str, str]:
    """自动概括 telescope / flies 的关键依存决定。"""

    token_by_lower = {token.text.lower(): token for token in doc}
    if "telescope" in token_by_lower:
        token = token_by_lower["telescope"]
        with_token = token_by_lower.get("with")
        if with_token is not None:
            return (
                f"with -> {with_token.head.text}; telescope -> {token.head.text}",
                "with 的支配词决定 PP 附着位置：连向 man 是“拿着望远镜的男人”，连向 saw 是“用望远镜看”。",
            )
        return f"telescope -> {token.head.text}", "模型直接把 telescope 连到了它认为的中心词。"

    if "flies" in token_by_lower:
        token = token_by_lower["flies"]
        return f"flies: {token.pos_} / {token.dep_}", "如果 POS 是 NOUN/PROPN，它更像“果蝇”；如果是 VERB，它更像“飞”。"

    return "等待侦探线索", "输入课堂歧义句后，这里会自动显示关键依存判断。"


def render_token_chips(doc) -> None:
    """用小标签展示词性，辅助观察 fruit flies 有没有被骗过。"""

    chips = []
    for token in doc:
        if token.is_space:
            continue
        chips.append(
            '<span class="token-chip">'
            f"{html.escape(token.text)} <small>{html.escape(token.pos_)}</small>"
            "</span>"
        )
    st.markdown("".join(chips), unsafe_allow_html=True)


def extract_core_arguments(doc) -> pd.DataFrame:
    """抽取核心论元和根节点，展示词、依存关系、支配词等信息。"""

    rows: list[dict[str, str | int]] = []
    for token in doc:
        if token.dep_ in TARGET_DEPS:
            rows.append(
                {
                    "序号": token.i + 1,
                    "词": token.text,
                    "词性": token.pos_,
                    "依存关系": token.dep_,
                    "中文说明": DEP_LABEL_CN.get(token.dep_, "核心关系"),
                    "支配词 Head": token.head.text if token.head != token else "自身",
                    "子节点": ", ".join(child.text for child in token.children) or "-",
                }
            )
    return pd.DataFrame(rows)


st.markdown(
    """
    <section class="hero-shell">
      <h1 class="app-title">A2 句法双引擎透视仪与歧义侦探</h1>
      <p class="app-subtitle">同一句话同时观察依存弧、成分树和核心论元，拆开“谁修饰谁”的艰难决定。</p>
    </section>
    """,
    unsafe_allow_html=True,
)

example_col1, example_col2, example_col3, spacer = st.columns([1.25, 1.1, 1.25, 4])
with example_col1:
    if st.button("望远镜歧义", use_container_width=True):
        st.session_state["sentence"] = DEFAULT_SENTENCE
with example_col2:
    if st.button("果蝇香蕉", use_container_width=True):
        st.session_state["sentence"] = FRUIT_SENTENCE
with example_col3:
    if st.button("中文挑战句", use_container_width=True):
        st.session_state["sentence"] = CHINESE_SENTENCE

if "sentence" not in st.session_state:
    st.session_state["sentence"] = DEFAULT_SENTENCE

sentence = st.text_input(
    "输入待分析句子",
    key="sentence",
    placeholder="例如：The boy saw the man with the telescope.",
)

model_col, note_col = st.columns([1, 3])
with model_col:
    language = st.selectbox(
        "spaCy 模型",
        ["英语 en_core_web_sm", "中文 zh_core_web_sm"],
        index=0,
    )

model_name = "zh_core_web_sm" if language.startswith("中文") else "en_core_web_sm"
nlp, model_warning = load_spacy_model(model_name)
doc = nlp(sentence)
decision, decision_note = dependency_decision(doc)
has_parser = bool(nlp.has_pipe("parser"))

with note_col:
    st.markdown(
        f"""
        <div class="insight-strip">
          <div class="insight-card"><small>当前模型</small><strong>{html.escape(model_name)}</strong></div>
          <div class="insight-card"><small>词数</small><strong>{len([t for t in doc if not t.is_space])}</strong></div>
          <div class="insight-card"><small>关键判断</small><strong>{html.escape(decision)}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(decision_note)

if model_warning:
    st.warning(model_warning)

st.subheader("词性速览")
render_token_chips(doc)

dep_tab, con_tab = st.tabs(["依存关系", "成分结构"])

with dep_tab:
    st.markdown("依存句法关注词与词之间的支配、修饰关系。箭头指向能帮助判断介词短语附着在哪里。")
    if has_parser:
        dep_html = dependency_svg(doc)
        st.html(f'<div class="tree-wrap">{dep_html}</div>')
    else:
        st.info("当前模型没有依存句法分析器，只能展示基础分词结果。英文部署请确认 requirements.txt 里包含 en_core_web_sm 模型 wheel。")

with con_tab:
    st.markdown("成分句法关注短语如何一层层嵌套。课堂 CFG 会尽量展示多个候选结构。")
    if model_name != "en_core_web_sm":
        st.info("当前选择的是中文 spaCy 模型；这里的课堂 CFG 主要覆盖英文示例，中文句子可重点观察依存图。")

    parse_views = parse_constituency(sentence)
    if not parse_views:
        st.warning("这句话超出了当前课堂 CFG 的覆盖范围。可以先试试两个按钮里的经典歧义句。")
    else:
        parse_tabs = st.tabs([f"候选 {i}" for i in range(1, len(parse_views) + 1)])
        for tab, view in zip(parse_tabs, parse_views):
            with tab:
                st.markdown(f"**{view.title}**")
                st.markdown(f'<div class="parse-caption">{html.escape(view.note)}</div>', unsafe_allow_html=True)
                st.html(f'<div class="tree-wrap">{render_tree_svg(view.tree)}</div>')
                with st.expander("查看括号化树文本"):
                    st.code(view.tree.pformat(margin=90), language="text")

st.divider()
st.subheader("核心论元提取器")
st.markdown("自动抽取依存分析中的 `nsubj`、`dobj`、`obj`、`pobj` 和 `ROOT`，用于观察主语、宾语、介词宾语与根节点。")
core_df = extract_core_arguments(doc)
if core_df.empty:
    st.info("当前句子没有抽取到目标依存关系。")
else:
    st.dataframe(core_df, use_container_width=True, hide_index=True)

with st.expander("Vibe 证明：本项目使用的关键 Prompt 记录"):
    st.markdown(
        """
        1. 请用 Streamlit 写一个 Web 应用，输入框默认句子为 `The boy saw the man with the telescope.`。
        2. 用 spaCy 和 displaCy 生成依存句法 SVG，并直接展示在页面中。
        3. benepar 环境可能卡住，请改用 NLTK CFG 手写课堂规则，展示成分树和介词短语附着歧义。
        4. UI 改成 `st.tabs`：一个标签展示依存关系，一个标签展示成分结构。
        5. 在底部增加“核心论元提取器”，抽取 `nsubj`、`dobj`、`pobj`、`ROOT` 等依存关系并用表格展示。
        """
    )
