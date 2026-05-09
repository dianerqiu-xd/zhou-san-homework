from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from discourse_core import (
    SAMPLE_FILES,
    cluster_table_rows,
    fastcoref_clusters,
    fetch_neural_edu_sample,
    find_explicit_connectives,
    load_spacy_pipeline,
    reconstruct_plain_text,
    render_coref_html,
    render_pdtb_html,
    render_segment_card,
    rule_based_edu_segment,
)


st.set_page_config(page_title="A5 篇章分析综合平台", page_icon="NLP", layout="wide")

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.3rem; padding-bottom: 2.3rem; }
      .soft-note { color:#475569; font-size:0.94rem; line-height:1.6; }
      .mini-title { font-weight:700; color:#0f172a; margin:0.3rem 0 0.35rem; }
      .edu-card {
        border:1px solid #dbe3ef;
        border-left:4px solid #2563eb;
        border-radius:8px;
        padding:0.68rem 0.75rem;
        margin:0.48rem 0;
        background:#ffffff;
        box-shadow:0 1px 2px rgba(15,23,42,0.05);
      }
      .edu-text { font-size:0.95rem; line-height:1.45; color:#0f172a; }
      .edu-note { margin-top:0.35rem; color:#64748b; font-size:0.78rem; }
      mark.boundary {
        background:#facc15;
        color:#111827;
        border-radius:4px;
        padding:0.05rem 0.18rem;
        font-weight:700;
      }
      .pdtb-text, .coref-text {
        border:1px solid #dbe3ef;
        border-radius:8px;
        padding:1rem;
        background:#ffffff;
        color:#111827;
        line-height:1.85;
        font-size:1rem;
      }
      .conn {
        border-radius:6px;
        padding:0.14rem 0.35rem;
        font-weight:800;
        color:#111827;
      }
      .conn-temporal { background:#bfdbfe; }
      .conn-contingency { background:#fecaca; }
      .conn-comparison { background:#ddd6fe; }
      .conn-expansion { background:#bbf7d0; }
      .mention {
        border-radius:6px;
        padding:0.1rem 0.28rem;
        box-decoration-break:clone;
        -webkit-box-decoration-break:clone;
        color:#111827;
        font-weight:650;
      }
      .arg-box {
        border-radius:8px;
        padding:0.85rem;
        min-height:5rem;
        border:1px solid #e2e8f0;
      }
      .arg1 { background:#eff6ff; }
      .arg2 { background:#fff7ed; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def cached_spacy():
    return load_spacy_pipeline()


@st.cache_data(show_spinner=False)
def cached_neural_sample(url: str):
    return fetch_neural_edu_sample(url)


@st.cache_data(show_spinner=False)
def cached_coref(text: str):
    return fastcoref_clusters(text)


st.title("A5 篇章分析综合平台")
st.markdown(
    '<div class="soft-note">面向 Week 6 篇章分析实验：把 EDU 切分、PDTB 显式关系抽取和指代消解放进一个可交互的 Streamlit 页面，用规则基线和真实数据/神经模型结果并排观察。</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("实验信息")
    st.write("Week 6 随堂 Vibe 实验")
    st.write("模块：EDU 切分 / PDTB 显式关系 / 指代消解")
    st.write("工具：Python、Streamlit、spaCy、requests、fastcoref")
    st.write("LLM：Codex GPT-5")
    st.divider()
    nlp, spacy_status = cached_spacy()
    st.caption(spacy_status)
    st.caption("首次使用 fastcoref 时可能需要下载模型；若不可用，页面会自动切换到规则演示。")


tab_edu, tab_pdtb, tab_coref, tab_report = st.tabs(
    ["1. EDU 切分对比", "2. PDTB 显式关系", "3. 指代消解可视化", "4. 实验观察"]
)

with tab_edu:
    st.subheader("模块 1：话语分割 EDU 切分")
    sample_name = st.selectbox("NeuralEDUSeg RST 样本文件", list(SAMPLE_FILES.keys()))
    max_sentences = st.slider("读取前 N 个句子用于展示", min_value=1, max_value=5, value=3)
    edus, sample_status = cached_neural_sample(SAMPLE_FILES[sample_name])
    plain_text = reconstruct_plain_text(edus, max_sentences=max_sentences)
    truth_edus = [edu for edu in edus if edu.text in plain_text or edu.sent_idx < max_sentences]

    st.caption(sample_status)
    with st.expander("查看重建后的纯文本", expanded=False):
        st.write(plain_text)

    baseline_segments = rule_based_edu_segment(plain_text, nlp)
    metric_left, metric_mid, metric_right = st.columns(3)
    metric_left.metric("规则基线 EDU 数", len(baseline_segments))
    metric_mid.metric("真实标注 EDU 数", len(truth_edus))
    metric_right.metric("数据来源", sample_name.replace(".out.preprocessed", ""))

    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown('<div class="mini-title">规则基线切分结果</div>', unsafe_allow_html=True)
        for idx, segment in enumerate(baseline_segments, start=1):
            st.markdown(
                render_segment_card(
                    segment.text,
                    segment.boundary_token,
                    f"EDU {idx} · {segment.reason} · {segment.token_count} tokens",
                ),
                unsafe_allow_html=True,
            )
    with right_col:
        st.markdown('<div class="mini-title">NeuralEDUSeg 数据集真实标注</div>', unsafe_allow_html=True)
        for idx, edu in enumerate(truth_edus, start=1):
            boundary = edu.words[-1] if edu.words else ""
            st.markdown(
                render_segment_card(
                    edu.text,
                    boundary,
                    f"EDU {idx} · sent_idx={edu.sent_idx} · 数据集中每一行就是一个 EDU",
                ),
                unsafe_allow_html=True,
            )

    st.info(
        "观察：规则通常容易在逗号或连接词处过度切分；真实标注会保留一些短语级 EDU，体现了 EDU 并不等同于完整句子。"
    )

with tab_pdtb:
    st.subheader("模块 2：浅层篇章分析与显式关系提取")
    default_sentence = (
        "Third-quarter sales in Europe were exceptionally strong, boosted by promotional "
        "programs and new products - although weaker foreign currencies reduced the company's earnings."
    )
    pdtb_text = st.text_area("输入英文句子", value=default_sentence, height=110)
    matches = find_explicit_connectives(pdtb_text)

    st.markdown(render_pdtb_html(pdtb_text, matches), unsafe_allow_html=True)
    if not matches:
        st.warning("暂未匹配到词表中的显式连接词。")
    else:
        selected_labels = [
            f"{idx + 1}. {match.connective} [{match.sense}]" for idx, match in enumerate(matches)
        ]
        selected_idx = st.selectbox("选择一个连接词查看 Arg1 / Arg2", range(len(matches)), format_func=lambda i: selected_labels[i])
        match = matches[selected_idx]
        st.caption(match.note)
        arg_col_1, arg_col_2 = st.columns(2)
        with arg_col_1:
            st.markdown(
                '<div class="arg-box arg1"><b>Arg1 前置论据</b><br><br>'
                + html.escape(match.arg1)
                + "</div>",
                unsafe_allow_html=True,
            )
        with arg_col_2:
            st.markdown(
                '<div class="arg-box arg2"><b>Arg2 后置论据</b><br><br>'
                + html.escape(match.arg2)
                + "</div>",
                unsafe_allow_html=True,
            )

        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Connective": item.connective,
                        "PDTB 顶级分类": item.sense,
                        "Arg1": item.arg1,
                        "Arg2": item.arg2,
                        "说明": item.note,
                    }
                    for item in matches
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    with st.expander('测试 "since" 的消歧样例'):
        st.markdown(
            """
            - Temporal: `Since 2019, the company has expanded into Europe.`
            - Contingency: `Since the weather was terrible, the match was canceled.`
            """
        )

with tab_coref:
    st.subheader("模块 3：指代消解 Coreference Resolution 可视化")
    default_coref = (
        "Barack Obama was born in Hawaii. He served as the 44th president of the United States. "
        "Obama met Michelle Obama in Chicago, and she later became First Lady. "
        "The couple said they valued public service because it shaped their lives."
    )
    coref_text = st.text_area("输入包含代词和实体的英文段落", value=default_coref, height=150)
    run_coref = st.button("运行指代消解", type="primary", width="stretch")

    if run_coref:
        with st.spinner("正在识别 Mention 并聚类为 Entity..."):
            clusters, coref_status = cached_coref(coref_text)
        st.caption(coref_status)
        if clusters:
            st.markdown(render_coref_html(coref_text, clusters), unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(cluster_table_rows(clusters)), width="stretch", hide_index=True)
        else:
            st.warning("没有识别到包含两个以上 Mention 的指代簇。")
    else:
        st.info("点击按钮后将优先调用 fastcoref；如果本机暂不可用，将使用规则降级版展示同色实体簇。")

with tab_report:
    st.subheader("实验观察记录")
    st.markdown(
        """
        **EDU 切分观察：** NeuralEDUSeg 的 RST 预处理数据以 JSONL 存储，每一行对应一个真实 EDU，并保留 `words / postags / sent_idx`。规则基线主要依赖标点、从属连接词和依存关系，因此会把“句法可见边界”当成 EDU 边界；真实标注更贴近篇章单位，能保留一些标题、插入语和非完整句结构。

        **PDTB 观察：** 显式连接词可以用词表快速抽取，例如 `although` 通常触发 Comparison。`since` 的消歧更难：它既可能表示 Temporal 的时间起点，也可能表示 Contingency 的原因。页面中用年份、日期词和原因从句启发式做了轻量区分，但仍不等价于完整语义消歧模型。

        **Coreference 观察：** fastcoref 类似课件中的端到端神经指代消解思路，会先发现 Mention，再把指向同一 Entity 的 Mention 聚成簇。高亮结果可以直观看到跨句回指，如 `Barack Obama / He / Obama`。如果模型不可用，规则降级只能展示概念，无法替代神经模型对上下文和候选 Mention 排序分数的建模。
        """
    )
