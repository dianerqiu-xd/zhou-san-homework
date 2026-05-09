from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from semantic_core import (
    compare_bert_contexts,
    extract_srl_frame,
    load_bert_components,
    load_spacy_pipeline,
    render_dependency_svg,
    run_lesk,
    srl_frame_to_dataframe,
)


st.set_page_config(page_title="A4 深层语义分析平台", page_icon="NLP", layout="wide")

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 2.2rem; }
      .soft-note {
        color: #475569;
        font-size: 0.94rem;
        line-height: 1.55;
      }
      .mini-title {
        color: #0f172a;
        font-size: 1rem;
        font-weight: 700;
        margin: 0.4rem 0 0.15rem;
      }
      .stDataFrame { border: 1px solid #e2e8f0; border-radius: 8px; }
      [data-testid="stMetricValue"] { font-size: 1.65rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def cached_bert():
    return load_bert_components("bert-base-uncased")


@st.cache_resource(show_spinner=False)
def cached_spacy():
    return load_spacy_pipeline("en_core_web_sm")


def show_lesk_result(sentence: str, target: str) -> None:
    result = run_lesk(sentence, target)
    st.dataframe(
        pd.DataFrame(
            [
                {"字段": "Target word", "结果": result.target_word},
                {"字段": "WordNet Synset", "结果": result.synset},
                {"字段": "Definition", "结果": result.definition},
                {"字段": "Lemmas", "结果": result.lemmas},
                {"字段": "Examples", "结果": result.examples},
                {"字段": "Status", "结果": result.status},
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )


st.title("A4 深层语义分析平台")
st.markdown(
    '<div class="soft-note">包含词义消歧 WSD 与语义角色标注 SRL 两个模块：一边观察 Lesk 与 BERT 的差异，一边用 spaCy 依存句法近似抽取“谁对谁在何时何地做了什么”。</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("实验信息")
    st.write("Week 5 随堂 Vibe 实验")
    st.write("工具：Python、Streamlit、NLTK、spaCy、Transformers")
    st.write("LLM：Codex GPT-5")
    st.divider()
    st.caption("提示：第一次点击 BERT 计算时会加载 bert-base-uncased，耗时取决于本地缓存和网络。")

tab_wsd, tab_srl, tab_report = st.tabs(["1. WSD 对比测试", "2. SRL 提取与可视化", "3. 实验观察"])

with tab_wsd:
    st.subheader("词义消歧：Lesk 释义匹配 vs BERT 上下文向量")
    col_input, col_result = st.columns([0.43, 0.57])

    with col_input:
        sentence_1 = st.text_area(
            "句子 1",
            value="I went to the bank to deposit my money.",
            height=90,
        )
        sentence_2 = st.text_area(
            "句子 2",
            value="I sat by the river bank.",
            height=90,
        )
        target_word = st.text_input("目标多义词", value="bank")
        run_bert = st.button("计算 BERT 词向量相似度", type="primary", use_container_width=True)

    with col_result:
        st.markdown('<div class="mini-title">传统方法：NLTK Lesk</div>', unsafe_allow_html=True)
        show_lesk_result(sentence_1, target_word)

    st.divider()
    if run_bert:
        try:
            with st.spinner("正在加载 BERT 并提取目标词上下文向量..."):
                tokenizer, model = cached_bert()
                emb_1, emb_2, similarity = compare_bert_contexts(
                    sentence_1,
                    sentence_2,
                    target_word,
                    tokenizer,
                    model,
                )

            metric_col, detail_col = st.columns([0.28, 0.72])
            with metric_col:
                st.metric("BERT 余弦相似度", f"{similarity:.4f}")
                st.caption("越接近 1 表示两个上下文中的目标词表示越相近。")
            with detail_col:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "句子": "句子 1",
                                "目标词 WordPiece": " ".join(emb_1.matched_tokens),
                                "Token indices": str(emb_1.token_indices),
                                "向量维度": len(emb_1.vector),
                            },
                            {
                                "句子": "句子 2",
                                "目标词 WordPiece": " ".join(emb_2.matched_tokens),
                                "Token indices": str(emb_2.token_indices),
                                "向量维度": len(emb_2.vector),
                            },
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            st.info("观察提示：同一个词形 bank 在金融机构和河岸语境中会得到不同的上下文向量，这正是动态上下文表示的核心。")
        except Exception as exc:
            st.error(f"BERT 模块暂时无法运行：{type(exc).__name__}: {exc}")
            st.caption("可检查 transformers/torch 是否安装，或本机是否已经缓存 bert-base-uncased。")
    else:
        st.info("点击上方按钮后，将用 bert-base-uncased 分别提取两个句子中目标词的上下文向量，并计算余弦相似度。")

with tab_srl:
    st.subheader("语义角色标注：依存句法启发式抽取")
    sentence = st.text_area(
        "输入英文句子",
        value="Apple is manufacturing new smartphones in China this year.",
        height=90,
    )
    try:
        nlp, model_status = cached_spacy()
        if "未能加载" in model_status:
            st.warning(model_status)
            st.caption("建议运行：python -m spacy download en_core_web_sm")
        else:
            st.caption(model_status)

        frame, doc = extract_srl_frame(sentence, nlp)
        role_col, note_col = st.columns([0.65, 0.35])
        with role_col:
            st.markdown('<div class="mini-title">谓词-论元结构</div>', unsafe_allow_html=True)
            st.dataframe(srl_frame_to_dataframe(frame), use_container_width=True, hide_index=True)
        with note_col:
            st.metric("Predicate", frame.predicate or "-")
            st.write(frame.method_note)
            st.caption("规则映射：nsubj → A0；dobj/obj → A1；地点和时间由实体、介词短语与时间修饰语综合判断。")

        st.markdown('<div class="mini-title">依存关系图 displaCy</div>', unsafe_allow_html=True)
        svg = render_dependency_svg(doc)
        if svg:
            components.html(svg, height=360, scrolling=True)
        else:
            st.info("当前未加载 spaCy 依存句法模型，因此无法绘制 displaCy 依存图。")
    except Exception as exc:
        st.error(f"SRL 模块暂时无法运行：{type(exc).__name__}: {exc}")

with tab_report:
    st.subheader("实验观察记录")
    st.markdown(
        """
        **WSD 观察：** Lesk 通过词典释义与上下文词的重合程度选择 WordNet Synset，优点是轻量、可解释；缺点是遇到短句、上下文词较少或词典释义覆盖不足时容易误判。

        **BERT 观察：** BERT 输出的是目标词在整句上下文中的动态向量。同一个 `bank` 在 `deposit my money` 和 `river bank` 中虽然词形相同，但向量会随上下文改变，可以用余弦相似度量化差异。

        **SRL 观察：** 本实验没有训练完整端到端 SRL 模型，而是利用 spaCy 依存句法将 `nsubj` 映射为 A0、`dobj/obj` 映射为 A1，并从实体和介词短语中抽取 AM-LOC / AM-TMP。它适合展示 P49 中“语义角色与依存关系相关”的思想。
        """
    )
