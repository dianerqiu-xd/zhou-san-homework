from __future__ import annotations

import streamlit as st


st.set_page_config(
    page_title="周三作业 A1-A9 汇总展示",
    page_icon="A1",
    layout="wide",
)


APPS = [
    ("A1", "中文词法分析", "中文分词、词性标注、繁简转换与词频统计。", "pages/01_A1_Chinese_Lexical_Analysis.py"),
    ("A2", "句法分析", "CFG 成分句法、spaCy 依存句法、歧义句解析对比。", "pages/02_A2_Syntax_Analysis.py"),
    ("A3", "语义表示", "One-hot、TF-IDF、Word2Vec、GloVe、FastText 与 LSA 可视化。", "pages/03_A3_Semantic_Representation.py"),
    ("A4", "深层语义分析", "词义消歧、语义角色、词向量相似度与语义推断展示。", "pages/04_A4_Deep_Semantics.py"),
    ("A5", "篇章分析", "EDU 切分、PDTB 显式关系、指代消解与篇章结构观察。", "pages/05_A5_Discourse_Analysis.py"),
    ("A6", "语言模型", "N-gram、RNN/LSTM 训练、BERT 填空与 GPT 生成实验。", "pages/06_A6_Language_Models.py"),
    ("A7", "信息抽取与知识图谱", "NER、BIO 标注、关系抽取与知识图谱结构展示。", "pages/07_A7_Information_Extraction.py"),
    ("A8", "机器翻译", "规则翻译、神经机器翻译与 BLEU 自动评测。", "pages/08_A8_Machine_Translation.py"),
    ("A9", "情感分析与意见挖掘", "情感分类、隐式情感识别、评价对象与观点摘要。", "pages/09_A9_Sentiment_Opinion.py"),
]


st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; }
    .app-card {
        border: 1px solid #d8dee9;
        border-radius: 8px;
        padding: 18px 18px 14px;
        min-height: 174px;
        background: #ffffff;
    }
    .app-code {
        color: #0f766e;
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }
    .app-title {
        color: #111827;
        font-size: 1.08rem;
        font-weight: 700;
        line-height: 1.35;
        margin-bottom: 0.55rem;
    }
    .app-desc {
        color: #4b5563;
        font-size: 0.94rem;
        line-height: 1.55;
        min-height: 4.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("周三作业 A1-A9 汇总展示")
st.caption("一个 Streamlit Cloud 公网 URL 访问九个自然语言处理实验页面。左侧侧边栏也可以直接切换页面。")

cols = st.columns(3)
for index, (code, title, desc, page) in enumerate(APPS):
    with cols[index % 3]:
        st.markdown(
            f"""
            <div class="app-card">
                <div class="app-code">{code}</div>
                <div class="app-title">{title}</div>
                <div class="app-desc">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.page_link(page, label=f"打开 {code}", icon=":material/open_in_new:")
        st.write("")

st.divider()
st.subheader("部署入口")
st.write("上传整个 `周三作业` 目录到 GitHub 后，在 Streamlit Community Cloud 新建 app。")
st.code("Main file path: Home.py", language="text")
st.write("部署完成后得到的 Streamlit URL 就是可直接打开的公网链接，不需要本地运行。")
