from __future__ import annotations

import re
import string
from functools import lru_cache

import streamlit as st
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from transformers import pipeline


MODEL_NAME = "Helsinki-NLP/opus-mt-en-zh"

RULE_DICTIONARY = {
    "i": "我",
    "you": "你",
    "he": "他",
    "she": "她",
    "we": "我们",
    "they": "他们",
    "it": "它",
    "am": "是",
    "is": "是",
    "are": "是",
    "was": "曾是",
    "were": "曾是",
    "be": "是",
    "have": "有",
    "has": "有",
    "had": "有",
    "do": "做",
    "does": "做",
    "did": "做了",
    "can": "能",
    "will": "将",
    "would": "会",
    "should": "应该",
    "may": "可能",
    "must": "必须",
    "not": "不",
    "no": "不",
    "yes": "是",
    "the": "这",
    "a": "一",
    "an": "一",
    "and": "和",
    "or": "或",
    "but": "但是",
    "if": "如果",
    "because": "因为",
    "so": "所以",
    "in": "在",
    "on": "在上",
    "at": "在",
    "to": "到",
    "from": "从",
    "of": "的",
    "for": "为了",
    "with": "和",
    "about": "关于",
    "this": "这个",
    "that": "那个",
    "these": "这些",
    "those": "那些",
    "rain": "雨",
    "rains": "下雨",
    "cats": "猫",
    "dogs": "狗",
    "cat": "猫",
    "dog": "狗",
    "student": "学生",
    "students": "学生",
    "teacher": "老师",
    "school": "学校",
    "book": "书",
    "books": "书",
    "city": "城市",
    "country": "国家",
    "world": "世界",
    "people": "人们",
    "language": "语言",
    "translation": "翻译",
    "machine": "机器",
    "learn": "学习",
    "learning": "学习",
    "model": "模型",
    "network": "网络",
    "neural": "神经",
    "computer": "计算机",
    "apple": "苹果",
    "bank": "银行",
    "river": "河流",
    "long": "长的",
    "complex": "复杂的",
    "simple": "简单的",
    "sentence": "句子",
    "good": "好的",
    "bad": "坏的",
    "important": "重要的",
    "beautiful": "美丽的",
    "big": "大的",
    "small": "小的",
    "fast": "快的",
    "slow": "慢的",
    "think": "认为",
    "know": "知道",
    "say": "说",
    "make": "制作",
    "take": "拿",
    "go": "去",
    "come": "来",
    "see": "看见",
    "use": "使用",
    "work": "工作",
    "time": "时间",
    "today": "今天",
    "tomorrow": "明天",
    "yesterday": "昨天",
}


def split_zh_chars(text: str) -> list[str]:
    return [ch for ch in re.sub(r"\s+", "", text.strip()) if ch not in string.punctuation and ch not in "，。！？；：、（）《》“”‘’"]


def rule_based_translate(text: str) -> str:
    tokens = re.findall(r"[A-Za-z']+|[0-9]+|[^\w\s]", text)
    translated: list[str] = []

    for token in tokens:
        if re.fullmatch(r"[^\w\s]", token):
            translated.append(token)
            continue

        normalized = token.lower().strip("'")
        translated.append(RULE_DICTIONARY.get(normalized, token))

    return " ".join(translated).replace(" ,", "，").replace(" .", "。").replace(" !", "！").replace(" ?", "？")


@st.cache_resource(show_spinner=False)
def load_translator():
    return pipeline("translation", model=MODEL_NAME)


def translate_with_nmt(text: str) -> str:
    translator = load_translator()
    result = translator(text, max_length=256)
    return result[0]["translation_text"]


def compute_bleu(reference: str, candidate: str) -> float:
    ref_tokens = split_zh_chars(reference)
    cand_tokens = split_zh_chars(candidate)

    if not ref_tokens or not cand_tokens:
        return 0.0

    smoothing = SmoothingFunction().method1
    return float(sentence_bleu([ref_tokens], cand_tokens, smoothing_function=smoothing))


def render_translation_result(label: str, text: str, accent: str) -> None:
    st.markdown(
        f"""
        <div class="result-box" style="border-top-color:{accent};">
            <div class="result-label">{label}</div>
            <div class="result-text">{text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(page_title="机器翻译机制与质量评测系统", layout="wide")

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.3rem; max-width: 1180px; }
      h1, h2, h3 { letter-spacing: 0; }
      .main-intro {
        padding: 0.8rem 0 1rem 0;
        color: #475569;
        line-height: 1.65;
      }
      .result-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 5px solid #2563eb;
        border-radius: 8px;
        padding: 1rem;
        min-height: 132px;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
      }
      .result-label {
        color: #64748b;
        font-size: 0.9rem;
        margin-bottom: 0.55rem;
        font-weight: 700;
      }
      .result-text {
        color: #0f172a;
        font-size: 1.08rem;
        line-height: 1.7;
        word-break: break-word;
      }
      .note {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        color: #475569;
        line-height: 1.65;
      }
      .score-band {
        border-radius: 8px;
        padding: 1rem;
        background: linear-gradient(90deg, #eef2ff, #ecfeff);
        border: 1px solid #c7d2fe;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("机器翻译机制对比与质量评测系统")
st.markdown(
    """
    <div class="main-intro">
    本应用把三类课堂实验放在同一个交互界面中：神经机器翻译、基于规则的逐词直译对比，以及 BLEU 自动评测。
    </div>
    """,
    unsafe_allow_html=True,
)

sample_sentences = [
    "It rains cats and dogs.",
    "The book that I bought yesterday is very interesting.",
    "I went to the bank after walking along the river bank.",
    "Although neural machine translation is powerful, it can still make mistakes in rare contexts.",
]

with st.sidebar:
    st.header("实验设置")
    selected_sample = st.selectbox("课堂观察样例", sample_sentences, index=0)
    st.caption(f"NMT 模型：{MODEL_NAME}")
    st.caption("直译规则：空格/标点分词 + 英汉词典替换")

tab_nmt, tab_compare, tab_bleu = st.tabs(["神经机器翻译", "规则直译 vs NMT", "BLEU 质量评测"])

with tab_nmt:
    st.subheader("模块 1：神经机器翻译引擎")
    nmt_input = st.text_area("输入英文句子", value=selected_sample, height=140, key="nmt_input")

    if st.button("生成 NMT 译文", type="primary", key="run_nmt"):
        if not nmt_input.strip():
            st.warning("请先输入英文句子。")
        else:
            try:
                with st.spinner("正在加载模型并生成中文译文..."):
                    nmt_translation = translate_with_nmt(nmt_input.strip())
                st.session_state["latest_source"] = nmt_input.strip()
                st.session_state["latest_nmt"] = nmt_translation
                render_translation_result("神经机器翻译输出", nmt_translation, "#2563eb")
            except Exception as exc:
                st.error("NMT 模型暂时无法加载或推理。请确认 transformers、sentencepiece 已安装，并且本机可以访问或已缓存模型。")
                st.exception(exc)

    st.markdown(
        """
        <div class="note">
        观察建议：输入 <b>It rains cats and dogs.</b> 这类俚语，比较模型是否能翻成“下大雨”，而不是逐字翻成“猫和狗”。
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab_compare:
    st.subheader("模块 2：基于规则的直译 vs 神经网络意译")
    compare_input = st.text_area("输入英文句子", value=st.session_state.get("latest_source", selected_sample), height=140, key="compare_input")

    if st.button("开始对比", type="primary", key="run_compare"):
        if not compare_input.strip():
            st.warning("请先输入英文句子。")
        else:
            rule_translation = rule_based_translate(compare_input.strip())
            try:
                with st.spinner("正在生成 NMT 译文用于对比..."):
                    compare_nmt = translate_with_nmt(compare_input.strip())
            except Exception as exc:
                compare_nmt = "NMT 模型加载失败，无法生成译文。"
                st.error("神经网络译文生成失败。")
                st.exception(exc)

            left, right = st.columns(2)
            with left:
                render_translation_result("基于规则的逐词直译", rule_translation, "#f97316")
            with right:
                render_translation_result("神经机器翻译", compare_nmt, "#16a34a")

            st.session_state["latest_source"] = compare_input.strip()
            st.session_state["latest_rule"] = rule_translation
            if "失败" not in compare_nmt:
                st.session_state["latest_nmt"] = compare_nmt

    st.markdown(
        """
        <div class="note">
        直译函数只会查词典并按原顺序拼接，因此很难处理语序调整、定语从句、一词多义和固定搭配。
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab_bleu:
    st.subheader("模块 3：机器翻译质量自动评测")

    bleu_source = st.text_area("待翻译英文原文", value=st.session_state.get("latest_source", selected_sample), height=100, key="bleu_source")
    reference = st.text_area("标准中文参考译文 Reference", value="雨下得很大。", height=100, key="bleu_ref")
    generate_candidate = st.button("调用 NMT 填入候选译文", key="fill_candidate")

    if generate_candidate:
        if not bleu_source.strip():
            st.warning("请先输入英文原文。")
        else:
            try:
                with st.spinner("正在调用 NMT 生成候选译文..."):
                    st.session_state["bleu_candidate"] = translate_with_nmt(bleu_source.strip())
                st.rerun()
            except Exception as exc:
                st.error("NMT 候选译文生成失败。")
                st.exception(exc)

    if "bleu_candidate" not in st.session_state and st.session_state.get("latest_nmt"):
        st.session_state["bleu_candidate"] = st.session_state["latest_nmt"]

    candidate = st.text_area("机器生成的候选译文 Candidate", height=100, key="bleu_candidate")
    score_candidate = st.button("计算 BLEU 分数", type="primary", key="score_bleu")

    if score_candidate:
        score = compute_bleu(reference, candidate)
        st.markdown(
            f"""
            <div class="score-band">
              <b>BLEU Score：</b> {score:.4f}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(min(score, 1.0))
        st.write(
            "BLEU 分数越接近 1，说明候选译文与参考译文在 n-gram 片段上越相似；越接近 0，说明词序或词面匹配越少。"
        )
        st.info(
            "注意：BLEU 更偏向表面词形匹配。语序全错但词汇重合时可能仍有一定分数；表达正确但使用同义词时，也可能因为 n-gram 不匹配而得分偏低。"
        )

    with st.expander("快速实验提示"):
        st.write("1. 参考译文填“雨下得很大。”，候选译文填“很大雨下得。”，观察语序错误对分数的影响。")
        st.write("2. 参考译文填“雨下得很大。”，候选译文填“倾盆大雨。”，观察同义表达对分数的影响。")
