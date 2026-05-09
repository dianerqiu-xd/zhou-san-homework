from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from lm_core import (
    DEFAULT_CORPUS,
    RNN_DEFAULT_CORPUS,
    build_ngram_model,
    compute_gpt2_perplexity,
    generate_chars,
    load_gpt2_for_ppl,
    load_mlm_pipeline,
    load_text_generation_pipeline,
    sentence_probability,
    top_ngram_rows,
    train_char_lm,
)


st.set_page_config(page_title="A6 语言模型训练与对比分析平台", page_icon="LM", layout="wide")

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.25rem; padding-bottom: 2.3rem; }
      .soft-note { color:#475569; font-size:0.95rem; line-height:1.6; }
      .mini-title { font-weight:700; color:#0f172a; margin:0.3rem 0 0.45rem; }
      .formula {
        border:1px solid #dbe3ef;
        border-radius:8px;
        background:#f8fafc;
        padding:0.75rem 0.9rem;
        color:#0f172a;
        line-height:1.7;
      }
      .model-card {
        border:1px solid #dbe3ef;
        border-radius:8px;
        padding:0.9rem;
        background:#ffffff;
        min-height:7.5rem;
      }
      .tag {
        display:inline-block;
        border-radius:999px;
        padding:0.08rem 0.5rem;
        margin:0 0.2rem 0.2rem 0;
        font-size:0.78rem;
        font-weight:700;
        background:#e0f2fe;
        color:#075985;
      }
      code { white-space: pre-wrap; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def cached_bert_mlm():
    return load_mlm_pipeline()


@st.cache_resource(show_spinner=False)
def cached_gpt2_generator():
    return load_text_generation_pipeline()


@st.cache_resource(show_spinner=False)
def cached_gpt2_ppl():
    return load_gpt2_for_ppl()


st.title("A6 语言模型训练与对比分析平台")
st.markdown(
    '<div class="soft-note">Week 7 随堂 Vibe 实验：用 Streamlit 把传统 n-gram、从零训练字符级 RNN、BERT/GPT-2 预训练架构对比，以及 GPT-2 困惑度评价放在同一个交互系统里。</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("实验信息")
    st.write("模块：n-gram / RNN-LM / BERT vs GPT-2 / Perplexity")
    st.write("工具：Python、Streamlit、nltk、PyTorch、transformers")
    st.write("AI 辅助编程工具与 LLM：Codex GPT-5")
    st.divider()
    st.caption("BERT 与 GPT-2 首次运行需要 Hugging Face 模型文件；如果环境无法联网或未安装 transformers，页面会显示原因。")


tab_ngram, tab_rnn, tab_pretrained, tab_ppl, tab_report = st.tabs(
    ["1. n-gram 与平滑", "2. RNN 训练", "3. BERT vs GPT-2", "4. 困惑度 PPL", "5. 实验观察"]
)

with tab_ngram:
    st.subheader("模块 1：n 元语言模型与加一平滑")
    col_left, col_right = st.columns([1.05, 0.95])

    with col_left:
        corpus = st.text_area("基础英文语料", value=DEFAULT_CORPUS, height=180)
        n_value = st.selectbox("n-gram 阶数", [2, 3], index=1, format_func=lambda x: "Bigram" if x == 2 else "Trigram")
        test_sentence = st.text_input(
            "待计算概率的句子",
            value="The company welcomed new investors",
        )
        use_smoothing = st.checkbox("开启 Add-one / Laplace Smoothing", value=False)

    model = build_ngram_model(corpus, n=n_value)
    raw_prob, raw_steps = sentence_probability(model, test_sentence, add_one=False)
    smooth_prob, smooth_steps = sentence_probability(model, test_sentence, add_one=True)
    active_prob = smooth_prob if use_smoothing else raw_prob
    active_steps = smooth_steps if use_smoothing else raw_steps

    with col_right:
        metric_a, metric_b, metric_c = st.columns(3)
        metric_a.metric("词表大小 V", len(model.vocab))
        metric_b.metric(f"{n_value}-gram 数", sum(model.ngram_counts.values()))
        metric_c.metric("句子联合概率", f"{active_prob:.3e}")
        st.markdown(
            """
            <div class="formula">
              未平滑：P(w|context)=Count(context,w)/Count(context)<br>
              加一平滑：P(w|context)=(Count(context,w)+1)/(Count(context)+V)
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("若某个三元组从未出现，未平滑概率为 0；加一平滑会把少量概率质量分配给未见事件。")

    zero_seen = any(step.probability == 0 for step in raw_steps)
    if zero_seen and not use_smoothing:
        st.warning("当前句子包含未见 n-gram，因此未平滑联合概率直接归零。勾选加一平滑可观察概率恢复为非零。")
    elif zero_seen and use_smoothing:
        st.success("加一平滑已把未见 n-gram 的概率从 0 调整为非零小概率。")

    step_rows = [
        {
            "Context": " ".join(step.context),
            "Next word": step.token,
            "Count(context,next)": step.count_ngram,
            "Count(context)": step.count_context,
            "Step probability": step.probability,
        }
        for step in active_steps
    ]
    st.dataframe(pd.DataFrame(step_rows), use_container_width=True)

    with st.expander("查看语料中频率最高的 n-gram"):
        st.dataframe(pd.DataFrame(top_ngram_rows(model)), use_container_width=True)

    st.markdown("**平滑前后对比**")
    st.dataframe(
        pd.DataFrame(
            [
                {"Setting": "未开启平滑", "Joint probability": raw_prob, "Log10 probability": math.log10(raw_prob) if raw_prob > 0 else "-inf"},
                {"Setting": "Add-one 平滑", "Joint probability": smooth_prob, "Log10 probability": math.log10(smooth_prob) if smooth_prob > 0 else "-inf"},
            ]
        ),
        use_container_width=True,
    )

with tab_rnn:
    st.subheader("模块 2：从零训练字符级 RNN 语言模型")
    rnn_col_1, rnn_col_2 = st.columns([1, 1])
    with rnn_col_1:
        train_text = st.text_area("训练语料", value=RNN_DEFAULT_CORPUS, height=150)
        cell_type = st.radio("循环单元", ["RNN", "LSTM"], horizontal=True)
        hidden_size = st.slider("Hidden Size", min_value=16, max_value=128, value=64, step=16)
        epochs = st.slider("Epochs", min_value=10, max_value=200, value=80, step=10)
        learning_rate = st.slider("Learning Rate", min_value=0.001, max_value=0.1, value=0.02, step=0.001, format="%.3f")
        train_button = st.button("开始训练", type="primary")

    with rnn_col_2:
        chart_slot = st.empty()
        status_slot = st.empty()
        if "rnn_losses" in st.session_state:
            chart_slot.line_chart(st.session_state["rnn_losses"])
            status_slot.caption(f"上次训练 final loss = {st.session_state['rnn_losses'][-1]:.4f}")
        else:
            chart_slot.info("点击开始训练后，这里会实时显示 Loss 曲线。")

    if train_button:
        losses_for_chart: list[float] = []

        def on_progress(epoch: int, losses: list[float]) -> None:
            losses_for_chart[:] = losses
            chart_slot.line_chart(losses_for_chart)
            status_slot.caption(f"Epoch {epoch}/{epochs} · loss={losses[-1]:.4f}")

        try:
            with st.spinner("正在训练字符级语言模型..."):
                bundle = train_char_lm(
                    train_text,
                    hidden_size=hidden_size,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    cell_type=cell_type,
                    progress_callback=on_progress,
                )
            st.session_state["rnn_bundle"] = bundle
            st.session_state["rnn_losses"] = bundle["losses"]
            st.success(f"训练完成：final loss = {bundle['losses'][-1]:.4f}，字符表大小 = {len(bundle['chars'])}")
        except Exception as exc:
            st.error(f"训练失败：{type(exc).__name__}: {exc}")

    st.divider()
    gen_col_1, gen_col_2, gen_col_3 = st.columns([0.8, 0.8, 1.2])
    with gen_col_1:
        seed = st.text_input("Seed 起始字符/短串", value="h")
    with gen_col_2:
        gen_len = st.slider("生成长度", min_value=20, max_value=120, value=50, step=10)
        temperature = st.slider("Temperature", min_value=0.2, max_value=1.5, value=0.8, step=0.1)
    with gen_col_3:
        if st.button("生成文本"):
            if "rnn_bundle" not in st.session_state:
                st.warning("请先训练模型。")
            else:
                try:
                    st.code(generate_chars(st.session_state["rnn_bundle"], seed=seed, length=gen_len, temperature=temperature))
                except Exception as exc:
                    st.error(f"生成失败：{type(exc).__name__}: {exc}")

with tab_pretrained:
    st.subheader("模块 3：预训练架构对比：Masked LM vs. Causal LM")
    bert_col, gpt_col = st.columns(2)

    with bert_col:
        st.markdown('<div class="mini-title">BERT Masked Language Modeling</div>', unsafe_allow_html=True)
        mask_text = st.text_input(
            "输入包含 [MASK] 的句子",
            value="The man went to the [MASK] to buy some milk.",
        )
        if st.button("BERT Top-5 填空"):
            if "[MASK]" not in mask_text:
                st.warning("BERT 输入中需要包含 [MASK]。")
            else:
                try:
                    with st.spinner("正在加载/调用 bert-base-uncased..."):
                        mlm = cached_bert_mlm()
                        predictions = mlm(mask_text, top_k=5)
                    rows = [
                        {
                            "Token": item["token_str"],
                            "Score": float(item["score"]),
                            "Completed sentence": item["sequence"],
                        }
                        for item in predictions
                    ]
                    st.dataframe(pd.DataFrame(rows), use_container_width=True)
                except Exception as exc:
                    st.error(f"BERT 推理失败：{type(exc).__name__}: {exc}")

    with gpt_col:
        st.markdown('<div class="mini-title">GPT-2 Causal Language Modeling</div>', unsafe_allow_html=True)
        prompt = st.text_input(
            "输入左侧前缀 Prompt",
            value="In the future, language models will",
        )
        if st.button("GPT-2 续写"):
            try:
                with st.spinner("正在加载/调用 gpt2..."):
                    generator = cached_gpt2_generator()
                    outputs = generator(
                        prompt,
                        max_new_tokens=40,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.92,
                        num_return_sequences=1,
                        pad_token_id=generator.tokenizer.eos_token_id,
                    )
                st.code(outputs[0]["generated_text"])
            except Exception as exc:
                st.error(f"GPT-2 生成失败：{type(exc).__name__}: {exc}")

    st.info("观察重点：BERT 看到 [MASK] 左右两侧上下文后做填空；GPT-2 只能根据左侧前缀逐 token 向右生成。")

with tab_ppl:
    st.subheader("模块 4：基于 GPT-2 的困惑度计算")
    ppl_text = st.text_area(
        "每行输入一个待评价英文句子",
        value="The students learned language models in class.\nBanana theory quickly swim under blue economics.",
        height=130,
    )
    if st.button("计算 PPL", type="primary"):
        sentences = [line.strip() for line in ppl_text.splitlines() if line.strip()]
        if not sentences:
            st.warning("请至少输入一个句子。")
        else:
            try:
                with st.spinner("正在加载/调用 GPT-2 计算交叉熵损失..."):
                    tokenizer, gpt2_model, torch = cached_gpt2_ppl()
                    rows = []
                    for sent in sentences:
                        loss, ppl, token_count = compute_gpt2_perplexity(sent, tokenizer, gpt2_model, torch)
                        rows.append(
                            {
                                "Sentence": sent,
                                "Token count": token_count,
                                "Cross-entropy loss": loss,
                                "Perplexity PPL = exp(loss)": ppl,
                            }
                        )
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
                st.caption("PPL 越低表示 GPT-2 对该句子的预测越不困惑，通常对应更自然、更常见的语言模式。")
            except Exception as exc:
                st.error(f"PPL 计算失败：{type(exc).__name__}: {exc}")

with tab_report:
    st.subheader("实验观察记录")
    st.markdown(
        """
        <span class="tag">n-gram</span>
        未开启平滑时，只要输入句子包含一个训练语料中不存在的 n-gram，联合概率就会被乘成 0，体现数据稀疏问题。开启 Add-one 后，分子加 1，分母加词表大小 V，未见事件获得很小但非零的概率。

        <span class="tag">RNN-LM</span>
        使用 `hello world hello world...` 这类重复语料训练时，Loss 会快速下降，生成文本也会逐渐出现相同的循环模式。Hidden Size 更大时容量更强，Epochs 更多时拟合更充分，但过小语料也容易被模型记忆。

        <span class="tag">BERT vs GPT-2</span>
        BERT 的 `[MASK]` 填空依赖左右上下文，适合观察双向注意力；GPT-2 从左到右续写，只能使用前缀信息，体现单向自回归约束。

        <span class="tag">Perplexity</span>
        通顺英文句子的 PPL 通常低于随机拼接词句，说明困惑度可以作为语言模型对文本建模质量的量化指标。
        """,
        unsafe_allow_html=True,
    )
