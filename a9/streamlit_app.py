from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sentiment_core import (
    MODEL_NAME,
    classify_expression_type,
    extract_aspects,
    predict_sentiment,
    run_batch,
    sentiment_color,
)


APP_DIR = Path(__file__).resolve().parent

SAMPLE_REVIEWS = [
    "这台手机屏幕很清晰，系统也很流畅，拍照效果比预期好很多。",
    "物流很快，包装完整，客服回复也比较及时。",
    "价格有点贵，但整体做工还不错，属于中规中矩。",
    "这屏幕画质太垃圾了，颜色发灰，看视频很难受。",
    "手机玩游戏半小时就没电了，还会明显发烫。",
    "外观漂亮，手感轻，给父母买很合适。",
    "太阳底下根本看不清屏幕上的字，出门导航很痛苦。",
    "用了两天暂时没发现问题，续航和拍照都还行。",
    "客服半天不回消息，申请退货流程也很麻烦。",
    "耳机音质很干净，降噪效果让我挺惊喜。",
    "包装盒有压痕，不过机器本身没问题。",
    "开十几个应用也不卡，性能比上一代强很多。",
    "刚收到就发现边框掉漆，做工完全不像正品。",
    "电池一天不用充，通勤和刷视频都够用。",
    "功能没有宣传得那么厉害，感觉性价比一般。",
]

LABEL_CN = {"Positive": "积极 Positive", "Negative": "消极 Negative", "Neutral": "中性 Neutral"}


st.set_page_config(
    page_title="Week 10 情感分析与舆情监测平台",
    page_icon="SA",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.1rem; padding-bottom: 2.2rem; max-width: 1280px; }
      .app-header {
        border: 1px solid rgba(59, 130, 246, 0.22);
        border-radius: 8px;
        padding: 1.05rem 1.15rem;
        background: linear-gradient(135deg, #07111f 0%, #10243c 58%, #123026 100%);
        color: #eef7ff;
      }
      .app-header h1 { margin: 0 0 0.3rem; font-size: 2rem; letter-spacing: 0; }
      .app-header p { margin: 0; color: #c7d8ea; line-height: 1.65; }
      .metric-panel {
        border: 1px solid #d7e2f0;
        border-radius: 8px;
        background: #ffffff;
        padding: 0.9rem 1rem;
        min-height: 6.4rem;
      }
      .screen-panel {
        border: 1px solid rgba(34, 197, 94, 0.24);
        border-radius: 8px;
        background: #07111f;
        padding: 1rem;
        color: #e2e8f0;
      }
      .screen-panel h3 { color: #f8fafc; margin-top: 0; }
      .soft-note { color: #526172; line-height: 1.65; font-size: 0.95rem; }
      .science-box {
        border-left: 4px solid #2563eb;
        background: #f8fafc;
        padding: 0.85rem 1rem;
        border-radius: 0 8px 8px 0;
        color: #1e293b;
        line-height: 1.65;
      }
      .result-pill {
        display: inline-block;
        border-radius: 999px;
        padding: 0.28rem 0.72rem;
        color: #ffffff;
        font-weight: 800;
        margin-bottom: 0.55rem;
      }
      div[data-testid="stMetricValue"] { font-size: 1.65rem; }
      .stTabs [data-baseweb="tab-list"] { gap: 0.4rem; }
      .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.65rem 0.9rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def gauge_chart(label: str, confidence: float) -> go.Figure:
    percent = round(confidence * 100, 1)
    color = sentiment_color(label)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=percent,
            number={"suffix": "%", "font": {"size": 42, "color": "#0f172a"}},
            title={"text": f"{LABEL_CN.get(label, label)} 置信度", "font": {"size": 18, "color": "#334155"}},
            gauge={
                "shape": "angular",
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94a3b8"},
                "bar": {"color": color, "thickness": 0.28},
                "bgcolor": "#f8fafc",
                "borderwidth": 1,
                "bordercolor": "#dbe3ef",
                "steps": [
                    {"range": [0, 50], "color": "#fee2e2"},
                    {"range": [50, 75], "color": "#fef3c7"},
                    {"range": [75, 100], "color": "#dcfce7"},
                ],
                "threshold": {"line": {"color": "#0f172a", "width": 3}, "thickness": 0.75, "value": percent},
            },
        )
    )
    fig.update_layout(height=330, margin=dict(l=24, r=24, t=48, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def sentiment_card(title: str, text: str) -> None:
    result = predict_sentiment(text)
    color = sentiment_color(result.label)
    st.markdown(f'<span class="result-pill" style="background:{color};">{LABEL_CN[result.label]}</span>', unsafe_allow_html=True)
    st.metric("Confidence Score", f"{result.confidence:.2%}")
    st.write(f"表达方式判断：**{classify_expression_type(text)}**")
    st.write(f"关注维度：**{'、'.join(extract_aspects(text))}**")
    st.caption(f"{title} · 来源：{result.source}" + (f" · {result.note}" if result.note else ""))


def pie_chart(counts: Counter) -> go.Figure:
    labels = ["Positive", "Negative", "Neutral"]
    values = [counts.get(label, 0) for label in labels]
    colors = [sentiment_color(label) for label in labels]
    fig = px.pie(
        names=[LABEL_CN[label] for label in labels],
        values=values,
        hole=0.46,
        color_discrete_sequence=colors,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label", marker=dict(line=dict(color="#07111f", width=2)))
    fig.update_layout(
        height=390,
        margin=dict(l=8, r=8, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        legend=dict(orientation="h", y=-0.06),
    )
    return fig


def aspect_bar(rows: list[dict[str, object]]) -> go.Figure:
    counter: Counter[str] = Counter()
    for row in rows:
        for aspect in str(row["关注维度"]).split("、"):
            counter[aspect] += 1
    data = pd.DataFrame(counter.most_common(), columns=["维度", "提及次数"])
    fig = px.bar(data, x="提及次数", y="维度", orientation="h", color="提及次数", color_continuous_scale="Teal")
    fig.update_layout(
        height=320,
        margin=dict(l=8, r=8, t=18, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.04)",
        font=dict(color="#e2e8f0"),
        coloraxis_showscale=False,
        xaxis=dict(gridcolor="rgba(148,163,184,0.2)"),
        yaxis=dict(categoryorder="total ascending"),
    )
    return fig


st.markdown(
    """
    <div class="app-header">
      <h1>Week 10 情感分析与意见挖掘平台</h1>
      <p>面向电商评论的细粒度情感分析实验：单句极性分类、显式/隐式表达观察、批量舆情统计与可视化决策看板。</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("实验配置")
    st.write("框架：Streamlit")
    st.write("模型：Hugging Face sentiment-analysis pipeline")
    st.code(MODEL_NAME, language="text")
    st.caption("首次运行模型可能需要联网下载。若不可用，应用会自动切换到本地规则兜底，保证实验页面可演示。")
    st.divider()
    st.write("可观察重点")
    st.write("1. 情感极性不等于置信度")
    st.write("2. 显式情感通常更容易识别")
    st.write("3. 批量统计可服务产品改进和风险预警")

tab_single, tab_expression, tab_dashboard = st.tabs(
    ["1. 基础情感分类", "2. 显式 vs 隐式情感", "3. 舆情挖掘仪表盘"]
)

with tab_single:
    st.subheader("模块 1：单文本情感极性分析与置信度量化")
    col_left, col_right = st.columns([0.95, 1.05])
    with col_left:
        default_review = "这款耳机音质很清晰，降噪效果也不错，通勤用非常满意。"
        review = st.text_area("请输入一段中文商品评论", value=default_review, height=170)
        analyze = st.button("分析情感", type="primary", use_container_width=True)
        st.markdown(
            '<div class="science-box">置信度表示模型对当前分类判断的把握程度。真实业务里，低置信度评论通常需要人工复核或进入二次模型判断。</div>',
            unsafe_allow_html=True,
        )
    with col_right:
        if analyze or review:
            with st.spinner("正在计算情感极性..."):
                result = predict_sentiment(review)
            top_a, top_b, top_c = st.columns(3)
            top_a.metric("情感极性", LABEL_CN[result.label])
            top_b.metric("Confidence", f"{result.confidence:.2%}")
            top_c.metric("模型来源", result.source)
            st.plotly_chart(gauge_chart(result.label, result.confidence), use_container_width=True)
            if result.note:
                st.info(result.note)

with tab_expression:
    st.subheader("模块 2：显式情感与隐式情感识别")
    st.markdown(
        """
        <div class="science-box">
        显式情感通常带有明显褒贬词，例如“太棒了”“很垃圾”；隐式情感不一定直接说喜欢或讨厌，而是用客观事实表达态度，例如“手机玩游戏半小时就没电了”。小型模型在隐式情感上更容易失误，这是课堂观察的关键。
        </div>
        """,
        unsafe_allow_html=True,
    )
    exp_col, imp_col = st.columns(2)
    with exp_col:
        explicit_text = st.text_area("显式情感评价", value="这屏幕画质太垃圾了，颜色也很假。", height=135)
        if st.button("分析显式评价", use_container_width=True):
            sentiment_card("显式情感评价", explicit_text)
    with imp_col:
        implicit_text = st.text_area("隐式客观描述", value="在太阳底下根本看不清屏幕上的字。", height=135)
        if st.button("分析隐式描述", use_container_width=True):
            sentiment_card("隐式客观描述", implicit_text)

    st.divider()
    compare_col_1, compare_col_2 = st.columns(2)
    with compare_col_1:
        st.markdown("**表达方式快速判定**")
        st.dataframe(
            pd.DataFrame(
                [
                    {"输入框": "显式情感评价", "判定": classify_expression_type(explicit_text)},
                    {"输入框": "隐式客观描述", "判定": classify_expression_type(implicit_text)},
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    with compare_col_2:
        st.markdown("**课堂观察提示**")
        st.write("对比两类输入的情感极性和置信度。如果隐式描述被判成中性，说明模型捕捉事实背后态度的能力仍有限。")

with tab_dashboard:
    st.subheader("模块 3：舆情挖掘与可视化仪表盘")
    load_col, hint_col = st.columns([0.7, 1.3])
    with load_col:
        generate = st.button("生成测试舆情数据并批量分析", type="primary", use_container_width=True)
    with hint_col:
        st.markdown(
            '<div class="soft-note">系统会自动生成 15 条包含好评、中评、差评的模拟商品评论，并逐条调用情感分析模块，最后聚合为口碑分布、负面预警和关注维度。</div>',
            unsafe_allow_html=True,
        )

    if generate or "batch_rows" in st.session_state:
        if generate:
            with st.spinner("正在进行批量情感分析..."):
                st.session_state["batch_rows"] = run_batch(SAMPLE_REVIEWS)

        rows = st.session_state["batch_rows"]
        counts = Counter(row["情感极性"] for row in rows)
        total = len(rows)
        negative_rate = counts.get("Negative", 0) / total if total else 0
        positive_rate = counts.get("Positive", 0) / total if total else 0

        with st.container():
            st.markdown('<div class="screen-panel">', unsafe_allow_html=True)
            st.markdown("### Opinion Mining Dashboard")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("评论总量", total)
            m2.metric("积极口碑", f"{positive_rate:.1%}")
            m3.metric("负面预警", f"{negative_rate:.1%}")
            m4.metric("最高频维度", Counter("、".join(str(row["关注维度"]) for row in rows).split("、")).most_common(1)[0][0])

            chart_col, aspect_col = st.columns([1.05, 0.95])
            with chart_col:
                st.plotly_chart(pie_chart(counts), use_container_width=True)
            with aspect_col:
                st.plotly_chart(aspect_bar(rows), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        df = pd.DataFrame(rows)
        st.dataframe(
            df.style.format({"置信度": "{:.2%}"}).applymap(
                lambda value: f"color: {sentiment_color(value)}; font-weight: 700;" if value in {"Positive", "Negative", "Neutral"} else "",
                subset=["情感极性"],
            ),
            use_container_width=True,
            hide_index=True,
        )

        if negative_rate >= 0.35:
            st.warning("负面评论比例偏高，建议优先排查高频维度，例如续航、屏幕、售后等。")
        elif positive_rate >= 0.55:
            st.success("整体口碑较好，可将高频正向维度沉淀为商品卖点。")
        else:
            st.info("整体评价较为分散，建议继续扩大样本量后观察趋势。")
    else:
        st.info("点击按钮后生成模拟评论并展示批量分析图表。")

