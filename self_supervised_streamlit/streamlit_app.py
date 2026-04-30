from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from ssl_core import (
    ROTATION_LABELS,
    make_demo_image,
    mask_images,
    predict_rotation_probs,
    reconstruct_images,
    resize_nearest,
    summarize_mask_results,
    to_display_image,
    train_masked_autoencoder,
    train_rotation_classifier,
)


REPORT_PATH = APP_DIR / "自监督图像实验报告.pdf"
HTML_REPORT_PATH = APP_DIR / "自监督图像实验报告_裘典儿_2025213456_可下载PDF.html"


st.set_page_config(page_title="自监督图像实验室", page_icon="ML", layout="wide")

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.3rem; padding-bottom: 2rem; }
      [data-testid="stMetricValue"] { font-size: 1.55rem; }
      .soft-note {
        color: #475569;
        font-size: 0.92rem;
        line-height: 1.55;
      }
      .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        margin: 0.6rem 0 0.25rem 0;
      }
      .tiny-label {
        color: #64748b;
        font-size: 0.82rem;
        margin-top: -0.35rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def cached_rotation(base_count: int, epochs: int, lr: float, seed: int) -> dict[str, object]:
    return train_rotation_classifier(base_count=base_count, epochs=epochs, lr=lr, seed=seed)


@st.cache_data(show_spinner=False)
def cached_mae(
    image_count: int,
    mask_ratio: float,
    patch_size: int,
    hidden_dim: int,
    epochs: int,
    lr: float,
    seed: int,
) -> dict[str, object]:
    return train_masked_autoencoder(
        image_count=image_count,
        mask_ratio=mask_ratio,
        patch_size=patch_size,
        hidden_dim=hidden_dim,
        epochs=epochs,
        lr=lr,
        seed=seed,
    )


def uploaded_to_array(uploaded_file, size: int = 32) -> np.ndarray | None:
    if uploaded_file is None:
        return None
    image = Image.open(uploaded_file).convert("RGB")
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def show_image_row(images: list[np.ndarray], captions: list[str], scale: int = 6) -> None:
    cols = st.columns(len(images))
    for col, image, caption in zip(cols, images, captions):
        with col:
            st.image(to_display_image(image, scale=scale), caption=caption, width="stretch")


def line_chart(history: list[dict[str, float]], columns: list[str]) -> None:
    df = pd.DataFrame(history)
    df["epoch"] = df["epoch"].astype(int)
    st.line_chart(df.set_index("epoch")[columns], width="stretch")


with st.sidebar:
    st.header("实验控制")
    page = st.radio(
        "模块",
        ["RotNet 旋转预测", "Mini-MAE 遮挡重建", "遮挡比例对比", "报告与提交"],
        label_visibility="collapsed",
    )
    seed = st.number_input("随机种子", min_value=0, max_value=9999, value=42, step=1)

    st.markdown('<div class="section-title">RotNet 参数</div>', unsafe_allow_html=True)
    rot_count = st.slider("旋转训练图片数", 32, 160, 88, step=8)
    rot_epochs = st.slider("旋转训练轮数", 4, 40, 18, step=2)
    rot_lr = st.slider("旋转学习率", 0.10, 1.50, 0.85, step=0.05)

    st.markdown('<div class="section-title">Mini-MAE 参数</div>', unsafe_allow_html=True)
    mae_count = st.slider("重建训练图片数", 32, 160, 96, step=8)
    mae_epochs = st.slider("重建训练轮数", 4, 40, 22, step=2)
    hidden_dim = st.select_slider("隐向量维度", options=[32, 48, 64, 96, 128], value=64)
    patch_size = st.select_slider("遮挡块大小", options=[2, 4, 8], value=4)
    mask_ratio = st.slider("当前遮挡比例", 0.10, 0.80, 0.50, step=0.05)
    mae_lr = st.slider("重建学习率", 0.003, 0.030, 0.012, step=0.003)

    uploaded = st.file_uploader("上传图片用于遮挡重建", type=["png", "jpg", "jpeg"])


st.title("自监督图像实验室：RotNet + Mini-MAE")
st.caption("轻量 NumPy 示例：用图像自身生成监督信号，观察 loss、accuracy、遮挡重建和设置对比。")


if page == "RotNet 旋转预测":
    st.subheader("图像变换类自监督：旋转角度预测")
    st.markdown(
        '<p class="soft-note">把每张无标签图片旋转为 0/90/180/270 四类，旋转角度天然成为伪标签。模型只看像素，学习判断图像被转到了哪个方向。</p>',
        unsafe_allow_html=True,
    )

    with st.spinner("正在训练 RotNet 线性分类器..."):
        result = cached_rotation(rot_count, rot_epochs, rot_lr, seed)

    history = result["history"]  # type: ignore[assignment]
    last = history[-1]  # type: ignore[index]
    metric_cols = st.columns(4)
    metric_cols[0].metric("训练 loss", f"{last['train_loss']:.3f}")
    metric_cols[1].metric("验证 loss", f"{last['val_loss']:.3f}")
    metric_cols[2].metric("训练准确率", f"{last['train_acc'] * 100:.1f}%")
    metric_cols[3].metric("验证准确率", f"{last['val_acc'] * 100:.1f}%")

    chart_cols = st.columns(2)
    with chart_cols[0]:
        st.markdown('<div class="section-title">Loss 变化</div>', unsafe_allow_html=True)
        line_chart(history, ["train_loss", "val_loss"])
    with chart_cols[1]:
        st.markdown('<div class="section-title">Accuracy 变化</div>', unsafe_allow_html=True)
        line_chart(history, ["train_acc", "val_acc"])

    sample_images = result["sample_images"]  # type: ignore[assignment]
    labels = result["sample_labels"]  # type: ignore[assignment]
    final_probs = result["final_probs"]  # type: ignore[assignment]
    initial_probs = result["initial_probs"]  # type: ignore[assignment]
    preds = np.asarray(final_probs).argmax(axis=1)

    st.markdown('<div class="section-title">输入图像、变换后图像与模型输出</div>', unsafe_allow_html=True)
    captions = [
        f"真实旋转 {ROTATION_LABELS[int(label)]} / 预测 {ROTATION_LABELS[int(pred)]}"
        for label, pred in zip(labels, preds)
    ]
    show_image_row(list(sample_images), captions)

    selected = st.selectbox("查看某个旋转样本的训练前后概率", options=list(range(4)), format_func=lambda i: f"{ROTATION_LABELS[i]} 度样本")
    prob_df = pd.DataFrame(
        {
            "训练前": np.asarray(initial_probs)[selected],
            "训练后": np.asarray(final_probs)[selected],
        },
        index=ROTATION_LABELS,
    )
    st.bar_chart(prob_df, width="stretch")


elif page == "Mini-MAE 遮挡重建":
    st.subheader("简化 MAE：遮挡图像重建")
    st.markdown(
        '<p class="soft-note">随机遮挡图像 patch，把遮挡图作为输入、原图作为目标，训练一个小型自编码器。这里的 loss 主要计算在被遮挡区域上。</p>',
        unsafe_allow_html=True,
    )

    with st.spinner("正在训练 Mini-MAE 自编码器..."):
        result = cached_mae(mae_count, mask_ratio, patch_size, hidden_dim, mae_epochs, mae_lr, seed + 17)

    history = result["history"]  # type: ignore[assignment]
    last = history[-1]  # type: ignore[index]
    metric_cols = st.columns(3)
    metric_cols[0].metric("遮挡区域 MSE", f"{last['sample_masked_mse']:.4f}")
    metric_cols[1].metric("整图 MSE", f"{last['sample_full_mse']:.4f}")
    metric_cols[2].metric("遮挡比例", f"{mask_ratio * 100:.0f}%")

    user_image = uploaded_to_array(uploaded, size=32)
    if user_image is None:
        user_image = make_demo_image(1234, size=32, seed=seed)
        image_caption = "示例输入图像"
    else:
        user_image = resize_nearest(user_image, size=32)
        image_caption = "上传输入图像"

    masked, mask = mask_images(user_image, mask_ratio=mask_ratio, patch_size=patch_size, seed=seed + 123)
    recon = reconstruct_images(result["model"], masked)[0]  # type: ignore[arg-type]
    error = np.abs(recon - user_image)

    st.markdown('<div class="section-title">输入、遮挡、模型输出与误差图</div>', unsafe_allow_html=True)
    show_image_row(
        [user_image, masked[0], recon, np.clip(error * 3.0, 0.0, 1.0)],
        [image_caption, "遮挡后的图像", "模型重建输出", "误差图 x3"],
    )

    st.markdown('<div class="section-title">训练前后重建效果</div>', unsafe_allow_html=True)
    show_image_row(
        [
            result["sample_original"],  # type: ignore[list-item]
            result["sample_masked"],  # type: ignore[list-item]
            result["initial_recon"],  # type: ignore[list-item]
            result["final_recon"],  # type: ignore[list-item]
        ],
        ["原图", "遮挡输入", "训练前输出", "训练后输出"],
    )

    st.markdown('<div class="section-title">Loss 变化</div>', unsafe_allow_html=True)
    line_chart(history, ["train_masked_mse", "sample_masked_mse", "sample_full_mse"])


elif page == "遮挡比例对比":
    st.subheader("两种设置对比：不同遮挡比例")
    st.markdown(
        '<p class="soft-note">固定模型结构和训练轮数，只改变遮挡比例。通常低遮挡比例更容易重建，高遮挡比例会让模型缺少上下文，MSE 更高。</p>',
        unsafe_allow_html=True,
    )

    ratios = st.multiselect("选择要对比的遮挡比例", [0.25, 0.50, 0.60, 0.75], default=[0.25, 0.60])
    if not ratios:
        st.warning("请至少选择一个遮挡比例。")
        st.stop()

    results: list[dict[str, object]] = []
    with st.spinner("正在训练对比实验..."):
        for ratio in ratios:
            results.append(cached_mae(mae_count, ratio, patch_size, hidden_dim, mae_epochs, mae_lr, seed + int(ratio * 1000)))

    st.dataframe(pd.DataFrame(summarize_mask_results(results)), width="stretch", hide_index=True)

    curve_df = pd.DataFrame()
    for result in results:
        hist = pd.DataFrame(result["history"])  # type: ignore[arg-type]
        label = f"{float(result['mask_ratio']) * 100:.0f}%"
        curve_df[label] = hist["sample_masked_mse"]
    curve_df.index = pd.RangeIndex(1, len(curve_df) + 1, name="epoch")
    st.line_chart(curve_df, width="stretch")

    st.markdown('<div class="section-title">不同遮挡比例的可视化结果</div>', unsafe_allow_html=True)
    for result in results:
        st.markdown(f"**遮挡比例 {float(result['mask_ratio']) * 100:.0f}%**")
        show_image_row(
            [
                result["sample_original"],  # type: ignore[list-item]
                result["sample_masked"],  # type: ignore[list-item]
                result["final_recon"],  # type: ignore[list-item]
            ],
            ["原图", "遮挡输入", "训练后输出"],
        )


else:
    st.subheader("报告与提交材料")
    st.markdown(
        """
        这里整理了本实验可提交材料：

        - `streamlit_app.py`：Streamlit 交互应用入口
        - `ssl_core.py`：核心自监督学习源码
        - `自监督图像实验报告.pdf`：包含 prompt、可视化截图/图表、小结和 Agent/LLM 说明
        - `自监督图像实验报告_裘典儿_2025213456_可下载PDF.html`：可用浏览器打印/保存为 PDF 的正式报告
        """.strip()
    )

    prompt_text = """
Vibe Coding：实现一个图像变换类自监督学习示例，如旋转预测、拼图重排、图像补全或颜色化；
实现一个 MAE 或 SimCLR 的简化示例，如图像遮挡重建，或基于数据增强的正负样本对比学习；
可视化输入图像、变换/遮挡后的图像、模型输出结果，并简单展示 loss 或准确率变化；
简单对比两种设置的效果，如不同遮挡比例、不同数据增强方式、训练前后效果对比；
实现成一个桌面 app 或 web 应用的形式，需要有交互操作；
提交 PDF 实验报告、核心源码 py 文件、可外链访问的 url（可选），并列出所使用的 Agent 或 LLM。
""".strip()
    st.text_area("实验 prompt", prompt_text, height=170)
    st.info("使用 Agent/LLM：Codex（GPT-5 coding agent，本地代码实现、调试与报告生成）。")

    if REPORT_PATH.exists():
        st.success(f"已生成报告：{REPORT_PATH.name}")
        st.download_button(
            "下载 PDF 实验报告",
            data=REPORT_PATH.read_bytes(),
            file_name=REPORT_PATH.name,
            mime="application/pdf",
            width="stretch",
        )
    else:
        st.warning("当前目录还没有 PDF。请在终端运行：python make_report.py")

    if HTML_REPORT_PATH.exists():
        st.download_button(
            "下载 HTML 报告（打开后可保存为 PDF）",
            data=HTML_REPORT_PATH.read_text(encoding="utf-8"),
            file_name=HTML_REPORT_PATH.name,
            mime="text/html",
            width="stretch",
        )

    st.markdown(
        """
        **Streamlit Cloud 部署提示**

        推送到 GitHub 后，在 Streamlit Community Cloud 新建应用，仓库选择本项目，Main file path 填：

        `self_supervised_streamlit/streamlit_app.py`
        """
    )
