from __future__ import annotations

import os
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ssl_streamlit_matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ssl_core import (
    ROTATION_LABELS,
    summarize_mask_results,
    train_masked_autoencoder,
    train_rotation_classifier,
)


APP_DIR = Path(__file__).resolve().parent
ASSET_DIR = APP_DIR / "report_assets"
PDF_PATH = APP_DIR / "自监督图像实验报告.pdf"

PROMPT_TEXT = """
Vibe Coding
1. 实现一个图像变换类自监督学习示例，如旋转预测、拼图重排、图像补全或颜色化；
2. 实现一个 MAE 或 SimCLR 的简化示例，如图像遮挡重建，或基于数据增强的正负样本对比学习；
3. 可视化输入图像、变换/遮挡后的图像、模型输出结果，并简单展示 loss 或准确率变化；
4. 简单对比两种设置的效果，如不同遮挡比例、不同数据增强方式、训练前后效果对比；
5. 实现成一个桌面 app 或 web 应用的形式，需要有交互操作；
6. 提交 PDF 实验报告、核心源码 py 文件、可外链访问的 url（可选）。
PS：列出所使用的 Agent 或 LLM。
""".strip()


def save_rotation_figure(result: dict[str, object], path: Path) -> None:
    sample_images = result["sample_images"]
    final_probs = result["final_probs"]
    preds = final_probs.argmax(axis=1)

    fig, axes = plt.subplots(2, 4, figsize=(11, 5.8))
    for i in range(4):
        axes[0, i].imshow(sample_images[i])
        axes[0, i].set_title(f"input rot {ROTATION_LABELS[i]}, pred {ROTATION_LABELS[preds[i]]}")
        axes[0, i].axis("off")

        axes[1, i].bar(ROTATION_LABELS, final_probs[i], color=["#2563eb", "#16a34a", "#f59e0b", "#dc2626"])
        axes[1, i].set_ylim(0, 1)
        axes[1, i].set_title("final probability")
        axes[1, i].tick_params(axis="x", labelrotation=0)
    fig.suptitle("RotNet self-supervised rotation prediction", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_mae_figure(results: list[dict[str, object]], path: Path) -> None:
    fig, axes = plt.subplots(len(results), 3, figsize=(9, 3.2 * len(results)))
    if len(results) == 1:
        axes = axes[None, :]

    for row, result in enumerate(results):
        ratio = float(result["mask_ratio"])
        titles = [f"original ({ratio:.0%} mask)", "masked input", "reconstruction"]
        images = [result["sample_original"], result["sample_masked"], result["final_recon"]]
        for col, (title, image) in enumerate(zip(titles, images)):
            axes[row, col].imshow(image)
            axes[row, col].set_title(title)
            axes[row, col].axis("off")
    fig.suptitle("Mini-MAE masked image reconstruction", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_loss_figure(rotation_result: dict[str, object], mae_results: list[dict[str, object]], path: Path) -> None:
    rot_history = pd.DataFrame(rotation_result["history"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    axes[0].plot(rot_history["epoch"], rot_history["train_loss"], label="train")
    axes[0].plot(rot_history["epoch"], rot_history["val_loss"], label="val")
    axes[0].set_title("RotNet loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    axes[1].plot(rot_history["epoch"], rot_history["train_acc"], label="train")
    axes[1].plot(rot_history["epoch"], rot_history["val_acc"], label="val")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("RotNet accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend()

    for result in mae_results:
        hist = pd.DataFrame(result["history"])
        axes[2].plot(hist["epoch"], hist["sample_masked_mse"], label=f"{float(result['mask_ratio']):.0%} mask")
    axes[2].set_title("Mini-MAE masked MSE")
    axes[2].set_xlabel("epoch")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def scaled_image(path: Path, width: float) -> RLImage:
    with PILImage.open(path) as image:
        w, h = image.size
    return RLImage(str(path), width=width, height=width * h / w)


def paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(text).replace("\n", "<br/>"), style)


def build_pdf(rotation_result: dict[str, object], mae_results: list[dict[str, object]], assets: dict[str, Path]) -> None:
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    styles = getSampleStyleSheet()
    normal = ParagraphStyle("CNBody", parent=styles["Normal"], fontName="STSong-Light", fontSize=10.5, leading=16)
    title = ParagraphStyle("CNTitle", parent=styles["Title"], fontName="STSong-Light", fontSize=20, leading=26)
    h2 = ParagraphStyle("CNH2", parent=styles["Heading2"], fontName="STSong-Light", fontSize=14, leading=20)

    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )
    story = []
    story.append(Paragraph("图像自监督学习实验报告", title))
    story.append(paragraph("日期：2026-04-30<br/>应用形式：Streamlit Web App<br/>核心源码：streamlit_app.py、ssl_core.py", normal))
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("一、Prompt 文本", h2))
    story.append(paragraph(PROMPT_TEXT, normal))

    story.append(Paragraph("二、实验设计", h2))
    story.append(
        paragraph(
            "本实验实现两个自监督任务。RotNet 将无标签图像旋转为 0、90、180、270 四类，并把旋转角作为伪标签训练分类器；Mini-MAE 随机遮挡图像 patch，用遮挡图像预测原图，在被遮挡区域计算重建 MSE。两个任务都使用 NumPy 实现轻量训练，便于在 Streamlit 中交互运行。",
            normal,
        )
    )

    story.append(Paragraph("三、可视化结果截图/图表", h2))
    story.append(paragraph("RotNet 输入图像、旋转变换图像与模型输出概率：", normal))
    story.append(scaled_image(assets["rotation"], width=16.2 * cm))
    story.append(Spacer(1, 0.15 * cm))
    story.append(paragraph("Mini-MAE 原图、遮挡输入与重建输出：", normal))
    story.append(scaled_image(assets["mae"], width=15.5 * cm))
    story.append(Spacer(1, 0.15 * cm))
    story.append(paragraph("训练过程中的 loss / accuracy 变化：", normal))
    story.append(scaled_image(assets["loss"], width=16.2 * cm))

    story.append(Paragraph("四、两种设置对比", h2))
    rows = [["遮挡比例", "最终遮挡区域 MSE", "最终整图 MSE"]]
    for row in summarize_mask_results(mae_results):
        rows.append([row["mask_ratio"], f"{row['final_masked_mse']:.4f}", f"{row['final_full_mse']:.4f}"])
    table = Table(rows, colWidths=[4 * cm, 5 * cm, 5 * cm])
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "STSong-Light"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#94a3b8")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(table)
    story.append(
        paragraph(
            "从实验结果看，遮挡比例较低时，可见上下文更多，重建误差通常更小；遮挡比例提高后，模型需要补全的信息更多，MSE 上升。RotNet 的准确率随训练轮数上升，说明旋转预测能够从图像变换中构造有效的自监督信号。",
            normal,
        )
    )

    story.append(Paragraph("五、小结与 Agent/LLM", h2))
    story.append(
        paragraph(
            "本实验用一个可交互 Web 应用展示了两类自监督学习思路：分类式预训练任务 RotNet，以及重建式预训练任务 Mini-MAE。应用支持调整训练轮数、学习率、遮挡比例、patch 大小和隐向量维度，并可上传图片观察重建效果。使用的 Agent/LLM：Codex（GPT-5 coding agent），负责代码生成、调试、可视化和报告生成。",
            normal,
        )
    )

    doc.build(story)


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    rotation_result = train_rotation_classifier(base_count=88, epochs=18, lr=0.85, seed=42)
    mae_25 = train_masked_autoencoder(image_count=96, mask_ratio=0.25, epochs=22, seed=67)
    mae_60 = train_masked_autoencoder(image_count=96, mask_ratio=0.60, epochs=22, seed=642)
    mae_results = [mae_25, mae_60]

    assets = {
        "rotation": ASSET_DIR / "rotation_prediction.png",
        "mae": ASSET_DIR / "mae_reconstruction.png",
        "loss": ASSET_DIR / "loss_curves.png",
    }
    save_rotation_figure(rotation_result, assets["rotation"])
    save_mae_figure(mae_results, assets["mae"])
    save_loss_figure(rotation_result, mae_results, assets["loss"])
    build_pdf(rotation_result, mae_results, assets)
    print(f"PDF generated: {PDF_PATH}")


if __name__ == "__main__":
    main()
