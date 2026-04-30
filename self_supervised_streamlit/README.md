# 自监督图像实验室：RotNet + Mini-MAE

这是一个用于课程实验的 Streamlit Web 应用，展示两个轻量自监督学习示例：

- RotNet 旋转预测：把图像旋转为 0/90/180/270 四类，用旋转角作为伪标签训练分类器。
- Mini-MAE 遮挡重建：随机遮挡图像 patch，训练小型自编码器重建原图。

应用支持交互调整训练轮数、学习率、遮挡比例、patch 大小和隐向量维度，并展示输入图像、变换/遮挡图像、模型输出、loss 和 accuracy 曲线。

## 文件说明

- `streamlit_app.py`：Streamlit 交互应用入口。
- `ssl_core.py`：核心自监督学习源码，包含数据生成、RotNet 和 Mini-MAE。
- `make_report.py`：生成 PDF 实验报告和图表素材。
- `自监督图像实验报告.pdf`：实验报告，生成后可直接提交。
- `report_assets/`：报告中使用的可视化图表。

## 本地运行

```bash
cd self_supervised_streamlit
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

打开浏览器访问：

```text
http://localhost:8501
```

## 生成实验报告

```bash
cd self_supervised_streamlit
python make_report.py
```

生成文件：

```text
自监督图像实验报告.pdf
```

## 部署到 Streamlit Community Cloud

将本项目推送到 GitHub 后，在 Streamlit Community Cloud 新建应用：

- Repository：选择当前 GitHub 仓库
- Branch：选择推送分支
- Main file path：`self_supervised_streamlit/streamlit_app.py`

部署完成后即可得到 `https://xxx.streamlit.app` 外链。

## 使用的 Agent / LLM

- Codex（GPT-5 coding agent）：代码实现、调试、可视化和报告生成。
