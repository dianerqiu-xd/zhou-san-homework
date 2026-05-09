# A2 句法双引擎透视仪与歧义侦探

这是一个用于 NLP Week 3 随堂实验的 Streamlit Web 应用。它把同一句话放进两个视角：

- 依存句法：使用 `spaCy` + `displaCy` 渲染依存弧 SVG。
- 成分句法：使用 `NLTK CFG` 生成课堂示例的候选成分树，并用自绘 SVG 展示。
- 核心论元提取：抽取 `nsubj`、`dobj`、`obj`、`pobj`、`ROOT` 等依存关系并展示表格。

默认句子：

```text
The boy saw the man with the telescope.
```

## 本地运行

```bash
cd /Users/qiudianer/周三作业/a2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

`requirements.txt` 已经预装英文 `en_core_web_sm` 模型，部署到 Streamlit Cloud 时不需要在页面运行阶段再下载模型。中文模型仅作为拓展选项；如果未安装，页面会显示提示并切换为基础分词兜底。

运行后 Streamlit 会给出本地 URL，通常是：

```text
http://localhost:8501
```

## 上传 GitHub

在作业总目录执行：

```bash
git add a2
git commit -m "Add A2 syntax parser Streamlit app"
git push
```

## 部署到 Streamlit Community Cloud 获取公开 URL

1. 打开 [Streamlit Community Cloud](https://share.streamlit.io/)。
2. 选择 `New app`。
3. 绑定你的 GitHub 仓库和分支。
4. `Main file path` 填写：

```text
a2/streamlit_app.py
```

5. 点击 `Advanced settings`，Python version 建议选 `3.11` 或 `3.12`。
6. 点击 `Deploy`，部署成功后会得到形如 `https://你的应用名.streamlit.app` 的公开 URL。

如果日志里出现 `a1_chinese_lexical_streamlit/streamlit_app.py`，说明部署入口选到了 A1 旧作业。请在 App settings 里把 `Main file path` 改成 `a2/streamlit_app.py`，或删除旧 app 后重新部署。

## 提交物清单

- `streamlit_app.py`：源代码，包含详细中文注释。
- `requirements.txt`：依赖清单。
- `侦探报告.md`：100-200 字实验报告，可直接提交。
- Web 应用截图：运行应用后自行截图上传教学系统。
