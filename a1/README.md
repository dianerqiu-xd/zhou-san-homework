# A1 多面手中文词法分析 Web 应用

这是一个用于 NLP 课堂作业的 Streamlit Web 应用，将“词语规范化、中文分词、词频统计、词性标注、多算法分词对比”串联到一个可视化页面中。

## 功能

- 输入一段中文长文本。
- 文本规范化：全角转半角、Unicode 规范化、繁体转简体、特殊符号清洗。
- 中文分词：使用 `jieba` 精确模式展示分词结果。
- 词频统计：统计高频词并用页面内置柱状图展示 Top 5。
- 多算法对比：比较 `jieba` 精确模式、全模式、搜索引擎模式和正向最大匹配。
- 词性标注：使用 `jieba.posseg`，并按名词、动词、形容词等类别着色。

## 本地运行

```bash
cd a1_chinese_lexical_streamlit
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

运行后浏览器打开：

```text
http://localhost:8501
```

## 上传 GitHub

```bash
git add a1_chinese_lexical_streamlit
git commit -m "Add A1 Chinese lexical Streamlit app"
git push
```

## 部署到 Streamlit Community Cloud 获取 URL

1. 打开 [Streamlit Community Cloud](https://share.streamlit.io/)。
2. 选择 `New app`。
3. 选择 GitHub 仓库和分支。
4. `Main file path` 填写：

```text
a1_chinese_lexical_streamlit/streamlit_app.py
```

5. 点击 `Deploy`，构建成功后会得到形如 `https://你的应用名.streamlit.app` 的公开 URL。

如果 Cloud 使用了过新的 Python 版本导致第三方库报错，可以在部署页面的 `Advanced settings` 中选择 Python 3.11 或 3.12 后重新部署。

## 目录结构

```text
a1_chinese_lexical_streamlit/
├── .streamlit/config.toml
├── README.md
├── nlp_core.py
├── requirements.txt
└── streamlit_app.py
```
