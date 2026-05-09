# A4 深层语义分析平台

这是 Week 5 随堂 Vibe 实验作业，实现了一个 Streamlit Web 应用：

- 模块 1：词义消歧 WSD，对比 NLTK Lesk 传统方法与 BERT 上下文词向量。
- 模块 2：语义角色标注 SRL，使用 spaCy 依存句法分析和启发式规则抽取 A0、Predicate、A1、AM-LOC、AM-TMP。

## 本地运行

```bash
cd /Users/qiudianer/周三作业/a4
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run streamlit_app.py
```

打开浏览器访问：

```text
http://localhost:8501
```

说明：第一次运行 BERT 模块时，`transformers` 会加载 `bert-base-uncased`。如果本地没有缓存，需要联网下载模型。

## 提交文件

- `streamlit_app.py`：交互式 Web 页面核心代码。
- `semantic_core.py`：WSD、BERT 向量、SRL 抽取和依存图渲染逻辑。
- `A4_深层语义分析平台_可视化页面.html`：可直接打开的 HTML 展示页。
- `A4_实验报告.txt`：实验报告文本版。
- `requirements.txt`：依赖列表。

## 工具与 LLM

- 编程工具：Codex
- LLM：Codex GPT-5
- 主要库：Streamlit、NLTK、spaCy、Hugging Face Transformers、PyTorch
