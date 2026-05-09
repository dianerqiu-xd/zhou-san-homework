# Week 10 情感分析与意见挖掘平台

Streamlit 实验应用，覆盖三个模块：

1. 单文本情感极性分类与置信度仪表盘
2. 显式情感与隐式情感表达对比
3. 批量电商评论舆情挖掘与可视化仪表盘

运行方式：

```bash
streamlit run streamlit_app.py
```

默认使用 Hugging Face 模型：

```text
lxyuan/distilbert-base-multilingual-cased-sentiments-student
```

如果模型文件无法联网下载，应用会自动切换到本地中文规则兜底，保证课堂演示流程可继续运行。
