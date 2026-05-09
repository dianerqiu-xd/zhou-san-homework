# A7 Week 8 信息抽取与知识图谱构建系统

一个用于课堂演示的信息抽取 Web 应用，集成：

- 命名实体识别（NER）
- BIO 序列标注展示
- 关系抽取（RE）
- 知识图谱交互可视化（vis-network）

## 目录结构

- `app.py`：Flask Web 服务入口，提供页面和 `/api/extract` 接口。
- `ie_core.py`：核心抽取逻辑，包括实体识别、BIO 标注和关系抽取。
- `templates/index.html`：可视化 Web 页面。
- `static/style.css`：页面样式。
- `实验报告.md`、`实验报告_可下载PDF.html`、`Week 8 实验报告.pdf`、`周三作业a7.pdf`：实验报告相关文件。
- `截屏2026-04-26 21.29.11.png`、`截屏2026-04-26 21.29.21.png`：报告截图素材。

## 本地运行

```bash
cd a7
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

浏览器打开：

```text
http://localhost:8000
```

## 功能说明

1. 输入中英文文本，点击抽取按钮。
2. 系统展示实体高亮结果，并可切换查看 BIO 序列。
3. 实体关系以表格列出（Subject / Predicate / Object）。
4. 自动构建知识图谱，支持拖拽与缩放。

## 当前抽取方案

当前使用规则、词典和正则表达式实现，便于课堂观察 NER、BIO 和关系抽取的内部流程。后续可以替换为 `spaCy`、`HanLP` 或大模型 API 以提升准确率。

## 使用工具与 LLM

- AI 辅助编程工具：Codex
- LLM：GPT-5 系列
- Web 技术：Python Flask、HTML/CSS/JavaScript、vis-network.js
