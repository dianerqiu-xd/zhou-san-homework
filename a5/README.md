# A5 篇章分析综合平台

这是 Week 6 随堂 Vibe 实验作业，使用 Streamlit 构建一个包含三个模块的交互式 Web 系统：

- 模块 1：EDU 话语分割，对比 spaCy 规则基线与 NeuralEDUSeg RST 数据集真实标注。
- 模块 2：PDTB 浅层篇章分析，抽取显式连接词并划分 Arg1 / Arg2。
- 模块 3：指代消解可视化，优先使用 fastcoref 输出 Coreference Clusters，并用同色高亮 Mention。

## 本地运行

```bash
cd /Users/qiudianer/周三作业/a5
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

打开浏览器访问：

```text
http://localhost:8501
```

说明：`requirements.txt` 已包含 `en_core_web_sm` 的 GitHub wheel，部署到 Streamlit Community Cloud 时不需要再手动运行 `python -m spacy download en_core_web_sm`。第一次运行 fastcoref 可能需要下载神经网络模型；如果当前环境无法下载或安装，页面会自动切换到规则降级版，以保证实验概念仍可展示。

## GitHub + Streamlit Cloud 部署

推荐方式：把 `a5` 文件夹作为一个单独 GitHub 仓库上传，或把整个作业仓库上传后在 Streamlit Cloud 中指定子目录入口。

部署时填写：

```text
Repository: 你的 GitHub 仓库
Branch: main
Main file path: a5/streamlit_app.py
Python version: 3.11
```

如果你只上传 `a5` 文件夹作为仓库根目录，则入口改为：

```text
Main file path: streamlit_app.py
Python version: 3.11
```

Streamlit Cloud 会读取 `a5/requirements.txt` 安装依赖。若 fastcoref 因云端内存或模型下载限制不可用，应用仍会打开，并在第三个模块显示规则降级版指代消解。

## 提交文件

- `streamlit_app.py`：交互式 Web 页面入口。
- `discourse_core.py`：EDU 数据抓取解析、规则分割、PDTB 抽取、fastcoref/规则指代消解逻辑。
- `A5_篇章分析综合平台_可视化页面.html`：可直接打开的静态展示页。
- `A5_实验报告.txt`：实验报告文本版。
- `requirements.txt`：依赖列表。

## 工具与 LLM

- 编程工具：Codex
- LLM：Codex GPT-5
- 主要库：Streamlit、spaCy、requests、fastcoref、pandas
