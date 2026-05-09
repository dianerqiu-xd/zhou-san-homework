# A6 语言模型训练与对比分析平台

Week 7 随堂 Vibe 实验提交文件。

## 文件说明

- `streamlit_app.py`：可交互 Streamlit 主程序，包含四个实验模块。
- `lm_core.py`：核心代码，包含 n-gram、加一平滑、字符级 RNN 训练、GPT-2 PPL 等逻辑。
- `A6_语言模型训练与对比分析平台_可视化页面.html`：提交用静态 HTML 页面预览。
- `A6_实验报告.txt`：实验报告。
- `requirements.txt`：依赖列表。

## 运行方式

```bash
cd /Users/qiudianer/周三作业/a6
pip install -r requirements.txt
streamlit run streamlit_app.py
```

BERT 与 GPT-2 首次运行需要下载 Hugging Face 模型文件。如果本地无法联网，前两个模块和 RNN 模块仍可运行，预训练模型模块会在页面中显示加载失败原因。
