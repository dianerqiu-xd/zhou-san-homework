# 周三作业 A1-A9 汇总展示

这个仓库把周三自然语言处理 A1 到 A9 作业整理成一个 Streamlit 多页面应用。

## 本地运行

```bash
streamlit run Home.py
```

## 云端部署

在 Streamlit Community Cloud 新建 app：

- Repository：本仓库
- Branch：`main`
- Main file path：`Home.py`

部署完成后，Streamlit Cloud 生成的 URL 就是九个作业页面的统一访问入口。

## 页面结构

- `Home.py`：总入口
- `pages/`：A1-A9 多页面入口
- `a1/` 到 `a9/`：每次作业的原始代码与报告
- `streamlit_runner.py`：为每个作业切换独立运行上下文，避免同名模块冲突
