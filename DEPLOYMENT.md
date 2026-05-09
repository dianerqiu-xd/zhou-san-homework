# 周三作业 A1-A9 云端部署说明

这个目录已经整理成一个 Streamlit 多页面总应用，可以通过一个公网 URL 展示 A1 到 A9 的交互效果。

## 部署方式

1. 把 `/Users/qiudianer/周三作业` 上传到 GitHub 仓库。
2. 打开 Streamlit Community Cloud，新建 app。
3. Repository 选择刚上传的仓库。
4. Branch 选择 `main`。
5. Main file path 填：

```text
Home.py
```

部署完成后，Streamlit Cloud 会生成一个公开 URL。以后只需要打开这个 URL，不需要在本地运行。

## 为什么不是 GitHub Pages

这 9 个作业主要是 Python/Streamlit app。GitHub Pages 只能托管静态网页，不能执行 Python，所以不能直接展示这些交互页面。GitHub 负责保存代码，Streamlit Cloud 负责在线运行代码并提供 URL。

## 入口文件

- `Home.py`：A1-A9 汇总首页。
- `pages/`：Streamlit 多页面入口。
- `streamlit_runner.py`：让每个原作业在自己的目录上下文里运行，避免同名模块冲突。
- `requirements.txt`：Streamlit Cloud 的统一依赖。

## 注意事项

A4、A6、A8、A9 会在首次使用部分模型功能时下载 Hugging Face 模型，首次打开可能较慢。如果云端资源不足，这些页面里的规则或轻量 fallback 仍可用于课堂展示。
