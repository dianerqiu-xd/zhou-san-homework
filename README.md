# Week 8 IE + KG 实验系统

一个用于课堂演示的信息抽取 Web 应用，集成：
- 命名实体识别（NER）
- BIO 序列标注展示
- 关系抽取（RE）
- 知识图谱交互可视化（vis-network）

## 目录结构

- `app.py`：Flask 服务入口
- `ie_core.py`：核心抽取逻辑（实体、BIO、关系）
- `templates/index.html`：前端页面
- `static/style.css`：样式
- `实验报告.md`：可提交报告文本

## 运行方式

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

浏览器打开：
- http://127.0.0.1:8000

## 功能说明

1. 输入中英文文本，点击“抽取并构建图谱”。
2. 系统展示实体高亮结果，并可切换查看 BIO 序列。
3. 实体关系以表格列出（Subject / Predicate / Object）。
4. 自动构建知识图谱，支持拖拽与缩放。

## 当前抽取方案

- 为课堂实验目的，当前使用**规则/词典 + 正则**实现（可解释、易观察）。
- 后续可替换为 `spaCy`、`HanLP` 或大模型 API 获取更高准确率。

## 部署到 Render（公网可访问）

项目已包含部署文件：
- `Procfile`
- `render.yaml`

按下面步骤操作即可：

1. 将项目上传到 GitHub（新建一个仓库后 push）。  
2. 打开 [Render](https://render.com/) 并登录。  
3. 进入 `New +` -> `Web Service` -> 连接你的 GitHub 仓库。  
4. Render 会自动读取配置；若需要手动填写：
   - Environment: `Python`
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `gunicorn app:app`
5. 点击 `Create Web Service`，等待部署完成。  
6. 部署成功后会得到一个 `https://xxx.onrender.com` 链接，其他人可以直接访问。  
