# 电商评论情感分析与意见挖掘平台

这是一个可部署到 Streamlit Community Cloud 的 Streamlit 项目。

## 文件结构

```text
app.py
requirements.txt
assets/
  google_mist_background.png
.streamlit/
  config.toml
```

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud 设置

- Main file path: `app.py`
- Python version: `3.12`
- Requirements file: `requirements.txt`

首次运行时会从 Hugging Face 下载情感分析模型，加载时间可能会稍长。
