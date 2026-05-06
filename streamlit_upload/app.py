# -*- coding: utf-8 -*-
import base64
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from transformers import pipeline


MODEL_NAME = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"

GOOGLE_BLUE = "#4285F4"
GOOGLE_GREEN = "#34A853"
GOOGLE_YELLOW = "#FBBC05"
GOOGLE_RED = "#EA4335"
TEXT_DARK = "#202124"
TEXT_MUTED = "#5f6368"
SURFACE = "#ffffff"
PAGE_BG = "#f8fafd"
BORDER = "#dadce0"
BACKGROUND_IMAGE_PATH = Path(__file__).with_name("assets") / "google_mist_background.png"
BACKGROUND_IMAGE_DATA_URI = (
    f"data:image/png;base64,{base64.b64encode(BACKGROUND_IMAGE_PATH.read_bytes()).decode('ascii')}"
    if BACKGROUND_IMAGE_PATH.exists()
    else ""
)
APP_BACKGROUND = (
    f'linear-gradient(rgba(255, 255, 255, 0.46), rgba(255, 255, 255, 0.58)), url("{BACKGROUND_IMAGE_DATA_URI}")'
    if BACKGROUND_IMAGE_DATA_URI
    else f"linear-gradient(180deg, #ffffff 0%, {PAGE_BG} 42%)"
)

LABEL_DISPLAY = {
    "positive": "Positive",
    "negative": "Negative",
    "neutral": "Neutral",
    "pos": "Positive",
    "neg": "Negative",
    "neu": "Neutral",
    "1 star": "Negative",
    "2 stars": "Negative",
    "3 stars": "Neutral",
    "4 stars": "Positive",
    "5 stars": "Positive",
}

LABEL_CN = {
    "Positive": "正面",
    "Negative": "负面",
    "Neutral": "中性",
}

LABEL_COLORS = {
    "Positive": GOOGLE_GREEN,
    "Negative": GOOGLE_RED,
    "Neutral": GOOGLE_BLUE,
}


@st.cache_resource(show_spinner=False)
def load_sentiment_model():
    try:
        return pipeline("sentiment-analysis", model=MODEL_NAME)
    except Exception as exc:
        raise RuntimeError(
            "模型加载失败。请检查网络连接、Hugging Face 访问权限，或确认依赖已正确安装。"
        ) from exc


def normalize_label(label):
    raw_label = str(label).strip().lower()
    if raw_label.startswith("label_"):
        raw_label = raw_label.replace("label_", "")
    return LABEL_DISPLAY.get(raw_label, LABEL_DISPLAY.get(raw_label.split("_")[-1], raw_label.title()))


def analyze_sentiment(text):
    cleaned_text = str(text or "").strip()
    if not cleaned_text:
        return {
            "ok": False,
            "error": "请输入需要分析的评论文本。",
            "label": "Neutral",
            "confidence": 0.0,
            "raw": None,
        }

    try:
        model = load_sentiment_model()
        result = model(cleaned_text, truncation=True, max_length=512)
        if isinstance(result, list):
            result = result[0]

        label = normalize_label(result.get("label", "Neutral"))
        if label not in LABEL_CN:
            label = "Neutral"

        confidence = float(result.get("score", 0.0))
        return {
            "ok": True,
            "error": "",
            "label": label,
            "confidence": confidence,
            "raw": result,
        }
    except RuntimeError as exc:
        return {
            "ok": False,
            "error": str(exc),
            "label": "Neutral",
            "confidence": 0.0,
            "raw": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"情感分析失败：{exc}",
            "label": "Neutral",
            "confidence": 0.0,
            "raw": None,
        }


def analyze_batch(comments):
    rows = []
    for idx, comment in enumerate(comments, start=1):
        result = analyze_sentiment(comment)
        rows.append(
            {
                "序号": idx,
                "评论文本": comment,
                "情感标签": result["label"] if result["ok"] else "Error",
                "中文含义": LABEL_CN.get(result["label"], "分析失败") if result["ok"] else "分析失败",
                "置信度": round(result["confidence"], 4),
                "状态": "成功" if result["ok"] else result["error"],
            }
        )
    return pd.DataFrame(rows)


def create_gauge_chart(confidence, label):
    color = LABEL_COLORS.get(label, GOOGLE_BLUE)
    return go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            number={"suffix": "%", "font": {"size": 34, "color": TEXT_DARK}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#bdc1c6"},
                "bar": {"color": color, "thickness": 0.28},
                "bgcolor": "#f1f3f4",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "#f1f3f4"},
                    {"range": [50, 75], "color": "#e8f0fe"},
                    {"range": [75, 100], "color": "#e6f4ea"},
                ],
            },
            domain={"x": [0, 1], "y": [0, 1]},
        )
    ).update_layout(
        height=280,
        margin={"l": 12, "r": 12, "t": 10, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Arial, Microsoft YaHei, sans-serif"},
    )


def create_pie_chart(counts):
    labels = ["Positive", "Neutral", "Negative"]
    values = [int(counts.get(label, 0)) for label in labels]
    colors = [LABEL_COLORS[label] for label in labels]
    return go.Figure(
        data=[
            go.Pie(
                labels=[f"{label}（{LABEL_CN[label]}）" for label in labels],
                values=values,
                hole=0.42,
                marker={"colors": colors, "line": {"color": "#ffffff", "width": 3}},
                textinfo="label+percent",
                hovertemplate="%{label}<br>数量：%{value}<br>占比：%{percent}<extra></extra>",
            )
        ]
    ).update_layout(
        height=390,
        margin={"l": 16, "r": 16, "t": 24, "b": 24},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Arial, Microsoft YaHei, sans-serif", "color": TEXT_DARK},
        legend={
            "orientation": "h",
            "y": -0.08,
            "x": 0.5,
            "xanchor": "center",
            "font": {"color": TEXT_DARK, "size": 13},
        },
    )


def get_mock_comments():
    return [
        "手机外观很好看，系统运行也很流畅，拍照效果超出预期。",
        "物流速度正常，包装没有破损，暂时还没深度使用。",
        "耳机音质很清晰，降噪效果不错，通勤路上体验很好。",
        "屏幕亮度太低了，在阳光下根本看不清字。",
        "客服回复很慢，问题处理了两天还没有结果。",
        "价格比活动前便宜了一些，整体还算可以。",
        "电池续航很强，出门一天不用带充电宝。",
        "用了三天就开始发热，玩游戏掉帧很明显。",
        "颜色和详情页基本一致，手感也比较舒服。",
        "按键松松垮垮的，感觉做工不太可靠。",
        "功能够用，适合日常办公和上网课。",
        "收到的时候盒子有压痕，不过商品本身没有问题。",
        "洗地机清洁能力很强，家里地面干净了很多。",
        "充电速度没有宣传里说得那么快。",
        "售后主动联系并解决了问题，这点挺加分。",
    ]


def generate_dashboard_mock_comments():
    st.session_state["mock_comments"] = get_mock_comments()
    st.session_state.pop("dashboard_batch_df", None)


def set_active_page(page_name):
    st.session_state["active_page"] = page_name


st.set_page_config(
    page_title="电商评论情感分析与意见挖掘平台",
    page_icon="SA",
    layout="wide",
)

st.markdown(
    f"""
    <style>
    .stApp {{
        background: {APP_BACKGROUND};
        background-size: cover;
        background-position: center center;
        background-repeat: no-repeat;
        background-attachment: fixed;
        color: {TEXT_DARK};
        font-family: Arial, "Microsoft YaHei", sans-serif;
    }}
    .main .block-container {{
        max-width: 1180px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }}
    h1, h2, h3, p, label, span {{
        letter-spacing: 0;
    }}
    .app-header {{
        position: relative;
        overflow: hidden;
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 18px;
        padding: 1.45rem 1.65rem 1.35rem;
        box-shadow: 0 2px 7px rgba(60, 64, 67, 0.12);
        margin-bottom: 1rem;
    }}
    .app-header::before {{
        content: "";
        position: absolute;
        inset: 0 0 auto 0;
        height: 7px;
        background: linear-gradient(90deg, {GOOGLE_BLUE} 0 25%, {GOOGLE_RED} 25% 50%, {GOOGLE_YELLOW} 50% 75%, {GOOGLE_GREEN} 75% 100%);
    }}
    .header-row {{
        display: flex;
        align-items: center;
        gap: 1rem;
    }}
    .header-mark {{
        width: 58px;
        height: 58px;
        border-radius: 16px;
        background:
            linear-gradient(135deg, {GOOGLE_BLUE} 0 48%, transparent 48%),
            linear-gradient(225deg, {GOOGLE_GREEN} 0 48%, transparent 48%),
            linear-gradient(45deg, {GOOGLE_RED} 0 48%, transparent 48%),
            linear-gradient(315deg, {GOOGLE_YELLOW} 0 48%, transparent 48%);
        box-shadow: inset 0 0 0 7px #ffffff, 0 1px 4px rgba(60, 64, 67, 0.18);
        flex: 0 0 auto;
    }}
    .header-kicker {{
        color: {GOOGLE_BLUE};
        font-size: 0.86rem;
        font-weight: 700;
        margin-bottom: 0.15rem;
    }}
    .header-title {{
        color: {TEXT_DARK};
        font-size: 2rem;
        line-height: 1.22;
        font-weight: 800;
        margin: 0;
    }}
    .st-key-module_nav {{
        margin: 0.55rem 0 1.45rem;
        max-width: 1180px;
        width: 100%;
    }}
    .st-key-module_nav div[data-testid="stHorizontalBlock"] {{
        width: 100% !important;
        display: flex !important;
        gap: 0.5rem !important;
        align-items: stretch !important;
    }}
    .st-key-module_nav div[data-testid="column"] {{
        flex: 1 1 0 !important;
        width: 0 !important;
        padding-left: 0 !important;
        padding-right: 0 !important;
    }}
    .st-key-module_nav div.stButton > button {{
        min-height: 54px;
        width: 100%;
        border-radius: 13px;
        font-size: 0.98rem;
        font-weight: 800;
        display: flex;
        align-items: center;
        justify-content: center;
        text-align: center;
        white-space: normal;
        line-height: 1.25;
        box-shadow: 0 1px 4px rgba(60, 64, 67, 0.13);
    }}
    .st-key-module_nav div.stButton > button[kind="secondary"] {{
        background: {SURFACE};
        color: {TEXT_DARK};
        border: 1px solid {BORDER};
    }}
    .st-key-module_nav div.stButton > button[kind="secondary"]:hover {{
        background: #f8fbff;
        color: #174ea6;
        border-color: {GOOGLE_BLUE};
    }}
    .st-key-module_nav div.stButton > button[kind="primary"] {{
        background: #e8f0fe;
        color: #174ea6;
        border: 1px solid {GOOGLE_BLUE};
        box-shadow: inset 0 -3px 0 {GOOGLE_BLUE}, 0 1px 4px rgba(66, 133, 244, 0.18);
    }}
    .st-key-module_nav .st-key-nav_basic div.stButton > button[kind="secondary"],
    .st-key-module_nav .st-key-nav_basic button[kind="secondary"] {{
        background: {SURFACE};
        color: {TEXT_DARK};
        border-color: {BORDER};
    }}
    .st-key-module_nav .st-key-nav_basic div.stButton > button[kind="secondary"]:hover,
    .st-key-module_nav .st-key-nav_basic button[kind="secondary"]:hover {{
        background: #e8f0fe;
        color: #174ea6;
        border-color: {GOOGLE_BLUE};
        box-shadow: 0 1px 5px rgba(66, 133, 244, 0.18);
    }}
    .st-key-module_nav .st-key-nav_basic div.stButton > button[kind="primary"],
    .st-key-module_nav .st-key-nav_basic button[kind="primary"] {{
        background: #e8f0fe;
        color: #174ea6;
        border-color: {GOOGLE_BLUE};
        box-shadow: inset 0 -3px 0 {GOOGLE_BLUE}, 0 1px 5px rgba(66, 133, 244, 0.2);
    }}
    .st-key-module_nav .st-key-nav_compare div.stButton > button[kind="secondary"],
    .st-key-module_nav .st-key-nav_compare button[kind="secondary"] {{
        background: {SURFACE};
        color: {TEXT_DARK};
        border-color: {BORDER};
    }}
    .st-key-module_nav .st-key-nav_compare div.stButton > button[kind="secondary"]:hover,
    .st-key-module_nav .st-key-nav_compare button[kind="secondary"]:hover {{
        background: #fef7e0;
        color: #8a5a00;
        border-color: {GOOGLE_YELLOW};
        box-shadow: 0 1px 5px rgba(251, 188, 5, 0.22);
    }}
    .st-key-module_nav .st-key-nav_compare div.stButton > button[kind="primary"],
    .st-key-module_nav .st-key-nav_compare button[kind="primary"] {{
        background: #fef7e0;
        color: #8a5a00;
        border-color: {GOOGLE_YELLOW};
        box-shadow: inset 0 -3px 0 {GOOGLE_YELLOW}, 0 1px 5px rgba(251, 188, 5, 0.24);
    }}
    .st-key-module_nav .st-key-nav_dashboard div.stButton > button[kind="secondary"],
    .st-key-module_nav .st-key-nav_dashboard button[kind="secondary"] {{
        background: {SURFACE};
        color: {TEXT_DARK};
        border-color: {BORDER};
    }}
    .st-key-module_nav .st-key-nav_dashboard div.stButton > button[kind="secondary"]:hover,
    .st-key-module_nav .st-key-nav_dashboard button[kind="secondary"]:hover {{
        background: #e6f4ea;
        color: #137333;
        border-color: {GOOGLE_GREEN};
        box-shadow: 0 1px 5px rgba(52, 168, 83, 0.2);
    }}
    .st-key-module_nav .st-key-nav_dashboard div.stButton > button[kind="primary"],
    .st-key-module_nav .st-key-nav_dashboard button[kind="primary"] {{
        background: #e6f4ea;
        color: #137333;
        border-color: {GOOGLE_GREEN};
        box-shadow: inset 0 -3px 0 {GOOGLE_GREEN}, 0 1px 5px rgba(52, 168, 83, 0.22);
    }}
    .st-key-module_nav .st-key-nav_basic button p {{
        color: inherit !important;
    }}
    .st-key-module_nav .st-key-nav_compare button p {{
        color: inherit !important;
    }}
    .st-key-module_nav .st-key-nav_dashboard button p {{
        color: inherit !important;
    }}
    .st-key-basic_input_card {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 18px;
        box-shadow: 0 1px 5px rgba(60, 64, 67, 0.12);
        padding: 1.3rem 1.35rem 1.2rem;
    }}
    .st-key-basic_input_card div[data-testid="stVerticalBlock"] {{
        gap: 0.72rem;
    }}
    .st-key-basic_input_card .section-title {{
        margin-bottom: 0.12rem;
    }}
    .st-key-basic_input_card .section-note {{
        margin: 0 0 0.18rem;
    }}
    .st-key-basic_input_card div[data-testid="stTextArea"] {{
        margin-top: 0.05rem;
        margin-bottom: 0.18rem;
    }}
    .st-key-basic_input_card div.stButton {{
        margin-top: 0.08rem;
        margin-bottom: 0.1rem;
    }}
    .st-key-basic_input_card .small-caption {{
        display: block;
        margin-top: 0.05rem;
    }}
    .st-key-basic_result_card {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 18px;
        box-shadow: 0 1px 5px rgba(60, 64, 67, 0.12);
        padding: 1.3rem 1.35rem 1.2rem;
        min-height: 405px;
    }}
    .st-key-explicit_input_card {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 18px;
        box-shadow: 0 1px 5px rgba(60, 64, 67, 0.12);
        padding: 1.25rem 1.3rem;
    }}
    .st-key-implicit_input_card {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 18px;
        box-shadow: 0 1px 5px rgba(60, 64, 67, 0.12);
        padding: 1.25rem 1.3rem;
    }}
    .st-key-compare_button_center {{
        margin: 1.35rem 0 1.05rem;
    }}
    .st-key-compare_button_center div.stButton > button:first-child {{
        width: 100%;
        min-height: 52px;
        border-radius: 12px;
        border: 1px solid #f9ab00;
        background: {GOOGLE_YELLOW};
        color: #3c2a00 !important;
        font-size: 1rem;
        font-weight: 800;
        box-shadow: 0 2px 6px rgba(251, 188, 5, 0.28);
    }}
    .st-key-compare_button_center div.stButton > button:first-child p {{
        color: #3c2a00 !important;
        font-weight: 800;
    }}
    .st-key-compare_button_center div.stButton > button:first-child:hover {{
        border-color: #e69500;
        background: #f9ab00;
        color: #3c2a00 !important;
    }}
    .st-key-compare_result_card {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 18px;
        box-shadow: 0 1px 5px rgba(60, 64, 67, 0.12);
        padding: 1.25rem 1.35rem 1.75rem;
        margin-top: 0.25rem;
    }}
    .compare-result-title {{
        color: {TEXT_DARK};
        font-size: 1.2rem;
        font-weight: 800;
        margin-bottom: 0.85rem;
    }}
    .compare-result-grid {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 1rem;
        margin-bottom: 0.25rem;
    }}
    .compare-result-item {{
        border: 1px solid #e8eaed;
        border-radius: 14px;
        padding: 1rem 1.05rem 1.25rem;
        background: #fbfcff;
    }}
    .compare-result-type {{
        color: {TEXT_MUTED};
        font-size: 0.9rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }}
    .compare-result-label {{
        font-size: 1.45rem;
        font-weight: 850;
        margin-bottom: 0.2rem;
    }}
    .compare-result-score {{
        color: {TEXT_MUTED};
        font-size: 0.96rem;
    }}
    .compare-result-divider {{
        height: 4px;
        width: 48px;
        border-radius: 999px;
        margin-top: 0.75rem;
    }}
    .st-key-emotion_explain_card {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 18px;
        box-shadow: 0 1px 5px rgba(60, 64, 67, 0.12);
        padding: 1.1rem 1.2rem;
    }}
    .st-key-dashboard_mock_card {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 18px;
        box-shadow: 0 1px 5px rgba(60, 64, 67, 0.12);
        padding: 1.2rem 1.25rem;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }}
    .st-key-dashboard_mock_card div[data-testid="stDataFrame"] {{
        background: #ffffff;
        color: {TEXT_DARK};
    }}
    .st-key-dashboard_action_buttons {{
        margin: 0.85rem 0 0.85rem;
    }}
    .st-key-dashboard_action_buttons div.stButton > button:first-child {{
        min-height: 48px;
        border-radius: 12px;
        border: 1px solid {GOOGLE_GREEN};
        background: {GOOGLE_GREEN};
        color: #ffffff !important;
        font-size: 0.98rem;
        font-weight: 800;
        box-shadow: 0 2px 6px rgba(52, 168, 83, 0.24);
    }}
    .st-key-dashboard_action_buttons div.stButton > button:first-child p {{
        color: #ffffff !important;
        font-weight: 800;
    }}
    .st-key-dashboard_action_buttons div.stButton > button:first-child:hover {{
        border-color: #188038;
        background: #188038;
        color: #ffffff !important;
    }}
    .st-key-module_nav .st-key-nav_basic button[kind="secondary"] {{
        background: {SURFACE} !important;
        color: {TEXT_DARK} !important;
        border-color: {BORDER} !important;
    }}
    .st-key-module_nav .st-key-nav_basic button[kind="secondary"]:hover {{
        background: #e8f0fe !important;
        color: #174ea6 !important;
        border-color: {GOOGLE_BLUE} !important;
    }}
    .st-key-module_nav .st-key-nav_basic button[kind="primary"] {{
        background: #e8f0fe !important;
        color: #174ea6 !important;
        border-color: {GOOGLE_BLUE} !important;
        box-shadow: inset 0 -3px 0 {GOOGLE_BLUE}, 0 1px 5px rgba(66, 133, 244, 0.2) !important;
    }}
    .st-key-module_nav .st-key-nav_compare button[kind="secondary"] {{
        background: {SURFACE} !important;
        color: {TEXT_DARK} !important;
        border-color: {BORDER} !important;
    }}
    .st-key-module_nav .st-key-nav_compare button[kind="secondary"]:hover {{
        background: #fef7e0 !important;
        color: #8a5a00 !important;
        border-color: {GOOGLE_YELLOW} !important;
    }}
    .st-key-module_nav .st-key-nav_compare button[kind="primary"] {{
        background: #fef7e0 !important;
        color: #8a5a00 !important;
        border-color: {GOOGLE_YELLOW} !important;
        box-shadow: inset 0 -3px 0 {GOOGLE_YELLOW}, 0 1px 5px rgba(251, 188, 5, 0.24) !important;
    }}
    .st-key-module_nav .st-key-nav_dashboard button[kind="secondary"] {{
        background: {SURFACE} !important;
        color: {TEXT_DARK} !important;
        border-color: {BORDER} !important;
    }}
    .st-key-module_nav .st-key-nav_dashboard button[kind="secondary"]:hover {{
        background: #e6f4ea !important;
        color: #137333 !important;
        border-color: {GOOGLE_GREEN} !important;
    }}
    .st-key-module_nav .st-key-nav_dashboard button[kind="primary"] {{
        background: #e6f4ea !important;
        color: #137333 !important;
        border-color: {GOOGLE_GREEN} !important;
        box-shadow: inset 0 -3px 0 {GOOGLE_GREEN}, 0 1px 5px rgba(52, 168, 83, 0.22) !important;
    }}
    .st-key-module_nav button p {{
        color: inherit !important;
    }}
    .st-key-dashboard_metrics_row {{
        margin: 1rem 0 1rem;
    }}
    .st-key-dashboard_chart_card {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 18px;
        box-shadow: 0 1px 5px rgba(60, 64, 67, 0.12);
        padding: 1.2rem 1.25rem;
        margin-top: 0;
    }}
    .st-key-dashboard_table_card {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 18px;
        box-shadow: 0 1px 5px rgba(60, 64, 67, 0.12);
        padding: 1.2rem 1.25rem;
        margin-top: 0;
    }}
    .st-key-dashboard_table_card div[data-testid="stDataFrame"] {{
        background: #ffffff;
        color: {TEXT_DARK};
    }}
    .st-key-dashboard_empty_card {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 18px;
        box-shadow: 0 1px 5px rgba(60, 64, 67, 0.12);
        padding: 1.2rem 1.25rem;
        margin-top: 1rem;
    }}
    .dashboard-ready-note {{
        background: #e6f4ea;
        border: 1px solid #ceead6;
        border-radius: 12px;
        color: #137333;
        font-size: 0.96rem;
        font-weight: 650;
        padding: 0.82rem 1rem;
        margin: 0 0 1rem;
    }}
    textarea {{
        background: #ffffff !important;
        color: {TEXT_DARK} !important;
        border: 1px solid #202124 !important;
        border-radius: 4px !important;
        box-shadow: none !important;
        outline: none !important;
    }}
    textarea:focus {{
        border-color: #202124 !important;
        box-shadow: none !important;
        outline: none !important;
    }}
    .section-title {{
        color: {TEXT_DARK};
        font-size: 1.55rem;
        font-weight: 800;
        margin: 0 0 0.2rem;
    }}
    .module-step-header {{
        display: grid;
        grid-template-columns: auto minmax(0, max-content) 1fr;
        align-items: center;
        gap: 0.95rem;
        margin: 2.1rem 0 0.85rem;
    }}
    .module-step-index {{
        width: 48px;
        height: 48px;
        border-radius: 14px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #ffffff;
        font-size: 1.05rem;
        font-weight: 850;
        box-shadow: 0 2px 6px rgba(60, 64, 67, 0.18);
    }}
    .module-step-text {{
        min-width: 0;
    }}
    .module-step-kicker {{
        color: {TEXT_MUTED};
        font-size: 0.82rem;
        font-weight: 750;
        line-height: 1.25;
        margin-bottom: 0.18rem;
    }}
    .module-step-title {{
        color: {TEXT_DARK};
        font-size: 1.58rem;
        font-weight: 850;
        line-height: 1.25;
    }}
    .module-step-line {{
        height: 2px;
        border-radius: 999px;
        background: linear-gradient(90deg, rgba(66, 133, 244, 0.62), rgba(218, 220, 224, 0));
    }}
    .module-step-line-yellow {{
        background: linear-gradient(90deg, rgba(251, 188, 5, 0.78), rgba(218, 220, 224, 0));
    }}
    .module-step-line-green {{
        background: linear-gradient(90deg, rgba(52, 168, 83, 0.74), rgba(218, 220, 224, 0));
    }}
    .module-step-index-blue {{
        background: {GOOGLE_BLUE};
    }}
    .module-step-index-yellow {{
        background: {GOOGLE_YELLOW};
        color: #5f4300;
    }}
    .module-step-index-green {{
        background: {GOOGLE_GREEN};
    }}
    .section-note {{
        color: {TEXT_MUTED};
        font-size: 0.92rem;
        line-height: 1.65;
        margin: 0;
    }}
    .small-caption {{
        color: {TEXT_MUTED};
        font-size: 0.88rem;
        line-height: 1.6;
    }}
    .result-label {{
        font-size: 1.55rem;
        font-weight: 800;
        margin: 0.15rem 0 0.1rem;
    }}
    .result-score {{
        color: {TEXT_MUTED};
        font-size: 0.98rem;
    }}
    .result-empty {{
        min-height: 300px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }}
    .chip-blue, .chip-green, .chip-yellow, .chip-red {{
        display: inline-block;
        padding: 0.18rem 0.58rem;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 700;
        margin-right: 0.35rem;
    }}
    .chip-blue {{ background: #e8f0fe; color: {GOOGLE_BLUE}; }}
    .chip-green {{ background: #e6f4ea; color: {GOOGLE_GREEN}; }}
    .chip-yellow {{ background: #fef7e0; color: #b06000; }}
    .chip-red {{ background: #fce8e6; color: {GOOGLE_RED}; }}
    .st-key-emotion_explain_card .chip-blue {{
        background: #fef7e0;
        color: #b06000;
    }}
    .metric-strip {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 14px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 1px 3px rgba(60, 64, 67, 0.10);
    }}
    .metric-value {{
        font-size: 2rem;
        font-weight: 800;
        line-height: 1.1;
    }}
    .metric-name {{
        color: {TEXT_MUTED};
        font-size: 0.9rem;
        margin-top: 0.25rem;
    }}
    .st-key-basic_input_card div.stButton > button:first-child,
    .st-key-explicit_input_card div.stButton > button:first-child,
    .st-key-implicit_input_card div.stButton > button:first-child,
    div[data-testid="stVerticalBlock"] > div.stButton > button:first-child {{
        border-radius: 10px;
        border: 1px solid {GOOGLE_BLUE};
        background: {GOOGLE_BLUE};
        color: white;
        font-weight: 700;
        padding: 0.48rem 1.1rem;
        box-shadow: 0 1px 3px rgba(66, 133, 244, 0.24);
    }}
    .st-key-basic_input_card div.stButton > button:first-child:hover,
    .st-key-explicit_input_card div.stButton > button:first-child:hover,
    .st-key-implicit_input_card div.stButton > button:first-child:hover,
    div[data-testid="stVerticalBlock"] > div.stButton > button:first-child:hover {{
        border-color: #3367d6;
        background: #3367d6;
        color: white;
    }}
    .st-key-explicit_input_card div.stButton > button:first-child,
    .st-key-implicit_input_card div.stButton > button:first-child {{
        border-color: #f9ab00;
        background: {GOOGLE_YELLOW};
        color: #3c2a00 !important;
        box-shadow: 0 1px 3px rgba(251, 188, 5, 0.28);
    }}
    .st-key-explicit_input_card div.stButton > button:first-child p,
    .st-key-implicit_input_card div.stButton > button:first-child p {{
        color: #3c2a00 !important;
        font-weight: 800;
    }}
    .st-key-explicit_input_card div.stButton > button:first-child:hover,
    .st-key-implicit_input_card div.stButton > button:first-child:hover {{
        border-color: #e69500;
        background: #f9ab00;
        color: #3c2a00 !important;
    }}
    .st-key-compare_button_center div.stButton > button:first-child {{
        border-color: #f9ab00;
        background: {GOOGLE_YELLOW};
        color: #3c2a00 !important;
        box-shadow: 0 2px 6px rgba(251, 188, 5, 0.28);
    }}
    .st-key-compare_button_center div.stButton > button:first-child p {{
        color: #3c2a00 !important;
    }}
    .st-key-compare_button_center div.stButton > button:first-child:hover {{
        border-color: #e69500;
        background: #f9ab00;
        color: #3c2a00 !important;
    }}
    .st-key-dashboard_action_buttons div.stButton > button:first-child {{
        border-color: {GOOGLE_GREEN};
        background: {GOOGLE_GREEN};
        color: #ffffff !important;
        box-shadow: 0 2px 6px rgba(52, 168, 83, 0.24);
    }}
    .st-key-dashboard_action_buttons div.stButton > button:first-child p {{
        color: #ffffff !important;
    }}
    .st-key-dashboard_action_buttons div.stButton > button:first-child:hover {{
        border-color: #188038;
        background: #188038;
        color: #ffffff !important;
    }}
    @media (max-width: 760px) {{
        .header-title {{
            font-size: 1.42rem;
        }}
        .header-mark {{
            width: 46px;
            height: 46px;
            border-radius: 13px;
        }}
        .st-key-module_nav div[data-testid="stHorizontalBlock"] {{
            flex-direction: column !important;
        }}
        .st-key-module_nav div[data-testid="column"] {{
            width: 100% !important;
            flex-basis: auto !important;
        }}
        .compare-result-grid {{
            grid-template-columns: 1fr;
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="app-header">
        <div class="header-row">
            <div class="header-mark"></div>
            <div>
                <div class="header-kicker">Sentiment Analysis Dashboard</div>
                <div class="header-title">电商评论情感分析与意见挖掘平台</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.spinner("正在准备情感分析模型，首次运行可能需要下载模型文件..."):
    model_ready = True
    model_error = ""
    try:
        load_sentiment_model()
    except RuntimeError as exc:
        model_ready = False
        model_error = str(exc)

if not model_ready:
    st.error(model_error)
    st.info("依赖安装完成后，请确保当前环境可以访问 Hugging Face 模型仓库，然后重新运行应用。")

nav_options = [
    "基础情感分类与置信度量化",
    "显式情感 vs 隐式情感识别",
    "舆情挖掘与可视化仪表盘",
]
if "active_page" not in st.session_state:
    st.session_state["active_page"] = nav_options[0]

with st.container(key="module_nav"):
    nav_col_1, nav_col_2, nav_col_3 = st.columns(3, gap="small")
    with nav_col_1:
        st.button(
            "基础情感分类与置信度量化",
            key="nav_basic",
            use_container_width=True,
            type="primary" if st.session_state["active_page"] == nav_options[0] else "secondary",
            on_click=set_active_page,
            args=(nav_options[0],),
        )
    with nav_col_2:
        st.button(
            "显式情感 vs 隐式情感识别",
            key="nav_compare",
            use_container_width=True,
            type="primary" if st.session_state["active_page"] == nav_options[1] else "secondary",
            on_click=set_active_page,
            args=(nav_options[1],),
        )
    with nav_col_3:
        st.button(
            "舆情挖掘与可视化仪表盘",
            key="nav_dashboard",
            use_container_width=True,
            type="primary" if st.session_state["active_page"] == nav_options[2] else "secondary",
            on_click=set_active_page,
            args=(nav_options[2],),
        )

active_page = st.session_state["active_page"]

if active_page == "基础情感分类与置信度量化":
    st.markdown(
        """
        <div class="module-step-header">
            <div class="module-step-index module-step-index-blue">01</div>
            <div class="module-step-text">
                <div class="module-step-kicker">单条评论 · 情感标签 · 置信度</div>
                <div class="module-step-title">基础情感分类与置信度量化</div>
            </div>
            <div class="module-step-line"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<span class="chip-green">Positive</span><span class="chip-yellow">Neutral</span><span class="chip-red">Negative</span>',
        unsafe_allow_html=True,
    )
    st.write("")

    left_col, right_col = st.columns([1.05, 1], gap="large")

    with left_col:
        with st.container(key="basic_input_card"):
            st.markdown('<div class="section-title" style="font-size:1.08rem;">输入中文商品评论</div>', unsafe_allow_html=True)
            st.markdown('<p class="section-note">输入一条商品评论，系统将输出情感标签与置信度。</p>', unsafe_allow_html=True)
            basic_text = st.text_area(
                "评论文本",
                value="这款手机拍照很清晰，电池也很耐用，整体体验不错。",
                height=170,
                placeholder="例如：这款耳机音质很好，但佩戴久了有点夹耳。",
                key="basic_text",
                label_visibility="collapsed",
            )
            basic_button = st.button("分析情感", key="basic_button")
            st.markdown(
                '<div class="small-caption">模型会返回 Positive、Negative 或 Neutral，并量化当前判断的置信度。</div>',
                unsafe_allow_html=True,
            )

    with right_col:
        with st.container(key="basic_result_card"):
            if basic_button:
                basic_result = analyze_sentiment(basic_text)
                if basic_result["ok"]:
                    label = basic_result["label"]
                    color = LABEL_COLORS[label]
                    st.markdown(
                        f"""
                        <div class="small-caption">情感识别结果</div>
                        <div class="result-label" style="color:{color};">{label}（{LABEL_CN[label]}）</div>
                        <div class="result-score">Confidence Score：{basic_result["confidence"]:.4f}</div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.plotly_chart(
                        create_gauge_chart(basic_result["confidence"], label),
                        use_container_width=True,
                        config={"displayModeBar": False},
                    )
                else:
                    st.warning(basic_result["error"])
            else:
                st.markdown(
                    f"""
                    <div class="result-empty">
                        <div class="small-caption">等待分析</div>
                        <div class="result-label" style="color:{GOOGLE_BLUE};">输入评论后点击按钮</div>
                        <div class="result-score">这里会显示情感标签和置信度仪表盘。</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

elif active_page == "显式情感 vs 隐式情感识别":
    st.markdown(
        """
        <div class="module-step-header">
            <div class="module-step-index module-step-index-yellow">02</div>
            <div class="module-step-text">
                <div class="module-step-kicker">显式表达 · 隐式事实 · 对比识别</div>
                <div class="module-step-title">显式情感 vs 隐式情感识别</div>
            </div>
            <div class="module-step-line module-step-line-yellow"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(key="emotion_explain_card"):
        st.markdown(
            """
            <span class="chip-blue">显式情感</span>
            <span class="small-caption">带有明显褒贬词的表达，例如“太垃圾了”“非常好用”。</span>
            <br>
            <span class="chip-yellow">隐式情感</span>
            <span class="small-caption">没有明显情感词，但通过事实描述体现态度，例如“太阳底下看不清屏幕上的字”。</span>
            """,
            unsafe_allow_html=True,
        )
    st.write("")

    explicit_col, implicit_col = st.columns(2, gap="large")

    with explicit_col:
        with st.container(key="explicit_input_card"):
            st.markdown('<div class="section-title" style="font-size:1.08rem;">显式情感评价</div>', unsafe_allow_html=True)
            explicit_text = st.text_area(
                "显式情感评价",
                value="这屏幕画质太垃圾了，看视频很难受。",
                height=145,
                key="explicit_text",
                label_visibility="collapsed",
            )
            explicit_button = st.button("分析显式情感", key="explicit_button")
            if explicit_button:
                explicit_result = analyze_sentiment(explicit_text)
                if explicit_result["ok"]:
                    label = explicit_result["label"]
                    st.markdown(
                        f"""
                        <div class="result-label" style="color:{LABEL_COLORS[label]};">{label}（{LABEL_CN[label]}）</div>
                        <div class="result-score">Confidence Score：{explicit_result["confidence"]:.4f}</div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.warning(explicit_result["error"])

    with implicit_col:
        with st.container(key="implicit_input_card"):
            st.markdown('<div class="section-title" style="font-size:1.08rem;">隐式客观描述</div>', unsafe_allow_html=True)
            implicit_text = st.text_area(
                "隐式客观描述",
                value="在太阳底下根本看不清屏幕上的字。",
                height=145,
                key="implicit_text",
                label_visibility="collapsed",
            )
            implicit_button = st.button("分析隐式情感", key="implicit_button")
            if implicit_button:
                implicit_result = analyze_sentiment(implicit_text)
                if implicit_result["ok"]:
                    label = implicit_result["label"]
                    st.markdown(
                        f"""
                        <div class="result-label" style="color:{LABEL_COLORS[label]};">{label}（{LABEL_CN[label]}）</div>
                        <div class="result-score">Confidence Score：{implicit_result["confidence"]:.4f}</div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.warning(implicit_result["error"])

    with st.container(key="compare_button_center"):
        compare_gap_left, compare_button_col, compare_gap_right = st.columns([1.3, 1, 1.3])
        with compare_button_col:
            compare_both_clicked = st.button(
                "同时对比两类情感",
                key="compare_both_button",
                use_container_width=True,
            )

    if compare_both_clicked:
        compare_explicit = analyze_sentiment(explicit_text)
        compare_implicit = analyze_sentiment(implicit_text)
        with st.container(key="compare_result_card"):
            if compare_explicit["ok"] and compare_implicit["ok"]:
                explicit_label = compare_explicit["label"]
                implicit_label = compare_implicit["label"]
                explicit_color = LABEL_COLORS[explicit_label]
                implicit_color = LABEL_COLORS[implicit_label]
                st.markdown(
                    f"""
                    <div class="compare-result-title">两类文本情感对比结果</div>
                    <div class="compare-result-grid">
                        <div class="compare-result-item">
                            <div class="compare-result-type">显式情感评价</div>
                            <div class="compare-result-label" style="color:{explicit_color};">
                                {explicit_label}（{LABEL_CN[explicit_label]}）
                            </div>
                            <div class="compare-result-score">Confidence Score：{compare_explicit["confidence"]:.4f}</div>
                            <div class="compare-result-divider" style="background:{explicit_color};"></div>
                        </div>
                        <div class="compare-result-item">
                            <div class="compare-result-type">隐式客观描述</div>
                            <div class="compare-result-label" style="color:{implicit_color};">
                                {implicit_label}（{LABEL_CN[implicit_label]}）
                            </div>
                            <div class="compare-result-score">Confidence Score：{compare_implicit["confidence"]:.4f}</div>
                            <div class="compare-result-divider" style="background:{implicit_color};"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown('<div class="compare-result-title">两类文本情感对比结果</div>', unsafe_allow_html=True)
                if not compare_explicit["ok"]:
                    st.warning(f"显式情感评价分析失败：{compare_explicit['error']}")
                if not compare_implicit["ok"]:
                    st.warning(f"隐式客观描述分析失败：{compare_implicit['error']}")

else:
    st.markdown(
        """
        <div class="module-step-header">
            <div class="module-step-index module-step-index-green">03</div>
            <div class="module-step-text">
                <div class="module-step-kicker">模拟数据 · 批量预测 · 舆情图表</div>
                <div class="module-step-title">舆情挖掘与可视化仪表盘</div>
            </div>
            <div class="module-step-line module-step-line-green"></div>
        </div>
        <p class="section-note">先生成模拟电商评论数据，再点击批量分析执行模型预测并输出统计图表。</p>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key="dashboard_action_buttons"):
        dashboard_button_left, dashboard_button_mid, dashboard_button_right = st.columns([1, 1, 5], gap="medium")
        with dashboard_button_left:
            generate_button = st.button(
                "生成测试与舆情数据",
                key="generate_button",
                use_container_width=True,
                on_click=generate_dashboard_mock_comments,
            )
        with dashboard_button_mid:
            analyze_batch_button = st.button(
                "批量分析",
                key="dashboard_batch_button",
                use_container_width=True,
                disabled="mock_comments" not in st.session_state,
            )

    if analyze_batch_button and "mock_comments" in st.session_state:
        with st.spinner("正在执行批量舆情分析..."):
            st.session_state["dashboard_batch_df"] = analyze_batch(st.session_state["mock_comments"])

    if "mock_comments" in st.session_state:
        comments = st.session_state["mock_comments"]
        with st.container(key="dashboard_mock_card"):
            st.write("模拟评论数据")
            mock_comments_df = pd.DataFrame({"评论文本": comments})
            mock_comments_styled = mock_comments_df.style.set_properties(
                **{
                    "background-color": "#ffffff",
                    "color": TEXT_DARK,
                    "border-color": "#e8eaed",
                }
            ).set_table_styles(
                [
                    {
                        "selector": "th",
                        "props": [
                            ("background-color", "#f8fafd"),
                            ("color", TEXT_DARK),
                            ("font-weight", "700"),
                        ],
                    }
                ]
            )
            st.dataframe(mock_comments_styled, use_container_width=True, hide_index=True)

        if "dashboard_batch_df" not in st.session_state:
            st.markdown(
                '<div class="dashboard-ready-note">模拟评论数据已生成。点击“批量分析”后，将输出情感统计、口碑比例图和逐条预测结果。</div>',
                unsafe_allow_html=True,
            )
        else:
            batch_df = st.session_state["dashboard_batch_df"]

            if (batch_df["情感标签"] == "Error").any():
                first_error = batch_df.loc[batch_df["情感标签"] == "Error", "状态"].iloc[0]
                st.error(first_error)
            else:
                counts = batch_df["情感标签"].value_counts().to_dict()

                with st.container(key="dashboard_metrics_row"):
                    metric_col_1, metric_col_2, metric_col_3 = st.columns(3, gap="medium")
                    with metric_col_1:
                        st.markdown(
                            f"""
                            <div class="metric-strip">
                                <div class="metric-value" style="color:{GOOGLE_GREEN};">{counts.get("Positive", 0)}</div>
                                <div class="metric-name">Positive 正面评论</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with metric_col_2:
                        st.markdown(
                            f"""
                            <div class="metric-strip">
                                <div class="metric-value" style="color:{GOOGLE_BLUE};">{counts.get("Neutral", 0)}</div>
                                <div class="metric-name">Neutral 中性评论</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with metric_col_3:
                        st.markdown(
                            f"""
                            <div class="metric-strip">
                                <div class="metric-value" style="color:{GOOGLE_RED};">{counts.get("Negative", 0)}</div>
                                <div class="metric-name">Negative 负面评论</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                chart_col, table_col = st.columns([0.95, 1.25], gap="small")
                with chart_col:
                    with st.container(key="dashboard_chart_card"):
                        st.write("整体口碑比例分布")
                        st.plotly_chart(
                            create_pie_chart(counts),
                            use_container_width=True,
                            theme=None,
                            config={"displayModeBar": False},
                        )

                with table_col:
                    with st.container(key="dashboard_table_card"):
                        st.write("逐条预测结果")
                        batch_result_styled = batch_df[
                            ["序号", "评论文本", "情感标签", "中文含义", "置信度"]
                        ].style.set_properties(
                            **{
                                "background-color": "#ffffff",
                                "color": TEXT_DARK,
                                "border-color": "#e8eaed",
                            }
                        ).set_table_styles(
                            [
                                {
                                    "selector": "th",
                                    "props": [
                                        ("background-color", "#f8fafd"),
                                        ("color", TEXT_DARK),
                                        ("font-weight", "700"),
                                    ],
                                }
                            ]
                        )
                        st.dataframe(
                            batch_result_styled,
                            use_container_width=True,
                            hide_index=True,
                        )
    else:
        with st.container(key="dashboard_empty_card"):
            st.markdown(
                f"""
                <div class="result-empty">
                    <div class="small-caption">尚未生成测试数据</div>
                    <div class="result-label" style="color:{GOOGLE_GREEN};">点击按钮开始批量分析</div>
                    <div class="result-score">系统会展示评论列表、三类情感计数、Pie Chart 和逐条分析表格。</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
