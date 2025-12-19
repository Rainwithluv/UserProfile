import pandas as pd
import json
import time
from llm import ask_siliconflow, extract_json_from_text

WINDOW_FILE = r"D:\code_VScode\python\用户画像\data\user_windows.csv"
OUT_FILE = r"D:\code_VScode\python\用户画像\data\tag.xlsx"

# =========================
# 1. 兴趣标签空间（固定！）
# =========================
INTEREST_LABELS = [
    "科技资讯", "教育", "医疗健康",
    "校园生活", "学习方法", "汽车", "宠物", "育儿",
    "生活分享", "个人成长", "动漫", "摄影", "星座",
    "娱乐影视", "音乐", "游戏", "旅游", "美食",
    "阅读写作", "知识分享", "明星", "情感",
    "健身运动", "时尚穿搭", "美容护肤",
    "时事评论", "搞笑", "体育", "艺术", "历史"
]
LABEL_SET = set(INTEREST_LABELS)

# =========================
# 2. Prompt 构造
# =========================
def build_window_prompt(texts: str) -> str:
    return f"""
你是一名用户兴趣分析专家。

下面是某用户在一个时间窗口内发布的多条文本，请根据这些文本判断该时间窗口内用户的主要兴趣方向。

【兴趣标签空间】：
{INTEREST_LABELS}

要求：
1. 只能从以上标签中选择兴趣
2. 精确选择 3-5 个最相关的标签
3. 不允许新增、改写、合并或缩写标签
4. 输出必须严格符合 JSON 格式
5. 不允许出现任何解释性文字或额外内容

文本内容：
{texts}

请仅输出 JSON，不要输出任何思考过程，格式示例：
{{"interests": ["美食", "生活分享", "宠物"]}}
"""

# =========================
# 3. 主流程（实时保存 Excel）
# =========================
def run_llm_for_windows():
    df = pd.read_csv(WINDOW_FILE)
    records = []

    # 如果已有输出文件，则先读取，避免重复处理
    try:
        out_df = pd.read_excel(OUT_FILE)
        processed = set(zip(out_df["uid"].astype(str), out_df["window_id"].astype(int)))
    except FileNotFoundError:
        out_df = pd.DataFrame(columns=["uid", "window_id", "tag"])
        processed = set()

    for idx, row in df.iterrows():
        uid = str(row["uid"])
        window_id = int(row["window_id"])
        texts = str(row["texts"])

        if (uid, window_id) in processed:
            continue  # 已处理过

        prompt = build_window_prompt(texts)
        raw = ask_siliconflow(prompt)

        try:
            parsed = extract_json_from_text(raw)
            interests = parsed.get("interests", [])

            # -------- 标签合法性过滤 --------
            interests = [x for x in interests if x in LABEL_SET]

        except Exception as e:
            print(f"[ERROR] uid={uid} window={window_id}: {e}")
            interests = []

        # 追加记录
        records.append({
            "uid": uid,
            "window_id": window_id,
            "tag": ", ".join(interests)
        })

        # 实时保存 Excel
        if records:
            temp_df = pd.DataFrame(records)
            out_df = pd.concat([out_df, temp_df], ignore_index=True)
            out_df.to_excel(OUT_FILE, index=False)
            records = []  # 清空缓存

        time.sleep(0.2)  # 避免过快调用

    print(f"🎉 窗口兴趣提取完成，已保存至 {OUT_FILE}")
    return out_df

# =========================
# 4. 显示每个用户最后窗口的兴趣
# =========================
def show_user_predictions(df: pd.DataFrame):
    print("\n================ 用户兴趣预测结果 ================\n")
    for uid, g in df.groupby("uid"):
        g = g.sort_values("window_id")
        last_tags = g.iloc[-1]["tag"]
        print(f"用户 {uid} 下一阶段兴趣预测：{last_tags if last_tags else '无'}")

if __name__ == "__main__":
    df_out = run_llm_for_windows()
    show_user_predictions(df_out)
