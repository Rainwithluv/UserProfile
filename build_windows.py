import pandas as pd

WINDOW_SIZE = 10

def build_windows(post_file=r"D:\code_VScode\python\用户画像\data\文本.xlsx", out_file=r"D:\code_VScode\python\用户画像\data\user_windows.csv"):
    df = pd.read_excel(post_file, engine="openpyxl")

    df["uid"] = df["uid"].astype(str)
    df = df.sort_values(by=["uid", "日期"])

    records = []

    for uid, g in df.groupby("uid"):
        g = g.reset_index(drop=True)
        texts = g["内容"].tolist()

        for i in range(0, len(texts) - WINDOW_SIZE + 1, WINDOW_SIZE):
            window_texts = texts[i:i+WINDOW_SIZE]
            records.append({
                "uid": uid,
                "window_id": i // WINDOW_SIZE,
                "texts": "\n".join(window_texts)
            })

    out = pd.DataFrame(records)
    out.to_csv(out_file, index=False, encoding="utf-8-sig")
    print(f"✅ 已生成 {len(out)} 个时间窗口 -> {out_file}")

if __name__ == "__main__":
    build_windows()
