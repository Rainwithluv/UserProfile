# train_interest_predictor.py
# -*- coding: utf-8 -*-

import json
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# =========================
# 0. 设备
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# 1. 兴趣标签空间（固定，与LLM部分保持一致）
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

# 修复原标签空间的语法错误（缺少逗号导致的标签合并问题）
# 重新构建标签映射，确保与LLM部分完全一致
label2id = {l: i for i, l in enumerate(INTEREST_LABELS)}
id2label = {i: l for l, i in label2id.items()}
NUM_LABELS = len(INTEREST_LABELS)

# =========================
# 2. 数据集（适配Excel文件，处理逗号分隔的标签）
# =========================
class InterestSequenceDataset(Dataset):
    """
    输入：过去 T 个窗口的兴趣（多标签）
    输出：下一个窗口的兴趣（多标签）
    支持Excel/CSV文件，字段：uid, window_id, tag（逗号分隔的标签）
    """

    def __init__(self, data_file, history_len=3):
        self.samples = []
        # 自动识别文件格式（Excel/CSV）
        if data_file.endswith('.xlsx'):
            df = pd.read_excel(data_file)
        else:
            df = pd.read_csv(data_file)

        # 处理标签列，将逗号分隔的字符串转为标签列表
        def process_tag(tag_str):
            if pd.isna(tag_str) or tag_str.strip() == "":
                return []
            # 分割逗号分隔的标签，去除空格
            return [tag.strip() for tag in tag_str.split(',')]

        for uid, g in df.groupby("uid"):
            # 按窗口ID排序，保证时序性
            g = g.sort_values("window_id")
            # 处理每个窗口的标签
            interests_seq = [process_tag(x) for x in g["tag"].tolist()]

            # 生成训练样本：历史history_len个窗口 -> 下一个窗口
            for i in range(len(interests_seq) - history_len):
                history = interests_seq[i:i + history_len]
                target = interests_seq[i + history_len]
                self.samples.append((history, target))

    def encode(self, labels):
        """将标签列表编码为二值张量"""
        vec = torch.zeros(NUM_LABELS, dtype=torch.float32)
        for l in labels:
            if l in label2id:
                vec[label2id[l]] = 1.0
        return vec

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        history, target = self.samples[idx]

        # 编码历史标签和目标标签
        hist_vec = torch.stack([self.encode(x) for x in history])  # [T, L]
        target_vec = self.encode(target)                           # [L]

        return hist_vec, target_vec

# =========================
# 3. LSTM 模型（保持原结构，优化数据类型）
# =========================
class InterestLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        # x: [B, T, L] (batch_size, history_len, num_labels)
        _, (h, _) = self.lstm(x)  # h: [1, B, hidden_dim]
        logits = self.fc(h[-1])   # logits: [B, L]
        return logits

# =========================
# 4. 训练函数（增加参数配置，优化训练过程）
# =========================
def train_model(data_file, history_len=3, epochs=10, batch_size=16, lr=1e-3):
    """
    训练LSTM模型
    :param data_file: 标签数据文件路径（xlsx/csv）
    :param history_len: 历史窗口长度
    :param epochs: 训练轮数
    :param batch_size: 批次大小
    :param lr: 学习率
    :return: 训练好的模型
    """
    dataset = InterestSequenceDataset(data_file, history_len=history_len)
    # 若数据集为空，给出提示
    if len(dataset) == 0:
        raise ValueError("数据集为空，请检查数据文件或历史窗口长度设置")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = InterestLSTM(NUM_LABELS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()  # 多标签分类损失

    print(f"开始训练模型，数据集大小：{len(dataset)}，批次大小：{batch_size}，训练轮数：{epochs}")
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            # 前向传播
            logits = model(x)
            loss = criterion(logits, y)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # 打印每轮损失
        avg_loss = total_loss / len(loader)
        print(f"Epoch [{epoch + 1}/{epochs}] | Average Loss: {avg_loss:.4f}")

    return model, history_len

# =========================
# 5. 推理函数（适配新的标签格式，优化预测逻辑）
# =========================
def predict_next_interest(model, history_labels, history_len=3, top_k=5):
    """
    预测用户下一个窗口的兴趣标签
    :param model: 训练好的模型
    :param history_labels: 历史标签列表（每个元素是标签列表）
    :param history_len: 历史窗口长度（需与训练时一致）
    :param top_k: 预测返回的标签数量
    :return: 预测的标签列表
    """
    model.eval()

    # 确保历史标签长度符合要求，不足则补空标签
    if len(history_labels) < history_len:
        # 补空标签（空列表）
        padding = [[] for _ in range(history_len - len(history_labels))]
        history_labels = padding + history_labels
    # 取最后history_len个标签
    history_labels = history_labels[-history_len:]

    with torch.no_grad():
        # 编码历史标签
        hist_vec = torch.stack([
            torch.tensor([1.0 if l in h else 0.0 for l in INTEREST_LABELS], dtype=torch.float32)
            for h in history_labels
        ]).unsqueeze(0).to(device)  # [1, T, L]

        # 前向传播获取预测logits
        logits = model(hist_vec)
        probs = torch.sigmoid(logits)[0]  # 转为概率值 [L]

        # 取概率最高的top_k个标签
        top_probs, top_ids = probs.topk(min(top_k, NUM_LABELS))
        # 过滤概率为0的标签（可选）
        pred_labels = [id2label[i.item()] for i, p in zip(top_ids, top_probs) if p > 0.0]

    return pred_labels

# =========================
# 6. 主程序（适配LLM的Excel输出，处理所有用户的预测）
# =========================
if __name__ == "__main__":
    # 配置文件路径（与LLM部分的输出文件一致）
    TAG_FILE = r"D:\code_VScode\python\用户画像\data\tag.xlsx"
    # 训练参数配置
    HISTORY_LEN = 3  # 历史窗口长度，可调整
    EPOCHS = 10
    BATCH_SIZE = 16
    TOP_K = 5  # 预测返回的标签数量（与LLM要求的3-5个一致）

    try:
        # 训练模型
        model, history_len = train_model(
            data_file=TAG_FILE,
            history_len=HISTORY_LEN,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE
        )

        # 读取标签数据，进行预测
        if TAG_FILE.endswith('.xlsx'):
            df = pd.read_excel(TAG_FILE)
        else:
            df = pd.read_csv(TAG_FILE)

        print("\n========= 用户下一窗口兴趣预测结果 =========\n")

        # 处理每个用户的预测
        for uid, g in df.groupby("uid"):
            # 按窗口ID排序，保证时序性
            g = g.sort_values("window_id")
            # 处理标签列，转为标签列表
            interests = [
                [] if pd.isna(tag) or tag.strip() == "" else [t.strip() for t in tag.split(',')]
                for tag in g["tag"].tolist()
            ]

            # 预测下一个窗口的兴趣（无论历史窗口是否足够，都进行预测）
            pred_labels = predict_next_interest(model, interests, history_len, top_k=TOP_K)

            # 输出预测结果
            if pred_labels:
                print(f"用户 {uid} 下一窗口兴趣预测：{', '.join(pred_labels)}")
            else:
                print(f"用户 {uid} 下一窗口兴趣预测：无（暂无足够特征）")

    except Exception as e:
        print(f"程序执行出错：{e}")