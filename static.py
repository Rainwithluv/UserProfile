# -*- coding: utf-8 -*-
"""
步骤1：计算平台活跃度 & 活跃标签
步骤2：提取高影响力用户
步骤3：活跃度 vs 影响力 关系分析
"""
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# ========== 1. 读用户数据，计算活跃度 ==========
user_file = r"D:\code_VScode\python\用户画像\data\用户.xlsx"
df_user = pd.read_excel(user_file)

# 标准化三列（Min-Max 0-1）
cols_scaled = ['微博数', '粉丝数', '关注数']
df_scaled = df_user[cols_scaled].copy()
df_scaled = (df_scaled - df_scaled.min()) / (df_scaled.max() - df_scaled.min())

# 给定权重计算平台活跃度
df_user['平台活跃度'] = (df_scaled['微博数'] * 0.4 +
                          df_scaled['粉丝数'] * 0.3 +
                          df_scaled['关注数'] * 0.3)

# 中位数划分活跃/不活跃
activity_threshold = df_user['平台活跃度'].median()
df_user['活跃标签'] = df_user['平台活跃度'].apply(
    lambda x: '活跃' if x >= activity_threshold else '不活跃')

# 高活跃用户 ID 列表
high_active_uids = set(df_user.loc[df_user['活跃标签'] == '活跃', '用户id'].astype(str))

# ========== 2. 读文本数据，提取高影响力用户 ==========
text_file = r"D:\code_VScode\python\用户画像\data\文本_llm_cleaned.xlsx"
df_text = pd.read_excel(text_file)

# 标准化影响力 0-1
df_text['影响力_scaled'] = (df_text['影响力'] - df_text['影响力'].min()) / \
                            (df_text['影响力'].max() - df_text['影响力'].min())
influence_threshold = df_text['影响力_scaled'].median()
high_inf_uids = set(df_text.loc[df_text['影响力_scaled'] >= influence_threshold, '用户id'].astype(str))

# ========== 3. 合并 & 分析关系 ==========
# 以用户为粒度，每人保留最大影响力
df_inf_agg = (df_text.groupby('用户id')['影响力_scaled']
              .max()
              .reset_index()
              .rename(columns={'影响力_scaled': '最大影响力'}))

df_merge = df_user.merge(df_inf_agg, left_on='用户id', right_on='用户id', how='left')

# 交叉表（活跃度 vs 高影响力）
cross = pd.crosstab(df_merge['活跃标签'],
                    df_merge['最大影响力'] >= influence_threshold,
                    margins=True)
print("=== 活跃度 vs 高影响力 交叉表 ===")
print(cross)

# 相关系数
corr = df_merge[['平台活跃度', '最大影响力']].corr().iloc[0, 1]
print(f"\nPearson 相关系数（活跃度 ↔ 最大影响力）: {corr:.3f}")

# 可视化
plt.figure(figsize=(6, 4))
sns.scatterplot(data=df_merge,
                x='平台活跃度',
                y='最大影响力',
                hue='活跃标签',
                alpha=0.7)
plt.axvline(activity_threshold, color='gray', ls='--', label='活跃度阈值')
plt.axhline(influence_threshold, color='orange', ls='--', label='影响力阈值')
plt.title(f'活跃度 vs 影响力（r={corr:.2f}）')
plt.legend()
plt.tight_layout()
plt.show()

# ========== 4. 输出结果文件 ==========
out_file = r"D:\code_VScode\python\用户画像\data\用户活跃影响力分析.xlsx"
with pd.ExcelWriter(out_file) as writer:
    df_user.to_excel(writer, sheet_name='用户活跃度', index=False)
    df_inf_agg.to_excel(writer, sheet_name='用户最大影响力', index=False)
    df_merge.to_excel(writer, sheet_name='合并表', index=False)
    cross.to_excel(writer, sheet_name='交叉表')

print("\n高活跃且高影响力用户 ID 示例：")
both_high = df_merge.loc[
    (df_merge['活跃标签'] == '活跃') & (df_merge['最大影响力'] >= influence_threshold),
    '用户id'
].astype(str).tolist()
print(both_high[:20])          # 只打前 20 个