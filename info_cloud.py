import pandas as pd
import re
import jieba
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# ---------------------- 1. 读取数据 ----------------------
df = pd.read_excel(r'D:\code_VScode\python\用户画像\data\用户.xlsx')

# 查看数据列名（确保与实际列名匹配）
print("数据列名：", df.columns.tolist())

# ---------------------- 2. 构造平台活跃度指标 ----------------------
# 选择微博数、粉丝数、关注数列，填充空值为0
activity_cols = ['微博数', '粉丝数', '关注数']
df[activity_cols] = df[activity_cols].fillna(0)

# 对数据进行MinMax标准化（缩放到0-1之间）
scaler = MinMaxScaler()
df_scaled = scaler.fit_transform(df[activity_cols])
df_scaled = pd.DataFrame(df_scaled, columns=[col + '_scaled' for col in activity_cols])

# 构造活跃度指标：加权和（可调整权重，如微博数权重0.4，粉丝数0.3，关注数0.3）
df['平台活跃度'] = df_scaled['微博数_scaled'] * 0.4 + df_scaled['粉丝数_scaled'] * 0.3 + df_scaled['关注数_scaled'] * 0.3

# 划分活跃/不活跃（以活跃度中位数为阈值，也可自定义）
activity_threshold = df['平台活跃度'].median()
df['活跃标签'] = df['平台活跃度'].apply(lambda x: '活跃' if x >= activity_threshold else '不活跃')

# ---------------------- 3. 清洗简介列 ----------------------
def clean_intro(intro):
    if pd.isna(intro):
        return ''
    # 去除链接（http/https开头，直到空格或结束）
    intro = re.sub(r'https?://[^\s]*', '', intro)
    # 去除特殊符号@ # ! ?
    intro = re.sub(r'[@#!?]', '', intro)
    # 去除邮箱（xxx@xxx.xxx格式）
    intro = re.sub(r'\w+@\w+\.\w+', '', intro)
    # 去除VX/QQ/wx（包括大小写、带数字的情况，如VX123、qq456）
    intro = re.sub(r'(VX|vx|QQ|qq|微信|WeChat)\w*', '', intro)
    # 去除多余空格
    intro = re.sub(r'\s+', ' ', intro).strip()
    return intro

df['清洗后简介'] = df['简介'].apply(clean_intro)

# ---------------------- 4. 提取星座信息（从生日列） ----------------------
def extract_constellation(birthday):
    if pd.isna(birthday):
        return ''
    # 生日格式：空值、“年-月-日 星座”、“月-日 星座”、“星座”
    # 提取最后面的星座部分（假设星座是中文，如白羊座、金牛座等）
    constellation_list = ['白羊座', '金牛座', '双子座', '巨蟹座', '狮子座', '处女座', 
                          '天秤座', '天蝎座', '射手座', '摩羯座', '水瓶座', '双鱼座']
    for const in constellation_list:
        if const in birthday:
            return const
    return ''

df['星座'] = df['生日'].apply(extract_constellation)

# ---------------------- 5. 为每个用户生成词云图 ----------------------
def generate_wordcloud(user_data, user_id):
    # 整合用户信息
    info_parts = [
        str(user_data['昵称']),
        '女' if user_data['性别'] == 'f' else '男' if user_data['性别'] == 'm' else '',
        user_data['星座'],
        str(user_data['所在地']),
        str(user_data['学习经历']),
        str(user_data['公司']),
        user_data['活跃标签'],
        user_data['清洗后简介'],
        str(user_data['认证信息'])
    ]
    # 过滤空值，拼接成文本
    text = ' '.join([part for part in info_parts if part and not pd.isna(part)])
    # 分词（中文分词）
    words = jieba.lcut(text)
    words = [word for word in words if len(word) > 0]  # 过滤空词
    if not words:  # 无内容时生成空词云
        words = ['无信息']
    text_final = ' '.join(words)
    
    # 生成词云（自定义背景色、尺寸）
    wc = WordCloud(
        width=800,
        height=600,
        background_color='white',
        font_path='simhei.ttf',  # 中文分词需要指定字体路径（系统需有该字体，或替换为其他中文字体路径）
        max_words=100,
        max_font_size=100
    ).generate(text_final)
    
    # 保存词云图
    plt.figure(figsize=(10, 8))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')  # 关闭坐标轴
    plt.title(f'用户{user_id}信息词云', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'用户{user_id}_词云图.png', dpi=300, bbox_inches='tight')
    plt.close()  # 关闭画布，释放内存

# 遍历每个用户生成词云
for idx, row in df.iterrows():
    user_id = row['用户id']
    generate_wordcloud(row, user_id)
    print(f'已生成用户{user_id}的词云图')

print("所有用户词云图生成完成！")