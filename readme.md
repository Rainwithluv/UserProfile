# **基于多维度数据融合的用户兴趣画像构建与预测研究**

## API配置

获取SiliconFlow API：[硅基流动 SiliconFlow - 致力于成为全球领先的 AI 能力提供商](https://siliconflow.cn/)

Windows 11配置API：设置-系统-系统信息-高级系统设置-环境变量-新建用户变量-确定

变量名：SILICONFLOW_API_KEY

变量值：刚刚复制的api

## 配置依赖

```
pip install requirements.txt
```

## 基于静态标签的用户画像分析

```
python info_cloud.py
```

```
python static.py
```

![1766147573205](image/readme/1766147573205.png)

![1766147598889](image/readme/1766147598889.png)

## 基于LLM的窗口化兴趣标签

```
python llm_windows.py
```

## LSTM预测个性化兴趣标签

```
python train.py
```

输出

![1766147537294](image/readme/1766147537294.png)
