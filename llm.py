# llm.py  —— 实时打印版
# -*- coding: utf-8 -*-
import os
import time
import json
import re
import random
from openai import OpenAI

# ---------- SiliconFlow 配置 ----------
client = OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url=os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
)

MODEL = "Pro/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
MAX_RETRIES = 3
BACKOFF_BASE = 1.5


# ---------- JSON 抽取（未改动） ----------
def extract_json_from_text(text: str):
    if not text or not isinstance(text, str):
        raise ValueError("LLM 返回空文本", text)

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    try:
        return json.loads(text)
    except:
        pass

    matches = re.findall(r"\{(?:[^{}]|\{[^{}]*\})*\}", text, flags=re.DOTALL)
    if not matches:
        raise ValueError("未找到 JSON", text[:200])

    candidate = max(matches, key=len)
    candidate = re.sub(r",\s*}", "}", candidate)
    candidate = re.sub(r",\s*]", "]", candidate)
    return json.loads(candidate)


# ---------- LLM 调用（实时打印 + 失败抛异常） ----------
def ask_siliconflow(prompt: str) -> str:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            #print("【LLM Request】>>", prompt[:100] + "..." if len(prompt) > 100 else prompt)
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0
            )
            content = resp.choices[0].message.content
            print("【LLM Response】>>", content)   # 实时打印完整返回
            return content
        except Exception as e:
            print(f"[WARN] LLM 调用失败 {attempt}/{MAX_RETRIES}: {e}")
            if attempt == MAX_RETRIES:
                raise RuntimeError("重试耗尽，LLM 调用失败") from e
            time.sleep(BACKOFF_BASE ** attempt + random.random())