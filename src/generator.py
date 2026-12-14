import os
import time
import random
import requests

def generate_answer(prompt, max_retries=3):
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        return "[错误] 请先在终端设置环境变量 DEEPSEEK_API_KEY"

    url = "https://api.deepseek.com/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    payload = {
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 500
    }

    # 有界重试逻辑
    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=10)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
            
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            # 如果还有重试次数
            if attempt < max_retries - 1:
                # 指数退避 + 随机抖动 (jitter)
                sleep_time = (2 ** attempt) + random.uniform(0, 1)
                print(f"[警告] API 超时或断网，{sleep_time:.1f} 秒后重试 (第 {attempt+1}/{max_retries} 次)...")
                time.sleep(sleep_time)
            else:
                return f"[API 请求失败] 网络错误，已重试 {max_retries} 次: {e}"
                
        except requests.exceptions.HTTPError as e:
            # 如果是 4xx 错误（比如 Key 错了），重试也没用，直接报错
            return f"[API 请求失败] HTTP 错误: {e}"