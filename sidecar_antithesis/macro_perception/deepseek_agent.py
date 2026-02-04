# QuantBot V3 Module: sidecar_antithesis/macro_perception/deepseek_agent.py
import json
import requests
import re
import numpy as np

class DeepSeekAgent:
    """
    宏观感知代理 (DeepSeek Adapter)
    架构位置: Sidecar Antithesis -> Macro Perception
    """
    
    def __init__(self, config):
        ds_conf = config['api_gateways']['deepseek']
        self.api_key = ds_conf.get('api_key')
        self.base_url = ds_conf.get('base_url')
        self.model_name = ds_conf.get('model')
        
    def analyze_macro_sentiment(self, symbols):
        """
        调用 LLM 生成 Black-Litterman 观点矩阵 (P, Q)
        """
        if not self.api_key or "YOUR" in self.api_key:
            print("⚠️ [Antithesis] No Valid API Key. Skipping AI View.")
            return [], [], []

        system_prompt = """你是一个宏观量化分析师。请输出严格JSON格式的Black-Litterman观点矩阵。
不要输出Markdown标记或开场白。
JSON格式: {"views_description": [], "P": [[1, -1, 0...]], "Q": [0.05]}
规则: P列顺序对应资产, Q为预期收益小数。"""
        
        user_prompt = f"分析资产: {symbols}。基于宏观环境给出2-3个显著交易观点。"
        
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model_name,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            "temperature": 0.2, "max_tokens": 2048, "stream": False
        }

        try:
            print(f"🧠 [Antithesis] Thinking via {self.model_name}...")
            resp = requests.post(f"{self.base_url}/chat/completions", json=payload, headers=headers, timeout=60)
            if resp.status_code == 200:
                content = resp.json()['choices'][0]['message']['content']
                # 清洗 DeepSeek R1 的思维链
                content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL)
                
                start, end = content.find('{'), content.rfind('}')
                if start != -1 and end != -1:
                    data = json.loads(content[start:end+1])
                    return data['views_description'], data['P'], data['Q']
        except Exception as e:
            print(f"❌ [Antithesis] Agent Error: {e}")
            
        return [], [], []