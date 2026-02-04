# QuantBot V3 Module: core_thesis/strategy_pool/rl_agent.py
import numpy as np
import pandas as pd
import os

# 尝试导入深度学习库，实现优雅降级
try:
    import torch
    from stable_baselines3 import PPO
    HAS_RL = True
except ImportError:
    HAS_RL = False

class FinRLAgent:
    """
    深度强化学习代理 (The Learner)
    架构位置: Core Thesis -> Strategy Pool -> RL Agent
    职责: 基于状态空间 (State) 输出动作概率 (Action Probability)，实现端到端交易。
    """
    
    def __init__(self, config):
        self.config = config
        self.model_path = "models/ppo_quantbot_v1.zip"
        self.model = None
        self.lookback = 30
        
        # 状态空间维度: [Returns, Volatility, RSI, MACD_Diff, Dist_MA20]
        self.state_dim = 5 
        
        if HAS_RL and os.path.exists(self.model_path):
            try:
                self.model = PPO.load(self.model_path)
                print(f"🧠 [RL-Agent] Loaded PPO Model from {self.model_path}")
            except Exception as e:
                print(f"⚠️ [RL-Agent] Model load failed: {e}. Switching to Heuristic Mode.")
        else:
            if HAS_RL:
                print(f"ℹ️ [RL-Agent] No trained model found at {self.model_path}. Using Heuristic Mode.")
            else:
                print("ℹ️ [RL-Agent] RL libraries not installed. Using Heuristic Mode.")

    def _construct_state(self, df):
        """
        构建状态向量 (State Representation)
        """
        if len(df) < self.lookback:
            return None
            
        # 简单的特征工程 (需与训练时保持一致)
        recent = df.iloc[-self.lookback:]
        
        # 1. 累积收益
        ret = (recent['close'].iloc[-1] / recent['close'].iloc[0]) - 1
        
        # 2. 波动率
        vol = recent['close'].pct_change().std()
        
        # 3. 均线距离
        ma20 = recent['close'].rolling(20).mean().iloc[-1]
        dist_ma = (recent['close'].iloc[-1] / ma20) - 1
        
        # 4. 简易动量 (模拟 RSI)
        delta = recent['close'].diff()
        gain = (delta.where(delta > 0, 0)).mean()
        loss = (-delta.where(delta < 0, 0)).mean()
        rs = gain / loss if loss != 0 else 0
        rsi_proxy = 1 - (1 / (1 + rs))
        
        # 5. 趋势强度
        trend = (recent['close'].iloc[-1] - recent['close'].min()) / (recent['close'].max() - recent['close'].min() + 1e-9)
        
        return np.array([ret, vol, dist_ma, rsi_proxy, trend])

    def predict(self, data_dict):
        """
        预测动作
        :return: dict {symbol: weight}
        """
        weights = {}
        
        for symbol, df in data_dict.items():
            if len(df) < 50:
                weights[symbol] = 0.0
                continue
                
            state = self._construct_state(df)
            if state is None: continue
            
            if self.model:
                # === Mode A: 真正的 DRL 推理 ===
                action, _ = self.model.predict(state, deterministic=True)
                # 假设 Action 是离散的: 0=Cash, 1=0.5x, 2=1.0x
                # 或者连续的: [-1, 1]
                # 这里简化为将输出映射到 [0, 1]
                if isinstance(action, np.ndarray):
                    raw_w = float(action[0])
                else:
                    raw_w = float(action)
                
                # Sigmoid 映射到 0-1
                weights[symbol] = 1 / (1 + np.exp(-raw_w))
                
            else:
                # === Mode B: 启发式模拟 (Heuristic Mock) ===
                # 这是一个 "Hard-coded Agent"，模仿 RL 的激进风格
                # 它喜欢高波动、强动量的资产
                
                ret, vol, dist_ma, rsi, trend = state
                
                score = 0
                # 策略: 追涨杀跌 (Momentum)
                if rsi > 0.6: score += 0.4
                if trend > 0.7: score += 0.3
                
                # 策略: 均值回归 (Reversion)
                if dist_ma < -0.05: score += 0.5  # 超跌
                if dist_ma > 0.10: score -= 0.3   # 超买
                
                # 策略: 波动率调整
                if vol > 0.05: score *= 0.8 # 高波降权
                
                weights[symbol] = np.clip(score, 0, 1)
                
        # 归一化
        total_score = sum(weights.values())
        if total_score == 0:
            return {s: 1.0/len(data_dict) for s in data_dict.keys()}
            
        final_weights = {k: v/total_score for k, v in weights.items()}
        return final_weights

    def train(self, env):
        """预留训练接口"""
        pass