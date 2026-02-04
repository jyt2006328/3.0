# QuantBot V3 Module: core_thesis/strategy_pool/cross_sectional.py
import pandas as pd
import numpy as np
import ta

class MultiFactorStrategy:
    """
    截面多因子选股策略
    架构位置: Core Thesis -> Strategy Pool
    职责: 输入面板数据，输出资产排序和权重。
    """
    
    def __init__(self, config=None):
        self.weights = {
            'momentum': 0.4,
            'trend': 0.4,
            'volatility': 0.2
        }
    
    def alpha_scoring(self, data_dict):
        """
        计算截面 Alpha 分数
        :param data_dict: {symbol: DataFrame(OHLCV)}
        """
        scores = {}
        
        for symbol, df in data_dict.items():
            if len(df) < 30: 
                scores[symbol] = 0
                continue
                
            try:
                # 因子1: RSI (Momentum)
                rsi = ta.momentum.rsi(df['close'], window=14).iloc[-1]
                s_mom = (rsi - 50) / 50
                
                # 因子2: MACD Diff (Trend)
                macd = ta.trend.MACD(df['close'])
                diff = macd.macd_diff().iloc[-1]
                price = df['close'].iloc[-1]
                s_trend = np.clip(diff / (price * 0.01), -1, 1)
                
                # 因子3: Volatility (Risk)
                # 我们偏好低波 (Low Vol Anomaly)
                vol = df['close'].pct_change().std()
                s_vol = np.clip(1 - (vol / 0.05), -1, 1)
                
                # 加权
                final = (s_mom * self.weights['momentum'] + 
                         s_trend * self.weights['trend'] + 
                         s_vol * self.weights['volatility'])
                         
                scores[symbol] = final
            except:
                scores[symbol] = 0
                
        return scores

    def generate_weights(self, scores_dict):
        """
        将分数转换为权重 (Z-Score + Softmax)
        """
        symbols = list(scores_dict.keys())
        raw = np.array([scores_dict[s] for s in symbols])
        
        # 极值处理
        raw = np.nan_to_num(raw)
        
        # Softmax 温度系数
        temperature = 2.0
        exp_s = np.exp(raw * temperature)
        
        if np.sum(exp_s) == 0:
            return {s: 1.0/len(symbols) for s in symbols}
            
        w_array = exp_s / np.sum(exp_s)
        return dict(zip(symbols, w_array))