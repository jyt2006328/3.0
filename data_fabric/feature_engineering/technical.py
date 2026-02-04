# QuantBot V3 Module: data_fabric/feature_engineering/technical.py
import pandas as pd
import numpy as np
import ta

class TechnicalFactorEngine:
    """
    技术因子工厂
    架构位置: Data Fabric -> Feature Engineering
    负责计算 RSI, MACD, Volatility 以及 Market Regime (牛熊判定)。
    """
    
    def __init__(self, config):
        self.ma_window = config['hyperparameters'].get('regime_filter_ma', 200)

    def calculate_factors(self, data_dict):
        """
        :param data_dict: {symbol: dataframe}
        :return: scores_dict, factor_df, regime
        """
        scores = {}
        details = {}
        
        # === 1. Market Regime Detection (牛熊线) ===
        # 默认牛市，如果 BTC 跌破 MA200 则为熊市
        market_regime = 1.0 
        if 'BTC' in data_dict:
            btc_df = data_dict['BTC']
            if len(btc_df) > self.ma_window:
                ma = btc_df['close'].rolling(self.ma_window).mean().iloc[-1]
                curr = btc_df['close'].iloc[-1]
                if curr < ma:
                    market_regime = 0.0 # Bear Market
        
        # print(f"   [FactorEngine] Market Regime: {'Bull' if market_regime==1 else 'Bear (Survival Mode On)'}")

        for symbol, df in data_dict.items():
            if len(df) < 50:
                scores[symbol] = 0
                continue
            
            try:
                # 因子计算逻辑 (与 MVP 一致)
                # 1. Momentum (RSI)
                # 处理数据不足的情况
                if len(df) < 20:
                    scores[symbol] = 0
                    continue

                rsi = ta.momentum.rsi(df['close'], window=14).iloc[-1]
                score_mom = (rsi - 50) / 50 
                
                # 2. Trend (MACD)
                macd = ta.trend.MACD(df['close'])
                diff = macd.macd_diff()
                if diff.empty:
                    score_trend = 0
                else:
                    macd_hist = diff.iloc[-1]
                    price = df['close'].iloc[-1]
                    score_trend = np.clip(macd_hist / (price * 0.01 + 1e-9), -1, 1)
                
                # 3. Low Volatility
                pct_change = df['close'].pct_change()
                vol = pct_change.std()
                if pd.isna(vol) or vol == 0:
                    score_vol = 0
                else:
                    score_vol = np.clip(1 - (vol / 0.05), -1, 1)
                
                # 综合打分
                raw_score = (0.4 * score_mom) + (0.4 * score_trend) + (0.2 * score_vol)
                
                # 熊市惩罚
                if market_regime == 0.0:
                    final_score = raw_score - 0.5
                else:
                    final_score = raw_score
                
                scores[symbol] = final_score
                details[symbol] = {
                    "RSI": rsi, "Trend": score_trend, "Final": final_score, 
                    "Score_Mom": score_mom, "Score_Trend": score_trend, "Score_LowVol": score_vol
                }
            except Exception as e:
                # print(f"⚠️ Factor Error {symbol}: {e}")
                scores[symbol] = 0
        
        return scores, pd.DataFrame(details).T, market_regime

    def get_signal_weights(self, scores_dict):
        """Softmax 转换得分 -> 权重 (Fix: Return Dict instead of Array)"""
        symbols = list(scores_dict.keys())
        if not symbols: return {}
        
        raw = np.array([scores_dict[s] for s in symbols])
        
        # 替换 NaN
        raw = np.nan_to_num(raw)
        
        # 使用 Softmax 变体
        exp_s = np.exp(raw * 2.0)
        
        if np.sum(exp_s) == 0: 
            # 异常情况回退到等权
            w = np.ones(len(symbols)) / len(symbols)
        else:
            w = exp_s / np.sum(exp_s)
        
        # [Critical Fix] 返回字典以匹配其他策略接口
        return dict(zip(symbols, w))