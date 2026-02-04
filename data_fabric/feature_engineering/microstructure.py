# QuantBot V3 Module: data_fabric/feature_engineering/microstructure.py
import pandas as pd
import numpy as np

class MicrostructureEngine:
    """
    微观结构因子引擎 (The Microscope)
    架构位置: Data Fabric -> Feature Engineering -> Microstructure
    职责: 从有限的 OHLCV 数据中推导资金流向和流动性指标。
    """
    
    def __init__(self, config=None):
        pass
        
    def calculate_features(self, df):
        """
        计算单标的的微观特征
        """
        if len(df) < 20: return None
        
        # 1. Kyle's Lambda (Amihud Illiquidity Proxy)
        # 定义: |Return| / (Volume * Price)
        # 意义: 单位成交金额带来的价格冲击。值越大，流动性越差。
        dollar_vol = df['volume'] * df['close']
        abs_ret = df['close'].pct_change().abs()
        illiquidity = (abs_ret / (dollar_vol + 1e-9)).rolling(14).mean()
        
        # 2. Buying/Selling Pressure (VPIN 近似)
        # 逻辑: 收盘价接近 High -> 买压大; 接近 Low -> 卖压大
        # BuyVol = Vol * (Close - Low) / (High - Low)
        # SellVol = Vol * (High - Close) / (High - Low)
        range_hl = df['high'] - df['low']
        buy_ratio = (df['close'] - df['low']) / (range_hl + 1e-9)
        buy_vol = df['volume'] * buy_ratio
        sell_vol = df['volume'] * (1 - buy_ratio)
        
        # Order Flow Imbalance (OFI)
        ofi = (buy_vol - sell_vol).rolling(14).sum()
        
        # 3. Roll Spread (有效价差估算)
        # 逻辑: 负的序列协方差隐含了买卖跳动
        # Spread = 2 * sqrt(-cov(dPt, dPt-1))
        delta_p = df['close'].diff()
        # 滚动计算自协方差
        cov_roll = delta_p.rolling(14).apply(lambda x: np.cov(x[:-1], x[1:])[0,1])
        # 只对负协方差开根号，正值置为0
        roll_spread = 2 * np.sqrt(np.maximum(-cov_roll, 0))
        
        # 4. Volatility Efficiency
        # 逻辑: High-Low Range / |Close-Open|
        # 接近 1 说明走势直接（趋势强），值很大说明日内噪音大
        body = (df['close'] - df['open']).abs()
        efficiency = (range_hl / (body + 1e-9)).rolling(14).mean()
        
        return pd.DataFrame({
            'kyle_lambda': illiquidity,
            'ofi_flow': ofi,
            'roll_spread': roll_spread,
            'noise_ratio': efficiency
        })

    def analyze_market_liquidity(self, data_dict):
        """
        全市场流动性扫描
        """
        liquidity_scores = {}
        flow_imbalance = {}
        
        for sym, df in data_dict.items():
            feats = self.calculate_features(df)
            if feats is not None:
                # 归一化评分 (0-100)
                # Kyle Lambda 越小越好 (流动性好)
                liq = 1 / (feats['kyle_lambda'].iloc[-1] + 1e-9)
                liquidity_scores[sym] = liq
                
                # OFI > 0 资金流入
                flow_imbalance[sym] = feats['ofi_flow'].iloc[-1]
                
        return liquidity_scores, flow_imbalance