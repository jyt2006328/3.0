# QuantBot V3 Module: core_thesis/backtest_engine/matcher.py
import numpy as np

class OrderMatcher:
    """
    订单撮合引擎
    架构位置: Core Thesis -> Backtest Engine -> Matcher
    职责: 模拟交易所撮合逻辑，计算真实的成交价格和费用。
    """
    
    def __init__(self, slippage_bps=5, impact_factor=0.1, fee_rate=0.001):
        """
        :param slippage_bps: 基础滑点 (基点)
        :param impact_factor: 市场冲击系数 (根据量的大小增加滑点)
        :param fee_rate: 交易所手续费
        """
        self.slippage = slippage_bps / 10000.0
        self.impact = impact_factor
        self.fee = fee_rate
        
    def match_order(self, side, quantity, current_price, market_volume):
        """
        撮合单个订单
        :return: executed_price, executed_qty, commission
        """
        if quantity <= 0: return 0, 0, 0
        
        # 1. 计算市场冲击 (Market Impact)
        # 简单模型: Impact = Factor * (MyOrder / MarketVolume)
        # 假设 market_volume 是当前K线的总成交量
        volume_share = quantity / (market_volume + 1e-9)
        impact_cost = self.impact * np.sqrt(volume_share)
        
        # 2. 基础滑点 (随机漫步 + 固有滑点)
        # 假设买入时价格向上滑，卖出向下滑
        random_slip = np.random.normal(0, self.slippage)
        base_direction = 1 if side == 'buy' else -1
        
        total_slippage_pct = self.slippage + impact_cost + abs(random_slip)
        
        if side == 'buy':
            exec_price = current_price * (1 + total_slippage_pct)
        else:
            exec_price = current_price * (1 - total_slippage_pct)
            
        # 3. 计算费用
        notional = exec_price * quantity
        commission = notional * self.fee
        
        # 模拟部分成交 (对于超大单)
        # 这里简化为全部成交，除非量大到离谱 (>10% 日成交)
        exec_qty = quantity
        if volume_share > 0.1:
            exec_qty = quantity * 0.8 # 只成交80%
            print(f"   ⚠️ [Matcher] Liquidity Constraint: Partial Fill {exec_qty}/{quantity}")
            
        return exec_price, exec_qty, commission