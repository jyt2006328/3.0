# QuantBot V3 Module: core_thesis/performance_analytics.py
import pandas as pd
import numpy as np

class PerformanceAnalytics:
    """
    绩效分析器 (The Scorecard)
    架构位置: Core Thesis -> Performance Analytics
    职责: 计算 Sharpe, Drawdown, Calmar 等核心指标。
    """
    
    def __init__(self, equity_curve, benchmark_curve=None, risk_free_rate=0.03):
        """
        :param equity_curve: pd.Series, index为日期
        """
        self.equity = pd.Series(equity_curve)
        self.rf = risk_free_rate
        # 计算日收益率
        self.returns = self.equity.pct_change().fillna(0)
        
    def generate_report(self):
        """生成全套指标字典"""
        if len(self.equity) < 2:
            return {}
            
        # 1. 累计收益 (Total Return)
        total_ret = (self.equity.iloc[-1] / self.equity.iloc[0]) - 1
        
        # 2. 年化收益 (CAGR) - 假设 365 天 (加密货币)
        days = (self.equity.index[-1] - self.equity.index[0]).days
        if days > 0:
            cagr = (self.equity.iloc[-1] / self.equity.iloc[0]) ** (365 / days) - 1
        else:
            cagr = 0
            
        # 3. 年化波动率 (Volatility)
        vol = self.returns.std() * np.sqrt(365)
        
        # 4. 夏普比率 (Sharpe Ratio)
        # Sharpe = (Rp - Rf) / Sigma
        sharpe = (cagr - self.rf) / vol if vol > 0 else 0
        
        # 5. 索提诺比率 (Sortino Ratio) - 只考虑下行波动
        downside_returns = self.returns[self.returns < 0]
        downside_vol = downside_returns.std() * np.sqrt(365)
        sortino = (cagr - self.rf) / downside_vol if downside_vol > 0 else 0
        
        # 6. 最大回撤 (Max Drawdown)
        cum_max = self.equity.cummax()
        drawdown = (self.equity - cum_max) / cum_max
        max_dd = drawdown.min()
        
        # 7. 卡玛比率 (Calmar Ratio) - 年化收益 / 最大回撤
        calmar = cagr / abs(max_dd) if max_dd != 0 else 0
        
        # 8. 胜率 (Win Rate)
        win_days = len(self.returns[self.returns > 0])
        total_days = len(self.returns[self.returns != 0])
        win_rate = win_days / total_days if total_days > 0 else 0
        
        return {
            "Total Return": total_ret,
            "CAGR": cagr,
            "Volatility": vol,
            "Sharpe Ratio": sharpe,
            "Sortino Ratio": sortino,
            "Max Drawdown": max_dd,
            "Calmar Ratio": calmar,
            "Win Rate": win_rate
        }

    def print_report(self, m=None):
        if m is None: m = self.generate_report()
        
        print("\n" + "="*45)
        print("📊 策略绩效报告 (Strategy Performance Report)")
        print("="*45)
        print(f"   💰 总收益率 (Total Return):   {m.get('Total Return', 0)*100:+.2f}%")
        print(f"   📅 年化收益 (CAGR):           {m.get('CAGR', 0)*100:+.2f}%")
        print(f"   📉 最大回撤 (Max Drawdown):   {m.get('Max Drawdown', 0)*100:.2f}%")
        print("-" * 45)
        print(f"   ⚡ 夏普比率 (Sharpe Ratio):     {m.get('Sharpe Ratio', 0):.2f}")
        print(f"   🛡️ 索提诺比率 (Sortino):       {m.get('Sortino Ratio', 0):.2f}")
        print(f"   🌊 卡玛比率 (Calmar Ratio):     {m.get('Calmar Ratio', 0):.2f}")
        print("-" * 45)
        print(f"   🎲 日胜率 (Win Rate):          {m.get('Win Rate', 0)*100:.2f}%")
        print(f"   🌊 年化波动 (Volatility):       {m.get('Volatility', 0)*100:.2f}%")
        print("="*45 + "\n")