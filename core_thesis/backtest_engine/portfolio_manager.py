# QuantBot V3 Module: core_thesis/backtest_engine/portfolio_manager.py
import pandas as pd
import numpy as np

class SimulatedPortfolio:
    """
    仿真持仓管理器 (The Ledger / Simplified OMS)
    架构位置: Core Thesis -> Backtest Engine -> Portfolio Manager
    职责: 维护账户状态 (Cash + Positions)，作为系统的 'Book of Record'。
    """
    
    def __init__(self, initial_cash=100000.0):
        self.initial_capital = initial_cash
        self.cash = initial_cash
        # positions结构: {symbol: quantity}
        self.positions = {} 
        # 交易流水
        self.trade_log = []
        # 每日净值快照
        self.history = []
        
    def get_position(self, symbol):
        """获取单个标的持仓数量"""
        return self.positions.get(symbol, 0.0)

    def update_valuation(self, current_prices, timestamp=None):
        """
        根据当前市场价格计算总权益 (NAV)
        :param current_prices: dict {symbol: price}
        :return: total_equity
        """
        pos_value = 0.0
        for sym, qty in self.positions.items():
            price = current_prices.get(sym, 0.0)
            if price > 0:
                pos_value += qty * price
                
        total_equity = self.cash + pos_value
        
        if timestamp:
            self.history.append({
                'timestamp': timestamp,
                'equity': total_equity,
                'cash': self.cash,
                'positions_val': pos_value
            })
            
        return total_equity

    def execute_trade(self, symbol, side, qty, price, commission, timestamp=None):
        """
        执行交易并更新账本 (Atomic Update)
        :param side: 'buy' or 'sell'
        """
        if qty <= 0: return
        
        cost = qty * price
        
        if side == 'buy':
            # 买入: 现金减少 (成本+佣金)，持仓增加
            if self.cash < (cost + commission):
                # 理论上 Matcher 或 Gate 应该拦截，这里做最后一道防线
                # 强制调整量以适应现金 (简化处理)
                return 
                
            self.cash -= (cost + commission)
            self.positions[symbol] = self.positions.get(symbol, 0.0) + qty
            
        elif side == 'sell':
            # 卖出: 现金增加 (收入-佣金)，持仓减少
            current_qty = self.positions.get(symbol, 0.0)
            if current_qty < qty:
                qty = current_qty # 不允许裸卖空
                
            revenue = qty * price
            self.cash += (revenue - commission)
            self.positions[symbol] = current_qty - qty
            
            # 清理极小碎片持仓 (Dust)
            if self.positions[symbol] < 1e-6:
                del self.positions[symbol]
                
        # 记录流水
        self.trade_log.append({
            'timestamp': timestamp,
            'symbol': symbol,
            'side': side,
            'price': price,
            'qty': qty,
            'commission': commission,
            'cash_balance': self.cash
        })
        
    def get_holdings_report(self):
        """返回当前持仓快照 DataFrame"""
        return pd.DataFrame([
            {'symbol': k, 'qty': v} for k, v in self.positions.items()
        ])