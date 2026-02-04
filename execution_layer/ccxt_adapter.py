# QuantBot V3 Module: execution_layer/ccxt_adapter.py
import ccxt
import pandas as pd

class CCXTAdapter:
    """
    交易所适配器
    架构位置: Execution Layer -> CCXT Adapter
    """
    
    def __init__(self, config):
        ex_conf = config['api_gateways']['exchange']
        self.paper = ex_conf['paper_trading']
        self.symbols = config['symbols']
        self.min_trade = config['risk_control']['min_trade_val']
        
        # Init CCXT (Binance as default)
        self.exchange = getattr(ccxt, ex_conf['id'])({
            'enableRateLimit': True,
            'options': {'defaultType': 'spot'}
        })
        
        # Paper Balance (内存级模拟)
        self.paper_balance = {"USDT": 10000.0}
        for s in self.symbols: self.paper_balance[s] = 0.0

    def fetch_portfolio(self):
        """获取当前持仓价值"""
        prices = self._get_prices()
        
        if self.paper:
            total = self.paper_balance["USDT"]
            pos = {}
            for s in self.symbols:
                amt = self.paper_balance.get(s, 0)
                pos[s] = amt
                total += amt * prices.get(s, 0)
            return total, pos, prices
        else:
            # 实盘逻辑暂略，同 MVP
            return 0.0, {}, prices

    def execute_rebalance(self, target_weights):
        """执行调仓"""
        equity, curr_pos, prices = self.fetch_portfolio()
        print(f"💰 [Execution] Equity: ${equity:,.2f} ({'PAPER' if self.paper else 'REAL'})")
        
        for i, sym in enumerate(self.symbols):
            price = prices.get(sym, 0)
            if price == 0: continue
            
            target_val = equity * target_weights[i]
            curr_val = curr_pos.get(sym, 0) * price
            diff = target_val - curr_val
            
            if abs(diff) < self.min_trade: continue
            
            side = 'buy' if diff > 0 else 'sell'
            amount = abs(diff) / price
            
            self._place_order(sym, side, amount, price)

    def _place_order(self, symbol, side, amount, price):
        val = amount * price
        if self.paper:
            print(f"   🚀 [Order] {side.upper()} {symbol}: {amount:.4f} @ ${price:.2f} (Val: ${val:.2f})")
            # 简单的模拟撮合
            if side == 'buy':
                if self.paper_balance["USDT"] >= val:
                    self.paper_balance["USDT"] -= val
                    self.paper_balance[symbol] += amount
            else:
                if self.paper_balance[symbol] >= amount:
                    self.paper_balance[symbol] -= amount
                    self.paper_balance["USDT"] += val
        else:
            print(f"   ⚠️ [RealTrade] API call not implemented for safety: {side} {symbol}")

    def _get_prices(self):
        prices = {}
        for s in self.symbols:
            try:
                t = self.exchange.fetch_ticker(f"{s}/USDT")
                prices[s] = t['last']
            except:
                prices[s] = 0
        return prices