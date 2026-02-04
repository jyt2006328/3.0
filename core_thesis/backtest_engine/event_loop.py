# QuantBot V3 Module: core_thesis/backtest_engine/event_loop.py
import pandas as pd
import numpy as np
from tqdm import tqdm

# 引入微服务组件
from data_fabric.qlib_provider import QlibProvider
from data_fabric.feature_engineering.technical import TechnicalFactorEngine
from data_fabric.feature_engineering.microstructure import MicrostructureEngine # [New]
from synthesis_engine.bl_mixer import BLMixer
from synthesis_engine.execution_gate import ExecutionGate
from core_thesis.backtest_engine.matcher import OrderMatcher
from core_thesis.backtest_engine.portfolio_manager import SimulatedPortfolio
from core_thesis.performance_analytics import PerformanceAnalytics

# 策略池
from core_thesis.strategy_pool.rl_agent import FinRLAgent # [New]
try:
    from core_thesis.strategy_pool.gp_alpha import GeneticAlphaStrategy
    HAS_GP = True
except ImportError:
    HAS_GP = False

class BacktestEventLoop:
    """
    事件驱动回测引擎 (The Time Machine) - Ensemble Version
    架构位置: Core Thesis -> Backtest Engine -> Event Loop
    职责: 协调时间推进，串联 Mixture of Experts 闭环。
    """
    
    def __init__(self, config):
        self.config = config
        self.symbols = config['symbols']
        
        # 1. 初始化各层微服务
        self.data_svc = QlibProvider(config)
        
        # 策略专家 (Experts)
        self.factor_svc = TechnicalFactorEngine(config)
        self.rl_agent = FinRLAgent(config)
        self.micro_svc = MicrostructureEngine(config)
        self.gp_strategy = GeneticAlphaStrategy(config) if HAS_GP else None
        
        # 融合与执行
        self.bl_engine = BLMixer(config)
        self.gate_svc = ExecutionGate(config)
        self.matcher = OrderMatcher(slippage_bps=5, impact_factor=0.1)
        
        # 账本
        self.portfolio = SimulatedPortfolio(initial_cash=100000.0)
        
    def run(self, days=180, ai_win_rate=None):
        """
        执行回测 (支持多策略融合)
        """
        print(f"⏳ [Backtest] Initializing Ensemble Time Machine for last {days} days...")
        
        # --- A. 数据准备 ---
        buffer = self.config['hyperparameters']['lookback_window'] + 50
        data_map = self.data_svc.fetch_realtime_data(self.symbols, limit=days + buffer)
        
        if not data_map:
            print("❌ [Backtest] No data fetched.")
            return None
            
        df_close = self.data_svc.get_aligned_close(data_map)
        df_vol = pd.DataFrame({s: data_map[s]['volume'] for s in self.symbols if s in data_map}).ffill().fillna(0)
        
        common_dates = df_close.index
        if len(common_dates) < buffer:
            print("❌ [Backtest] Insufficient data length.")
            return None
            
        test_dates = common_dates[-(days):] 
        print(f"🚀 [Backtest] Running from {test_dates[0]} to {test_dates[-1]}")
        
        # 如果有 GP，先进行预训练 (Pre-train on history before test start)
        # 注意：严谨回测应采用 Rolling Window 训练，这里为 MVP 简化为一次性预训练
        if self.gp_strategy:
            # 使用回测开始前的数据训练
            train_data = {s: df.loc[:test_dates[0]] for s, df in data_map.items()}
            self.gp_strategy.fit(train_data)
        
        # --- B. 时间步进循环 ---
        for t in tqdm(range(len(test_dates)), desc="Simulating"):
            current_date = test_dates[t]
            raw_idx = list(common_dates).index(current_date)
            
            # Point-in-Time 切片数据
            slice_data = {}
            for s in self.symbols:
                if s in data_map:
                    # 包含到今天为止的数据
                    slice_data[s] = data_map[s].iloc[:raw_idx+1]
            
            # --- 1. 策略专家投票 (Experts Voting) ---
            
            # Expert A: Technical
            scores, _, regime = self.factor_svc.calculate_factors(slice_data)
            w_tech = self.factor_svc.get_signal_weights(scores)
            
            # Expert B: RL Agent
            w_rl = self.rl_agent.predict(slice_data)
            
            # Expert C: Genetic (Optional)
            w_gp = {s: 0.0 for s in self.symbols}
            if self.gp_strategy:
                w_gp = self.gp_strategy.predict_weights(slice_data)
                
            # --- 2. 策略融合 (Ensemble) ---
            # 简单固定权重融合 (未来可用 RL 动态调整这些权重)
            # w_final = 0.4*Tech + 0.4*RL + 0.2*GP
            w_ensemble = np.zeros(len(self.symbols))
            for i, sym in enumerate(self.symbols):
                val = (w_tech.get(sym, 0) * 0.4 + 
                       w_rl.get(sym, 0) * 0.4 + 
                       w_gp.get(sym, 0) * 0.2)
                w_ensemble[i] = val
            
            # 归一化
            if np.sum(w_ensemble) > 0:
                w_ensemble = w_ensemble / np.sum(w_ensemble)
            
            # --- 3. BL & Risk (Synthesis) ---
            # 回测中简化 BL，直接使用 Ensemble 结果作为 Target
            # 也可以在这里引入模拟的 AI 观点 (P, Q)
            w_target = w_ensemble
            
            # 获取当前权益
            current_prices = df_close.loc[current_date].to_dict()
            total_equity = self.portfolio.update_valuation(current_prices, timestamp=current_date)
            
            # 风控检查
            _, w_safe, _ = self.gate_svc.check_safety(w_target, total_equity)
            
            # --- 4. 执行 (Execution) ---
            market_vols = df_vol.loc[current_date].to_dict()
            
            for i, sym in enumerate(self.symbols):
                if sym not in current_prices: continue
                price = current_prices[sym]
                if pd.isna(price) or price <= 0: continue
                
                target_val = total_equity * w_safe[i]
                current_qty = self.portfolio.get_position(sym)
                current_val = current_qty * price
                diff_val = target_val - current_val
                
                if abs(diff_val) < self.config['risk_control']['min_trade_val']:
                    continue
                
                side = 'buy' if diff_val > 0 else 'sell'
                qty_to_trade = abs(diff_val) / price
                
                exec_price, exec_qty, comm = self.matcher.match_order(
                    side, qty_to_trade, price, market_vols.get(sym, 1e9)
                )
                
                self.portfolio.execute_trade(
                    sym, side, exec_qty, exec_price, comm, timestamp=current_date
                )
        
        # --- C. 绩效归因 ---
        print("📊 [Backtest] Calculating Performance Metrics...")
        equity_df = pd.DataFrame(self.portfolio.history).set_index('timestamp')
        if equity_df.empty:
            return None
            
        analytics = PerformanceAnalytics(equity_df['equity'])
        report = analytics.generate_report()
        analytics.print_report(report)
        
        return pd.DataFrame({'Strategy': equity_df['equity']})

if __name__ == "__main__":
    pass