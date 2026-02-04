# QuantBot V3 Module: core_thesis/portfolio_optimizer.py
import pandas as pd
import itertools
import numpy as np

# 引用回测引擎进行模拟
from core_thesis.backtest_engine.event_loop import BacktestEventLoop

class GridSearchOptimizer:
    """
    网格搜索优化器
    架构位置: Core Thesis -> Portfolio Optimizer
    职责: 遍历超参数空间，寻找最优夏普比率。
    """
    
    def __init__(self, config):
        self.base_config = config
        
    def run_grid_search(self, param_grid):
        """
        执行网格搜索
        :param param_grid: {'risk_aversion_delta': [...], 'tau': [...], 'lookback_window': [...]}
        """
        keys = param_grid.keys()
        combinations = list(itertools.product(*param_grid.values()))
        
        results = []
        total = len(combinations)
        print(f"🔍 [Optimizer] Starting Grid Search with {total} combinations...")
        
        for i, values in enumerate(combinations):
            # 1. 构造临时配置
            temp_config = self.base_config.copy()
            # 深拷贝 hyperparameters 防止污染
            temp_config['hyperparameters'] = self.base_config['hyperparameters'].copy()
            
            current_params = dict(zip(keys, values))
            for k, v in current_params.items():
                temp_config['hyperparameters'][k] = v
                
            # 2. 实例化回测引擎
            # 注意：BacktestEventLoop 每次实例化都会重新初始化组件，这是安全的
            engine = BacktestEventLoop(temp_config)
            
            # 3. 运行回测 (固定 180 天，不开启 AI 模拟以提高速度)
            res_df = engine.run(days=180, ai_win_rate=None)
            
            if res_df is not None:
                # 计算指标
                returns = res_df['Strategy'].pct_change()
                vol = returns.std() * np.sqrt(365)
                total_ret = (res_df['Strategy'].iloc[-1] / res_df['Strategy'].iloc[0]) - 1
                sharpe = (total_ret * (365/180) - 0.03) / vol if vol > 0 else 0
                
                record = current_params.copy()
                record['Sharpe'] = sharpe
                record['Total Return'] = total_ret
                results.append(record)
                
            print(f"   [{i+1}/{total}] Params: {current_params} -> Sharpe: {sharpe:.2f}")
            
        return pd.DataFrame(results)