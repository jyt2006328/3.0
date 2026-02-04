# QuantBot V3 Module: main_orchestrator.py
import json
import time
import sys
import os
import numpy as np
import argparse
import asyncio  # [New] 引入 asyncio 以支持新的 OMS 和 Streamer
from datetime import datetime

# 确保项目根目录在 sys.path 中
sys.path.append(os.getcwd())

# --- 1. 原有组件 (保留) ---
from data_fabric.qlib_provider import QlibProvider
from data_fabric.feature_engineering.technical import TechnicalFactorEngine
from data_fabric.feature_engineering.microstructure import MicrostructureEngine
from data_fabric.storage_engine import StorageEngine
from sidecar_antithesis.macro_perception.deepseek_agent import DeepSeekAgent
from synthesis_engine.bl_mixer import BLMixer
from synthesis_engine.execution_gate import ExecutionGate
from synthesis_engine.rlhf_reward_model import RLHFRewardModel
# from execution_layer.ccxt_adapter import CCXTAdapter # [已替换] 被 OMS 替代
from core_thesis.strategy_pool.rl_agent import FinRLAgent
from knowledge_base.news_scraper import NewsScraper

# --- 2. 新增模块 (The Final 10) ---
# [B. 数据与感知]
from data_fabric.stream_ingest import DataFabricStreamer
from sidecar_antithesis.macro_perception.sentiment_analyzer import LocalSentimentEngine
# [C. 交互与解释]
from sidecar_antithesis.human_interface.feedback_collector import FeedbackCollector
# [D. 执行层]
from execution_layer.order_management import OrderManagementSystem, OrderRequest

try:
    from core_thesis.strategy_pool.gp_alpha import GeneticAlphaStrategy
    HAS_GP = True
except ImportError:
    HAS_GP = False

class QuantBotOrchestrator:
    """
    QuantBot V3 总指挥 (Headless Autonomous Agent)
    职责: 在后台自动执行 '正反合' 全流程，受 Dashboard 总开关控制。
    """
    
    def __init__(self):
        self.config = self._load_config()
        self.symbols = self.config['symbols']
        self.state_file = "configs/runtime_state.json"
        
        self._init_services()
        
    def _load_config(self):
        paths = ["configs/system_config.json", "QuantBot_v3/configs/system_config.json"]
        for p in paths:
            if os.path.exists(p):
                with open(p, 'r') as f: return json.load(f)
        # 如果找不到，提供一个基础默认配置防止报错
        print("⚠️ Config not found, using default fallback.")
        return {
            "symbols": ["BTC", "ETH"],
            "hyperparameters": {"lookback_window": 100},
            "risk_control": {"min_trade_val": 10.0}
        }

    def _check_master_switch(self):
        """检查全局熔断开关"""
        if not os.path.exists(self.state_file):
            return True # 默认放行
        try:
            with open(self.state_file, 'r') as f:
                state = json.load(f)
                return state.get("is_active", True)
        except Exception:
            return True

    def _init_services(self):
        print("🛠️ [Init] Bootstrapping Microservices...")
        c = self.config
        
        # 1. Data Fabric
        self.data_svc = QlibProvider(c)
        self.streamer = DataFabricStreamer()  # [New] 实时流
        self.storage_svc = StorageEngine()
        self.scraper_svc = NewsScraper(c)
        
        # 2. Strategy Pool
        self.tech_svc = TechnicalFactorEngine(c)
        self.rl_svc = FinRLAgent(c)
        self.micro_svc = MicrostructureEngine(c)
        self.gp_svc = GeneticAlphaStrategy(c) if HAS_GP else None
        
        # 3. Perception & Antithesis
        self.ai_svc = DeepSeekAgent(c)
        self.sentiment_svc = LocalSentimentEngine(mode="vader") # [New] 本地情感引擎
        
        # 4. Synthesis & XAI
        self.bl_svc = BLMixer(c)
        self.rlhf_svc = RLHFRewardModel(c)
        self.gate_svc = ExecutionGate(c)
        self.feedback_svc = FeedbackCollector() # [New] 反馈收集
        
        # 5. Execution Layer
        # self.exec_svc = CCXTAdapter(c) # [Removed]
        self.oms = OrderManagementSystem() # [New] 统一 OMS
        
        print("✅ [Init] All systems operational.")

    async def _ensure_async_services_started(self):
        """确保异步服务（OMS/Streamer）已启动"""
        if not self.oms.running:
            await self.oms.start()
            # 简单订阅
            binance_symbols = [f"{s.lower()}usdt" for s in self.symbols]
            self.streamer.add_binance_source(binance_symbols)
            # Streamer 作为一个后台任务运行
            asyncio.create_task(self.streamer.start())

    async def run_pipeline(self):
        """执行一次完整的决策闭环 (Async Version)"""
        
        # --- [CRITICAL] 熔断检查 ---
        if not self._check_master_switch():
            print(f"[{datetime.now().strftime('%H:%M:%S')}] 🛑 SYSTEM HALTED BY MASTER SWITCH. Standing by...")
            return
        # -------------------------

        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 🚀 Starting Pipeline...")
        
        # 确保 OMS 和 Streamer 已连接
        await self._ensure_async_services_started()

        try:
            # --- Phase 1: Data Ingest ---
            lookback = self.config.get('hyperparameters', {}).get('lookback_window', 365) + 50
            data_map = self.data_svc.fetch_realtime_data(self.symbols, limit=lookback)
            
            if not data_map: 
                print("   ⚠️ Data fetch failed. Skipping cycle.")
                return

            df_close = self.data_svc.get_aligned_close(data_map)

            # --- Phase 2: Thesis - Strategy Ensemble ---
            # 2.1 Technical
            scores_tech, _, regime = self.tech_svc.calculate_factors(data_map)
            raw_w_tech = self.tech_svc.get_signal_weights(scores_tech)
            
            # 处理权重字典
            if isinstance(raw_w_tech, dict):
                w_tech = raw_w_tech
            else:
                w_tech = dict(zip(self.symbols, raw_w_tech)) if len(raw_w_tech) == len(self.symbols) else {s: 0.0 for s in self.symbols}

            # 2.2 RL Agent
            w_rl = self.rl_svc.predict(data_map)
            
            # 2.3 GP Alpha
            w_gp = {s: 0.0 for s in self.symbols}
            if self.gp_svc:
                w_gp = self.gp_svc.predict_weights(data_map)
                
            # 2.4 Ensemble (Weights: 0.4 Tech, 0.4 RL, 0.2 GP)
            w_ensemble = np.zeros(len(self.symbols))
            for i, sym in enumerate(self.symbols):
                val = (w_tech.get(sym, 0.0) * 0.4 + 
                       w_rl.get(sym, 0.0) * 0.4 + 
                       w_gp.get(sym, 0.0) * 0.2)
                w_ensemble[i] = val
            
            # Normalize
            if np.sum(np.abs(w_ensemble)) > 0:
                w_ensemble = w_ensemble / np.sum(np.abs(w_ensemble))
                
            print(f"   🧠 [Thesis] Ensemble Generated. Regime: {'Bull' if regime==1 else 'Bear'}")

            # --- Phase 3: Antithesis - Macro Perception ---
            # 计算协方差矩阵和市值（用于BL模型）
            log_ret = np.log(df_close / df_close.shift(1)).dropna()
            if not log_ret.empty:
                cov_matrix = log_ret.cov().values * 365
                # 简单估算市值权重（倒数波动率）
                vol = log_ret.std().values + 1e-9
                mkt_caps = 1 / vol
            else:
                cov_matrix = np.eye(len(self.symbols))
                mkt_caps = np.ones(len(self.symbols))
            
            # [New] 本地情感分析
            # 实际部署时应从 scraper 获取新闻，这里用 Placeholder 演示
            news_summary = "Market is volatile but showing signs of recovery." 
            sentiment = self.sentiment_svc.analyze(news_summary)
            print(f"   📰 [Perception] Local Sentiment: {sentiment['label']} ({sentiment['score']:.2f})")

            # LLM DeepSeek 分析
            try:
                descs, P, Q = self.ai_svc.analyze_macro_sentiment(self.symbols)
                if descs: 
                    print(f"   👁️ [Antithesis] AI Views: {len(descs)} insights found.")
            except Exception as e:
                print(f"   ⚠️ AI Service unavailable: {e}. Proceeding without macro views.")
                descs, P, Q = [], [], []

            # --- Phase 4: Synthesis ---
            if regime == 0.0: # Bear market protection
                print("   🛡️ [Synthesis] Bear Mode Active. Skipping BL Fusion.")
                w_bl = w_ensemble
            else:
                w_post = self.bl_svc.compute_posterior(cov_matrix, mkt_caps, P, Q)
                # 50% Thesis + 50% Antithesis
                w_bl = 0.5 * w_ensemble + 0.5 * w_post
                
            w_final = self.rlhf_svc.apply_evolution(self.symbols, w_bl)

            # --- Phase 5: Risk Gate ---
            # [New] 通过 OMS 获取资产
            positions_data = await self.oms.get_positions()
            # 假设 USDT 是主要计价货币，这里做一个简单的总资产估算
            total_equity = positions_data.get('total', {}).get('USDT', 10000.0)

            is_safe, w_safe, msg = self.gate_svc.check_safety(w_final, total_equity)
            print(f"   🚪 [Gate] {msg}")

            # --- Phase 6: Execution ---
            if not self._check_master_switch():
                print("🛑 Switch toggled OFF during calculation. Execution aborted.")
                return

            if is_safe:
                print("   💸 [Execution] Sending Rebalance Orders via OMS...")
                
                # [New] 使用 OMS 进行智能路由
                # 这里是一个简单的 Rebalance 逻辑：计算目标持仓差额并发单
                current_prices = df_close.iloc[-1]
                
                for i, sym in enumerate(self.symbols):
                    target_pct = w_safe[i]
                    target_val = total_equity * target_pct
                    
                    # 获取当前持仓 (需要适配 OMS 返回的结构)
                    # 假设 positions_data['free'] 返回 { 'BTC': 0.1, ... }
                    curr_pos = positions_data.get('free', {}).get(sym, 0.0)
                    curr_price = current_prices[sym]
                    curr_val = curr_pos * curr_price
                    
                    diff_val = target_val - curr_val
                    min_trade = self.config.get('risk_control', {}).get('min_trade_val', 10.0)
                    
                    if abs(diff_val) > min_trade:
                        side = 'BUY' if diff_val > 0 else 'SELL'
                        qty = abs(diff_val) / curr_price
                        
                        # 构建 OrderRequest
                        req = OrderRequest(
                            symbol=f"{sym}/USDT", # 构造 Crypto 交易对
                            volume=float(f"{qty:.6f}"), # 精度控制
                            side=side,
                            order_type='LIMIT',
                            price=float(curr_price)
                        )
                        
                        # [Async] 提交订单
                        success = await self.oms.submit_order(req)
                        if success:
                            print(f"      -> Order Sent: {side} {qty:.4f} {sym}")
                        else:
                            print(f"      -> Order Failed: {sym}")

                # 记录决策
                self.storage_svc.log_decision(self.symbols, w_safe, f"Auto-Rebalance. Views: {str(descs)}")
            
            print(f"✅ Pipeline Cycle Complete.")
            
        except Exception as e:
            print(f"❌ Critical Error in Pipeline: {e}")
            import traceback
            traceback.print_exc()

    async def start_loop(self, interval=300):
        """启动守护进程循环 (Async Version)"""
        print(f"♾️ [Daemon] Starting infinite loop (Interval: {interval}s)")
        print("   Press Ctrl+C to stop.")
        
        while True:
            try:
                # [New] 使用 await 调用异步 pipeline
                await self.run_pipeline()
                
                print(f"   💤 Sleeping for {interval}s...")
                await asyncio.sleep(interval)
                
            except KeyboardInterrupt:
                print("\n🛑 [Daemon] Stopping Orchestrator.")
                break
            except Exception as e:
                print(f"⚠️ [Daemon] Unexpected Crash: {e}. Restarting in 10s...")
                await asyncio.sleep(10)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='QuantBot V3 Orchestrator')
    parser.add_argument('--loop', action='store_true', help='Run in continuous daemon mode')
    parser.add_argument('--interval', type=int, default=3600, help='Loop interval in seconds (default: 3600)')
    args = parser.parse_args()
    
    bot = QuantBotOrchestrator()
    
    # [New] 使用 asyncio.run 启动异步循环
    if args.loop:
        asyncio.run(bot.start_loop(args.interval))
    else:
        # 单次运行
        asyncio.run(bot.run_pipeline())