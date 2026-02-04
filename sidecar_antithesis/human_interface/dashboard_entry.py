# QuantBot V3 Module: sidecar_antithesis/human_interface/dashboard_entry.py
import streamlit as st
import json
import sys
import os

# --- 0. 环境引导 (Bootstrapping) ---
current_dir = os.path.dirname(os.path.abspath(__file__))
# [FIX] 修正路径回退层级：
# current_dir = .../human_interface
# up1 = .../sidecar_antithesis
# up2 = .../QUANT3.0 (Project Root)
project_root = os.path.dirname(os.path.dirname(current_dir))

if project_root not in sys.path:
    sys.path.append(project_root)

# 引入核心组件
from data_fabric.qlib_provider import QlibProvider
from data_fabric.feature_engineering.technical import TechnicalFactorEngine
from data_fabric.feature_engineering.microstructure import MicrostructureEngine
from data_fabric.storage_engine import StorageEngine
from knowledge_base.news_scraper import NewsScraper
from sidecar_antithesis.macro_perception.deepseek_agent import DeepSeekAgent
from sidecar_antithesis.xai_service.shap_explainer import LinearSHAPExplainer
from synthesis_engine.bl_mixer import BLMixer
from synthesis_engine.rlhf_reward_model import RLHFRewardModel
from synthesis_engine.execution_gate import ExecutionGate
from core_thesis.portfolio_optimizer import GridSearchOptimizer
from core_thesis.strategy_pool.rl_agent import FinRLAgent

try:
    from core_thesis.strategy_pool.gp_alpha import GeneticAlphaStrategy
    HAS_GP = True
except ImportError:
    HAS_GP = False

# 引入 UI 组件
try:
    from sidecar_antithesis.human_interface.components import page_live, page_backtest, page_optimization, page_settings
except ImportError:
    from components import page_live, page_backtest, page_optimization, page_settings

# --- 1. 全局配置 (Global Config) ---
st.set_page_config(
    page_title="QuantBot V3 Cockpit", 
    layout="wide", 
    page_icon="📡",
    initial_sidebar_state="expanded"
)

# 加载配置
@st.cache_resource
def load_system_config():
    possible_paths = [
        os.path.join(project_root, "configs", "system_config.json"),
        "configs/system_config.json"
    ]
    for p in possible_paths:
        if os.path.exists(p):
            with open(p, 'r') as f: return json.load(f)
    return None

config = load_system_config()
if not config:
    st.error(f"❌ Critical Error: system_config.json not found in {project_root}/configs")
    st.stop()

# --- [NEW] 系统治理模块 (Governance Module) ---
STATE_FILE = os.path.join(project_root, "configs", "runtime_state.json")

def get_system_state():
    """读取系统运行状态"""
    if not os.path.exists(STATE_FILE):
        return True # 默认开启
    try:
        with open(STATE_FILE, 'r') as f:
            state = json.load(f)
            return state.get("is_active", True)
    except:
        return True

def set_system_state(is_active):
    """写入系统运行状态"""
    # [FIX] 防御性编程：写入前确保目录存在
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    
    with open(STATE_FILE, 'w') as f:
        json.dump({"is_active": is_active, "updated_at": str(st.session_state.get('time', ''))}, f)

# --- 2. 服务依赖注入 (Dependency Injection) ---
@st.cache_resource
def init_services(_config):
    """单例模式初始化所有微服务"""
    db_path = os.path.join(project_root, "data", "quantbot_v3.db")
    
    services = {
        "data": QlibProvider(_config),
        "factor": TechnicalFactorEngine(_config),
        "micro": MicrostructureEngine(_config),
        "storage": StorageEngine(db_path),
        "scraper": NewsScraper(_config),
        "ai": DeepSeekAgent(_config),
        "rl_agent": FinRLAgent(_config),
        "xai": LinearSHAPExplainer(_config),
        "bl": BLMixer(_config),
        "rlhf": RLHFRewardModel(_config),
        "gate": ExecutionGate(_config),
        "optimizer": GridSearchOptimizer(_config)
    }
    
    if HAS_GP:
        services["gp"] = GeneticAlphaStrategy(_config)
    
    return services

with st.spinner("正在初始化量子核心 (Initializing Core Services)..."):
    services = init_services(config)

# --- 3. 导航架构与总控 (Navigation & Master Switch) ---
st.sidebar.title("🧬 QuantBot V3")
st.sidebar.caption(f"Ver: {config.get('version', '3.x')} | Mode: {'PAPER' if config['api_gateways']['exchange']['paper_trading'] else 'REAL'}")

st.sidebar.markdown("---")
st.sidebar.subheader("🚨 总控开关 (Master Switch)")

# 渲染总开关
current_state = get_system_state()
if current_state:
    status_msg = "🟢 系统运行中 (SYSTEM ARMED)"
    toggle_val = True
else:
    status_msg = "🛑 全局熔断 (SYSTEM HALTED)"
    toggle_val = False

new_state = st.sidebar.toggle(status_msg, value=toggle_val)

# 状态变更处理
if new_state != current_state:
    set_system_state(new_state)
    st.rerun()

if not new_state:
    st.sidebar.error("⚠️ ORCHESTRATOR PAUSED")
    st.sidebar.warning("后台自动交易线程已挂起。仅允许手动操作或回测。")

st.sidebar.markdown("---")

# 侧边栏状态指示
api_status = "🟢 Online" if config['api_gateways']['exchange']['paper_trading'] else "🔴 Live Trading"
st.sidebar.info(f"Exchange Link: {api_status}")

nav = st.sidebar.radio("Command Center", [
    "🚀 实盘控制台 (Live Console)", 
    "🧪 回测实验室 (Backtest Lab)", 
    "🛠️ 参数寻优 (Optimization)", 
    "⚙️ 系统管理 (System Admin)"
])

# --- 4. 路由分发 ---
if "实盘" in nav:
    page_live.render(services, config)
elif "回测" in nav:
    page_backtest.render(services, config)
elif "寻优" in nav:
    page_optimization.render(services, config)
elif "管理" in nav:
    page_settings.render(services, config)