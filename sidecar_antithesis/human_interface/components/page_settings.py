import streamlit as st
import pandas as pd
import json

def render(services, config):
    st.title("⚙️ 系统管理 (System Admin)")
    
    tab1, tab2, tab3 = st.tabs(["🧠 记忆库与反馈", "🛠️ 参数配置", "💾 数据管理"])
    
    # --- Tab 1: 记忆库 ---
    with tab1:
        st.subheader("决策日志与 RLHF 样本")
        try:
            # 尝试查询 human_feedback 表 (如果存在)
            try:
                df = pd.read_sql("SELECT * FROM human_feedback ORDER BY timestamp DESC LIMIT 50", services['storage'].conn)
                st.dataframe(df, use_container_width=True)
            except:
                st.info("Human Feedback 表暂为空，显示 Decision Log")
                df_log = pd.read_sql("SELECT * FROM decision_log ORDER BY id DESC LIMIT 20", services['storage'].conn)
                st.dataframe(df_log, use_container_width=True)
        except Exception as e:
            st.error(f"数据库读取失败: {e}")

    # --- Tab 2: 配置编辑 (模拟) ---
    with tab2:
        st.subheader("模型超参数热更新")
        
        c1, c2 = st.columns(2)
        with c1:
            new_lookback = st.number_input("Lookback Window", 30, 365, config['hyperparameters'].get('lookback_window', 90))
            new_risk = st.number_input("Risk Delta", 1.0, 10.0, config['hyperparameters'].get('risk_aversion_delta', 2.5))
        with c2:
            new_tau = st.number_input("Tau", 0.01, 1.0, config['hyperparameters'].get('tau', 0.1))
            
        if st.button("💾 保存配置 (当前仅内存生效)"):
            # 实际项目中这里应写入 json 文件
            config['hyperparameters']['lookback_window'] = new_lookback
            config['hyperparameters']['risk_aversion_delta'] = new_risk
            config['hyperparameters']['tau'] = new_tau
            st.success("配置已更新！请去实盘页面验证变化。")

    # --- Tab 3: 数据管理 ---
    with tab3:
        st.subheader("缓存控制")
        st.info(f"当前监控资产: {len(config['symbols'])} 个")
        
        if st.button("🧹 清除 Streamlit 缓存"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success("全系统缓存已清除，请刷新页面。")