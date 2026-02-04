# QuantBot V3 Module: sidecar_antithesis/human_interface/components/page_live.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import time
from datetime import datetime

def render(services, config):
    # --- 1. 状态栏与控制 (Header & Controls) ---
    col_header, col_ctrl = st.columns([3, 1])
    
    with col_header:
        st.title("🚀 实盘指挥室 (Live Cockpit)")
        st.caption(f"System Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Strategy Ensemble: Active")
        
    with col_ctrl:
        # 自动刷新控制器
        refresh_rate = st.selectbox("刷新频率 (Auto-Refresh)", 
                                  options=[0, 10, 30, 60], 
                                  format_func=lambda x: "🚫 暂停" if x==0 else f"⏱️ {x}s",
                                  index=2) # 默认30s
    
    # 手动刷新按钮
    if st.button("🔄 立即同步 (Sync Now)", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    # --- 2. 核心计算流 (The Pipeline) ---
    symbols = config['symbols']
    
    try:
        # A. 数据获取 (Data Layer)
        data_map = services['data'].fetch_realtime_data(symbols, limit=config['hyperparameters']['lookback_window'] + 50)
        if not data_map:
            st.warning("⚠️ 等待数据流接入 (Waiting for Data Stream)...")
            if refresh_rate > 0:
                time.sleep(refresh_rate)
                st.rerun()
            return

        df_close = services['data'].get_aligned_close(data_map)
        
        # B. 策略池计算 (Strategy Pool - Mixture of Experts)
        # 1. Technical (Thesis Base)
        scores_tech, factor_df, regime = services['factor'].calculate_factors(data_map)
        raw_w_tech = services['factor'].get_signal_weights(scores_tech)
        
        # [CRITICAL FIX] 强类型转换：无论底层返回 Array 还是 Dict，都统一转为 Dict
        if isinstance(raw_w_tech, dict):
            w_tech = raw_w_tech
        else:
            # 如果是 numpy array，则按顺序映射到 symbols
            # 确保长度匹配，防止 index error
            if len(raw_w_tech) == len(symbols):
                w_tech = dict(zip(symbols, raw_w_tech))
            else:
                w_tech = {s: 0.0 for s in symbols} # 异常兜底
        
        # 2. RL Agent (The Learner)
        w_rl = services['rl_agent'].predict(data_map)
        
        # 3. Genetic Programming (The Evolution) - Optional
        w_gp = {s: 0.0 for s in symbols}
        if "gp" in services:
            w_gp = services['gp'].predict_weights(data_map)
            
        # 4. Microstructure (The Microscope)
        liq_scores, _ = services['micro'].analyze_market_liquidity(data_map)
        
        # C. 策略融合 (Ensemble Logic)
        # 定义专家权重
        ensemble_weights = {
            'Technical': 0.4,
            'RL_Agent': 0.4,
            'Genetic': 0.2
        }
        
        w_ensemble = np.zeros(len(symbols))
        for i, sym in enumerate(symbols):
            # 现在 w_tech 必定是字典，.get() 方法安全了
            val = (w_tech.get(sym, 0.0) * ensemble_weights['Technical'] +
                   w_rl.get(sym, 0.0) * ensemble_weights['RL_Agent'] +
                   w_gp.get(sym, 0.0) * ensemble_weights['Genetic'])
            w_ensemble[i] = val
            
        # 归一化
        if np.sum(w_ensemble) > 0:
            w_ensemble = w_ensemble / np.sum(w_ensemble)
        
        # XAI 解释
        shap_df = services['xai'].explain_score(factor_df)
        
        # BL 协方差准备
        log_ret = np.log(df_close/df_close.shift(1)).dropna()
        if not log_ret.empty:
            cov_matrix = log_ret.cov().values * 365
            mkt_caps = (1 / (log_ret.std().values + 1e-9))
        else:
            cov_matrix = np.eye(len(symbols))
            mkt_caps = np.ones(len(symbols))

        # D. 宏观感知 (Antithesis)
        if 'live_ai_view' not in st.session_state:
            st.session_state['live_ai_view'] = ([], [], [])
        descs, P, Q = st.session_state['live_ai_view']
        
        # E. 融合 (Synthesis)
        if regime == 0.0:
            w_bl = w_ensemble # 熊市回退
        else:
            w_bl = services['bl'].compute_posterior(cov_matrix, mkt_caps, P, Q)
            w_bl = 0.5 * w_ensemble + 0.5 * w_bl
            
        # F. 进化 (Evolution)
        w_final = services['rlhf'].apply_evolution(symbols, w_bl)
        
        # G. 风控 (Gate)
        _, w_safe, risk_msg = services['gate'].check_safety(w_final, 100000)
        
    except Exception as e:
        st.error(f"Pipeline Error: {e}")
        # 打印简要堆栈，帮助排查
        import traceback
        st.caption(traceback.format_exc())
        return

    # --- 3. 态势感知 UI (Situational Awareness) ---
    
    # 3.1 顶部指标
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Market Regime", "Bull 🟢" if regime==1 else "Bear 🔴", help="基于 BTC MA200")
    
    # 策略离散度计算前再次确保类型安全
    tech_vals = [w_tech.get(s, 0) for s in symbols]
    rl_vals = [w_rl.get(s, 0) for s in symbols]
    divergence = np.std([tech_vals, rl_vals])
    
    m2.metric("Strategy Divergence", f"{divergence:.3f}", help="策略间分歧度")
    m3.metric("Liquidity Score", f"{np.mean(list(liq_scores.values())):.1f}", "Avg Kyle Lambda")
    m4.metric("RLHF Status", "Active", "Learning enabled")

    st.divider()

    # 3.2 主作战界面
    col_main, col_intel = st.columns([2, 1])
    
    with col_main:
        st.subheader("🤖 混合专家系统 (Mixture of Experts)")
        
        # 构造详细权重 DataFrame
        df_w = pd.DataFrame({
            "Symbol": symbols,
            "Tech (Thesis)": tech_vals,
            "RL Agent": rl_vals,
            "Genetic": [w_gp.get(s,0) for s in symbols],
            "➡ Ensemble": w_ensemble,
            "➡ Final Exec": w_safe
        })
        
        tab_vote, tab_data, tab_xai = st.tabs(["🗳️ 策略投票板", "🔢 详细数据", "🔍 因子解释"])
        
        with tab_vote:
            fig = px.bar(df_w.melt(id_vars='Symbol', value_vars=['Tech (Thesis)', 'RL Agent', 'Genetic', '➡ Ensemble']), 
                         x='Symbol', y='value', color='variable',
                         barmode='group', title="多策略观点对比 (Strategy Voting)",
                         color_discrete_sequence=px.colors.qualitative.Pastel)
            st.plotly_chart(fig, use_container_width=True)
            
        with tab_data:
            st.dataframe(df_w.style.background_gradient(cmap='Blues', axis=0), use_container_width=True)
            
        with tab_xai:
            if not shap_df.empty:
                st.caption("技术因子 SHAP 归因 (Why Technical Says So?)")
                fig_shap = go.Figure(data=go.Heatmap(
                    z=shap_df.T.values,
                    x=shap_df.index,
                    y=shap_df.columns,
                    colorscale='RdBu_r',
                    zmid=0
                ))
                fig_shap.update_layout(title="Feature Contribution Heatmap", height=400)
                st.plotly_chart(fig_shap, use_container_width=True)
                
        if "Passed" not in risk_msg:
            st.warning(f"🛡️ 风控介入: {risk_msg}")
        else:
            st.success(f"✅ {risk_msg}")

    # 3.3 侧边栏情报流
    with col_intel:
        st.subheader("📰 实时情报 (Intel Stream)")
        
        with st.spinner("Updating Intel..."):
            news_items = services['scraper'].fetch_latest_news(symbols, limit=5)
            
        news_container = st.container(height=400)
        for news in news_items:
            color = "green" if "Bullish" in news.get('sentiment_tag', '') else \
                    "red" if "Bearish" in news.get('sentiment_tag', '') else "gray"
            
            news_container.markdown(f"""
            **[:{color}[{news.get('sentiment_tag', 'INFO')}]] {news['title']}** *{news['timestamp']} | {news['source']}*
            """)
            news_container.divider()
            
        st.subheader("🧠 认知反馈")
        c1, c2 = st.columns(2)
        if c1.button("👍 批准", use_container_width=True):
            services['storage'].log_decision(symbols, w_safe, "Approve: Ensemble")
            st.toast("✅ 正反馈已记录")
        if c2.button("👎 驳回", use_container_width=True):
            services['storage'].log_decision(symbols, w_safe, "Reject: Ensemble")
            st.toast("❌ 负反馈已记录")

    if refresh_rate > 0:
        time.sleep(refresh_rate)
        st.rerun()