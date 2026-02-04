# QuantBot V3 Module: sidecar_antithesis/human_interface/components/page_backtest.py
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from core_thesis.backtest_engine.event_loop import BacktestEventLoop
from core_thesis.performance_analytics import PerformanceAnalytics

def render(services, config):
    st.title("🧪 回测实验室 (Backtest Lab)")
    st.markdown("---")
    
    # --- 1. 参数控制区 (Control Panel) ---
    with st.sidebar:
        st.header("⚙️ 时光机参数")
        
        # 回测周期
        days = st.slider("回测窗口 (Days)", 30, 365, 90, help="向后回溯的天数")
        
        # 压力测试参数
        st.subheader("🔮 上帝模式 (压力测试)")
        use_ai_sim = st.checkbox("模拟 AI 预测增强", value=False)
        ai_win_rate = None
        if use_ai_sim:
            ai_win_rate = st.slider("假设 AI 胜率", 0.1, 0.9, 0.6, 
                                  help="模拟 DeepSeek 给出正确 P/Q 观点的概率")
        
        # 启动按钮
        run_btn = st.button("🚀 启动回测 (Launch)", type="primary", use_container_width=True)
        st.caption(f"当前策略组合: {config['symbols']}")

    # --- 2. 核心逻辑区 (Execution Core) ---
    if run_btn:
        # 实例化引擎 (每次点击都生成新的实例以重置状态)
        engine = BacktestEventLoop(config)
        
        with st.spinner(f"正在推演过去 {days} 天的市场博弈..."):
            # A. 运行回测
            try:
                # result_df 包含 'Strategy' 列 (净值)
                equity_df = engine.run(days=days, ai_win_rate=ai_win_rate)
            except Exception as e:
                st.error(f"回测引擎崩溃: {e}")
                st.stop()
                
            if equity_df is None or equity_df.empty:
                st.warning("⚠️ 未生成回测数据 (可能是数据源连接失败或数据不足)")
                st.stop()
                
            # B. 计算绩效
            analytics = PerformanceAnalytics(equity_df['Strategy'])
            metrics = analytics.generate_report()
            
            # C. 获取内部数据 (账本)
            trade_log = pd.DataFrame(engine.portfolio.trade_log)
            history_df = pd.DataFrame(engine.portfolio.history)

        # --- 3. 结果展示区 (Dashboard) ---
        st.success("✅ 回测完成 (Backtest Complete)")
        
        # 3.1 核心指标卡片 (KPIs)
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("总收益 (Total Return)", f"{metrics.get('Total Return', 0)*100:+.2f}%")
        kpi2.metric("夏普比率 (Sharpe)", f"{metrics.get('Sharpe Ratio', 0):.2f}")
        kpi3.metric("最大回撤 (MaxDD)", f"{metrics.get('Max Drawdown', 0)*100:.2f}%", delta_color="inverse")
        kpi4.metric("胜率 (Win Rate)", f"{metrics.get('Win Rate', 0)*100:.2f}%")
        
        # 3.2 可视化图表 (Visuals)
        tab_equity, tab_drawdown, tab_trades = st.tabs(["📈 净值曲线", "📉 回撤分析", "📝 交易账本"])
        
        with tab_equity:
            # 绘制净值与持仓市值堆叠图
            if not history_df.empty:
                fig = px.area(history_df, x='timestamp', y=['cash', 'positions_val'], 
                              title="账户资产结构 (Cash vs Positions)",
                              labels={'value': 'Value ($)', 'variable': 'Asset Type'},
                              color_discrete_sequence=['#2E86C1', '#D4AC0D'])
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.line_chart(equity_df['Strategy'])
                
        with tab_drawdown:
            # 计算回撤序列
            wealth_index = analytics.equity
            previous_peaks = wealth_index.cummax()
            drawdown = (wealth_index - previous_peaks) / previous_peaks
            
            fig_dd = px.area(drawdown, title="历史回撤深度 (Underwater Plot)",
                             labels={'value': 'Drawdown %', 'index': 'Date'},
                             color_discrete_sequence=['#E74C3C'])
            st.plotly_chart(fig_dd, use_container_width=True)
            
        with tab_trades:
            st.subheader("交易流水 (Trade Log)")
            if not trade_log.empty:
                # 简单统计
                st.caption(f"共执行交易: {len(trade_log)} 笔 | 总佣金支出: ${trade_log['commission'].sum():.2f}")
                
                # 格式化展示
                display_log = trade_log.copy()
                display_log['timestamp'] = pd.to_datetime(display_log['timestamp']).dt.strftime('%Y-%m-%d')
                
                # 样式高亮
                def highlight_side(s):
                    return ['background-color: #d4edda; color: green' if v == 'buy' else 'background-color: #f8d7da; color: red' for v in s]
                
                st.dataframe(
                    display_log[['timestamp', 'symbol', 'side', 'price', 'qty', 'commission', 'cash_balance']]
                    .style.apply(highlight_side, subset=['side'])
                    .format({'price': '{:.2f}', 'qty': '{:.4f}', 'commission': '{:.4f}', 'cash_balance': '{:.2f}'}),
                    use_container_width=True
                )
            else:
                st.info("本次回测期间无交易触发 (可能是市场处于 Bear Regime 或未达阈值)")
    else:
        st.info("👈 请在左侧侧边栏配置参数并启动回测。")
        # 默认展示一个空状态图
        st.image("https://placehold.co/800x300/1e1e1e/FFF?text=Ready+to+Launch+Time+Machine", use_container_width=True)