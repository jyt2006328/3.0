import streamlit as st
import plotly.express as px

def render(services, config):
    st.title("🛠️ 超参数网格搜索 (Grid Search)")
    
    c1, c2 = st.columns([1, 2])
    
    with c1:
        st.subheader("搜索空间定义")
        r_range = st.multiselect("Risk Aversion (Delta)", [1.0, 2.5, 5.0, 10.0], default=[2.5, 5.0])
        t_range = st.multiselect("Tau (Uncertainty)", [0.05, 0.1, 0.2, 0.5], default=[0.1, 0.2])
        
        start_btn = st.button("🔍 开始暴力搜索", type="primary")
        
    with c2:
        if start_btn:
            grid = {
                'risk_aversion_delta': r_range,
                'tau': t_range,
                'lookback_window': [90] # 固定一个维度以减少计算量
            }
            
            with st.spinner("正在进行并行回测计算..."):
                df_res = services['optimizer'].run_grid_search(grid)
            
            st.success("寻优完成！")
            
            # 结果展示
            best = df_res.sort_values('Sharpe', ascending=False).iloc[0]
            st.info(f"🏆 **最佳参数组合**: Delta={best['risk_aversion_delta']}, Tau={best['tau']} (Sharpe: {best['Sharpe']:.2f})")
            
            st.dataframe(df_res.sort_values('Sharpe', ascending=False), use_container_width=True)
            
            # 热力图
            if len(r_range) > 1 and len(t_range) > 1:
                pivot = df_res.pivot_table(index='risk_aversion_delta', columns='tau', values='Sharpe')
                fig = px.imshow(pivot, title="Sharpe Ratio Heatmap", text_auto=True, color_continuous_scale='Viridis')
                st.plotly_chart(fig)