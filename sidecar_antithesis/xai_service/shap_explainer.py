# QuantBot V3 Module: sidecar_antithesis/xai_service/shap_explainer.py
import pandas as pd
import numpy as np

class LinearSHAPExplainer:
    """
    轻量级 SHAP 解释器
    架构位置: Sidecar Antithesis -> XAI Service
    职责: 对因子工厂的打分进行归因，解释"为什么看多/看空"。
    """
    
    def __init__(self, config=None):
        # 必须与 TechnicalFactorEngine 中的权重保持一致
        # 在完全体中，这些权重应该从 config 读取或由模型训练得出
        self.weights = {
            'Momentum (RSI)': 0.4,
            'Trend (MACD)': 0.4,
            'Low Volatility': 0.2
        }
        
    def explain_score(self, factor_details):
        """
        计算 SHAP 值 (贡献度)
        :param factor_details: DataFrame, 包含 'Score_Mom', 'Score_Trend', 'Score_LowVol'
        :return: DataFrame (SHAP values)
        """
        shap_values = pd.DataFrame(index=factor_details.index)
        
        # 线性模型的 SHAP 值就是: 特征值 * 权重 - (基准值 * 权重)
        # 这里假设基准值为 0 (中性市场)
        
        try:
            if 'Score_Mom' in factor_details.columns:
                shap_values['Momentum'] = factor_details['Score_Mom'] * self.weights['Momentum (RSI)']
            
            if 'Score_Trend' in factor_details.columns:
                shap_values['Trend'] = factor_details['Score_Trend'] * self.weights['Trend (MACD)']
                
            if 'Score_LowVol' in factor_details.columns:
                shap_values['Volatility'] = factor_details['Score_LowVol'] * self.weights['Low Volatility']
                
            # 加上一列 Total 用于校验
            shap_values['Total_Score'] = shap_values.sum(axis=1)
            
            return shap_values
            
        except Exception as e:
            print(f"⚠️ [XAI] Explanation failed: {e}")
            return pd.DataFrame()

    def generate_natural_language(self, symbol, shap_row):
        """生成自然语言解释"""
        try:
            top_factor = shap_row.idxmax()
            score = shap_row[top_factor]
            
            if score > 0.1:
                return f"看多由 {top_factor} 主导 (贡献 +{score:.2f})"
            elif score < -0.1:
                return f"看空受 {top_factor} 拖累 (贡献 {score:.2f})"
            else:
                return "观点中性，无显著驱动因子"
        except:
            return "无法解释"