# QuantBot V3 Module: xai_service/lime_worker.py
# Architecture Compliance Checked.
import logging
import numpy as np
import pandas as pd
from typing import Any, Callable, Dict, List, Optional

# 尝试导入 lime，如果不存在则提供 Mock 实现以防报错
try:
    import lime
    import lime.lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False

logger = logging.getLogger("xai_lime")

class LocalInterpreter:
    """
    LIME (Local Interpretable Model-agnostic Explanations) 封装器
    
    职责:
    针对单笔交易决策，提供特征重要性解释。
    回答: "为什么在这个时间点，对于这个资产，模型给出了 Buy 信号？"
    """

    def __init__(self, training_data: pd.DataFrame, feature_names: List[str], mode: str = 'classification'):
        """
        初始化解释器
        
        Args:
            training_data: 用于统计特征分布的背景数据 (Pandas DataFrame or Numpy array)
            feature_names: 特征列名列表
            mode: 'classification' (预测涨跌) 或 'regression' (预测收益率)
        """
        self.feature_names = feature_names
        self.explainer = None
        
        if not LIME_AVAILABLE:
            logger.warning("LIME 库未安装 (pip install lime)。XAI 功能将不可用。")
            return

        # 将 DataFrame 转换为 numpy 用于 LIME
        train_np = training_data.values if isinstance(training_data, pd.DataFrame) else training_data

        try:
            self.explainer = lime.lime_tabular.LimeTabularExplainer(
                training_data=train_np,
                feature_names=self.feature_names,
                class_names=['Sell', 'Hold', 'Buy'] if mode == 'classification' else None,
                mode=mode,
                verbose=False,
                random_state=42
            )
            logger.info("LIME 解释器初始化就绪")
        except Exception as e:
            logger.error(f"LIME 初始化失败: {e}")

    def explain_instance(self, 
                         data_instance: np.ndarray, 
                         predict_fn: Callable, 
                         num_features: int = 5) -> Dict[str, float]:
        """
        解释单个实例
        
        Args:
            data_instance: 当前时刻的特征向量 (1D array)
            predict_fn: 模型的预测函数 (必须接收 2D array 输入，返回概率或数值)
            num_features: 返回前 N 个最重要的特征
            
        Returns:
            Dict: { 'RSI_14 > 70': -0.45, 'MA_50 < Price': 0.32 }
            正值表示支持当前预测结果，负值表示反对。
        """
        if not self.explainer:
            return {"error": "LIME_not_initialized"}

        try:
            # LIME 需要 data_instance 是 1D numpy array
            if isinstance(data_instance, pd.Series):
                data_instance = data_instance.values
            
            # 生成解释对象
            # num_samples 是扰动采样次数，越多越准但越慢，实盘通常设为 1000-5000
            exp = self.explainer.explain_instance(
                data_row=data_instance,
                predict_fn=predict_fn,
                num_features=num_features,
                num_samples=1000 
            )
            
            # 提取解释列表 [(feature_condition, weight), ...]
            explanation_list = exp.as_list()
            
            # 转换为字典格式方便前端 JSON 展示
            result = {k: v for k, v in explanation_list}
            
            logger.info(f"LIME 解释完成，Top 影响因子: {list(result.keys())}")
            return result

        except Exception as e:
            logger.error(f"解释生成失败: {e}")
            return {"error": str(e)}

    def simple_contribution_analysis(self, data_instance, coefficients):
        """
        备用方案：如果是线性模型，直接计算贡献度 (Feature * Coef)
        比 LIME 快得多，但仅适用于线性模型。
        """
        pass

# 使用示例 (伪代码):
# def model_predict_wrapper(input_array):
#     return complex_rl_model.predict(input_array)
# 
# interpreter = LocalInterpreter(train_df, feature_names=['RSI', 'MACD', ...])
# explanation = interpreter.explain_instance(current_market_features, model_predict_wrapper)
# print(explanation)