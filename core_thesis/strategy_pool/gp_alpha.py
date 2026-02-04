# QuantBot V3 Module: core_thesis/strategy_pool/gp_alpha.py
import numpy as np
import pandas as pd
try:
    from gplearn.genetic import SymbolicTransformer
    HAS_GP = True
except ImportError:
    HAS_GP = False

class GeneticAlphaStrategy:
    """
    遗传规划 Alpha 工厂 (Evolutionary Engine)
    架构位置: Core Thesis -> Strategy Pool
    职责: 利用符号回归自动挖掘非线性因子公式 (Symbolic Regression)。
    """
    
    def __init__(self, config):
        self.generations = 5  # 进化代数 (实盘建议 20+)
        self.population_size = 500 # 种群规模
        self.tournament_size = 20
        self.hall_of_fame = 20
        self.n_components = 3 # 最终保留的前3名因子
        self.feature_names = ['open', 'high', 'low', 'close', 'volume']
        self.gp_model = None
        
        if not HAS_GP:
            print("⚠️ [GP-Alpha] 'gplearn' not installed. Strategy disabled.")

    def _prepare_data(self, data_dict):
        """
        数据对齐与展平 (GP 需要 2D 数组)
        :return: X (Features), y (Target/Next Return)
        """
        # 简单处理：将所有标的数据拼接
        X_list = []
        y_list = []
        
        for sym, df in data_dict.items():
            if len(df) < 50: continue
            
            # 构造特征 (归一化)
            df_feat = df[self.feature_names].copy()
            # 简单的归一化: 除以收盘价或对数差分
            for col in ['open', 'high', 'low']:
                df_feat[col] = df_feat[col] / df_feat['close']
            df_feat['volume'] = np.log1p(df_feat['volume'])
            df_feat['close'] = 1.0 # close本身作为基准
            
            # 构造目标: 下一期收益
            target = df['close'].pct_change().shift(-1)
            
            # 去除空值
            valid_idx = ~target.isna()
            X_list.append(df_feat[valid_idx].values)
            y_list.append(target[valid_idx].values)
            
        if not X_list: return None, None
        
        return np.vstack(X_list), np.concatenate(y_list)

    def fit(self, data_dict):
        """
        训练遗传模型 (挖掘因子)
        """
        if not HAS_GP: return
        
        print(f"🧬 [GP-Alpha] Starting Evolution ({self.generations} gens)...")
        X, y = self._prepare_data(data_dict)
        if X is None: return

        # 定义函数集
        function_set = ['add', 'sub', 'mul', 'div', 'sqrt', 'log', 'abs', 'neg', 'inv', 'max', 'min']
        
        self.gp_model = SymbolicTransformer(
            generations=self.generations,
            population_size=self.population_size,
            hall_of_fame=self.hall_of_fame,
            n_components=self.n_components,
            function_set=function_set,
            parsimony_coefficient=0.001,
            max_samples=0.9,
            verbose=1,
            random_state=42
        )
        
        self.gp_model.fit(X, y)
        print("✅ [GP-Alpha] Evolution Complete. Top Factors found.")
        
        # 打印挖掘出的公式
        for i, program in enumerate(self.gp_model._best_programs):
            if program:
                print(f"   Factor_{i}: {program}")

    def predict_weights(self, data_dict):
        """
        应用挖掘出的因子进行预测
        """
        if not HAS_GP or self.gp_model is None:
            # 回退：返回等权
            symbols = list(data_dict.keys())
            return {s: 1.0/len(symbols) for s in symbols}
            
        scores = {}
        for sym, df in data_dict.items():
            if len(df) < 5: 
                scores[sym] = 0
                continue
                
            # 准备单条数据的最新特征
            # 注意：需与训练时的预处理保持一致
            last_row = df.iloc[-1]
            feat_vec = np.array([
                last_row['open']/last_row['close'],
                last_row['high']/last_row['close'],
                last_row['low']/last_row['close'],
                1.0, # close
                np.log1p(last_row['volume'])
            ]).reshape(1, -1)
            
            # 生成因子值
            gp_features = self.gp_model.transform(feat_vec)
            # 简单策略：将所有生成的因子值求和作为最终得分
            # (更高级的做法是将这些因子输入线性回归模型)
            final_score = np.sum(gp_features)
            scores[sym] = final_score
            
        # Softmax 转权重
        symbols = list(scores.keys())
        raw_scores = np.array([scores[s] for s in symbols])
        
        # 处理异常值
        raw_scores = np.nan_to_num(raw_scores)
        
        exp_s = np.exp(raw_scores)
        if np.sum(exp_s) == 0:
            return {s: 1.0/len(symbols) for s in symbols}
            
        w = exp_s / np.sum(exp_s)
        return dict(zip(symbols, w))