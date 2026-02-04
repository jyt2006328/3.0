# QuantBot V3 Module: synthesis_engine/bl_mixer.py
import numpy as np
from scipy.optimize import minimize

class BLMixer:
    """
    Black-Litterman 混合器
    架构位置: Synthesis Engine
    负责将 Thesis (数学先验) 和 Antithesis (AI/人 观点) 融合。
    """

    def __init__(self, config):
        # 从配置中读取 Grid Search 寻优后的参数
        self.delta = config['hyperparameters']['risk_aversion_delta']
        self.tau = config['hyperparameters']['tau']

    def compute_posterior(self, cov_matrix, market_caps, P, Q, confidence_decay=0.1):
        """
        计算后验分布 (Posterior)
        """
        # 1. 计算先验 (Implied Equilibrium)
        if np.sum(market_caps) == 0:
            w_mkt = np.ones(len(market_caps)) / len(market_caps)
        else:
            w_mkt = np.array(market_caps) / np.sum(market_caps)
            
        pi = self.delta * np.dot(cov_matrix, w_mkt)
        
        # 2. 融合观点
        # 维度对齐
        P, Q = np.array(P), np.array(Q)
        if len(P) == 0 or len(Q) == 0:
            return w_mkt # 回退
            
        min_len = min(len(P), len(Q))
        P, Q = P[:min_len], Q[:min_len]
        
        # 构造不确定性矩阵 Omega
        # 这里使用配置中的衰减系数动态生成
        omega = np.eye(min_len) * self.tau * confidence_decay
        
        # BL 核心公式
        try:
            tau_sigma_inv = np.linalg.inv(self.tau * cov_matrix)
            omega_inv = np.linalg.inv(omega)
            
            term1 = tau_sigma_inv + np.dot(np.dot(P.T, omega_inv), P)
            term2 = np.dot(tau_sigma_inv, pi) + np.dot(np.dot(P.T, omega_inv), Q)
            
            er_post = np.dot(np.linalg.inv(term1), term2)
            cov_post = cov_matrix + np.linalg.inv(term1)
            
            return self._mean_variance_opt(er_post, cov_post)
        except Exception as e:
            print(f"⚠️ [Synthesis] BL Math Error: {e}, Fallback to Market Cap.")
            return w_mkt

    def _mean_variance_opt(self, exp_ret, cov):
        """内部使用的均值方差优化器"""
        n = len(exp_ret)
        args = (exp_ret, cov)
        
        def neg_sharpe(w, r, c):
            p_r = np.sum(r * w)
            p_v = np.dot(w.T, np.dot(c, w))
            if p_v <= 0: return 100
            return -(p_r / np.sqrt(p_v))

        cons = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(n))
        
        res = minimize(neg_sharpe, [1./n]*n, args=args, bounds=bounds, constraints=cons, method='SLSQP')
        return res.x