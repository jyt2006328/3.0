# QuantBot V3 Module: synthesis_engine/rlhf_reward_model.py
import numpy as np
import json
import pandas as pd
from data_fabric.storage_engine import StorageEngine

class RLHFRewardModel:
    """
    人类反馈奖励模型 (RLHF Adapter)
    架构位置: Synthesis Engine -> RLHF Reward Model
    职责: 读取 Knowledge Base (SQLite) 中的人类偏好，计算权重惩罚项。
    """
    
    def __init__(self, config):
        # 复用存储引擎连接
        self.storage = StorageEngine()
        self.learning_rate = config.get('rlhf_learning_rate', 0.2)  # 进化速率
        self.feedback_types = config.get('feedback_types', ['Reject', 'Approve'])
        self.max_feedback_records = config.get('max_feedback_records', 100)
        
    def _get_feedback_data(self):
        """
        获取人类反馈数据，优先使用human_feedback表，降级使用decision_log
        """
        c = self.storage.conn.cursor()
        
        # 1. 检查是否存在专门的feedback表
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='human_feedback'")
        has_feedback_table = c.fetchone() is not None
        
        if has_feedback_table:
            # 使用V3设计的规范表
            try:
                query = f'''
                    SELECT d.symbols, d.weights, h.feedback_type
                    FROM human_feedback h
                    JOIN decision_log d ON h.decision_id = d.id
                    WHERE h.feedback_type IN (-1, 1)  # -1: dislike, 1: like
                    ORDER BY h.timestamp DESC
                    LIMIT {self.max_feedback_records}
                '''
                return pd.read_sql_query(query, self.storage.conn), "feedback_table"
            except Exception as e:
                print(f"   ⚠️ [RLHF] Feedback table query failed: {e}")
                # 降级到decision_log查询
        
        # 2. 降级：从decision_log的memo字段解析
        try:
            # 构建更灵活的查询条件
            conditions = []
            if 'Reject' in self.feedback_types:
                conditions.append("memo LIKE '%Reject%'")
            if 'Approve' in self.feedback_types:
                conditions.append("memo LIKE '%Approve%'")
            
            if not conditions:
                return pd.DataFrame(), "no_conditions"
                
            where_clause = " OR ".join(conditions)
            query = f'''
                SELECT symbols, weights, memo
                FROM decision_log
                WHERE {where_clause}
                ORDER BY id DESC
                LIMIT {self.max_feedback_records}
            '''
            return pd.read_sql_query(query, self.storage.conn), "decision_log"
        except Exception as e:
            print(f"   ⚠️ [RLHF] Decision log query failed: {e}")
            return pd.DataFrame(), "error"
    
    def _calculate_feedback_penalty(self, symbols, feedback_data, data_source):
        """
        根据反馈数据计算惩罚向量
        """
        penalty_vector = np.zeros(len(symbols))
        positive_vector = np.zeros(len(symbols))
        count_negative = 0
        count_positive = 0
        
        for _, row in feedback_data.iterrows():
            try:
                hist_syms = json.loads(row['symbols'])
                hist_w = json.loads(row['weights'])
                
                # 检查符号列表是否匹配当前组合
                if hist_syms != symbols:
                    continue
                
                if data_source == "feedback_table":
                    # 从规范表获取反馈类型
                    feedback_type = row['feedback_type']
                    if feedback_type == -1:  # 负面反馈
                        penalty_vector += np.array(hist_w)
                        count_negative += 1
                    elif feedback_type == 1:  # 正面反馈
                        positive_vector += np.array(hist_w)
                        count_positive += 1
                else:
                    # 从memo字段解析反馈类型
                    memo = row.get('memo', '').lower()
                    if 'reject' in memo:
                        penalty_vector += np.array(hist_w)
                        count_negative += 1
                    elif 'approve' in memo:
                        positive_vector += np.array(hist_w)
                        count_positive += 1
                        
            except (json.JSONDecodeError, ValueError, KeyError) as e:
                continue
        
        return penalty_vector, positive_vector, count_negative, count_positive
    
    def apply_evolution(self, symbols, proposed_weights):
        """
        V3 标准接口: 执行进化修正
        """
        # 1. 获取反馈数据
        feedback_data, data_source = self._get_feedback_data()
        
        if feedback_data.empty:
            # 无反馈数据，返回原始权重
            return proposed_weights
        
        print(f"   📊 [RLHF] Loaded {len(feedback_data)} feedback records from {data_source}")
        
        # 2. 计算反馈影响向量
        penalty_vector, positive_vector, neg_count, pos_count = self._calculate_feedback_penalty(
            symbols, feedback_data, data_source
        )
        
        if neg_count == 0 and pos_count == 0:
            return proposed_weights
        
        # 3. 应用进化修正
        final_weights = proposed_weights.copy()
        
        if neg_count > 0:
            # 应用惩罚（对负面反馈）
            avg_penalty = penalty_vector / neg_count
            penalty_effect = avg_penalty * self.learning_rate
            final_weights -= penalty_effect
            print(f"   🧬 [RLHF] Applying penalty based on {neg_count} rejections")
        
        if pos_count > 0:
            # 应用奖励（对正面反馈）- 可选，根据需求开启
            # avg_reward = positive_vector / pos_count
            # reward_effect = avg_reward * (self.learning_rate * 0.5)  # 奖励系数较低
            # final_weights += reward_effect
            # print(f"   👍 [RLHF] Considering {pos_count} approvals")
            pass
        
        # 4. 确保权重有效
        # 防止负权重
        final_weights = np.maximum(final_weights, 0)
        
        # 防止所有权重归零
        if np.sum(final_weights) == 0:
            print(f"   ⚠️ [RLHF] All weights penalized to zero, reverting to original")
            return proposed_weights
        
        # 归一化
        final_weights = final_weights / np.sum(final_weights)
        
        # 5. 记录调整信息（可选调试）
        if neg_count > 0 or pos_count > 0:
            weight_change = np.abs(final_weights - proposed_weights).sum()
            print(f"   📈 [RLHF] Total weight change: {weight_change:.4f}")
        
        return final_weights