# QuantBot V3 Module: human_interface/feedback_collector.py
# Architecture Compliance Checked.
import sqlite3
import json
import logging
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Any, Union

# 配置日志
logger = logging.getLogger("feedback_collector")

class FeedbackCollector:
    """
    RLHF 反馈收集器
    职责:
    1. 记录人类专家(您)对交易信号的 'Approve' / 'Reject' 操作。
    2. 将这些交互记录转化为 Reward Model 可用的训练样本 (State, Action, Human_Reward)。
    """

    def __init__(self, db_path: str = "data/quantbot_v3.db"):
        self.db_path = db_path
        self._init_storage()

    def _init_storage(self):
        """初始化反馈存储表"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 创建反馈记录表
        # state_snapshot: 当时市场状态的 JSON 快照 (features)
        # model_action: 模型建议的动作 (Buy/Sell)
        # human_decision: 人类的决定 (Approve/Reject/Override)
        # override_value: 如果人类修改了仓位，具体数值是多少
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS human_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                trade_signal_id TEXT,
                symbol TEXT,
                state_snapshot TEXT,
                model_proposed_action TEXT,
                model_confidence REAL,
                human_decision TEXT, 
                human_rationale TEXT,
                override_action TEXT
            )
        ''')
        
        # 创建 RLHF 训练数据集视图或表（可选，这里简化为直接查询）
        conn.commit()
        conn.close()

    def log_feedback(self, 
                     signal_id: str,
                     symbol: str,
                     state_vector: Dict[str, Any],
                     model_action: str,
                     model_confidence: float,
                     human_decision: str,
                     rationale: str = "",
                     override_action: Optional[str] = None):
        """
        核心方法：记录一次人机交互
        
        Args:
            signal_id: 信号唯一ID
            state_vector: 当时的因子/特征字典 (State)
            model_action: 模型想干什么 (Action)
            human_decision: 'approve', 'reject', 'pass'
            rationale: 人类专家输入的理由 (用于后续 NLP 分析或作为注释)
            override_action: 如果人类手动改单，改成了什么
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO human_feedback 
                (trade_signal_id, symbol, state_snapshot, model_proposed_action, 
                 model_confidence, human_decision, human_rationale, override_action, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                signal_id,
                symbol,
                json.dumps(state_vector), # 序列化状态向量
                model_action,
                model_confidence,
                human_decision,
                rationale,
                override_action,
                datetime.now().isoformat()
            ))
            
            conn.commit()
            conn.close()
            logger.info(f"反馈已记录: Signal {signal_id} -> {human_decision}")
            
        except Exception as e:
            logger.error(f"记录反馈失败: {e}")

    def export_to_reward_dataset(self, limit: int = 1000) -> pd.DataFrame:
        """
        导出数据用于训练 Reward Model
        
        Logic:
        - Approve -> Reward = +1.0 (或基于实际收益修正)
        - Reject -> Reward = -1.0
        """
        conn = sqlite3.connect(self.db_path)
        query = f"SELECT * FROM human_feedback ORDER BY timestamp DESC LIMIT {limit}"
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if df.empty:
            return pd.DataFrame()

        # 数据清洗与格式化
        training_data = []
        for _, row in df.iterrows():
            decision = row['human_decision'].lower()
            
            # 简单的二元奖励映射
            if decision == 'approve':
                reward = 1.0
            elif decision == 'reject':
                reward = -1.0
            else:
                continue # 忽略不确定的操作
            
            training_data.append({
                'state': row['state_snapshot'], # 这是一个 JSON string，训练时需解析
                'action': row['model_proposed_action'],
                'reward': reward,
                'timestamp': row['timestamp']
            })
            
        return pd.DataFrame(training_data)

    def get_recent_stats(self):
        """获取最近的反馈统计，用于 Dashboard 展示"""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query("SELECT human_decision FROM human_feedback LIMIT 100", conn)
        conn.close()
        
        if df.empty:
            return {"approve_rate": 0, "total": 0}
            
        counts = df['human_decision'].value_counts()
        total = len(df)
        approve_rate = counts.get('approve', 0) / total
        
        return {
            "total_interactions": total,
            "approve_rate": round(approve_rate, 2),
            "reject_count": int(counts.get('reject', 0))
        }