# QuantBot V3 Module: synthesis_engine/execution_gate.py
import numpy as np

class ExecutionGate:
    """
    执行风控门卫
    架构位置: Synthesis Engine -> Execution Gate
    """
    
    def __init__(self, config):
        self.max_pos = config['risk_control']['max_position']
        self.min_trade = config['risk_control']['min_trade_val']
        
    def check_safety(self, target_weights, total_equity):
        """
        :return: is_safe, safe_weights, message
        """
        safe_weights = target_weights.copy()
        msgs = []
        
        # 1. 单标的持仓限制
        for i, w in enumerate(safe_weights):
            if w > self.max_pos:
                safe_weights[i] = self.max_pos
                msgs.append(f"⚠️ Asset[{i}] weight {w:.2f} clipped to {self.max_pos}")
        
        # 2. 归一化 (如果被截断，剩余部分变成现金/未分配)
        # 这里我们不做强制归一化到1，允许持有现金
        
        msg_str = " | ".join(msgs) if msgs else "✅ Risk Check Passed"
        return True, safe_weights, msg_str