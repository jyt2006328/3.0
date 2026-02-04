# QuantBot V3 Module: execution_layer/algo_trader/vwap.py
import numpy as np

class VWAPStrategy:
    """
    VWAP (Volume Weighted Average Price) 拆单算法
    架构位置: Execution Layer -> Algo Trader
    目标: 跟随市场成交量分布下单，在市场活跃时多成交。
    """
    
    def __init__(self, total_quantity, volume_profile=None):
        """
        :param volume_profile: 历史成交量分布曲线 (归一化列表)，若为None则使用默认U型曲线
        """
        self.total_quantity = total_quantity
        # 默认的加密货币全天成交量曲线 (简化模拟: 两头高中间低)
        if volume_profile is None:
            # 模拟24小时分布，每小时一个点
            base_curve = np.array([
                0.8, 0.6, 0.4, 0.3, 0.3, 0.4, 0.6, 0.9, # 00-08 (亚洲早盘活跃)
                1.0, 0.9, 0.8, 0.7, 0.6, 0.6, 0.7, 0.9, # 08-16 (欧洲/混盘)
                1.2, 1.5, 1.3, 1.1, 1.0, 0.9, 0.8, 0.9  # 16-24 (美股时段活跃)
            ])
            self.volume_profile = base_curve / np.sum(base_curve)
        else:
            self.volume_profile = np.array(volume_profile)
            
    def get_slice_qty(self, current_hour_index):
        """
        获取当前小时应执行的数量
        """
        if 0 <= current_hour_index < len(self.volume_profile):
            ratio = self.volume_profile[current_hour_index]
            return self.total_quantity * ratio
        return 0