# QuantBot V3 Module: execution_layer/algo_trader/twap.py
import numpy as np
import time
from datetime import datetime, timedelta

class TWAPStrategy:
    """
    TWAP (Time Weighted Average Price) 拆单算法
    架构位置: Execution Layer -> Algo Trader
    目标: 在设定时间内均匀拆解订单，降低冲击成本。
    """
    
    def __init__(self, total_quantity, duration_minutes=60, slice_interval=5):
        """
        :param total_quantity: 总下单数量
        :param duration_minutes: 执行总时长
        :param slice_interval: 每次拆单间隔(分钟)
        """
        self.total_quantity = total_quantity
        self.duration = duration_minutes
        self.interval = slice_interval
        self.num_slices = int(duration_minutes / slice_interval)
        self.slice_size = total_quantity / self.num_slices
        self.executed_qty = 0
        
    def generate_schedule(self):
        """生成拆单计划表"""
        schedule = []
        now = datetime.now()
        
        for i in range(self.num_slices):
            exec_time = now + timedelta(minutes=i * self.interval)
            # 添加一点随机性 (+/- 10%) 防止被高频算法识别
            noise = np.random.uniform(0.9, 1.1)
            qty = self.slice_size * noise
            
            # 修正最后一片，确保总量一致
            if i == self.num_slices - 1:
                qty = self.total_quantity - sum(s['qty'] for s in schedule)
                
            schedule.append({
                'slice_id': i,
                'exec_time': exec_time.strftime("%H:%M:%S"),
                'qty': round(qty, 4)
            })
            
        print(f"🤖 [TWAP] Generated {self.num_slices} slices for total {self.total_quantity}")
        return schedule