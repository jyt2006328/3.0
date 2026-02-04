# QuantBot V3 Module: order_management.py
# Architecture Compliance Checked.
import asyncio
import logging
import uuid
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

# 引入下层适配器
from .ccxt_adapter import CCXTAdapter
from .vnpy_adapter import VnpyAdapter
from .algo_trader.twap import TWAPStrategy
from .algo_trader.vwap import VWAPStrategy

logger = logging.getLogger("OMS")

@dataclass
class OrderRequest:
    symbol: str
    volume: float
    side: str  # 'BUY' or 'SELL'
    order_type: str = 'LIMIT'
    price: float = 0.0
    strategy_id: str = 'MANUAL'
    algo_type: str = 'NORMAL'  # 'NORMAL', 'TWAP', 'VWAP'
    duration: int = 300  # 算法单执行持续时间(秒)
    order_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: str = 'PENDING'
    created_at: float = field(default_factory=lambda: datetime.now().timestamp())

class OrderManagementSystem:
    """
    QUANT3.0 统一订单管理系统 (OMS)
    
    职责:
    1. 路由: 根据 Symbol 将订单分发给 CCXT (Crypto) 或 Vnpy (Futures)
    2. 拆单: 识别大单并调用 AlgoTrader 进行拆解
    3. 状态: 维护活动订单的内存状态
    """

    def __init__(self):
        self.active_orders: Dict[str, OrderRequest] = {}
        self.ccxt_adapter = CCXTAdapter()
        self.vnpy_adapter = VnpyAdapter()
        self.running = False
        
        # 算法执行器池
        self.algo_executors = {} 

    async def start(self):
        """启动 OMS 服务"""
        logger.info("OMS 启动中...")
        self.running = True
        # 初始化连接
        await self.ccxt_adapter.init_exchange()
        # await self.vnpy_adapter.connect() # CTP连接通常需要单独配置
        logger.info("OMS 就绪")

    async def submit_order(self, order: OrderRequest) -> bool:
        """
        提交订单入口
        """
        logger.info(f"收到订单请求: {order.side} {order.volume} {order.symbol} @ {order.algo_type}")
        
        # 1. 风控检查 (简易版)
        if order.volume <= 0:
            logger.error(f"订单数量无效: {order.volume}")
            return False

        self.active_orders[order.order_id] = order

        # 2. 判断是否需要算法拆单
        if order.algo_type in ['TWAP', 'VWAP']:
            return await self._start_algo_execution(order)
        
        # 3. 普通订单直接路由
        return await self._route_execution(order)

    async def _route_execution(self, order: OrderRequest) -> bool:
        """
        路由逻辑:
        - '/' 结尾 (BTC/USDT) -> Crypto (CCXT)
        - '.' 结尾 (rb2305.SHFE) -> Futures (Vn.py)
        """
        try:
            if '/' in order.symbol:
                # Crypto Route
                result = await self.ccxt_adapter.create_order(
                    symbol=order.symbol,
                    type=order.order_type.lower(),
                    side=order.side.lower(),
                    amount=order.volume,
                    price=order.price
                )
                order.status = 'SUBMITTED'
                logger.info(f"CCXT 订单已提交: {result['id']}")
                return True
                
            elif '.' in order.symbol or len(order.symbol) < 8: # 简单判断逻辑
                # Futures Route (CTP)
                result = self.vnpy_adapter.send_order(
                    symbol=order.symbol,
                    direction=order.side,
                    volume=order.volume,
                    price=order.price
                )
                order.status = 'SUBMITTED'
                logger.info(f"Vn.py 订单已提交: {result}")
                return True
                
            else:
                logger.error(f"无法识别的 Symbol 格式: {order.symbol}")
                return False

        except Exception as e:
            logger.error(f"下单执行失败: {e}")
            order.status = 'FAILED'
            return False

    async def _start_algo_execution(self, order: OrderRequest) -> bool:
        """启动算法交易子任务"""
        logger.info(f"启动 {order.algo_type} 算法执行...")
        
        if order.algo_type == 'TWAP':
            strategy = TWAPStrategy(self.ccxt_adapter, order)
        elif order.algo_type == 'VWAP':
            strategy = VWAPStrategy(self.ccxt_adapter, order)
        else:
            return False
            
        # 异步启动策略，不阻塞主循环
        task = asyncio.create_task(strategy.run())
        self.algo_executors[order.order_id] = task
        return True

    async def cancel_order(self, order_id: str):
        """撤单逻辑"""
        if order_id in self.active_orders:
            # 如果是算法单，取消 Task
            if order_id in self.algo_executors:
                self.algo_executors[order_id].cancel()
                logger.info(f"算法单 {order_id} 已停止")
            
            # TODO: 发送交易所撤单请求
            order = self.active_orders[order_id]
            order.status = 'CANCELLED'
            logger.info(f"订单 {order_id} 已撤销")

    async def get_positions(self):
        """聚合查询持仓"""
        crypto_pos = await self.ccxt_adapter.fetch_balance()
        futures_pos = self.vnpy_adapter.get_all_positions()
        return {**crypto_pos, **futures_pos}