import asyncio
import json
import logging
import time
from typing import Callable, Dict, List, Optional, Union
from dataclasses import dataclass
from datetime import datetime

# 尝试导入 websockets，如果未安装则提示
try:
    import websockets
except ImportError:
    websockets = None

# 配置日志
logger = logging.getLogger("stream_ingest")

@dataclass
class TickData:
    symbol: str
    timestamp: float
    price: float
    volume: float
    bid: float = 0.0
    ask: float = 0.0
    source: str = "unknown"

class StreamConnector:
    """流连接器基类"""
    async def connect(self): raise NotImplementedError
    async def subscribe(self, symbols: List[str]): raise NotImplementedError
    async def listen(self, callback: Callable[[TickData], None]): raise NotImplementedError

class BinanceWebSocketStreamer(StreamConnector):
    """
    Binance WebSocket 实时行情接入
    实现断线重连和心跳机制
    """
    BASE_URL = "wss://stream.binance.com:9443/ws"

    def __init__(self, api_key: Optional[str] = None):
        if websockets is None:
            raise ImportError("请安装 'websockets' 库以使用实时流接入: pip install websockets")
        self.api_key = api_key
        self.ws = None
        self.symbols = []
        self.running = False
        self.reconnect_delay = 5  # 秒

    async def connect(self):
        """建立 WebSocket 连接"""
        logger.info(f"正在连接到行情源: {self.BASE_URL}...")
        try:
            self.ws = await websockets.connect(self.BASE_URL)
            self.running = True
            logger.info("行情源连接成功")
            # 如果有待订阅的列表，重新订阅
            if self.symbols:
                await self._send_subscribe(self.symbols)
        except Exception as e:
            logger.error(f"连接失败: {e}")
            self.running = False

    async def subscribe(self, symbols: List[str]):
        """订阅交易对，例如 ['btcusdt', 'ethusdt']"""
        self.symbols = [s.lower() for s in symbols]
        if self.running and self.ws:
            await self._send_subscribe(self.symbols)

    async def _send_subscribe(self, symbols: List[str]):
        """发送订阅指令协议"""
        streams = [f"{s}@trade" for s in symbols] # 订阅逐笔成交
        payload = {
            "method": "SUBSCRIBE",
            "params": streams,
            "id": int(time.time())
        }
        await self.ws.send(json.dumps(payload))
        logger.info(f"已订阅流: {streams}")

    async def listen(self, callback: Callable[[TickData], None]):
        """
        主循环：监听消息并回调
        实现自动重连机制
        """
        while True:
            try:
                if not self.running or not self.ws:
                    await self.connect()
                    
                async for message in self.ws:
                    data = json.loads(message)
                    
                    # 忽略心跳或非交易数据
                    if "e" not in data or data["e"] != "trade":
                        continue

                    # 解析 Binance 数据格式
                    tick = TickData(
                        symbol=data['s'],           # Symbol
                        timestamp=data['E'] / 1000, # Event time (ms -> s)
                        price=float(data['p']),     # Price
                        volume=float(data['q']),    # Quantity
                        source="binance_ws"
                    )
                    
                    # 异步或同步回调
                    if asyncio.iscoroutinefunction(callback):
                        await callback(tick)
                    else:
                        callback(tick)
            
            except Exception as e:
                logger.error(f"流连接中断: {e}")
                self.running = False
                logger.info(f"{self.reconnect_delay}秒后尝试重连...")
                await asyncio.sleep(self.reconnect_delay)

class DataFabricStreamer:
    """
    DataFabric 的统一流入口
    可以同时管理 WebSocket, ZMQ (用于本地回测或模拟) 等多个源
    """
    def __init__(self):
        self.connectors: List[StreamConnector] = []
        self.data_queue = asyncio.Queue()

    def add_binance_source(self, symbols: List[str]):
        connector = BinanceWebSocketStreamer()
        # 预存订阅列表，实际连接在 start 时发生
        connector.symbols = symbols 
        self.connectors.append(connector)

    async def _ingest_callback(self, tick: TickData):
        """将清洗后的 Tick 放入内部队列"""
        # 这里可以加入简单的流式计算（如实时计算 VWAP）
        await self.data_queue.put(tick)
        # print(f"Ingest: {tick.symbol} @ {tick.price}") # Debug

    async def start(self):
        """启动所有连接器"""
        tasks = []
        for conn in self.connectors:
            # 启动连接器的监听循环，绑定回调
            tasks.append(asyncio.create_task(conn.listen(self._ingest_callback)))
        
        logger.info("DataFabric 流接入层已启动")
        await asyncio.gather(*tasks)

    async def get_latest_tick(self) -> TickData:
        """下游消费者调用此方法获取数据"""
        return await self.data_queue.get()

# 用法示例 (在 main_orchestrator 中调用):
# streamer = DataFabricStreamer()
# streamer.add_binance_source(['btcusdt', 'ethusdt'])
# asyncio.run(streamer.start())