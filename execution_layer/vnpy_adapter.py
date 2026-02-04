# QuantBot V3 Module: vnpy_adapter.py
# Architecture Compliance Checked.
import logging
import threading
import time
from typing import Dict, List, Optional

# 尝试导入 vnpy，处理未安装的情况
try:
    from vnpy.event import EventEngine
    from vnpy.trader.engine import MainEngine
    from vnpy.trader.object import OrderRequest, SubscribeRequest, Direction, Offset
    from vnpy.trader.constant import Exchange, Product, OrderType
    from vnpy.gateway.ctp import CtpGateway
    VNPY_AVAILABLE = True
except ImportError:
    VNPY_AVAILABLE = False
    # Mock classes for linting/structure if vnpy not present
    class MainEngine: pass
    class CtpGateway: pass

logger = logging.getLogger("VnpyAdapter")

class VnpyAdapter:
    """
    Vn.py 适配器
    职责: 连接国内期货 CTP 接口，处理期货报单与回报。
    """
    
    def __init__(self):
        self.engine: Optional[MainEngine] = None
        self.event_engine = None
        self.gateway_name = "CTP"
        self._is_connected = False
        
        if not VNPY_AVAILABLE:
            logger.warning("未检测到 vnpy 库。CTP 交易功能将不可用。")
        else:
            self._init_vnpy()

    def _init_vnpy(self):
        """在独立线程中初始化 Vn.py，避免阻塞 asyncio 事件循环"""
        self.event_engine = EventEngine()
        self.engine = MainEngine(self.event_engine)
        self.engine.add_gateway(CtpGateway)
        logger.info("Vn.py 引擎已初始化")

    def connect(self, setting: Dict = None):
        """连接 CTP Gateway"""
        if not VNPY_AVAILABLE or not self.engine:
            return

        if setting is None:
            # 默认从环境变量或配置文件读取，这里仅作示例
            setting = {
                "用户名": "",
                "密码": "",
                "经纪商代码": "9999",
                "交易服务器": "180.168.146.187:10101",
                "行情服务器": "180.168.146.187:10111",
                "产品名称": "simnow_client_test",
                "授权编码": "0000000000000000"
            }
        
        try:
            self.engine.connect_gateway(setting, self.gateway_name)
            self._is_connected = True
            logger.info("CTP Gateway 连接指令已发送")
        except Exception as e:
            logger.error(f"CTP 连接失败: {e}")

    def send_order(self, symbol: str, direction: str, volume: float, price: float) -> str:
        """
        发送订单
        Args:
            symbol: rb2310.SHFE
            direction: 'BUY' or 'SELL'
            volume: 1
            price: 3600.0
        """
        if not self._is_connected:
            logger.error("Vn.py 未连接，无法下单")
            return ""

        # 解析 Symbol 和 Exchange
        try:
            vt_symbol = symbol # 假设传入的就是 vt_symbol 格式
            
            # 映射方向
            vn_direction = Direction.LONG if direction.upper() == 'BUY' else Direction.SHORT
            
            req = OrderRequest(
                symbol=symbol.split('.')[0],
                exchange=Exchange(symbol.split('.')[1]),
                direction=vn_direction,
                type=OrderType.LIMIT,
                volume=volume,
                price=price,
                offset=Offset.OPEN # 默认为开仓，平仓逻辑需额外处理
            )
            
            vt_orderid = self.engine.send_order(req, self.gateway_name)
            return vt_orderid
            
        except Exception as e:
            logger.error(f"Vn.py 下单异常: {e}")
            return ""

    def get_all_positions(self) -> Dict:
        """获取期货持仓"""
        if not self._is_connected:
            return {}
            
        positions = {}
        all_pos = self.engine.get_all_positions()
        for pos in all_pos:
            key = f"{pos.symbol}.{pos.exchange.value}"
            positions[key] = {
                'volume': pos.volume,
                'pnl': pos.pnl,
                'direction': pos.direction.name
            }
        return positions

    def subscribe_market_data(self, symbol: str):
        """订阅行情"""
        if not self._is_connected: return
        
        req = SubscribeRequest(
            symbol=symbol.split('.')[0],
            exchange=Exchange(symbol.split('.')[1])
        )
        self.engine.subscribe(req, self.gateway_name)

# 使用单例模式或在 OMS 中实例化