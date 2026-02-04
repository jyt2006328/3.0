# QuantBot V3 Module: data_fabric/qlib_provider.py
import ccxt
import pandas as pd
import time
import numpy as np

class QlibProvider:
    """
    数据接入适配器。
    目前底层使用 CCXT 直连交易所，未来可无缝切换至 Qlib 离线数据源。
    """

    def __init__(self, config):
        self.exchange_id = config['api_gateways']['exchange']['id']
        try:
            self.exchange = getattr(ccxt, self.exchange_id)({
                'enableRateLimit': True,
                'timeout': 15000,
            })
        except Exception as e:
            print(f"❌ [DataFabric] Exchange Init Failed: {e}")
            self.exchange = None

    def fetch_realtime_data(self, symbols, limit=100):
        """模拟 Qlib 的数据加载接口"""
        data_dict = {}
        if not self.exchange: return None

        print(f"📡 [DataFabric] Streaming data from {self.exchange_id}...")
        
        for symbol in symbols:
            pair = f"{symbol}/USDT"
            try:
                ohlcv = self.exchange.fetch_ohlcv(pair, '1d', limit=limit)
                if not ohlcv: continue

                df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                df.set_index('timestamp', inplace=True)
                
                # 简单清洗
                df = df.ffill().dropna()
                data_dict[symbol] = df
                time.sleep(0.1)
            except Exception as e:
                print(f"   ⚠️ Fetch Error {pair}: {e}")
        
        return data_dict

    def get_aligned_close(self, data_dict):
        """工具方法：获取对齐的收盘价"""
        df_close = pd.DataFrame()
        for symbol, df in data_dict.items():
            df_close[symbol] = df['close']
        return df_close.ffill().dropna()