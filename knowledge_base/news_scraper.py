# QuantBot V3 Module: knowledge_base/news_scraper.py
import requests
import json
import random
import time
from datetime import datetime, timedelta

class NewsScraper:
    """
    新闻情报采集器 (The Eyes)
    架构位置: Knowledge Base -> Scraper
    职责: 获取非结构化文本数据（新闻、社交媒体），为 DeepSeek 提供上下文。
    """
    
    def __init__(self, config):
        self.config = config
        # 这里预留真实 API 的配置，如 CryptoPanic 或 NewsAPI
        self.api_key = config.get('api_gateways', {}).get('news_api', {}).get('key', None)
        self.base_url = "https://cryptopanic.com/api/v1/posts/"
        
    def fetch_latest_news(self, symbols, limit=10):
        """
        获取相关标的最新新闻
        :param symbols: 资产列表 ["BTC", "ETH"]
        :return: list of dict [{'title':..., 'source':..., 'sentiment':...}]
        """
        # 1. 如果配置了 API Key，尝试真实请求
        if self.api_key and "YOUR" not in self.api_key:
            return self._fetch_real_api(symbols, limit)
        
        # 2. 否则，生成高保真模拟数据 (为了系统可运行性)
        print("🌐 [Scraper] API Key not found. Using Simulation Mode for News.")
        return self._simulate_news_stream(symbols, limit)

    def _fetch_real_api(self, symbols, limit):
        """真实 API 调用逻辑"""
        news_items = []
        try:
            # 简单示例：获取 CryptoPanic 数据
            currencies = ",".join(symbols)
            url = f"{self.base_url}?auth_token={self.api_key}&currencies={currencies}&filter=important"
            resp = requests.get(url, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                for post in data.get('results', [])[:limit]:
                    news_items.append({
                        "timestamp": post['created_at'],
                        "title": post['title'],
                        "source": post['domain'],
                        "url": post['url'],
                        "content": post['title'] # 简版仅用标题
                    })
        except Exception as e:
            print(f"⚠️ [Scraper] API Fetch Error: {e}")
        
        return news_items

    def _simulate_news_stream(self, symbols, limit):
        """
        生成符合当前宏观语境的模拟新闻，用于测试 DeepSeek 的感知能力
        """
        templates = [
            ("Bullish", "{sym} transaction volume spikes 20% amid ETF inflow rumors."),
            ("Bearish", "Regulatory uncertainty clouds {sym} outlook as SEC delays ruling."),
            ("Neutral", "{sym} consolidates above support levels, waiting for macro cues."),
            ("Bullish", "Whale alert: 5000 {sym} moved to cold wallet, signaling accumulation."),
            ("Bearish", "Inflation concerns weigh on risk assets, {sym} faces sell pressure.")
        ]
        
        news_batch = []
        now = datetime.now()
        
        for i in range(limit):
            sym = random.choice(symbols)
            sentiment, text_tmpl = random.choice(templates)
            
            # 生成带时间戳的新闻
            t_news = now - timedelta(hours=random.randint(1, 48))
            
            item = {
                "timestamp": t_news.strftime("%Y-%m-%d %H:%M:%S"),
                "title": text_tmpl.format(sym=sym),
                "source": "SimulatedWire",
                "sentiment_tag": sentiment, # 预打标，方便调试
                "content": f"Full report regarding {sym} market movement..."
            }
            news_batch.append(item)
            
        # 按时间倒序
        news_batch.sort(key=lambda x: x['timestamp'], reverse=True)
        return news_batch

if __name__ == "__main__":
    # Unit Test
    scraper = NewsScraper({})
    news = scraper.fetch_latest_news(["BTC", "ETH"], 5)
    print(json.dumps(news, indent=2))