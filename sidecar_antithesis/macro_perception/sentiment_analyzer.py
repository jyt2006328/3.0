import logging
from typing import Dict, Union, Optional

# 配置日志
logger = logging.getLogger("sentiment_engine")

class LocalSentimentEngine:
    """
    本地 NLP 引擎
    职责：在不消耗 LLM Token 的情况下，对高频新闻流进行快速情感打分。
    模式：
    1. VADER (默认): 基于规则，极快，适合社交媒体短文本。
    2. FinBERT (可选): 基于 Transformer，金融领域精准，需要 torch 和 transformers 库。
    """

    def __init__(self, mode: str = "vader", device: str = "cpu"):
        self.mode = mode
        self.device = device
        self.analyzer = None
        self._initialize_model()

    def _initialize_model(self):
        """根据模式初始化底层模型"""
        logger.info(f"正在初始化本地情感引擎，模式: {self.mode}...")

        if self.mode == "vader":
            try:
                from nltk.sentiment.vader import SentimentIntensityAnalyzer
                import nltk
                # 确保词库已下载
                try:
                    nltk.data.find('sentiment/vader_lexicon.zip')
                except LookupError:
                    nltk.download('vader_lexicon', quiet=True)
                
                self.analyzer = SentimentIntensityAnalyzer()
                logger.info("VADER 引擎初始化成功")
            except ImportError:
                logger.error("缺少 nltk 库。请安装: pip install nltk")
                self.analyzer = None

        elif self.mode == "finbert":
            try:
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                from transformers import pipeline
                
                logger.info("正在加载 ProsusAI/finbert 模型 (可能需要下载)...")
                # 使用 HuggingFace 的 Pipeline 简化推理
                self.analyzer = pipeline(
                    "sentiment-analysis", 
                    model="ProsusAI/finbert", 
                    device=-1 if self.device == "cpu" else 0
                )
                logger.info("FinBERT 引擎初始化成功")
            except ImportError:
                logger.error("缺少 transformers/torch 库。请安装: pip install transformers torch")
                self.analyzer = None
            except Exception as e:
                logger.error(f"FinBERT 加载失败: {e}。回退到 VADER 模式。")
                self.mode = "vader"
                self._initialize_model()

    def analyze(self, text: str) -> Dict[str, Union[float, str]]:
        """
        分析文本情感
        返回: {'score': float (-1.0 到 1.0), 'label': str, 'confidence': float}
        """
        if not text or not self.analyzer:
            return {"score": 0.0, "label": "neutral", "confidence": 0.0}

        try:
            if self.mode == "vader":
                return self._analyze_vader(text)
            elif self.mode == "finbert":
                return self._analyze_finbert(text)
        except Exception as e:
            logger.error(f"情感分析出错: {e}")
            return {"score": 0.0, "label": "error", "confidence": 0.0}

    def _analyze_vader(self, text: str) -> Dict:
        """
        VADER 输出: compound score (-1 到 1)
        """
        # VADER 处理金融术语较弱，可以手动扩展词典
        # 例如: self.analyzer.lexicon.update({'long': 2.0, 'short': -2.0})
        
        scores = self.analyzer.polarity_scores(text)
        compound = scores['compound']
        
        label = "neutral"
        if compound >= 0.05:
            label = "positive"
        elif compound <= -0.05:
            label = "negative"
            
        return {
            "score": compound,
            "label": label,
            "confidence": abs(compound) # VADER 复合分数本身可视作置信度
        }

    def _analyze_finbert(self, text: str) -> Dict:
        """
        FinBERT 输出: label (positive/negative/neutral) 和 score (概率)
        """
        result = self.analyzer(text)[0]
        label = result['label'] # 'positive', 'negative', 'neutral'
        score = result['score'] # 概率 0-1

        # 将 FinBERT 的概率转换为 -1 到 1 的标量，方便量化模型使用
        mapped_score = 0.0
        if label == 'positive':
            mapped_score = score
        elif label == 'negative':
            mapped_score = -score
        else: # neutral
            mapped_score = 0.0

        return {
            "score": mapped_score,
            "label": label,
            "confidence": score
        }

# 使用示例
if __name__ == "__main__":
    # 测试代码
    news_1 = "Bitcoin hits all-time high as institutional interest surges."
    news_2 = "Regulatory crackdown causes panic selling in crypto markets."
    
    # 初始化引擎 (默认 VADER)
    engine = LocalSentimentEngine(mode="vader")
    
    print(f"News: {news_1}")
    print(f"Result: {engine.analyze(news_1)}")
    
    print(f"News: {news_2}")
    print(f"Result: {engine.analyze(news_2)}")