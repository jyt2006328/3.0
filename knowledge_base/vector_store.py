# QuantBot V3 Module: knowledge_base/vector_store.py
import pandas as pd
import json
import os
import uuid

# 尝试导入向量库，如果环境未安装则降级
try:
    import chromadb
    from chromadb.config import Settings
    HAS_CHROMA = True
except ImportError:
    HAS_CHROMA = False

class VectorKnowledgeBase:
    """
    向量记忆库 (The Memory / Hippocampus)
    架构位置: Knowledge Base -> Vector Store
    职责: 存储新闻向量，支持语义检索 (RAG)，为 DeepSeek 提供长期记忆。
    """
    
    def __init__(self, db_path="./data/vector_db"):
        self.db_path = db_path
        self.collection_name = "market_sentiment_v1"
        self.client = None
        self.collection = None
        
        if HAS_CHROMA:
            try:
                # 初始化持久化 ChromaDB
                self.client = chromadb.PersistentClient(path=db_path)
                self.collection = self.client.get_or_create_collection(name=self.collection_name)
                print(f"🧠 [VectorStore] ChromaDB initialized at {db_path}")
            except Exception as e:
                print(f"⚠️ [VectorStore] Init failed: {e}. Running in degraded mode.")
                HAS_CHROMA = False
        else:
            print("⚠️ [VectorStore] chromadb not found. Running in Memory-Only Mock mode.")
            self.mock_storage = []

    def add_documents(self, documents):
        """
        存入文档
        :param documents: list of dict {'id': str, 'text': str, 'metadata': dict}
        """
        if not documents: return
        
        texts = [doc['text'] for doc in documents]
        metadatas = [doc['metadata'] for doc in documents]
        ids = [doc.get('id', str(uuid.uuid4())) for doc in documents]
        
        if HAS_CHROMA and self.collection:
            self.collection.upsert(
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            print(f"💾 [VectorStore] Memorized {len(documents)} insights.")
        else:
            # 降级模式：存入内存列表
            for i, txt in enumerate(texts):
                self.mock_storage.append({
                    "text": txt,
                    "metadata": metadatas[i]
                })

    def query_similar(self, query_text, n_results=5):
        """
        语义检索相关记忆 (RAG 核心)
        """
        if HAS_CHROMA and self.collection:
            results = self.collection.query(
                query_texts=[query_text],
                n_results=n_results
            )
            # 格式化返回结果
            # results['documents'] 是 list of list
            if results['documents']:
                return results['documents'][0] 
            return []
        else:
            # 降级模式：简单的关键词匹配
            return [
                doc['text'] for doc in self.mock_storage 
                if any(w in doc['text'].lower() for w in query_text.lower().split())
            ][:n_results]

    def clear(self):
        if HAS_CHROMA and self.client:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.get_or_create_collection(self.collection_name)