# QuantBot V3 Module: data_fabric/storage_engine.py
import sqlite3
import json
import os
from datetime import datetime

class StorageEngine:
    """
    持久化层
    架构位置: Data Fabric -> Storage Engine (SQLite)
    """
    
    def __init__(self, db_path="data/quantbot_v3.db"):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_db()
        
    def _init_db(self):
        c = self.conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS decision_log 
                     (id INTEGER PRIMARY KEY, timestamp TEXT, symbols TEXT, weights TEXT, memo TEXT)''')
        self.conn.commit()
        
    def log_decision(self, symbols, weights, memo):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        c = self.conn.cursor()
        c.execute("INSERT INTO decision_log (timestamp, symbols, weights, memo) VALUES (?,?,?,?)",
                  (ts, json.dumps(symbols), json.dumps(weights.tolist()), json.dumps(memo)))
        self.conn.commit()
        print(f"💾 [Storage] Decision Logged. ID: {c.lastrowid}")
        
    def close(self):
        self.conn.close()