#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
调试sources数据结构，检查API返回的数据格式
"""

import sys
import os
import json
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE_URL = "http://localhost:8000"
TIMEOUT = 120

def call_api(endpoint: str, data: dict):
    """调用API接口"""
    url = f"{BASE_URL}{endpoint}"
    headers = {"Content-Type": "application/json; charset=utf-8"}
    
    try:
        response = requests.post(url, json=data, headers=headers, timeout=TIMEOUT)
        response.encoding = 'utf-8'
        
        if response.status_code == 200:
            result = response.json()
            return result
        else:
            print(f"请求失败 {response.status_code}: {response.text}")
            return None
    except Exception as e:
        print(f"请求异常: {e}")
        return None

# 测试问题
test_question = "什么是存储过程？"

# 测试在线接口
print("=== 测试在线接口 ===")
data = {
    "student_id": "test_user",
    "question": test_question,
    "session_id": "test_session"
}

response = call_api("/api/question", data)
if response and response.get("code") == 200:
    data = response.get("data", {})
    sources = data.get("sources", [])
    print(f"返回的sources数量: {len(sources)}")
    
    for i, source in enumerate(sources):
        print(f"\n来源 {i+1}:")
        print(f"  source: {source.get('source')}")
        print(f"  knowledge_point: {source.get('knowledge_point')}")
        print(f"  keywords: {source.get('keywords')}")
        print(f"  relevance_score: {source.get('relevance_score')}")
        print(f"  chapter: {source.get('chapter')}")
        print(f"  page: {source.get('page')}")
        print(f"  category: {source.get('category')}")
        print(f"  content片段: {str(source.get('content', ''))[:100]}...")
        print(f"  metadata类型: {type(source.get('metadata'))}")
        if isinstance(source.get('metadata'), dict):
            print(f"  metadata内容: {json.dumps(source['metadata'], ensure_ascii=False)[:200]}...")

# 测试离线接口
print("\n\n=== 测试离线接口 ===")
response = call_api("/api/question/offline", data)
if response and response.get("code") == 200:
    data = response.get("data", {})
    sources = data.get("sources", [])
    print(f"返回的sources数量: {len(sources)}")
    
    for i, source in enumerate(sources):
        print(f"\n来源 {i+1}:")
        print(f"  source: {source.get('source')}")
        print(f"  knowledge_point: {source.get('knowledge_point')}")
        print(f"  keywords: {source.get('keywords')}")
        print(f"  relevance_score: {source.get('relevance_score')}")
        print(f"  chapter: {source.get('chapter')}")
        print(f"  page: {source.get('page')}")
        print(f"  category: {source.get('category')}")
        print(f"  content片段: {str(source.get('content', ''))[:100]}...")
        print(f"  metadata类型: {type(source.get('metadata'))}")
        if isinstance(source.get('metadata'), dict):
            print(f"  metadata内容: {json.dumps(source['metadata'], ensure_ascii=False)[:200]}...")
