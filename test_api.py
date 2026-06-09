#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测试API接口"""

import requests
import json

def test_api():
    test_questions = [
        'SQL索引如何提高查询性能？',
        '数据库规范化的三个范式是什么？',
        '如何创建MySQL索引？',
        '事务和锁的区别是什么？',
        'SELECT语句的执行顺序是什么？',
        '数据库死锁是如何产生的？',
        'NoSQL和关系型数据库的区别？'
    ]
    
    for q in test_questions:
        print(f'\n=== 测试问题: {q}')
        try:
            r = requests.post('http://localhost:8000/api/optimized_question', json={'question': q}, timeout=60)
            result = r.json()
            print(f'状态码: {result.get("code", "N/A")}')
            print(f'消息: {result.get("message", "N/A")}')
            if 'data' in result:
                data = result['data']
                print(f'执行时间: {data.get("execution_time", 0):.2f}秒')
                print(f'检索时间: {data.get("retrieval_time", 0):.2f}秒')
                print(f'返回来源数: {len(data.get("sources", []))}')
                if data.get('sources'):
                    max_relevance = max(s.get('relevance_score', 0) for s in data['sources'])
                    print(f'最高相关度: {max_relevance:.4f}')
        except Exception as e:
            print(f'错误: {e}')

if __name__ == '__main__':
    test_api()