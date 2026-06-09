#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试RAG检索模块

使用新创建的chroma_db数据库测试AdvancedRAGRetriever的检索功能
"""

import os
import sys
import json

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from core.database.dual_vector_db_manager import DualVectorDBManager
from advanced_retrieval.advanced_rag_retriever import AdvancedRAGRetriever

def test_rag_retrieval():
    """测试RAG检索功能"""
    print("=" * 60)
    print("🔍 测试RAG检索模块")
    print("=" * 60)
    
    # 1. 初始化双向量数据库管理器
    print("1. 初始化双向量数据库管理器...")
    try:
        dual_db = DualVectorDBManager(db_path="./chroma_db")
        print("   ✅ 双向量数据库管理器初始化成功")
        
        # 检查数据库统计信息
        stats = dual_db.get_stats()
        print(f"   📊 主数据库: {stats['main_database']['total_documents']} 文档")
        print(f"   📊 备份数据库: {stats['backup_database']['total_documents']} 文档")
        print(f"   📁 数据库路径: {stats['db_path']}")
        
        if stats['main_database']['total_documents'] == 0:
            print("   ⚠️  数据库为空，请先运行 rebuild_dual_vector_db_with_additional_courseware.py")
            return False
            
    except Exception as e:
        print(f"   ❌ 双向量数据库管理器初始化失败: {e}")
        return False
    
    # 2. 初始化AdvancedRAGRetriever
    print("\n2. 初始化AdvancedRAGRetriever...")
    try:
        # 注意：这里我们传递main_db作为vector_store
        retriever = AdvancedRAGRetriever(vector_store=dual_db.main_db)
        print("   ✅ AdvancedRAGRetriever初始化成功")
    except Exception as e:
        print(f"   ❌ AdvancedRAGRetriever初始化失败: {e}")
        return False
    
    # 3. 测试检索功能
    print("\n3. 测试检索功能...")
    
    # 测试查询列表
    test_queries = [
        "什么是数据库",
        "SQL中的SELECT语句",
        "数据库事务的ACID特性",
        "如何创建索引",
        "数据库范式是什么"
    ]
    
    for query in test_queries:
        print(f"\n   📝 查询: {query}")
        print("   " + "-" * 50)
        
        try:
            # 执行检索
            result = retriever.retrieve(
                query=query,
                top_k=3,
                use_query_expansion=True,
                use_reranking=True
            )
            
            # 打印结果
            print(f"   🔍 扩展查询: {result['expanded_queries']}")
            print(f"   📈 执行时间: {result['execution_time']:.2f}秒")
            print(f"   📊 检索结果: {len(result['results'])} 条")
            
            # 打印详细结果
            if result['results']:
                for i, item in enumerate(result['results'], 1):
                    metadata = item.get('metadata', {})
                    similarity = item.get('similarity', item.get('score', 0))
                    
                    print(f"\n   📄 结果 {i}:")
                    print(f"      相似度: {similarity:.4f}")
                    print(f"      来源: {metadata.get('source', '未知')}")
                    print(f"      章节: {metadata.get('chapter', '未知')}")
                    print(f"      页码: {metadata.get('page', '未知')}")
                    print(f"      关键词: {metadata.get('keywords', [])}")
                    print(f"      内容: {item.get('content', '')[:150]}...")
            else:
                print("   ⚠️  无检索结果")
                
        except Exception as e:
            print(f"   ❌ 检索失败: {e}")
    
    # 4. 测试sources提取
    print("\n4. 测试sources提取...")
    try:
        test_query = "数据库设计"
        result = retriever.retrieve(test_query, top_k=2)
        
        if result.get('sources'):
            print(f"   📝 测试查询: {test_query}")
            print("   " + "-" * 50)
            
            for i, source in enumerate(result['sources'], 1):
                print(f"\n   📄 Source {i}:")
                print(f"      来源: {source['source']}")
                print(f"      章节: {source['chapter']}")
                print(f"      页码: {source['page']}")
                print(f"      关键词: {source['keywords']}")
                print(f"      相关性: {source['relevance_score']:.4f}")
                print(f"      内容摘要: {source['content']}")
        else:
            print("   ⚠️  无sources结果")
            
    except Exception as e:
        print(f"   ❌ Sources提取失败: {e}")
    
    # 5. 测试不同参数
    print("\n5. 测试不同参数配置...")
    test_configs = [
        {"name": "默认配置", "use_query_expansion": True, "use_reranking": True},
        {"name": "禁用查询扩展", "use_query_expansion": False, "use_reranking": True},
        {"name": "禁用重排序", "use_query_expansion": True, "use_reranking": False},
    ]
    
    test_query = "SQL查询优化"
    for config in test_configs:
        print(f"\n   📝 配置: {config['name']}")
        print("   " + "-" * 50)
        
        try:
            result = retriever.retrieve(
                query=test_query,
                top_k=2,
                use_query_expansion=config['use_query_expansion'],
                use_reranking=config['use_reranking']
            )
            
            print(f"   🔍 扩展查询: {result['expanded_queries']}")
            print(f"   📈 执行时间: {result['execution_time']:.2f}秒")
            print(f"   📊 检索结果: {len(result['results'])} 条")
            
            if result['results']:
                print(f"   📄 第一个结果相似度: {result['results'][0].get('similarity', 0):.4f}")
                
        except Exception as e:
            print(f"   ❌ 测试失败: {e}")
    
    print("\n" + "=" * 60)
    print("✅ RAG检索模块测试完成")
    print("=" * 60)
    return True

if __name__ == "__main__":
    test_rag_retrieval()