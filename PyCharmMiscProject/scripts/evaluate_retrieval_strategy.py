#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
混合检索策略评估脚本

功能：
1. 评估向量检索和关键词检索的效果
2. 检查诊断向量相似度极低的问题
3. 测试关键词匹配和元数据相关性
4. 分析检索结果的相关性和质量

数据库：chroma_db
模型：BAAI-bge-large-zh
"""

import os
import sys
import json
from datetime import datetime

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.database.memory_vector_store import MemoryVectorStore

def evaluate_retrieval_strategy():
    """评估混合检索策略"""
    
    print("=" * 80)
    print("混合检索策略评估")
    print("=" * 80)
    print(f"评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 初始化向量存储（使用BAAI-bge-large-zh模型）
    print("\n初始化向量存储...")
    vector_store = MemoryVectorStore(
        db_path="./memory_db",
        collection_name="database_course",
        embedding_model="BAAI/bge-large-zh"
    )
    
    print(f"✓ 向量存储初始化成功")
    print(f"  文档总数: {len(vector_store.documents)}")
    print(f"  使用模型: {vector_store.embedding_model}")
    print(f"  FAISS加速: {'已启用' if vector_store.use_faiss else '未启用'}")
    
    # 测试查询
    test_queries = [
        "什么是数据库规范化？",
        "事务的ACID特性是什么？",
        "主键和外键的区别是什么？"
    ]
    
    print("\n" + "=" * 80)
    print("开始评估检索策略...")
    print("=" * 80)
    
    # 评估结果汇总
    evaluation_results = []
    
    for query in test_queries:
        print(f"\n查询: {query}")
        print("-" * 80)
        
        # 1. 测试向量检索
        print("1. 向量检索结果:")
        vector_results = vector_store.similarity_search(query, top_k=3)
        
        if vector_results:
            for i, result in enumerate(vector_results, 1):
                print(f"  结果 {i}:")
                print(f"    综合分数: {result['combined_score']:.4f}")
                print(f"    向量相似度: {result['similarity']:.4f}")
                print(f"    元数据相关性: {result['metadata_relevance']:.4f}")
                print(f"    关键词匹配: {result['keyword_match_score']:.4f}")
                print(f"    内容预览: {result['content'][:100]}...")
                print()
        else:
            print("  无结果")
        
        # 2. 测试混合检索 (暂时跳过以避免内存问题)
        print("2. 混合检索结果:")
        print("  暂时跳过混合检索以避免内存问题")
        
        # 3. 分析检索质量
        print("3. 检索质量分析:")
        if vector_results:
            avg_similarity = sum(r['similarity'] for r in vector_results) / len(vector_results)
            avg_metadata_relevance = sum(r['metadata_relevance'] for r in vector_results) / len(vector_results)
            avg_keyword_match = sum(r['keyword_match_score'] for r in vector_results) / len(vector_results)
            avg_combined_score = sum(r['combined_score'] for r in vector_results) / len(vector_results)
            
            print(f"  平均向量相似度: {avg_similarity:.4f}")
            print(f"  平均元数据相关性: {avg_metadata_relevance:.4f}")
            print(f"  平均关键词匹配: {avg_keyword_match:.4f}")
            print(f"  平均综合分数: {avg_combined_score:.4f}")
            
            # 诊断问题
            if avg_similarity < 0.3:
                print("  ⚠️  向量相似度极低，可能存在问题")
            if avg_keyword_match < 0.3:
                print("  ⚠️  关键词匹配分数低，可能存在问题")
            if avg_metadata_relevance < 0.3:
                print("  ⚠️  元数据相关性低，可能存在问题")
            
            # 保存评估结果
            evaluation_results.append({
                'query': query,
                'avg_similarity': avg_similarity,
                'avg_metadata_relevance': avg_metadata_relevance,
                'avg_keyword_match': avg_keyword_match,
                'avg_combined_score': avg_combined_score,
                'vector_results_count': len(vector_results),
                'hybrid_results_count': 0  # 暂时设置为0，因为跳过了混合检索
            })
        else:
            print("  无结果可分析")
    
    # 生成评估报告
    print("\n" + "=" * 80)
    print("评估报告总结")
    print("=" * 80)
    
    if evaluation_results:
        # 计算总体平均值
        total_avg_similarity = sum(r['avg_similarity'] for r in evaluation_results) / len(evaluation_results)
        total_avg_metadata = sum(r['avg_metadata_relevance'] for r in evaluation_results) / len(evaluation_results)
        total_avg_keyword = sum(r['avg_keyword_match'] for r in evaluation_results) / len(evaluation_results)
        total_avg_combined = sum(r['avg_combined_score'] for r in evaluation_results) / len(evaluation_results)
        
        print(f"总体评估结果:")
        print(f"  平均向量相似度: {total_avg_similarity:.4f}")
        print(f"  平均元数据相关性: {total_avg_metadata:.4f}")
        print(f"  平均关键词匹配: {total_avg_keyword:.4f}")
        print(f"  平均综合分数: {total_avg_combined:.4f}")
        
        # 分析问题
        print("\n问题分析:")
        if total_avg_similarity < 0.3:
            print("  ⚠️  向量相似度整体偏低，可能原因：")
            print("    - 嵌入模型选择不当")
            print("    - 向量归一化问题")
            print("    - 文档质量或相关性问题")
        
        if total_avg_keyword < 0.3:
            print("  ⚠️  关键词匹配整体偏低，可能原因：")
            print("    - 关键词提取不充分")
            print("    - 匹配逻辑存在问题")
            print("    - 查询与文档词汇不匹配")
        
        if total_avg_metadata < 0.3:
            print("  ⚠️  元数据相关性整体偏低，可能原因：")
            print("    - 元数据信息不完整")
            print("    - 元数据与内容不匹配")
            print("    - 相关性计算逻辑问题")
        
        # 生成详细报告文件
        report_path = f"./retrieval_evaluation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        report_data = {
            'evaluation_time': datetime.now().isoformat(),
            'model': vector_store.embedding_model,
            'document_count': len(vector_store.documents),
            'overall_metrics': {
                'avg_similarity': total_avg_similarity,
                'avg_metadata_relevance': total_avg_metadata,
                'avg_keyword_match': total_avg_keyword,
                'avg_combined_score': total_avg_combined
            },
            'detailed_results': evaluation_results
        }
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n详细评估报告已保存至: {report_path}")
    else:
        print("  无评估结果")
    
    print("\n" + "=" * 80)
    print("评估完成")
    print("=" * 80)

if __name__ == "__main__":
    evaluate_retrieval_strategy()
