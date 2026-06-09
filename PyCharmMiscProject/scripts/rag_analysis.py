"""
分析RAG检索效果的脚本
用于诊断和优化检索性能
"""

import json
from typing import Dict, List, Any
from advanced_retrieval.advanced_rag_retriever import AdvancedRAGRetriever
from core.database.memory_vector_store import MemoryVectorStore
from config.config import settings


def analyze_vector_database():
    """分析向量数据库的内容"""
    print("=" * 80)
    print("向量数据库内容分析")
    print("=" * 80)
    
    # 初始化向量存储（使用与import_courseware_pdf.py相同的路径）
    vector_store = MemoryVectorStore(
        db_path="./chroma_db",
        collection_name="database_course"
    )
    
    # 获取所有文档（get_all_documents返回的是字符串列表）
    all_docs_content = vector_store.get_all_documents()
    
    # 获取所有元数据
    all_metadatas = vector_store.metadatas
    
    print(f"总文档数: {len(all_docs_content)}")
    
    # 合并文档内容和元数据
    all_docs = []
    for i, (content, metadata) in enumerate(zip(all_docs_content, all_metadatas)):
        all_docs.append({
            'content': content,
            'metadata': metadata
        })
    
    # 分析文档类型分布
    source_types = {}
    for doc in all_docs:
        source_type = doc.get('metadata', {}).get('source_type', 'unknown')
        source_types[source_type] = source_types.get(source_type, 0) + 1
    
    print("\n文档类型分布:")
    for source_type, count in sorted(source_types.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / len(all_docs)) * 100
        print(f"  {source_type}: {count} ({percentage:.1f}%)")
    
    # 分析章节分布
    chapters = {}
    for doc in all_docs:
        chapter = doc.get('metadata', {}).get('chapter', 'unknown')
        chapters[chapter] = chapters.get(chapter, 0) + 1
    
    print("\n章节分布 (前10个):")
    for chapter, count in sorted(chapters.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {chapter}: {count}")
    
    # 分析内容长度分布
    content_lengths = [len(doc.get('content', '')) for doc in all_docs]
    if content_lengths:
        print(f"\n内容长度统计:")
        print(f"  最小: {min(content_lengths)}")
        print(f"  最大: {max(content_lengths)}")
        print(f"  平均: {sum(content_lengths) / len(content_lengths):.1f}")
    
    return all_docs


def test_retrieval_with_analysis(queries: List[str]):
    """测试检索并分析结果"""
    print("\n" + "=" * 80)
    print("检索测试分析")
    print("=" * 80)
    
    # 初始化向量存储（使用与import_courseware_pdf.py相同的路径）
    vector_store = MemoryVectorStore(
        db_path="./chroma_db",
        collection_name="database_course"
    )
    
    # 初始化RAG检索器
    retriever = AdvancedRAGRetriever(vector_store=vector_store)
    
    results = []
    for i, query in enumerate(queries, 1):
        print(f"\n[{i}/{len(queries)}] 测试查询: {query}")
        
        try:
            # 执行检索
            retrieval_result = retriever.retrieve(
                query=query,
                top_k=5,
                similarity_threshold=settings.SIMILARITY_THRESHOLD
            )
            
            # 检索结果是一个字典，包含results键
            retrieved_docs = retrieval_result.get('results', [])
            
            print(f"  检索结果数: {len(retrieved_docs)}")
            
            if retrieved_docs:
                # 分析结果
                scores = [doc.get('score', 0) for doc in retrieved_docs]
                avg_score = sum(scores) / len(scores)
                
                print(f"  平均分数: {avg_score:.4f}")
                print(f"  分数范围: {min(scores):.4f} - {max(scores):.4f}")
                
                # 分析文档类型分布
                source_types = {}
                for doc in retrieved_docs:
                    # 处理metadata可能是字符串的情况
                    metadata = doc.get('metadata', {})
                    if isinstance(metadata, str):
                        metadata = {}
                    source_type = metadata.get('source_type', 'unknown')
                    source_types[source_type] = source_types.get(source_type, 0) + 1
                
                print(f"  文档类型分布: {source_types}")
                
                # 显示前3个结果的内容片段
                print(f"  前3个结果片段:")
                for j, doc in enumerate(retrieved_docs[:3], 1):
                    content = doc.get('content', '')
                    content_preview = content[:100] if len(content) > 100 else content
                    metadata = doc.get('metadata', {})
                    if isinstance(metadata, str):
                        metadata = {}
                    source_type = metadata.get('source_type', 'unknown')
                    print(f"    [{j}] [{source_type}] {content_preview}...")
                
                results.append({
                    'query': query,
                    'retrieved_count': len(retrieved_docs),
                    'avg_score': avg_score,
                    'source_types': source_types
                })
            else:
                print(f"  未找到匹配结果")
                results.append({
                    'query': query,
                    'retrieved_count': 0,
                    'avg_score': 0,
                    'source_types': {}
                })
        
        except Exception as e:
            print(f"  错误: {str(e)}")
            import traceback
            traceback.print_exc()
            results.append({
                'query': query,
                'error': str(e)
            })
    
    return results


def main():
    """主函数"""
    print("RAG检索效果分析工具")
    print("=" * 80)
    
    # 1. 分析向量数据库
    all_docs = analyze_vector_database()
    
    # 2. 测试检索
    test_queries = [
        "数据库事务的ACID特性",
        "SQL索引的作用和类型",
        "数据库范式和规范化",
        "主键和外键的区别",
        "数据库并发控制",
        "SQL查询优化",
        "数据库连接操作",
        "事务隔离级别",
        "数据库备份和恢复",
        "B树索引结构"
    ]
    
    retrieval_results = test_retrieval_with_analysis(test_queries)
    
    # 3. 生成分析报告
    print("\n" + "=" * 80)
    print("分析总结")
    print("=" * 80)
    
    successful_retrievals = [r for r in retrieval_results if r.get('retrieved_count', 0) > 0]
    if successful_retrievals:
        avg_scores = [r['avg_score'] for r in successful_retrievals]
        print(f"成功检索数: {len(successful_retrievals)}/{len(test_queries)}")
        print(f"平均检索分数: {sum(avg_scores) / len(avg_scores):.4f}")
        print(f"最高检索分数: {max(avg_scores):.4f}")
        print(f"最低检索分数: {min(avg_scores):.4f}")
    
    # 保存结果到文件
    report = {
        'database_stats': {
            'total_docs': len(all_docs),
            'source_types': {},
            'chapters': {}
        },
        'retrieval_results': retrieval_results
    }
    
    # 统计文档类型
    for doc in all_docs:
        source_type = doc.get('metadata', {}).get('source_type', 'unknown')
        report['database_stats']['source_types'][source_type] = \
            report['database_stats']['source_types'].get(source_type, 0) + 1
    
    # 统计章节
    for doc in all_docs:
        chapter = doc.get('metadata', {}).get('chapter', 'unknown')
        report['database_stats']['chapters'][chapter] = \
            report['database_stats']['chapters'].get(chapter, 0) + 1
    
    report_file = 'rag_analysis_report.json'
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"\n分析报告已保存至: {report_file}")


if __name__ == "__main__":
    main()