#!/usr/bin/env python3
"""
分析检索内容与实际问题和内置知识库的相关性
"""

from core.rag.database_tutor import DatabaseTutor
from datetime import datetime
import json


def analyze_relevance():
    """分析相关性"""
    print("=== 分析检索内容与实际问题和内置知识库的相关性 ===")
    print(f"分析时间: {datetime.now().isoformat()}")
    print()
    
    # 初始化数据库导师
    db_tutor = DatabaseTutor()
    
    # 测试问题列表（覆盖多种类型）
    test_cases = [
        {
            "id": 1,
            "question": "什么是数据库规范化",
            "type": "概念",
            "expected_concepts": ["规范化", "范式", "1NF", "2NF", "3NF"],
            "expected_chapters": [5]
        },
        {
            "id": 2,
            "question": "主键和外键的区别",
            "type": "比较",
            "expected_concepts": ["主键", "外键", "唯一标识", "参照关系"],
            "expected_chapters": [2, 9]
        },
        {
            "id": 3,
            "question": "事务的ACID特性是什么",
            "type": "概念",
            "expected_concepts": ["事务", "ACID", "原子性", "一致性", "隔离性", "持久性"],
            "expected_chapters": [7]
        },
        {
            "id": 4,
            "question": "索引如何提高查询性能",
            "type": "应用",
            "expected_concepts": ["索引", "查询优化", "B树", "哈希索引"],
            "expected_chapters": [6]
        },
        {
            "id": 5,
            "question": "SQL中JOIN语句的类型",
            "type": "概念",
            "expected_concepts": ["JOIN", "内连接", "外连接", "左连接", "右连接"],
            "expected_chapters": [4]
        },
        {
            "id": 6,
            "question": "编写SQL语句查询所有学生的姓名和年龄",
            "type": "SQL编写",
            "expected_concepts": ["SQL", "SELECT", "查询"],
            "expected_chapters": [3]
        },
        {
            "id": 7,
            "question": "数据库设计的基本原则是什么",
            "type": "概念",
            "expected_concepts": ["数据库设计", "范式", "关系模型"],
            "expected_chapters": [5]
        },
        {
            "id": 8,
            "question": "什么是数据库事务？它有哪些特性？",
            "type": "概念",
            "expected_concepts": ["事务", "ACID", "原子性", "一致性", "隔离性", "持久性"],
            "expected_chapters": [7]
        }
    ]
    
    analysis_results = []
    
    for test_case in test_cases:
        print(f"\n=== 分析案例 {test_case['id']} ===")
        print(f"问题: {test_case['question']}")
        print(f"类型: {test_case['type']}")
        print("=" * 60)
        
        try:
            # 执行问答
            result = db_tutor.answer_question(test_case['question'], top_k=5, retrieval_strategy="hybrid")
            
            # 分析回答质量
            analysis = {
                "test_id": test_case['id'],
                "question": test_case['question'],
                "question_type": test_case['type'],
                "answer_length": len(result['answer']),
                "sources_count": len(result['sources']),
                "relevance_analysis": {
                    "expected_concepts": test_case['expected_concepts'],
                    "found_concepts": [],
                    "expected_chapters": test_case['expected_chapters'],
                    "found_chapters": [],
                    "content_relevance": [],
                    "integration_quality": ""
                },
                "quality_metrics": result.get('quality_metrics', {}),
                "timing": datetime.now().isoformat()
            }
            
            # 检查是否包含预期概念
            answer_lower = result['answer'].lower()
            for concept in test_case['expected_concepts']:
                if concept.lower() in answer_lower:
                    analysis['relevance_analysis']['found_concepts'].append(concept)
            
            # 检查找到的章节
            found_chapters = set()
            for source in result['sources']:
                chapter = source.get('category', '未知')
                if chapter != '未知':
                    found_chapters.add(chapter)
            analysis['relevance_analysis']['found_chapters'] = list(found_chapters)
            
            # 分析每个来源的相关性
            for i, source in enumerate(result['sources']):
                source_analysis = {
                    "source_name": source.get('source', '未知'),
                    "category": source.get('category', '未知'),
                    "relevance_score": source.get('relevance', 0.0),
                    "matches_expected_concepts": any(
                        concept.lower() in source.get('source', '').lower() 
                        for concept in test_case['expected_concepts']
                    )
                }
                analysis['relevance_analysis']['content_relevance'].append(source_analysis)
            
            # 评估整合质量
            integration_score = evaluate_integration(result, test_case)
            analysis['relevance_analysis']['integration_quality'] = integration_score
            
            # 计算相关性指标
            concept_coverage = len(analysis['relevance_analysis']['found_concepts']) / len(test_case['expected_concepts'])
            chapter_coverage = len(set(analysis['relevance_analysis']['found_chapters']) & set(str(c) for c in test_case['expected_chapters'])) / len(test_case['expected_chapters'])
            
            analysis['metrics'] = {
                "concept_coverage": round(concept_coverage, 2),
                "chapter_coverage": round(chapter_coverage, 2),
                "source_diversity": len(set(s['source'] for s in result['sources'])),
                "relevance_score": sum(s.get('relevance', 0.0) for s in result['sources']) / len(result['sources']) if result['sources'] else 0.0
            }
            
            # 生成评估报告
            generate_report(analysis)
            analysis_results.append(analysis)
            
        except Exception as e:
            print(f"分析失败: {e}")
            continue
    
    # 保存分析结果
    with open("relevance_analysis_results.json", "w", encoding="utf-8") as f:
        json.dump(analysis_results, f, ensure_ascii=False, indent=2)
    
    print("\n=== 综合分析 ===")
    print("-" * 60)
    
    if analysis_results:
        avg_concept_coverage = sum(a['metrics']['concept_coverage'] for a in analysis_results) / len(analysis_results)
        avg_chapter_coverage = sum(a['metrics']['chapter_coverage'] for a in analysis_results) / len(analysis_results)
        avg_relevance_score = sum(a['metrics']['relevance_score'] for a in analysis_results) / len(analysis_results)
        
        print(f"平均概念覆盖率: {avg_concept_coverage:.2f}")
        print(f"平均章节覆盖率: {avg_chapter_coverage:.2f}")
        print(f"平均相关度分数: {avg_relevance_score:.4f}")
        
        # 按问题类型分析
        type_analysis = {}
        for a in analysis_results:
            q_type = a['question_type']
            if q_type not in type_analysis:
                type_analysis[q_type] = {"count": 0, "concept_coverage": [], "relevance_score": []}
            type_analysis[q_type]["count"] += 1
            type_analysis[q_type]["concept_coverage"].append(a['metrics']['concept_coverage'])
            type_analysis[q_type]["relevance_score"].append(a['metrics']['relevance_score'])
        
        print("\n按问题类型分析:")
        for q_type, data in type_analysis.items():
            avg_cc = sum(data['concept_coverage']) / len(data['concept_coverage'])
            avg_rs = sum(data['relevance_score']) / len(data['relevance_score'])
            print(f"  {q_type}: {data['count']}个问题, 平均概念覆盖率: {avg_cc:.2f}, 平均相关度: {avg_rs:.4f}")
    
    print("\n=== 分析完成 ===")
    print("分析结果已保存到: relevance_analysis_results.json")


def evaluate_integration(result, test_case):
    """评估内容整合质量"""
    answer = result['answer']
    sources = result['sources']
    
    # 检查整合质量的指标
    indicators = {
        "answer_length": len(answer) > 100,
        "has_structure": "#" in answer or "##" in answer,
        "has_summary": "总结" in answer,
        "source_diversity": len(set(s.get('source', '') for s in sources)) > 1,
        "relevance_coverage": len(sources) > 0,
        "content_quality": '。' in answer  # 检查是否有完整句子
    }
    
    # 计算整合分数
    score = sum(1 for v in indicators.values() if v)
    total = len(indicators)
    
    if score >= total * 0.8:
        return "excellent"
    elif score >= total * 0.6:
        return "good"
    elif score >= total * 0.4:
        return "fair"
    else:
        return "poor"


def generate_report(analysis):
    """生成分析报告"""
    print(f"\n--- 分析报告 ---")
    print(f"问题: {analysis['question']}")
    print(f"问题类型: {analysis['question_type']}")
    print(f"回答长度: {analysis['answer_length']} 字符")
    print(f"参考资料数: {analysis['sources_count']} 个")
    
    # 概念覆盖率
    concept_coverage = analysis['metrics']['concept_coverage']
    print(f"概念覆盖率: {concept_coverage:.2f} ({len(analysis['relevance_analysis']['found_concepts'])}/{len(analysis['relevance_analysis']['expected_concepts'])})")
    print(f"找到的概念: {analysis['relevance_analysis']['found_concepts']}")
    print(f"预期概念: {analysis['relevance_analysis']['expected_concepts']}")
    
    # 章节覆盖率
    chapter_coverage = analysis['metrics']['chapter_coverage']
    print(f"章节覆盖率: {chapter_coverage:.2f}")
    print(f"找到的章节: {analysis['relevance_analysis']['found_chapters']}")
    print(f"预期章节: {analysis['relevance_analysis']['expected_chapters']}")
    
    # 内容整合质量
    integration_quality = analysis['relevance_analysis']['integration_quality']
    print(f"内容整合质量: {integration_quality}")
    
    # 相关度分数
    relevance_score = analysis['metrics']['relevance_score']
    print(f"平均相关度分数: {relevance_score:.4f}")
    
    # 参考资料分析
    print(f"\n参考资料分析:")
    for i, source in enumerate(analysis['relevance_analysis']['content_relevance'], 1):
        print(f"  {i}. {source['source_name']}")
        print(f"     类别: {source['category']}")
        print(f"     相关度: {source['relevance_score']:.4f}")
        print(f"     匹配预期概念: {'YES' if source['matches_expected_concepts'] else 'NO'}")
    
    # 回答预览
    print(f"\n回答预览:")
    # 从分析结果中获取answer
    preview = "[预览未生成]"
    if 'answer' in analysis:
        preview = analysis['answer'][:200] + "..." if analysis['answer'] else "[预览未生成]"
    print(preview)
    
    print("-" * 40)


if __name__ == "__main__":
    analyze_relevance()
