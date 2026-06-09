#!/usr/bin/env python3
"""
分析是否需要在问答中增加知识点
"""

from core.offline_qa import OfflineQA

def analyze_knowledge_points():
    """分析知识点提取和使用情况"""
    print("分析是否需要在问答中增加知识点...")
    
    try:
        offline_qa = OfflineQA()
        
        # 测试问题
        test_questions = [
            "什么是数据库规范化？",
            "主键和外键的区别是什么？",
            "SQL中的JOIN语句有哪些类型？",
            "事务的ACID特性是什么？",
            "什么是索引，它有什么作用？"
        ]
        
        for question in test_questions:
            print(f"\n{'='*60}")
            print(f"分析问题: {question}")
            print(f"{'='*60}")
            
            # 获取回答结果
            result = offline_qa.ask(question, top_k=3)
            
            print(f"\n当前提取的知识点:")
            knowledge_points = result.get('knowledge_points', [])
            for i, kp in enumerate(knowledge_points, 1):
                print(f"  {i}. {kp.get('name', '未知')} - {kp.get('source', '未知')}")
            
            # 分析知识点质量
            print(f"\n知识点分析:")
            print(f"  知识点数量: {len(knowledge_points)}")
            
            # 评估知识点相关性
            relevant_kps = [kp for kp in knowledge_points if 
                           any(keyword in kp.get('name', '').lower() or 
                               keyword in kp.get('content', '').lower() 
                               for keyword in question.lower().split())]
            print(f"  相关知识点数量: {len(relevant_kps)}")
            print(f"  相关性比例: {len(relevant_kps)/len(knowledge_points)*100:.1f}%" if knowledge_points else "  无知识点")
            
            # 分析知识点来源分布
            source_distribution = {}
            for kp in knowledge_points:
                source = kp.get('source', '未知')
                source_distribution[source] = source_distribution.get(source, 0) + 1
            
            print(f"\n知识点来源分布:")
            for source, count in source_distribution.items():
                print(f"  {source}: {count}")
        
        print(f"\n{'='*60}")
        print("知识点分析总结:")
        print(f"{'='*60}")
        print("1. 必要性分析:")
        print("   - 知识点有助于用户快速理解核心概念")
        print("   - 提供结构化的知识体系")
        print("   - 便于用户后续学习和复习")
        print("   - 增强回答的专业性和可信度")
        
        print("\n2. 现状问题:")
        print("   - 知识点名称不够准确（如'建立'、'关键字'等）")
        print("   - 知识点与问题的相关性不够强")
        print("   - 知识点来源多样但缺乏统一管理")
        
        print("\n3. 改进建议:")
        print("   - 优化知识点提取算法，确保名称准确")
        print("   - 增加知识点与问题的相关性评估")
        print("   - 统一知识点来源和分类")
        print("   - 在回答中突出显示知识点")
        print("   - 提供知识点之间的关联关系")
        
        print("\n结论: 建议在问答中增加知识点，并改进知识点提取和展示方式。")
        
    except Exception as e:
        print(f"分析失败: {e}")

if __name__ == "__main__":
    analyze_knowledge_points()
