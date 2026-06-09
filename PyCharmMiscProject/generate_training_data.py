#!/usr/bin/env python3
"""
生成训练数据脚本
为相关性分类器和质量评估器生成训练数据
"""

import sys
import os
import json
from pathlib import Path

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def generate_relevance_training_data():
    """生成相关性分类器的训练数据"""
    print("生成相关性分类器训练数据...")
    
    # 数据库相关查询
    queries = [
        "什么是数据库索引？",
        "SQL JOIN操作如何使用？",
        "数据库事务的ACID特性是什么？",
        "如何优化SQL查询性能？",
        "数据库规范化有哪些范式？",
        "什么是死锁？如何避免？",
        "SQL中的子查询怎么写？",
        "数据库备份与恢复的方法有哪些？",
        "如何创建数据库索引？",
        "SQL中的聚合函数有哪些？"
    ]
    
    # 相关文档
    relevant_docs = [
        "数据库索引是一种数据结构，用于提高数据库查询效率。B树索引是最常用的索引类型。",
        "SQL JOIN用于将多个表中的数据连接起来，包括内连接、外连接等类型。",
        "ACID是指原子性、一致性、隔离性和持久性，是数据库事务的基本特性。",
        "优化SQL查询性能的方法包括创建索引、优化查询语句、使用合适的数据类型等。",
        "数据库规范化的范式包括第一范式、第二范式、第三范式、BCNF等。",
        "死锁是指两个或多个事务相互等待对方释放资源的情况，可以通过合理的锁策略避免。",
        "子查询是嵌套在其他SQL语句中的查询，可用于复杂的数据检索。",
        "数据库备份方法包括完全备份、增量备份、差异备份等，恢复策略包括完全恢复和不完全恢复。",
        "创建数据库索引可以使用CREATE INDEX语句，指定索引名称、表名和列名。",
        "SQL中的聚合函数包括COUNT、SUM、AVG、MAX、MIN等，用于对数据进行统计计算。"
    ]
    
    # 不相关文档
    irrelevant_docs = [
        "Python是一种流行的编程语言，适用于多种领域。",
        "机器学习是人工智能的一个分支，用于让计算机从数据中学习。",
        "HTML是用于创建网页的标记语言。",
        "操作系统是管理计算机硬件和软件资源的系统软件。",
        "网络协议是计算机网络中通信的规则和标准。",
        "云计算是一种通过网络提供计算资源的服务模式。",
        "区块链是一种分布式账本技术，用于记录交易。",
        "大数据是指规模巨大的数据集合，需要特殊的处理技术。",
        "物联网是指通过互联网连接的智能设备网络。",
        "网络安全是保护计算机网络免受攻击的技术。"
    ]
    
    # 生成训练数据
    training_data = []
    
    # 相关样本（标签1）
    for i, (query, doc) in enumerate(zip(queries, relevant_docs)):
        training_data.append({
            "query": query,
            "document": doc,
            "label": 1,
            "metadata": {
                "query_length": len(query),
                "doc_length": len(doc),
                "relevance_score": 0.8 + (i % 3) * 0.1
            }
        })
    
    # 不相关样本（标签0）
    for i, query in enumerate(queries):
        for j, doc in enumerate(irrelevant_docs[:3]):  # 每个查询对应3个不相关文档
            training_data.append({
                "query": query,
                "document": doc,
                "label": 0,
                "metadata": {
                    "query_length": len(query),
                    "doc_length": len(doc),
                    "relevance_score": 0.1 + (j % 3) * 0.1
                }
            })
    
    # 保存数据
    output_dir = Path("./data")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / "relevance_training_data.json", "w", encoding="utf-8") as f:
        json.dump(training_data, f, ensure_ascii=False, indent=2)
    
    print(f"生成了 {len(training_data)} 条相关性分类训练数据")
    return training_data


def generate_quality_training_data():
    """生成质量评估器的训练数据"""
    print("\n生成质量评估器训练数据...")
    
    # 高质量内容
    high_quality_contents = [
        "数据库索引是一种数据结构，用于提高数据库查询效率。B树索引是最常用的索引类型，它能够支持高效的范围查询和排序操作。索引可以显著提高查询速度，但也会增加写入操作的开销，因此需要在查询性能和写入性能之间进行权衡。",
        "SQL JOIN用于将多个表中的数据连接起来，包括内连接(INNER JOIN)、左外连接(LEFT JOIN)、右外连接(RIGHT JOIN)和全外连接(FULL JOIN)等类型。内连接只返回两个表中匹配的行，外连接则会返回一个表中的所有行，以及另一个表中匹配的行。",
        "ACID是指原子性(Atomicity)、一致性(Consistency)、隔离性(Isolation)和持久性(Durability)，是数据库事务的基本特性。原子性确保事务要么完全执行，要么完全不执行；一致性确保事务执行后数据库从一个一致状态变为另一个一致状态；隔离性确保并发执行的事务不会相互干扰；持久性确保一旦事务提交，其结果将永久保存。",
        "优化SQL查询性能的方法包括：1. 创建合适的索引；2. 优化查询语句，避免全表扫描；3. 使用合适的数据类型；4. 合理设计表结构；5. 使用分区表；6. 避免使用SELECT *；7. 合理使用JOIN操作；8. 定期更新统计信息。",
        "数据库规范化的范式包括：第一范式(1NF)要求列不可再分；第二范式(2NF)要求非主属性完全依赖于主键；第三范式(3NF)要求非主属性不依赖于其他非主属性；BCNF要求所有决定因素都包含主键。规范化可以减少数据冗余，提高数据一致性。"
    ]
    
    # 中等质量内容
    medium_quality_contents = [
        "数据库索引是一种数据结构，用于提高查询效率。",
        "SQL JOIN用于连接表，有内连接和外连接。",
        "ACID是数据库事务的特性，包括原子性、一致性、隔离性和持久性。",
        "优化SQL查询可以通过创建索引、优化语句等方法。",
        "数据库规范化包括第一范式、第二范式、第三范式等。"
    ]
    
    # 低质量内容
    low_quality_contents = [
        "数据库索引就是索引。",
        "SQL JOIN就是连接。",
        "ACID是四个特性。",
        "优化SQL查询很重要。",
        "数据库规范化是必要的。"
    ]
    
    # 生成训练数据
    training_data = []
    
    # 高质量样本（标签2）
    for content in high_quality_contents:
        training_data.append({
            "content": content,
            "label": 2,
            "metadata": {
                "length": len(content),
                "sentence_count": content.count("。") + 1,
                "word_count": len(content.split()),
                "is_definition": True,
                "is_explanation": True
            }
        })
    
    # 中等质量样本（标签1）
    for content in medium_quality_contents:
        training_data.append({
            "content": content,
            "label": 1,
            "metadata": {
                "length": len(content),
                "sentence_count": content.count("。") + 1,
                "word_count": len(content.split()),
                "is_definition": True,
                "is_explanation": False
            }
        })
    
    # 低质量样本（标签0）
    for content in low_quality_contents:
        training_data.append({
            "content": content,
            "label": 0,
            "metadata": {
                "length": len(content),
                "sentence_count": content.count("。") + 1,
                "word_count": len(content.split()),
                "is_definition": False,
                "is_explanation": False
            }
        })
    
    # 保存数据
    output_dir = Path("./data")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / "quality_training_data.json", "w", encoding="utf-8") as f:
        json.dump(training_data, f, ensure_ascii=False, indent=2)
    
    print(f"生成了 {len(training_data)} 条质量评估训练数据")
    return training_data


def generate_intent_training_data():
    """生成意图识别的训练数据"""
    print("\n生成意图识别训练数据...")
    
    # 意图类型
    intents = [
        "concept",  # 概念定义
        "comparison",  # 比较
        "application",  # 应用
        "example",  # 示例
        "explanation",  # 解释
        "troubleshooting",  # 故障排查
        "optimization",  # 优化
        "syntax",  # 语法
        "best_practice",  # 最佳实践
        "theory"  # 理论
    ]
    
    # 每个意图的示例查询
    intent_examples = {
        "concept": [
            "什么是数据库索引？",
            "SQL是什么？",
            "什么是事务？",
            "数据库范式的定义是什么？",
            "什么是死锁？"
        ],
        "comparison": [
            "内连接和外连接有什么区别？",
            "MySQL和PostgreSQL的区别是什么？",
            "B树索引和哈希索引的区别？",
            "第一范式和第二范式的区别？",
            "聚集索引和非聚集索引的区别？"
        ],
        "application": [
            "如何创建数据库表？",
            "怎么使用SQL的JOIN操作？",
            "如何优化SQL查询？",
            "怎样备份数据库？",
            "如何创建索引？"
        ],
        "example": [
            "给我一个SQL SELECT语句的例子",
            "存储过程的示例代码",
            "触发器的例子",
            "子查询的示例",
            "事务的示例代码"
        ],
        "explanation": [
            "为什么会出现死锁？",
            "为什么需要数据库规范化？",
            "为什么索引能提高查询速度？",
            "为什么事务需要ACID特性？",
            "为什么JOIN操作可能会很慢？"
        ],
        "troubleshooting": [
            "SQL查询执行缓慢怎么办？",
            "数据库连接失败如何解决？",
            "死锁如何处理？",
            "索引失效怎么办？",
            "数据不一致如何解决？"
        ],
        "optimization": [
            "如何优化数据库性能？",
            "如何优化SQL查询？",
            "如何优化索引设计？",
            "如何优化事务处理？",
            "如何优化存储空间？"
        ],
        "syntax": [
            "SQL SELECT语句的语法是什么？",
            "CREATE TABLE语句的语法",
            "JOIN语句的语法",
            "事务的语法",
            "索引创建的语法"
        ],
        "best_practice": [
            "数据库设计的最佳实践",
            "SQL编写的最佳实践",
            "索引设计的最佳实践",
            "事务处理的最佳实践",
            "数据库安全的最佳实践"
        ],
        "theory": [
            "数据库事务的理论基础",
            "数据库规范化的理论",
            "索引的工作原理",
            "并发控制的理论",
            "查询优化的理论基础"
        ]
    }
    
    # 生成训练数据
    training_data = []
    
    for intent, examples in intent_examples.items():
        for example in examples:
            training_data.append({
                "query": example,
                "intent": intent
            })
    
    # 保存数据
    output_dir = Path("./data")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / "intent_training_data.json", "w", encoding="utf-8") as f:
        json.dump(training_data, f, ensure_ascii=False, indent=2)
    
    print(f"生成了 {len(training_data)} 条意图识别训练数据")
    return training_data


def main():
    """主函数"""
    print("开始生成训练数据...\n")
    
    generate_relevance_training_data()
    generate_quality_training_data()
    generate_intent_training_data()
    
    print("\n所有训练数据生成完成！")


if __name__ == "__main__":
    main()
