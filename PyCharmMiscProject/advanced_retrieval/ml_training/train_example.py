"""
离线机器学习训练示例

本脚本演示如何使用 advanced_retrieval 包中的机器学习训练模块
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from advanced_retrieval.ml_training import OfflineMLTrainer, RelevanceClassifier, QualityEstimator


def create_sample_data():
    """创建示例训练数据"""
    
    print("创建示例数据...")
    
    queries = [
        "什么是数据库规范化？",
        "数据库规范化的目的是什么？",
        "如何进行数据库规范化？",
        "什么是第一范式？",
        "什么是第二范式？",
        "什么是第三范式？",
        "什么是BCNF？",
        "什么是主键？",
        "什么是外键？",
        "什么是视图？",
        "什么是索引？",
        "什么是事务？",
        "什么是ACID？",
        "什么是隔离级别？",
        "什么是死锁？"
    ]
    
    documents = [
        "数据库规范化是组织数据库表以减少数据冗余和提高数据完整性的过程。规范化通过将数据分解到多个相关表中，消除重复数据，确保数据一致性。",
        "数据库规范化的主要目的是消除数据冗余、避免更新异常、确保数据完整性、提高数据一致性。规范化通过一系列范式规则来指导数据库设计。",
        "数据库规范化通过应用一系列范式规则来实现，包括第一范式(1NF)、第二范式(2NF)、第三范式(3NF)和BCNF等。每个范式都有特定的要求和目标。",
        "第一范式(1NF)要求数据库表中的每个字段都是原子性的，不可再分。每个单元格只能包含一个值，不能有重复的列。",
        "第二范式(2NF)要求表必须满足第一范式，并且所有非主键字段都必须完全依赖于主键。这意味着不能存在部分依赖。",
        "第三范式(3NF)要求表必须满足第二范式，并且所有非主键字段都必须直接依赖于主键，不能存在传递依赖。",
        "BCNF(Boyce-Codd范式)是第三范式的增强版本，要求表中的每个决定因素都必须是候选键。BCNF比3NF更严格，能消除更多的冗余。",
        "主键是表中唯一标识每一行的一个或多个字段。主键的值必须唯一且不能为空，用于确保表中每条记录的唯一性。",
        "外键是一个表中的字段，它引用另一个表的主键。外键用于建立表之间的关系，确保参照完整性。",
        "视图是基于一个或多个表的虚拟表。视图不存储数据，而是存储查询定义。视图可以简化复杂查询，提供数据安全性。",
        "索引是数据库中用于加速数据检索的数据结构。索引类似于书籍的目录，可以快速定位数据，但会增加存储开销和更新成本。",
        "事务是数据库操作的一个逻辑单元，包含一组操作序列。事务要么全部执行成功，要么全部失败回滚，确保数据一致性。",
        "ACID是事务的四个基本特性：原子性、一致性、隔离性和持久性。这些特性确保事务的可靠性和数据完整性。",
        "隔离级别定义了事务之间的隔离程度。常见的隔离级别包括读未提交、读已提交、可重复读和可串行化。",
        "死锁是指两个或多个事务互相等待对方释放资源，导致所有事务都无法继续执行的状态。死锁需要通过超时或死锁检测来处理。"
    ]
    
    relevance_labels = [
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2
    ]
    
    metadata = [
        {'score': 0.95, 'relevance_score': 0.92, 'length': 100, 'chapter': '1', 'is_definition': True},
        {'score': 0.93, 'relevance_score': 0.90, 'length': 120, 'chapter': '1', 'is_explanation': True},
        {'score': 0.91, 'relevance_score': 0.88, 'length': 110, 'chapter': '1', 'is_explanation': True},
        {'score': 0.94, 'relevance_score': 0.91, 'length': 95, 'chapter': '2', 'is_definition': True},
        {'score': 0.92, 'relevance_score': 0.89, 'length': 105, 'chapter': '2', 'is_definition': True},
        {'score': 0.90, 'relevance_score': 0.87, 'length': 100, 'chapter': '2', 'is_definition': True},
        {'score': 0.88, 'relevance_score': 0.85, 'length': 115, 'chapter': '2', 'is_definition': True},
        {'score': 0.96, 'relevance_score': 0.94, 'length': 90, 'chapter': '3', 'is_definition': True},
        {'score': 0.94, 'relevance_score': 0.92, 'length': 95, 'chapter': '3', 'is_definition': True},
        {'score': 0.92, 'relevance_score': 0.90, 'length': 100, 'chapter': '4', 'is_definition': True},
        {'score': 0.90, 'relevance_score': 0.88, 'length': 110, 'chapter': '4', 'is_definition': True},
        {'score': 0.95, 'relevance_score': 0.93, 'length': 105, 'chapter': '5', 'is_definition': True},
        {'score': 0.93, 'relevance_score': 0.91, 'length': 100, 'chapter': '5', 'is_explanation': True},
        {'score': 0.91, 'relevance_score': 0.89, 'length': 95, 'chapter': '5', 'is_definition': True},
        {'score': 0.89, 'relevance_score': 0.87, 'length': 110, 'chapter': '5', 'is_explanation': True}
    ]
    
    print(f"✅ 创建了 {len(queries)} 个查询和 {len(documents)} 个文档")
    
    return queries, documents, relevance_labels, metadata


def train_relevance_classifier():
    """训练相关性分类器"""
    
    print("\n" + "="*60)
    print("训练相关性分类器")
    print("="*60 + "\n")
    
    queries, documents, relevance_labels, metadata = create_sample_data()
    
    classifier = RelevanceClassifier(model_dir="./models/relevance")
    
    results = classifier.train_relevance(
        queries=queries,
        documents=documents,
        relevance_labels=relevance_labels,
        metadata=metadata
    )
    
    print(f"\n训练结果:")
    print(f"准确率: {results['accuracy']:.4f}")
    
    model_path = classifier.save_model("relevance_classifier")
    print(f"\n✅ 模型已保存到: {model_path}")
    
    test_query = "什么是数据库规范化？"
    test_documents = [
        "数据库规范化是组织数据库表以减少数据冗余的过程。",
        "Python是一种编程语言。",
        "数据库索引用于加速数据检索。"
    ]
    
    print(f"\n测试查询: {test_query}")
    predictions = classifier.predict_relevance(test_query, test_documents)
    
    print("\n预测结果:")
    for pred in predictions:
        print(f"文档: {pred['document']}")
        print(f"预测: {pred['prediction']}, 置信度: {pred['confidence']:.4f}")
        print()
    
    return classifier


def train_quality_estimator():
    """训练质量评估器"""
    
    print("\n" + "="*60)
    print("训练质量评估器")
    print("="*60 + "\n")
    
    contents = [
        "数据库规范化是组织数据库表以减少数据冗余和提高数据完整性的过程。规范化通过将数据分解到多个相关表中，消除重复数据，确保数据一致性。",
        "数据库是一个有组织的数据集合。",
        "数据库规范化的主要目的是消除数据冗余、避免更新异常、确保数据完整性、提高数据一致性。规范化通过一系列范式规则来指导数据库设计。",
        "这是一个短句子。",
        "数据库规范化通过应用一系列范式规则来实现，包括第一范式(1NF)、第二范式(2NF)、第三范式(3NF)和BCNF等。每个范式都有特定的要求和目标。"
    ]
    
    quality_labels = [2, 0, 2, 0, 2]
    
    metadata = [
        {'score': 0.95, 'relevance_score': 0.92, 'length': 100, 'chapter': '1', 'is_definition': True},
        {'score': 0.50, 'relevance_score': 0.40, 'length': 15, 'chapter': '1', 'is_definition': False},
        {'score': 0.93, 'relevance_score': 0.90, 'length': 120, 'chapter': '1', 'is_explanation': True},
        {'score': 0.30, 'relevance_score': 0.20, 'length': 8, 'chapter': '1', 'is_definition': False},
        {'score': 0.91, 'relevance_score': 0.88, 'length': 110, 'chapter': '1', 'is_explanation': True}
    ]
    
    estimator = QualityEstimator(model_dir="./models/quality")
    
    results = estimator.train_quality(
        contents=contents,
        quality_labels=quality_labels,
        metadata=metadata
    )
    
    print(f"\n训练结果:")
    print(f"准确率: {results['accuracy']:.4f}")
    
    model_path = estimator.save_model("quality_estimator")
    print(f"\n✅ 模型已保存到: {model_path}")
    
    test_contents = [
        "数据库规范化是组织数据库表的过程。",
        "数据库规范化通过应用一系列范式规则来实现，包括第一范式(1NF)、第二范式(2NF)、第三范式(3NF)和BCNF等。每个范式都有特定的要求和目标。规范化可以消除数据冗余，提高数据完整性。"
    ]
    
    print("\n测试内容:")
    predictions = estimator.estimate_quality(test_contents)
    
    for pred in predictions:
        print(f"内容: {pred['content']}")
        print(f"质量等级: {pred['quality_level']}, 置信度: {pred['confidence']:.4f}")
        print()
    
    return estimator


def main():
    """主函数"""
    
    print("="*60)
    print("离线机器学习训练示例")
    print("="*60)
    
    try:
        relevance_classifier = train_relevance_classifier()
        quality_estimator = train_quality_estimator()
        
        print("\n" + "="*60)
        print("训练完成！")
        print("="*60)
        
        print("\n模型信息:")
        print(f"相关性分类器: {relevance_classifier.get_model_info()}")
        print(f"质量评估器: {quality_estimator.get_model_info()}")
        
    except Exception as e:
        print(f"\n❌ 训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()