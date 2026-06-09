#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
学习排序模型更新和持续优化脚本

用于监控模型性能并自动更新模型
"""

import os
import sys
import numpy as np
import json
import time
from pathlib import Path
from typing import List, Dict, Tuple

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from core.database.dual_vector_db_manager import DualVectorDBManager
from core.retrieval.learning_to_rank import LearningToRankManager

def monitor_model_performance(dual_db: DualVectorDBManager, test_queries: List[str]) -> Dict[str, float]:
    """
    监控模型性能
    
    Args:
        dual_db: 双向量数据库管理器
        test_queries: 测试查询列表
        
    Returns:
        性能指标字典
    """
    print("监控模型性能...")
    
    performance_metrics = {
        'avg_precision': 0.0,
        'avg_recall': 0.0,
        'avg_f1': 0.0
    }
    
    # 模拟性能评估
    # 实际应用中，应该使用人工标注的测试集进行评估
    for query in test_queries:
        print(f"测试查询: {query}")
        
        # 对每个查询，从两个集合中获取结果
        for collection in ['database_concepts', 'sql_statements']:
            dual_db.set_collection(collection)
            results = dual_db.search(query, top_k=5)
            
            # 模拟评估指标
            # 实际应用中，应该与人工标注的结果进行比较
            precision = 0.7 + np.random.rand() * 0.3  # 模拟精度
            recall = 0.6 + np.random.rand() * 0.3   # 模拟召回率
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            performance_metrics['avg_precision'] += precision
            performance_metrics['avg_recall'] += recall
            performance_metrics['avg_f1'] += f1
    
    # 计算平均值
    total_tests = len(test_queries) * 2  # 每个查询测试两个集合
    if total_tests > 0:
        performance_metrics['avg_precision'] /= total_tests
        performance_metrics['avg_recall'] /= total_tests
        performance_metrics['avg_f1'] /= total_tests
    
    print(f"模型性能: 精度={performance_metrics['avg_precision']:.4f}, 召回率={performance_metrics['avg_recall']:.4f}, F1={performance_metrics['avg_f1']:.4f}")
    return performance_metrics

def collect_new_training_data(dual_db: DualVectorDBManager, new_queries: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """
    收集新的训练数据
    
    Args:
        dual_db: 双向量数据库管理器
        new_queries: 新的查询列表
        
    Returns:
        (特征矩阵, 标签)
    """
    print("收集新的训练数据...")
    
    features = []
    labels = []
    
    for query in new_queries:
        print(f"处理新查询: {query}")
        
        # 对每个查询，从两个集合中获取结果
        for collection in ['database_concepts', 'sql_statements']:
            dual_db.set_collection(collection)
            results = dual_db.search(query, top_k=5)
            
            # 为每个结果生成特征和标签
            for i, result in enumerate(results):
                # 模拟标签：排名越靠前，标签越高
                label = 5 - i  # 5为最高，1为最低
                
                # 提取特征
                ltr_manager = LearningToRankManager()
                feature = ltr_manager.extract_features(
                    query=query,
                    doc=result['content'],
                    metadata={
                        'similarity': result.get('similarity', 0.0),
                        'metadata_relevance': result.get('metadata_relevance', 0.0),
                        'keyword_match_score': result.get('keyword_match_score', 0.0),
                        'content_relevance': result.get('content_relevance', 0.0),
                        'document_quality': result.get('document_quality', 0.0),
                        'query_type': 'other'  # 简化处理
                    },
                    collection=collection
                )
                
                features.append(feature)
                labels.append(label)
    
    print(f"收集到 {len(features)} 条新训练数据")
    return np.array(features), np.array(labels)

def update_model_if_needed(dual_db: DualVectorDBManager, performance_metrics: Dict[str, float], threshold: float = 0.7):
    """
    如果性能低于阈值，更新模型
    
    Args:
        dual_db: 双向量数据库管理器
        performance_metrics: 性能指标
        threshold: 性能阈值
        
    Returns:
        是否更新了模型
    """
    print("评估是否需要更新模型...")
    
    # 检查性能是否低于阈值
    if performance_metrics['avg_f1'] < threshold:
        print("模型性能低于阈值，开始更新模型...")
        
        # 生成新的查询数据
        new_queries = [
            "如何优化SQL查询性能？",
            "数据库索引的类型和使用场景",
            "事务隔离级别及其影响",
            "数据库设计的最佳实践",
            "SQL注入攻击的防范措施"
        ]
        
        # 收集新的训练数据
        X_new, y_new = collect_new_training_data(dual_db, new_queries)
        
        if len(X_new) > 0:
            # 更新模型
            ltr_manager = LearningToRankManager()
            success = ltr_manager.update_model(X_new, y_new)
            
            if success:
                print("模型更新成功！")
                return True
            else:
                print("模型更新失败")
                return False
        else:
            print("没有收集到新的训练数据")
            return False
    else:
        print("模型性能满足要求，不需要更新")
        return False

def main():
    """
    主函数
    """
    print("=" * 80)
    print("学习排序模型更新和持续优化")
    print("=" * 80)
    
    # 初始化双向量数据库
    print("初始化双向量数据库...")
    dual_db = DualVectorDBManager(
        db_path="./dual_vector_db",
        use_memory_store=True
    )
    
    # 定义测试查询
    test_queries = [
        "数据库的定义和作用",
        "如何使用GROUP BY子句？",
        "数据库事务的概念",
        "SQL中的子查询",
        "数据库规范化的步骤"
    ]
    
    # 监控模型性能
    performance_metrics = monitor_model_performance(dual_db, test_queries)
    
    # 检查是否需要更新模型
    updated = update_model_if_needed(dual_db, performance_metrics)
    
    if updated:
        # 重新评估更新后的模型
        print("\n评估更新后的模型性能...")
        new_performance = monitor_model_performance(dual_db, test_queries)
        print("\n更新前后性能对比:")
        print(f"更新前 F1: {performance_metrics['avg_f1']:.4f}")
        print(f"更新后 F1: {new_performance['avg_f1']:.4f}")
    
    print("\n" + "=" * 80)
    print("模型更新和优化完成！")
    print("=" * 80)

if __name__ == "__main__":
    main()
