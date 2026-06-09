import os
import re
import pickle
import numpy as np
from typing import List, Dict, Optional
from core.ml.sql_feature_extractor import SQLFeatureExtractor


class SQLMatcher:
    """SQL匹配器
    
    基于LightGBM模型进行SQL语句相似度匹配
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """初始化SQL匹配器
        
        Args:
            model_path: 模型文件路径
        """
        self.extractor = SQLFeatureExtractor()
        self.model = self._load_model(model_path)
        self.sql_keywords = [
            'SELECT', 'FROM', 'WHERE', 'JOIN', 'LEFT', 'RIGHT', 'INNER', 'OUTER',
            'FULL', 'CROSS', 'NATURAL', 'ON', 'AND', 'OR', 'NOT', 'IN', 'EXISTS',
            'BETWEEN', 'LIKE', 'IS', 'NULL', 'AS', 'ORDER', 'BY', 'GROUP',
            'HAVING', 'LIMIT', 'OFFSET', 'UNION', 'ALL', 'DISTINCT', 'CASE', 'WHEN',
            'THEN', 'ELSE', 'END', 'OVER', 'PARTITION', 'ROW_NUMBER', 'RANK',
            'DENSE_RANK', 'LAG', 'LEAD', 'FIRST_VALUE', 'LAST_VALUE'
        ]
    
    def _load_model(self, model_path: Optional[str]) -> Optional[object]:
        """加载LightGBM模型
        
        Args:
            model_path: 模型文件路径
            
        Returns:
            加载的模型对象
        """
        if model_path and os.path.exists(model_path):
            try:
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
                print(f"成功加载模型: {model_path}")
                return model
            except Exception as e:
                print(f"加载模型失败: {str(e)}")
                return None
        else:
            # 尝试默认路径
            default_paths = [
                './models/sql_optimizer_v2.pkl',
                './core/ml/models/sql_optimizer_v2.pkl',
                './models/sql_optimizer.pkl'
            ]
            
            for path in default_paths:
                if os.path.exists(path):
                    try:
                        with open(path, 'rb') as f:
                            model = pickle.load(f)
                        print(f"成功加载默认模型: {path}")
                        return model
                    except Exception as e:
                        print(f"加载默认模型失败: {str(e)}")
                        continue
            
            print("未找到模型文件，将使用基于规则的匹配")
            return None
    
    def match_sql(self, query: str, sql_text: str) -> float:
        """匹配SQL语句
        
        Args:
            query: 用户查询
            sql_text: SQL语句
            
        Returns:
            匹配相似度（0-1之间）
        """
        try:
            if self.model:
                # 使用模型计算相似度
                return self._model_based_match(query, sql_text)
            else:
                # 使用基于规则的匹配
                return self._rule_based_match(query, sql_text)
        except Exception as e:
            print(f"匹配SQL失败: {str(e)}")
            return 0.0
    
    def _model_based_match(self, query: str, sql_text: str) -> float:
        """基于模型的SQL匹配
        
        Args:
            query: 用户查询
            sql_text: SQL语句
            
        Returns:
            匹配相似度
        """
        try:
            # 提取特征
            feature = self.extractor.extract(sql_text, chapter="", is_exercise=False)
            
            # 转换特征为模型输入格式
            feature_vector = self._feature_to_vector(feature)
            
            # 使用模型预测
            if hasattr(self.model, 'predict'):
                # 对于分类模型
                prediction = self.model.predict([feature_vector])[0]
            elif hasattr(self.model, 'predict_proba'):
                # 对于概率模型
                prediction = self.model.predict_proba([feature_vector])[0][1]
            else:
                # 回退到基于规则的匹配
                return self._rule_based_match(query, sql_text)
            
            # 归一化到0-1之间
            similarity = float(prediction)
            similarity = max(0.0, min(1.0, similarity))
            
            return similarity
        except Exception as e:
            print(f"模型匹配失败: {str(e)}")
            return self._rule_based_match(query, sql_text)
    
    def _rule_based_match(self, query: str, sql_text: str) -> float:
        """基于规则的SQL匹配
        
        Args:
            query: 用户查询
            sql_text: SQL语句
            
        Returns:
            匹配相似度
        """
        query_lower = query.lower()
        sql_lower = sql_text.lower()
        
        # 计算关键词匹配
        keyword_score = self._calculate_keyword_match(query_lower, sql_lower)
        
        # 计算结构匹配
        structure_score = self._calculate_structure_match(query_lower, sql_lower)
        
        # 计算语义匹配
        semantic_score = self._calculate_semantic_match(query_lower, sql_lower)
        
        # 综合评分
        total_score = 0.4 * keyword_score + 0.3 * structure_score + 0.3 * semantic_score
        
        return total_score
    
    def _calculate_keyword_match(self, query: str, sql_text: str) -> float:
        """计算关键词匹配分数
        
        Args:
            query: 用户查询
            sql_text: SQL语句
            
        Returns:
            关键词匹配分数
        """
        # 提取查询中的关键词
        query_keywords = set()
        for keyword in self.sql_keywords:
            if keyword.lower() in query:
                query_keywords.add(keyword.lower())
        
        # 提取SQL中的关键词
        sql_keywords = set()
        for keyword in self.sql_keywords:
            if keyword.lower() in sql_text:
                sql_keywords.add(keyword.lower())
        
        # 计算交集
        if not query_keywords:
            return 0.5  # 没有关键词时的默认分数
        
        intersection = query_keywords & sql_keywords
        return len(intersection) / len(query_keywords)
    
    def _calculate_structure_match(self, query: str, sql_text: str) -> float:
        """计算结构匹配分数
        
        Args:
            query: 用户查询
            sql_text: SQL语句
            
        Returns:
            结构匹配分数
        """
        # 检查SQL类型
        sql_types = ['select', 'insert', 'update', 'delete', 'create', 'alter']
        
        query_type = None
        for sql_type in sql_types:
            if sql_type in query:
                query_type = sql_type
                break
        
        if not query_type:
            return 0.5
        
        if query_type in sql_text:
            return 1.0
        else:
            return 0.0
    
    def _calculate_semantic_match(self, query: str, sql_text: str) -> float:
        """计算语义匹配分数
        
        Args:
            query: 用户查询
            sql_text: SQL语句
            
        Returns:
            语义匹配分数
        """
        # 简单的文本相似度计算
        query_words = set(query.split())
        sql_words = set(sql_text.split())
        
        if not query_words:
            return 0.5
        
        intersection = query_words & sql_words
        return len(intersection) / len(query_words)
    
    def _feature_to_vector(self, feature) -> List[float]:
        """将特征对象转换为向量
        
        Args:
            feature: SQLFeature对象
            
        Returns:
            特征向量
        """
        # 提取特征值
        features = [
            feature.select_count,
            feature.from_count,
            feature.where_count,
            feature.join_count,
            feature.subquery_count,
            feature.group_by_count,
            feature.order_by_count,
            feature.having_count,
            feature.limit_count,
            feature.union_count,
            feature.distinct_count,
            feature.avg_function_count,
            feature.count_function_count,
            feature.sum_function_count,
            feature.max_function_count,
            feature.min_function_count,
            feature.case_when_count,
            feature.in_count,
            feature.not_in_count,
            feature.exists_count,
            feature.not_exists_count,
            feature.like_count,
            feature.is_null_count,
            feature.between_count,
            feature.and_count,
            feature.or_count,
            feature.table_count,
            feature.column_count,
            feature.avg_clause_length,
            int(feature.has_order_by_index),
            int(feature.has_group_by_index),
            int(feature.has_subquery),
            int(feature.has_aggregate),
            int(feature.has_window_function)
        ]
        
        return features
    
    def rank_sql_examples(self, query: str, sql_examples: List[Dict]) -> List[Dict]:
        """对SQL示例进行排序
        
        Args:
            query: 用户查询
            sql_examples: SQL示例列表
            
        Returns:
            排序后的SQL示例列表
        """
        ranked_examples = []
        
        for example in sql_examples:
            similarity = self.match_sql(query, example['sql_text'])
            ranked_examples.append({
                **example,
                'similarity': similarity
            })
        
        # 按相似度排序
        ranked_examples.sort(key=lambda x: x['similarity'], reverse=True)
        
        return ranked_examples


if __name__ == "__main__":
    # 测试代码
    matcher = SQLMatcher()
    
    # 测试查询
    query = "查询所有员工信息"
    
    # 测试SQL示例
    sql_examples = [
        {'sql_text': 'SELECT * FROM employees;', 'description': '查询所有员工信息'},
        {'sql_text': 'SELECT name, age FROM employees WHERE age > 30;', 'description': '查询年龄大于30的员工'},
        {'sql_text': 'INSERT INTO employees (name, age) VALUES (\'张三\', 25);', 'description': '插入新员工'},
        {'sql_text': 'UPDATE employees SET age = 26 WHERE name = \'张三\';', 'description': '更新员工年龄'}
    ]
    
    # 排序SQL示例
    ranked_examples = matcher.rank_sql_examples(query, sql_examples)
    
    print(f"查询: {query}")
    print("\n排序后的SQL示例:")
    
    for i, example in enumerate(ranked_examples, 1):
        print(f"\n{i}. 相似度: {example['similarity']:.4f}")
        print(f"   SQL: {example['sql_text']}")
        print(f"   描述: {example['description']}")
