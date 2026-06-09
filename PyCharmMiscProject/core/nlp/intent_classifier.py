from transformers import BertForSequenceClassification, BertTokenizer, BertModel
import torch
from typing import List, Dict, Optional, Tuple, Any
import numpy as np


class IntentClassifier:
    """学习意图分类器
    
    使用BERT模型对用户查询进行意图分类，支持多种学习意图类型
    """
    
    def __init__(self, model_name: str = "bert-base-chinese"):
        """初始化意图分类器
        
        Args:
            model_name: 预训练模型名称或本地模型路径
        """
        import os
        
        # 尝试使用微调后的模型
        fine_tuned_model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'model_cache', 'intent_classifier_finetuned')
        
        if os.path.exists(fine_tuned_model_path):
            print(f"使用微调后的模型: {fine_tuned_model_path}")
            self.tokenizer = BertTokenizer.from_pretrained(fine_tuned_model_path)
            self.model = BertForSequenceClassification.from_pretrained(fine_tuned_model_path)
        else:
            print(f"使用预训练模型: {model_name}")
            try:
                self.tokenizer = BertTokenizer.from_pretrained(model_name)
                self.model = BertForSequenceClassification.from_pretrained(
                    model_name,
                    num_labels=6  # 6种意图类型
                )
            except Exception as e:
                print(f"加载模型失败: {e}")
                print("使用默认分类逻辑")
                self.tokenizer = None
                self.model = None
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.model:
            self.model.to(self.device)
        
        # 意图类型映射
        self.intent_map = {
            0: "concept",      # 概念理解
            1: "application",  # 方法应用
            2: "comparison",   # 比较分析
            3: "explanation",  # 原理解释
            4: "example",      # 示例请求
            5: "other"         # 其他类型
        }
    
    def classify_intent(self, query: str) -> Tuple[str, float]:
        """分类查询意图
        
        Args:
            query: 用户查询
            
        Returns:
            (意图类型, 置信度)
        """
        if self.model and self.tokenizer:
            try:
                inputs = self.tokenizer(
                    query,
                    max_length=128,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt"
                ).to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    logits = outputs.logits
                    probabilities = torch.softmax(logits, dim=1)
                    max_prob, predicted = torch.max(probabilities, dim=1)
                
                intent_type = self.intent_map[predicted.item()]
                confidence = max_prob.item()
                
                return intent_type, confidence
            except Exception as e:
                print(f"模型分类失败: {e}")
                # 回退到基于规则的分类
                return self._rule_based_classification(query)
        else:
            # 使用基于规则的分类
            return self._rule_based_classification(query)
    
    def _rule_based_classification(self, query: str) -> Tuple[str, float]:
        """基于规则的意图分类
        
        Args:
            query: 用户查询
            
        Returns:
            (意图类型, 置信度)
        """
        query_lower = query.lower()
        
        # 计算各意图类型的分数
        scores = {
            'concept': 0,
            'application': 0,
            'comparison': 0,
            'explanation': 0,
            'example': 0,
            'other': 0
        }
        
        # 概念类问题
        concept_keywords = ['什么是', 'what is', '是什么', '定义', 'define', '概念', '含义', 'meaning', '解释', 'explain', '描述', 'describe', '介绍', 'introduce', '概述', 'overview', '总结', 'summary', '原理', 'principle', '机制', 'mechanism', '特点', 'feature', '特性', 'property', '作用', 'function', '功能', 'purpose']
        for keyword in concept_keywords:
            if keyword in query_lower:
                scores['concept'] += 1
        
        # 应用类问题
        application_keywords = ['如何使用', '怎么用', 'how to use', '如何应用', '怎样使用', '应用场景', 'application', '使用场景', 'use case', '实际应用', 'practical', '实战', '案例', 'case', '操作', 'operate', '执行', 'execute', '实现', 'implement', '配置', 'configure', '部署', 'deploy', '设置', 'setup']
        for keyword in application_keywords:
            if keyword in query_lower:
                scores['application'] += 1
        
        # 比较类问题
        comparison_keywords = ['区别', '不同', '对比', '比较', 'difference', 'compare', '差异', 'distinction', 'vs', 'versus', '和', '与', '以及', '区别是什么', '有什么不同', '区别在哪', '相同点', '相同', 'similar', '差异点', '区别点', '比较', '对比']
        for keyword in comparison_keywords:
            if keyword in query_lower:
                scores['comparison'] += 1
        
        # 解释类问题
        explanation_keywords = ['为什么', 'why', '如何', '怎样', 'how', '解释', 'explain', '说明', 'illustrate', '原因', 'reason', '原理', 'principle', '机制', 'mechanism', '过程', 'process', '流程', 'flow', '步骤', 'step', '方法', 'method', '方式', 'way']
        for keyword in explanation_keywords:
            if keyword in query_lower:
                scores['explanation'] += 1
        
        # 示例类问题
        example_keywords = ['举例', 'example', '例子', 'instance', 'sample', '比如', 'for example', '例如', 'such as', '示范', 'demonstrate', '演示', 'show', '展示', '实例', 'instance', '具体', 'specific', '实际', 'actual']
        for keyword in example_keywords:
            if keyword in query_lower:
                scores['example'] += 1
        
        # 其他类型
        if max(scores.values()) == 0:
            scores['other'] = 1
        
        # 选择分数最高的类型
        max_score = max(scores.values())
        intent_type = max(scores, key=scores.get)
        
        # 计算置信度
        total_score = sum(scores.values())
        confidence = max_score / total_score if total_score > 0 else 0.5
        
        return intent_type, confidence
    
    def batch_classify_intent(self, queries: List[str]) -> List[Tuple[str, float]]:
        """批量分类查询意图
        
        Args:
            queries: 查询列表
            
        Returns:
            (意图类型, 置信度)列表
        """
        results = []
        for query in queries:
            intent, confidence = self.classify_intent(query)
            results.append((intent, confidence))
        return results


class KeywordExtractor:
    """关键词提取器
    
    使用BERT模型提取查询中的关键词
    """
    
    def __init__(self, model_name: str = "bert-base-chinese"):
        """初始化关键词提取器
        
        Args:
            model_name: 预训练模型名称
        """
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
    
    def extract_keywords(self, text: str, top_k: int = 5) -> List[str]:
        """提取关键词
        
        Args:
            text: 文本内容
            top_k: 返回的关键词数量
            
        Returns:
            关键词列表
        """
        # 数据库领域特定词汇（高权重）
        domain_keywords = {
            '数据库', '事务', '索引', '范式', '主键', '外键', '约束',
            'SQL', '查询', '插入', '更新', '删除', '创建', '修改',
            '表', '视图', '存储过程', '触发器', '函数', '游标',
            'ACID', '隔离级别', '锁', '并发', '一致性', '持久性',
            '原子性', 'B树', '哈希', '聚簇索引', '非聚簇索引',
            '关系模型', '实体', '属性', '关系', 'ER图', '规范化',
            '1NF', '2NF', '3NF', 'BCNF', '第四范式', '第五范式',
            'SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER',
            'TRUNCATE', 'RENAME', 'COMMIT', 'ROLLBACK', 'SAVEPOINT',
            'GRANT', 'REVOKE', 'MERGE', 'UPSERT', 'REPLACE',
            'FROM', 'WHERE', 'GROUP BY', 'ORDER BY', 'HAVING', 'LIMIT', 'OFFSET',
            'JOIN', 'INNER JOIN', 'LEFT JOIN', 'RIGHT JOIN', 'FULL JOIN',
            'CROSS JOIN', 'SELF JOIN', 'NATURAL JOIN',
            'ON', 'USING', 'AS', 'DISTINCT', 'TOP', 'ALL', 'ANY', 'SOME',
            'LIKE', 'IN', 'BETWEEN', 'IS NULL', 'IS NOT NULL', 'EXISTS', 'NOT EXISTS',
            'UNION', 'UNION ALL', 'INTERSECT', 'EXCEPT', 'MINUS',
            'CASE', 'WHEN', 'THEN', 'ELSE', 'END', 'COALESCE', 'NULLIF',
            'COUNT', 'SUM', 'AVG', 'MAX', 'MIN', 'GROUP_CONCAT', 'STRING_AGG',
            'STDDEV', 'VARIANCE', 'MEDIAN', 'MODE', 'PERCENTILE',
            'INT', 'INTEGER', 'VARCHAR', 'CHAR', 'TEXT', 'DATE', 'TIME', 
            'DATETIME', 'TIMESTAMP', 'BOOLEAN', 'BOOL', 'FLOAT', 'DOUBLE', 
            'DECIMAL', 'NUMERIC', 'BLOB', 'CLOB', 'JSON', 'XML',
            'BIGINT', 'SMALLINT', 'TINYINT', 'ENUM', 'SET',
            'GEOMETRY', 'POINT', 'LINESTRING', 'POLYGON',
            '连接', '内连接', '外连接', '左连接', '右连接', '子查询',
            '聚合', '分组', '排序', '分页', '事务日志', '备份', '恢复',
            '索引优化', '查询优化', '执行计划', '死锁', '活锁', '饥饿',
            '读写分离', '分库分表', '数据迁移', '数据同步',
            '嵌套查询', '相关子查询', '非相关子查询', '标量子查询',
            '表表达式', 'CTE', 'WITH子句', '递归查询', '层次查询',
            '窗口函数', '分析函数', 'ROW_NUMBER', 'RANK', 'DENSE_RANK',
            'LAG', 'LEAD', 'PARTITION BY', 'OVER',
            'MySQL', 'PostgreSQL', 'Oracle', 'SQL Server', 'SQLite', 'MongoDB',
            'Redis', 'Elasticsearch', 'Cassandra', 'HBase', 'MariaDB',
            'TiDB', 'OceanBase', 'PolarDB', 'GaussDB',
            'JDBC', 'ODBC', 'ORM', 'SQL注入', '参数化查询', '存储引擎',
            'InnoDB', 'MyISAM', 'Memory', '临时表', '视图', '同义词',
            '序列', '自增', 'UUID', '外键约束', '唯一约束', '非空约束',
            '默认值', '检查约束', '索引覆盖', '复合索引', '前缀索引',
            '全文索引', '空间索引', '位图索引', '倒排索引',
            '主从复制', '读写分离', '负载均衡', '高可用', '容灾',
            '分片', '分区', '水平分区', '垂直分区', '范围分区', '哈希分区',
            '列式存储', '行式存储', 'OLTP', 'OLAP', 'HTAP',
            '连接池', '缓存', '预编译', '批处理', '批量插入',
            '执行计划', 'EXPLAIN', '索引提示', '查询重写', '统计信息',
            '索引选择性', '基数', '过滤因子', '回表', '索引扫描', '全表扫描',
            '查询缓存', '结果缓存', '缓冲池', '脏页', '检查点',
            '权限管理', '角色', '用户', '授权', '撤销', '审计',
            '加密', '脱敏', '数据备份', '增量备份', '差异备份',
            '日志', '二进制日志', '重做日志', '撤销日志',
            'ER模型', '实体关系', '属性', '关系', '基数',
            '一对一', '一对多', '多对多', '继承', '泛化',
            '弱实体', '强实体', '依赖关系', '标识依赖',
            '字符串函数', '数字函数', '日期函数', '转换函数',
            'SUBSTRING', 'CONCAT', 'LENGTH', 'TRIM', 'UPPER', 'LOWER',
            'ABS', 'ROUND', 'FLOOR', 'CEILING', 'POWER', 'SQRT',
            'NOW', 'CURRENT_DATE', 'CURRENT_TIME', 'DATE_ADD', 'DATE_SUB',
            'CAST', 'CONVERT', 'TRY_CAST', 'TRY_CONVERT',
            '触发器', '存储过程', '函数', '游标', '事务',
            '保存点', '隔离级别', '读未提交', '读已提交', '可重复读', '串行化',
            '幻读', '脏读', '不可重复读', '乐观锁', '悲观锁',
            '行锁', '表锁', '页锁', '间隙锁', '临键锁',
            '监控', '告警', '性能分析', '慢查询', '死锁检测',
            '容量规划', '扩容', '缩容', '迁移', '升级',
            '补丁', '维护', '优化', '调优', '故障排查'
        }
        
        # 首先尝试基于规则的关键词提取
        import re
        words = re.findall(r'[\u4e00-\u9fa5]+|[a-zA-Z]+', text)
        
        # 过滤出领域词汇和长度大于1的词
        candidate_keywords = []
        for word in words:
            if word in domain_keywords or len(word) > 1:
                candidate_keywords.append(word)
        
        # 如果有足够的候选关键词，直接返回
        if candidate_keywords:
            # 计算词频
            word_freq = {}
            for word in candidate_keywords:
                word_freq[word] = word_freq.get(word, 0) + 1
            
            # 排序并返回
            sorted_keywords = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
            keywords = [word for word, freq in sorted_keywords[:top_k]]
            return keywords
        
        # 如果基于规则的提取失败，尝试使用BERT
        if self.tokenizer and self.model:
            try:
                inputs = self.tokenizer(
                    text,
                    max_length=128,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt"
                ).to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    hidden_states = outputs.last_hidden_state
                
                # 计算token的重要性分数
                token_importance = hidden_states.squeeze(0)  # 去掉batch维度
                token_importance = torch.norm(token_importance, dim=1)
                
                # 获取token及其分数
                tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
                token_scores = []
                current_token = ""
                current_score = 0.0
                
                for token, score in zip(tokens, token_importance):
                    if token not in ["[CLS]", "[SEP]", "[PAD]"]:
                        # 处理分词结果，合并子词
                        if token.startswith("##"):
                            current_token += token[2:]
                            current_score += score.item()
                        else:
                            if current_token:
                                token_scores.append((current_token, current_score))
                            current_token = token
                            current_score = score.item()
                
                # 添加最后一个token
                if current_token:
                    token_scores.append((current_token, current_score))
                
                # 优化得分计算：为领域词汇增加权重
                optimized_scores = []
                for token, score in token_scores:
                    # 为领域词汇增加权重
                    if token in domain_keywords:
                        score *= 2.0
                    # 为长词增加权重
                    if len(token) > 2:
                        score *= (1.0 + len(token) * 0.1)
                    optimized_scores.append((token, score))
                
                # 排序并返回top_k关键词
                optimized_scores.sort(key=lambda x: x[1], reverse=True)
                keywords = [token for token, _ in optimized_scores[:top_k]]
                
                # 过滤掉无意义的单字
                keywords = [kw for kw in keywords if len(kw) > 1 or kw in domain_keywords]
                
                return keywords
            except Exception as e:
                print(f"BERT关键词提取失败: {e}")
        
        # 最终回退方案
        return [word for word in words if len(word) > 1][:top_k]


class QueryUnderstandingEnhancer:
    """查询理解增强器
    
    结合意图分类和关键词提取，增强查询理解能力
    """
    
    def __init__(self):
        """初始化查询理解增强器"""
        self.intent_classifier = IntentClassifier()
        self.keyword_extractor = KeywordExtractor()
    
    def enhance_query(self, query: str) -> Dict[str, Any]:
        """增强查询理解
        
        Args:
            query: 用户查询
            
        Returns:
            增强后的查询信息，包含意图类型、置信度、关键词等
        """
        # 分类意图
        intent_type, confidence = self.intent_classifier.classify_intent(query)
        
        # 提取关键词
        keywords = self.keyword_extractor.extract_keywords(query)
        
        return {
            "original_query": query,
            "intent_type": intent_type,
            "confidence": confidence,
            "keywords": keywords
        }
    
    def batch_enhance_query(self, queries: List[str]) -> List[Dict[str, Any]]:
        """批量增强查询理解
        
        Args:
            queries: 查询列表
            
        Returns:
            增强后的查询信息列表
        """
        results = []
        for query in queries:
            enhanced_query = self.enhance_query(query)
            results.append(enhanced_query)
        return results


def get_intent_classifier() -> IntentClassifier:
    """获取意图分类器实例
    
    Returns:
        意图分类器实例
    """
    return IntentClassifier()

def get_keyword_extractor() -> KeywordExtractor:
    """获取关键词提取器实例
    
    Returns:
        关键词提取器实例
    """
    return KeywordExtractor()

def get_query_understanding_enhancer() -> QueryUnderstandingEnhancer:
    """获取查询理解增强器实例
    
    Returns:
        查询理解增强器实例
    """
    return QueryUnderstandingEnhancer()
