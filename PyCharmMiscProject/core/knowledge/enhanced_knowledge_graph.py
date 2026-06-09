"""
增强知识图谱模块

扩展知识图谱的实体和关系覆盖范围，改进实体识别和关系推理算法，
增加与向量检索的协同机制。
"""

import os
import re
import json
import numpy as np
from typing import List, Dict, Set, Tuple, Optional, Any
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


class EnhancedKnowledgeGraph:
    """增强知识图谱
    
    特性：
    1. 扩展的实体和关系覆盖
    2. 改进的实体识别（规则+语义）
    3. 多跳关系推理
    4. 与向量检索的协同
    
    Attributes:
        entities: 实体字典
        relations: 关系字典
        entity_embeddings: 实体嵌入向量
        relation_patterns: 关系模式
    """
    
    def __init__(self, kg_path: Optional[str] = None, 
                 embedding_model=None,
                 auto_expand: bool = True,
                 use_sentence_transformer: bool = True):
        """初始化增强知识图谱
        
        Args:
            kg_path: 知识图谱文件路径
            embedding_model: 嵌入模型（可以是任何支持encode方法的模型）
            auto_expand: 是否自动扩展实体
            use_sentence_transformer: 是否使用SentenceTransformer作为默认模型
        """
        self.kg_path = kg_path
        self.auto_expand = auto_expand
        self.use_sentence_transformer = use_sentence_transformer
        
        # 设置嵌入模型
        if embedding_model is not None:
            self.embedding_model = embedding_model
        elif use_sentence_transformer:
            # 尝试加载SentenceTransformer模型
            try:
                from core.utils.embedding_model_manager import get_embedding_model
                self.embedding_model = get_embedding_model('BAAI/bge-large-zh')
                logger.info("成功加载SentenceTransformer模型: BAAI/bge-large-zh")
            except Exception as e:
                logger.warning(f"加载SentenceTransformer模型失败: {e}")
                self.embedding_model = None
        else:
            self.embedding_model = None
        
        # 加载或构建知识图谱
        self.entities = {}
        self.relations = defaultdict(list)
        self.entity_embeddings = {}
        self.entity_aliases = defaultdict(set)
        
        # 实体识别模式
        self.entity_patterns = {}
        self.relation_patterns = {}
        
        # 初始化
        self._initialize_kg()
        
        logger.info(f"增强知识图谱初始化完成，包含 {len(self.entities)} 个实体")
    
    def _initialize_kg(self):
        """初始化知识图谱"""
        if self.kg_path and os.path.exists(self.kg_path):
            self._load_from_file(self.kg_path)
        else:
            self._build_comprehensive_kg()
        
        # 构建实体识别模式
        self._build_entity_patterns()
        self._build_relation_patterns()
        
        # 预计算实体嵌入
        if self.embedding_model:
            self._precompute_embeddings()
    
    def _build_comprehensive_kg(self):
        """构建全面的知识图谱"""
        # 扩展的实体定义
        self.entities = {
            # 核心概念
            'database': {
                'name': 'Database',
                'aliases': ['数据库', 'DBMS', '数据管理系统', 'Database System'],
                'category': 'core_concept',
                'definition': 'A structured collection of data stored electronically in a computer system.',
                'attributes': {'type': 'system', 'importance': 'high'}
            },
            'relational_database': {
                'name': 'Relational Database',
                'aliases': ['关系数据库', '关系型数据库', 'RDBMS'],
                'category': 'core_concept',
                'definition': 'A database based on the relational model of data.',
                'attributes': {'type': 'database_type', 'model': 'relational'}
            },
            'sql': {
                'name': 'SQL',
                'aliases': ['Structured Query Language', '结构化查询语言', 'SQL语言'],
                'category': 'language',
                'definition': 'A domain-specific language used for managing relational databases.',
                'attributes': {'type': 'query_language', 'standard': 'ANSI'}
            },
            
            # SQL操作
            'select': {
                'name': 'SELECT',
                'aliases': ['查询', '选择', 'SELECT语句', '查询语句'],
                'category': 'sql_operation',
                'definition': 'Retrieves data from one or more tables.',
                'attributes': {'type': 'DQL', 'complexity': 'basic'}
            },
            'insert': {
                'name': 'INSERT',
                'aliases': ['插入', '添加', 'INSERT语句'],
                'category': 'sql_operation',
                'definition': 'Adds new rows to a table.',
                'attributes': {'type': 'DML', 'complexity': 'basic'}
            },
            'update': {
                'name': 'UPDATE',
                'aliases': ['更新', '修改', 'UPDATE语句'],
                'category': 'sql_operation',
                'definition': 'Modifies existing data in a table.',
                'attributes': {'type': 'DML', 'complexity': 'basic'}
            },
            'delete': {
                'name': 'DELETE',
                'aliases': ['删除', '移除', 'DELETE语句'],
                'category': 'sql_operation',
                'definition': 'Removes rows from a table.',
                'attributes': {'type': 'DML', 'complexity': 'basic'}
            },
            'join': {
                'name': 'JOIN',
                'aliases': ['连接', '联接', '表连接', 'JOIN操作'],
                'category': 'sql_operation',
                'definition': 'Combines rows from two or more tables based on a related column.',
                'attributes': {'type': 'DQL', 'complexity': 'advanced'}
            },
            'group_by': {
                'name': 'GROUP BY',
                'aliases': ['分组', '分组统计', 'GROUP BY子句'],
                'category': 'sql_operation',
                'definition': 'Groups rows that have the same values into summary rows.',
                'attributes': {'type': 'DQL', 'complexity': 'intermediate'}
            },
            'order_by': {
                'name': 'ORDER BY',
                'aliases': ['排序', 'ORDER BY子句'],
                'category': 'sql_operation',
                'definition': 'Sorts the result set in ascending or descending order.',
                'attributes': {'type': 'DQL', 'complexity': 'basic'}
            },
            'subquery': {
                'name': 'Subquery',
                'aliases': ['子查询', '嵌套查询', '内部查询'],
                'category': 'sql_operation',
                'definition': 'A query nested inside another query.',
                'attributes': {'type': 'DQL', 'complexity': 'advanced'}
            },
            
            # 完整性约束
            'primary_key': {
                'name': 'Primary Key',
                'aliases': ['主键', '主关键字', '主码'],
                'category': 'constraint',
                'definition': 'A column or set of columns that uniquely identifies each row in a table.',
                'attributes': {'type': 'integrity_constraint', 'uniqueness': 'unique'}
            },
            'foreign_key': {
                'name': 'Foreign Key',
                'aliases': ['外键', '外关键字', '外码'],
                'category': 'constraint',
                'definition': 'A column or set of columns that establishes a link between data in two tables.',
                'attributes': {'type': 'integrity_constraint', 'referential': True}
            },
            'unique_constraint': {
                'name': 'UNIQUE Constraint',
                'aliases': ['唯一约束', '唯一性约束'],
                'category': 'constraint',
                'definition': 'Ensures all values in a column are different.',
                'attributes': {'type': 'integrity_constraint', 'uniqueness': 'unique'}
            },
            'not_null': {
                'name': 'NOT NULL',
                'aliases': ['非空约束', 'NOT NULL约束'],
                'category': 'constraint',
                'definition': 'Ensures a column cannot have NULL value.',
                'attributes': {'type': 'integrity_constraint', 'nullability': 'not_null'}
            },
            
            # 规范化
            'normalization': {
                'name': 'Normalization',
                'aliases': ['规范化', '范式', 'Database Normalization'],
                'category': 'design_concept',
                'definition': 'The process of organizing data to minimize redundancy.',
                'attributes': {'type': 'design_process', 'goal': 'reduce_redundancy'}
            },
            '1nf': {
                'name': 'First Normal Form',
                'aliases': ['第一范式', '1NF', '第一正规形式'],
                'category': 'normal_form',
                'definition': 'Each table cell should contain a single value, and each record needs to be unique.',
                'attributes': {'level': 1, 'requirement': 'atomic_values'}
            },
            '2nf': {
                'name': 'Second Normal Form',
                'aliases': ['第二范式', '2NF', '第二正规形式'],
                'category': 'normal_form',
                'definition': 'Must be in 1NF and have no partial dependency.',
                'attributes': {'level': 2, 'requirement': 'no_partial_dependency'}
            },
            '3nf': {
                'name': 'Third Normal Form',
                'aliases': ['第三范式', '3NF', '第三正规形式'],
                'category': 'normal_form',
                'definition': 'Must be in 2NF and have no transitive dependency.',
                'attributes': {'level': 3, 'requirement': 'no_transitive_dependency'}
            },
            'bcnf': {
                'name': 'BCNF',
                'aliases': ['BC范式', 'Boyce-Codd Normal Form', 'BC正规形式'],
                'category': 'normal_form',
                'definition': 'A stronger version of 3NF where every determinant is a candidate key.',
                'attributes': {'level': 3.5, 'requirement': 'determinant_is_key'}
            },
            
            # 事务
            'transaction': {
                'name': 'Transaction',
                'aliases': ['事务', '数据库事务'],
                'category': 'core_concept',
                'definition': 'A sequence of operations performed as a single logical unit of work.',
                'attributes': {'type': 'processing_unit', 'atomicity': True}
            },
            'acid': {
                'name': 'ACID',
                'aliases': ['ACID特性', 'ACID属性'],
                'category': 'property',
                'definition': 'A set of properties guaranteeing reliable processing of database transactions.',
                'attributes': {'type': 'transaction_property', 'components': ['A', 'C', 'I', 'D']}
            },
            'atomicity': {
                'name': 'Atomicity',
                'aliases': ['原子性'],
                'category': 'acid_property',
                'definition': 'All operations in a transaction complete successfully or none do.',
                'attributes': {'type': 'acid_component', 'letter': 'A'}
            },
            'consistency': {
                'name': 'Consistency',
                'aliases': ['一致性'],
                'category': 'acid_property',
                'definition': 'A transaction brings the database from one valid state to another.',
                'attributes': {'type': 'acid_component', 'letter': 'C'}
            },
            'isolation': {
                'name': 'Isolation',
                'aliases': ['隔离性'],
                'category': 'acid_property',
                'definition': 'Concurrent transactions do not interfere with each other.',
                'attributes': {'type': 'acid_component', 'letter': 'I'}
            },
            'durability': {
                'name': 'Durability',
                'aliases': ['持久性'],
                'category': 'acid_property',
                'definition': 'Completed transactions persist even in case of system failure.',
                'attributes': {'type': 'acid_component', 'letter': 'D'}
            },
            
            # 索引
            'index': {
                'name': 'Index',
                'aliases': ['索引', '数据库索引'],
                'category': 'structure',
                'definition': 'A data structure that improves the speed of data retrieval.',
                'attributes': {'type': 'access_structure', 'purpose': 'performance'}
            },
            'b_tree_index': {
                'name': 'B-Tree Index',
                'aliases': ['B树索引', 'B-Tree', 'B树'],
                'category': 'index_type',
                'definition': 'A self-balancing tree data structure maintaining sorted data.',
                'attributes': {'type': 'index_structure', 'balanced': True}
            },
            'hash_index': {
                'name': 'Hash Index',
                'aliases': ['哈希索引', '散列索引'],
                'category': 'index_type',
                'definition': 'Uses a hash function to compute the location of data.',
                'attributes': {'type': 'index_structure', 'exact_match': True}
            },
            
            # 并发控制
            'concurrency_control': {
                'name': 'Concurrency Control',
                'aliases': ['并发控制', '并发管理'],
                'category': 'mechanism',
                'definition': 'Management of simultaneous operations without conflicting with each other.',
                'attributes': {'type': 'control_mechanism', 'scope': 'transaction'}
            },
            'lock': {
                'name': 'Lock',
                'aliases': ['锁', '锁定机制'],
                'category': 'mechanism',
                'definition': 'A mechanism to control access to data items in a concurrent environment.',
                'attributes': {'type': 'synchronization', 'granularity': 'variable'}
            },
            'deadlock': {
                'name': 'Deadlock',
                'aliases': ['死锁'],
                'category': 'problem',
                'definition': 'A situation where two or more transactions wait indefinitely for each other.',
                'attributes': {'type': 'concurrency_problem', 'severity': 'high'}
            },
            
            # 恢复
            'recovery': {
                'name': 'Recovery',
                'aliases': ['恢复', '数据库恢复'],
                'category': 'mechanism',
                'definition': 'The process of restoring the database to a consistent state after a failure.',
                'attributes': {'type': 'fault_tolerance', 'trigger': 'failure'}
            },
            'backup': {
                'name': 'Backup',
                'aliases': ['备份', '数据备份'],
                'category': 'operation',
                'definition': 'A copy of data that can be used to restore the original.',
                'attributes': {'type': 'preventive_measure', 'frequency': 'periodic'}
            },
            'log': {
                'name': 'Log',
                'aliases': ['日志', '事务日志'],
                'category': 'structure',
                'definition': 'A record of all changes made to the database.',
                'attributes': {'type': 'audit_trail', 'usage': 'recovery'}
            }
        }
        
        # 构建关系
        self.relations = defaultdict(list)
        
        # 层次关系
        self.relations['database'].extend([
            {'target': 'relational_database', 'type': 'has_subtype', 'weight': 1.0},
            {'target': 'sql', 'type': 'uses_language', 'weight': 0.9}
        ])
        
        self.relations['relational_database'].extend([
            {'target': 'sql', 'type': 'uses', 'weight': 1.0},
            {'target': 'normalization', 'type': 'applies', 'weight': 0.8},
            {'target': 'transaction', 'type': 'supports', 'weight': 0.9}
        ])
        
        self.relations['sql'].extend([
            {'target': 'select', 'type': 'includes', 'weight': 1.0},
            {'target': 'insert', 'type': 'includes', 'weight': 1.0},
            {'target': 'update', 'type': 'includes', 'weight': 1.0},
            {'target': 'delete', 'type': 'includes', 'weight': 1.0},
            {'target': 'join', 'type': 'includes', 'weight': 0.9},
            {'target': 'subquery', 'type': 'supports', 'weight': 0.8}
        ])
        
        self.relations['transaction'].extend([
            {'target': 'acid', 'type': 'has_property', 'weight': 1.0},
            {'target': 'concurrency_control', 'type': 'requires', 'weight': 0.9},
            {'target': 'recovery', 'type': 'requires', 'weight': 0.8}
        ])
        
        self.relations['acid'].extend([
            {'target': 'atomicity', 'type': 'consists_of', 'weight': 1.0},
            {'target': 'consistency', 'type': 'consists_of', 'weight': 1.0},
            {'target': 'isolation', 'type': 'consists_of', 'weight': 1.0},
            {'target': 'durability', 'type': 'consists_of', 'weight': 1.0}
        ])
        
        self.relations['normalization'].extend([
            {'target': '1nf', 'type': 'includes', 'weight': 1.0},
            {'target': '2nf', 'type': 'includes', 'weight': 0.9},
            {'target': '3nf', 'type': 'includes', 'weight': 0.9},
            {'target': 'bcnf', 'type': 'includes', 'weight': 0.8}
        ])
        
        self.relations['index'].extend([
            {'target': 'b_tree_index', 'type': 'has_type', 'weight': 0.9},
            {'target': 'hash_index', 'type': 'has_type', 'weight': 0.7}
        ])
        
        self.relations['concurrency_control'].extend([
            {'target': 'lock', 'type': 'uses', 'weight': 0.9},
            {'target': 'deadlock', 'type': 'prevents', 'weight': 0.8}
        ])
        
        self.relations['recovery'].extend([
            {'target': 'backup', 'type': 'uses', 'weight': 0.9},
            {'target': 'log', 'type': 'uses', 'weight': 1.0}
        ])
        
        # 构建别名映射
        for entity_id, entity_data in self.entities.items():
            aliases = entity_data.get('aliases', [])
            self.entity_aliases[entity_id].update(aliases)
            # 也添加实体名称作为别名
            self.entity_aliases[entity_id].add(entity_data['name'].lower())
    
    def _build_entity_patterns(self):
        """构建实体识别模式
        
        注意：中文没有单词边界，所以不使用\\b边界匹配
        """
        self.entity_patterns = {}
        
        for entity_id, entity_data in self.entities.items():
            patterns = []
            
            name = entity_data['name']
            aliases = entity_data.get('aliases', [])
            
            for term in [name] + aliases:
                if self._is_chinese(term):
                    patterns.append(re.escape(term))
                else:
                    patterns.append(r'\b' + re.escape(term) + r'\b')
            
            self.entity_patterns[entity_id] = patterns
    
    def _is_chinese(self, text: str) -> bool:
        """检查文本是否包含中文字符"""
        for char in text:
            if '\u4e00' <= char <= '\u9fff':
                return True
        return False
    
    def _build_relation_patterns(self):
        """构建关系模式"""
        self.relation_patterns = {
            'is_a': [r'\b(is a|是一种|是|are)\b'],
            'has_part': [r'\b(has|have|包含|包括|consists of)\b'],
            'uses': [r'\b(uses|use|使用|采用|utilizes)\b'],
            'requires': [r'\b(requires|require|需要|依赖|depends on)\b'],
            'produces': [r'\b(produces|produce|生成|产生|creates)\b'],
            'prevents': [r'\b(prevents|prevent|防止|预防|avoids)\b'],
            'causes': [r'\b(causes|cause|导致|引起|results in)\b']
        }
    
    def _precompute_embeddings(self):
        """预计算实体嵌入向量"""
        if not self.embedding_model:
            return
        
        try:
            for entity_id, entity_data in self.entities.items():
                text = f"{entity_data['name']}: {entity_data.get('definition', '')}"
                embedding = self._get_embedding(text)
                if embedding is not None:
                    self.entity_embeddings[entity_id] = embedding
            
            logger.info(f"预计算了 {len(self.entity_embeddings)} 个实体嵌入")
        except Exception as e:
            logger.warning(f"实体嵌入预计算失败: {e}")
    
    def _get_embedding(self, text: str) -> Optional[np.ndarray]:
        """获取文本的嵌入向量
        
        兼容多种嵌入模型接口：
        - SentenceTransformer: model.encode([text])[0]
        - ChromaDB EmbeddingFunction: model([text])[0] 或 model(text)
        """
        if not self.embedding_model:
            return None
        
        try:
            if hasattr(self.embedding_model, 'encode'):
                return self.embedding_model.encode([text])[0]
            elif callable(self.embedding_model):
                result = self.embedding_model([text])
                if isinstance(result, list) and len(result) > 0:
                    return np.array(result[0])
                return np.array(result)
            else:
                logger.warning(f"不支持的嵌入模型类型: {type(self.embedding_model)}")
                return None
        except Exception as e:
            logger.warning(f"获取嵌入向量失败: {e}")
            return None
    
    def identify_entities(self, text: str, use_semantic: bool = True) -> List[Dict]:
        """识别文本中的实体
        
        Args:
            text: 输入文本
            use_semantic: 是否使用语义匹配
            
        Returns:
            识别出的实体列表
        """
        identified = []
        text_lower = text.lower()
        
        # 1. 基于规则的匹配
        for entity_id, patterns in self.entity_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text_lower, re.IGNORECASE):
                    entity_data = self.entities[entity_id].copy()
                    entity_data['id'] = entity_id
                    entity_data['match_type'] = 'rule'
                    identified.append(entity_data)
                    break
        
        # 2. 语义匹配（如果启用且有嵌入模型）
        if use_semantic and self.embedding_model and self.entity_embeddings:
            text_embedding = self._get_embedding(text)
            if text_embedding is not None:
                for entity_id, entity_embedding in self.entity_embeddings.items():
                    similarity = self._cosine_similarity(text_embedding, entity_embedding)
                    
                    if similarity > 0.7 and not any(e['id'] == entity_id for e in identified):
                        entity_data = self.entities[entity_id].copy()
                        entity_data['id'] = entity_id
                        entity_data['match_type'] = 'semantic'
                        entity_data['similarity'] = similarity
                        identified.append(entity_data)
        
        # 按相似度排序
        identified.sort(key=lambda x: x.get('similarity', 1.0), reverse=True)
        
        return identified
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算余弦相似度"""
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(np.dot(vec1, vec2) / (norm1 * norm2))
    
    def get_related_entities(self, entity_id: str, 
                            relation_type: Optional[str] = None,
                            depth: int = 1) -> List[Dict]:
        """获取相关实体
        
        Args:
            entity_id: 实体ID
            relation_type: 关系类型过滤
            depth: 搜索深度
            
        Returns:
            相关实体列表
        """
        if entity_id not in self.entities:
            return []
        
        related = []
        visited = {entity_id}
        queue = [(entity_id, 0)]
        
        while queue:
            current_id, current_depth = queue.pop(0)
            
            if current_depth >= depth:
                continue
            
            # 获取关系
            relations = self.relations.get(current_id, [])
            
            for rel in relations:
                target_id = rel['target']
                
                if target_id in visited:
                    continue
                
                if relation_type and rel['type'] != relation_type:
                    continue
                
                if target_id in self.entities:
                    entity_data = self.entities[target_id].copy()
                    entity_data['id'] = target_id
                    entity_data['relation'] = rel['type']
                    entity_data['relation_weight'] = rel['weight']
                    entity_data['depth'] = current_depth + 1
                    related.append(entity_data)
                    
                    visited.add(target_id)
                    queue.append((target_id, current_depth + 1))
        
        # 按关系权重排序
        related.sort(key=lambda x: x.get('relation_weight', 0), reverse=True)
        
        return related
    
    def reason_relationship(self, entity1_id: str, entity2_id: str) -> Optional[Dict]:
        """推理两个实体之间的关系
        
        Args:
            entity1_id: 第一个实体ID
            entity2_id: 第二个实体ID
            
        Returns:
            关系信息或None
        """
        # 直接关系
        relations1 = self.relations.get(entity1_id, [])
        for rel in relations1:
            if rel['target'] == entity2_id:
                return {
                    'source': entity1_id,
                    'target': entity2_id,
                    'type': rel['type'],
                    'weight': rel['weight'],
                    'path': [entity1_id, entity2_id]
                }
        
        # 反向关系
        relations2 = self.relations.get(entity2_id, [])
        for rel in relations2:
            if rel['target'] == entity1_id:
                return {
                    'source': entity1_id,
                    'target': entity2_id,
                    'type': f"reverse_{rel['type']}",
                    'weight': rel['weight'],
                    'path': [entity1_id, entity2_id]
                }
        
        # 多跳关系（最多3跳）
        path = self._find_path(entity1_id, entity2_id, max_depth=3)
        if path:
            return {
                'source': entity1_id,
                'target': entity2_id,
                'type': 'indirect',
                'weight': 0.5 ** (len(path) - 1),  # 权重随路径长度衰减
                'path': path
            }
        
        return None
    
    def _find_path(self, start: str, end: str, max_depth: int = 3) -> Optional[List[str]]:
        """查找两个实体之间的路径
        
        Args:
            start: 起始实体
            end: 目标实体
            max_depth: 最大深度
            
        Returns:
            路径列表或None
        """
        if start == end:
            return [start]
        
        visited = {start}
        queue = [(start, [start])]
        
        while queue:
            current, path = queue.pop(0)
            
            if len(path) > max_depth:
                continue
            
            relations = self.relations.get(current, [])
            
            for rel in relations:
                target = rel['target']
                
                if target == end:
                    return path + [target]
                
                if target not in visited and target in self.entities:
                    visited.add(target)
                    queue.append((target, path + [target]))
        
        return None
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """基于知识图谱的搜索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            
        Returns:
            搜索结果列表
        """
        # 识别查询中的实体
        entities = self.identify_entities(query)
        
        if not entities:
            return []
        
        results = []
        
        # 为每个识别的实体生成结果
        for entity in entities:
            entity_id = entity['id']
            
            # 添加实体本身
            result = {
                'content': entity.get('definition', ''),
                'metadata': {
                    'entity_id': entity_id,
                    'entity_name': entity['name'],
                    'category': entity.get('category', 'unknown'),
                    'aliases': list(entity.get('aliases', [])),
                    'match_type': entity.get('match_type', 'unknown')
                },
                'score': entity.get('similarity', 1.0),
                'source': 'knowledge_graph',
                'type': 'entity'
            }
            results.append(result)
            
            # 获取相关实体
            related = self.get_related_entities(entity_id, depth=2)
            
            for rel_entity in related[:3]:  # 限制每个实体的相关实体数量
                rel_result = {
                    'content': f"{entity['name']} {rel_entity['relation']} {rel_entity['name']}: "
                              f"{rel_entity.get('definition', '')}",
                    'metadata': {
                        'entity_id': rel_entity['id'],
                        'entity_name': rel_entity['name'],
                        'relation': rel_entity['relation'],
                        'source_entity': entity_id,
                        'category': rel_entity.get('category', 'unknown')
                    },
                    'score': rel_entity.get('relation_weight', 0.5) * 0.8,  # 相关实体分数稍低
                    'source': 'knowledge_graph',
                    'type': 'relationship'
                }
                results.append(rel_result)
        
        # 去重并排序
        seen_entities = set()
        unique_results = []
        
        for result in results:
            entity_id = result['metadata'].get('entity_id')
            if entity_id not in seen_entities:
                seen_entities.add(entity_id)
                unique_results.append(result)
        
        unique_results.sort(key=lambda x: x['score'], reverse=True)
        
        return unique_results[:top_k]
    
    def expand_query(self, query: str, expansion_type: str = 'entities') -> str:
        """扩展查询
        
        Args:
            query: 原始查询
            expansion_type: 扩展类型 ('entities', 'synonyms', 'related')
            
        Returns:
            扩展后的查询
        """
        entities = self.identify_entities(query)
        
        if not entities:
            return query
        
        expansion_terms = []
        
        for entity in entities:
            if expansion_type == 'entities':
                # 添加实体别名
                aliases = entity.get('aliases', [])
                expansion_terms.extend(aliases[:2])  # 限制别名数量
                
            elif expansion_type == 'synonyms':
                # 添加同义词（简化实现）
                expansion_terms.append(entity['name'])
                
            elif expansion_type == 'related':
                # 添加相关实体
                related = self.get_related_entities(entity['id'], depth=1)
                for rel in related[:2]:
                    expansion_terms.append(rel['name'])
        
        if expansion_terms:
            expanded_query = f"{query} {' '.join(expansion_terms)}"
            return expanded_query
        
        return query
    
    def save_to_file(self, filepath: str):
        """保存知识图谱到文件
        
        Args:
            filepath: 文件路径
        """
        kg_data = {
            'entities': self.entities,
            'relations': dict(self.relations),
            'version': '2.0'
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(kg_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"知识图谱已保存到: {filepath}")
    
    def _load_from_file(self, filepath: str):
        """从文件加载知识图谱
        
        Args:
            filepath: 文件路径
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            kg_data = json.load(f)
        
        self.entities = kg_data.get('entities', {})
        self.relations = defaultdict(list, kg_data.get('relations', {}))
        
        logger.info(f"从文件加载了 {len(self.entities)} 个实体")


# 便捷函数
def create_enhanced_kg(embedding_model=None, kg_path: Optional[str] = None) -> EnhancedKnowledgeGraph:
    """创建增强知识图谱的便捷函数
    
    Args:
        embedding_model: 嵌入模型
        kg_path: 知识图谱文件路径
        
    Returns:
        增强知识图谱实例
    """
    return EnhancedKnowledgeGraph(embedding_model=embedding_model, kg_path=kg_path)


if __name__ == "__main__":
    # 测试代码
    print("=" * 80)
    print("增强知识图谱测试")
    print("=" * 80)
    
    # 创建知识图谱
    kg = EnhancedKnowledgeGraph()
    
    print(f"\n知识图谱包含 {len(kg.entities)} 个实体")
    print(f"包含 {len(kg.relations)} 个关系")
    
    # 测试实体识别
    print("\n1. 实体识别测试")
    print("-" * 80)
    
    test_queries = [
        "什么是数据库事务的ACID特性？",
        "SQL中的JOIN操作怎么使用？",
        "数据库规范化有哪些范式？",
        "如何优化数据库查询性能？"
    ]
    
    for query in test_queries:
        entities = kg.identify_entities(query, use_semantic=False)
        print(f"\n查询: {query}")
        print(f"识别实体: {[e['name'] for e in entities]}")
    
    # 测试关系推理
    print("\n2. 关系推理测试")
    print("-" * 80)
    
    relationship = kg.reason_relationship('transaction', 'acid')
    if relationship:
        print(f"事务和ACID的关系: {relationship['type']} (权重: {relationship['weight']})")
    
    relationship = kg.reason_relationship('sql', 'join')
    if relationship:
        print(f"SQL和JOIN的关系: {relationship['type']} (权重: {relationship['weight']})")
    
    # 测试查询扩展
    print("\n3. 查询扩展测试")
    print("-" * 80)
    
    query = "数据库事务"
    expanded = kg.expand_query(query, expansion_type='entities')
    print(f"原始查询: {query}")
    print(f"扩展后: {expanded}")
    
    # 测试搜索
    print("\n4. 知识图谱搜索测试")
    print("-" * 80)
    
    results = kg.search("SQL JOIN操作", top_k=3)
    print(f"搜索 'SQL JOIN操作':")
    for i, result in enumerate(results, 1):
        print(f"  {i}. {result['metadata']['entity_name']} "
              f"(分数: {result['score']:.3f}, 类型: {result['type']})")
    
    print("\n" + "=" * 80)
    print("测试完成")
    print("=" * 80)
