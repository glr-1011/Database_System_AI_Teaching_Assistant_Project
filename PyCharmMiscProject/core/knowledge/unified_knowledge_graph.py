"""
统一知识图谱模块

整合了两个知识图谱实现的优势：
1. KnowledgeGraphAssistant - 基于实体识别和关系推理
2. KnowledgeGraphEnhancer - 基于networkx图结构

提供统一的知识图谱接口，增强实体识别能力。
"""

import os
import sys
import json
import re
from typing import List, Dict, Optional, Any, Set
from collections import defaultdict

try:
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, project_root)
except:
    pass


class UnifiedKnowledgeGraph:
    """统一知识图谱
    
    整合了多种知识图谱实现的优势：
    1. 基于实体识别的检索
    2. 基于图结构的关系推理
    3. 增强的实体识别能力
    4. 多语言支持（中英文）
    
    Attributes:
        knowledge_graph: 知识图谱数据
        entity_patterns: 实体识别模式
        graph: NetworkX图结构（可选）
    """
    
    def __init__(self, kg_path: Optional[str] = None, use_networkx: bool = True):
        """初始化统一知识图谱
        
        Args:
            kg_path: 知识图谱文件路径（可选）
            use_networkx: 是否使用NetworkX图结构
        """
        self.kg_path = kg_path
        self.use_networkx = use_networkx
        self.knowledge_graph = self._load_knowledge_graph(kg_path) if kg_path else self._build_default_kg()
        self.graph = self._build_networkx_graph() if use_networkx else None
        
        # 增强的实体识别模式
        self.entity_patterns = self._build_enhanced_entity_patterns()
        
        # 实体别名映射
        self.entity_aliases = self._build_entity_aliases()
    
    def _build_enhanced_entity_patterns(self) -> Dict[str, str]:
        """构建增强的实体识别模式
        
        Returns:
            实体识别模式字典
        """
        patterns = {
            # 基础概念
            'database': r'\b(database|databases|数据库|数据管理系统|dbms)\b',
            'data_model': r'\b(data model|数据模型|数据模型)\b',
            'relational_model': r'\b(relational model|关系模型)\b',
            'er_model': r'\b(er model|er模型|实体关系模型)\b',
            
            # SQL相关
            'sql': r'\b(sql|structured query language|结构化查询语言)\b',
            'select': r'\b(select|选择|查询)\b',
            'insert': r'\b(insert|插入)\b',
            'update': r'\b(update|更新)\b',
            'delete': r'\b(delete|删除)\b',
            'create': r'\b(create|创建)\b',
            'alter': r'\b(alter|修改|改变)\b',
            'drop': r'\b(drop|丢弃|删除)\b',
            'join': r'\b(join|连接|联接)\b',
            'where': r'\b(where|条件|筛选)\b',
            'group_by': r'\b(group by|分组)\b',
            'order_by': r'\b(order by|排序)\b',
            'having': r'\b(having|分组筛选)\b',
            
            # 完整性
            'integrity': r'\b(integrity|完整性|一致性)\b',
            'primary_key': r'\b(primary key|主键|主关键字)\b',
            'foreign_key': r'\b(foreign key|外键|外关键字)\b',
            'unique': r'\b(unique|唯一)\b',
            'not_null': r'\b(not null|非空)\b',
            'check': r'\b(check|检查)\b',
            'constraint': r'\b(constraint|约束|限制)\b',
            'entity_integrity': r'\b(entity integrity|实体完整性)\b',
            'referential_integrity': r'\b(referential integrity|参照完整性)\b',
            'user_defined_integrity': r'\b(user defined integrity|用户定义完整性)\b',
            
            # 规范化
            'normalization': r'\b(normalization|范式|规范化|标准形式)\b',
            '1nf': r'\b(1nf|first normal form|第一范式)\b',
            '2nf': r'\b(2nf|second normal form|第二范式)\b',
            '3nf': r'\b(3nf|third normal form|第三范式)\b',
            'bcnf': r'\b(bcnf|boyce-codd normal form|bc范式|boyce-codd范式)\b',
            '4nf': r'\b(4nf|fourth normal form|第四范式)\b',
            '5nf': r'\b(5nf|fifth normal form|第五范式)\b',
            'functional_dependency': r'\b(functional dependency|函数依赖)\b',
            'partial_dependency': r'\b(partial dependency|部分依赖)\b',
            'transitive_dependency': r'\b(transitive dependency|传递依赖)\b',
            
            # 事务
            'transaction': r'\b(transaction|transactions|事务|交易)\b',
            'acid': r'\b(acid)\b',
            'atomicity': r'\b(atomicity|原子性)\b',
            'consistency': r'\b(consistency|一致性)\b',
            'isolation': r'\b(isolation|隔离性)\b',
            'durability': r'\b(durability|持久性)\b',
            
            # 并发
            'concurrency': r'\b(concurrency|并发|并行)\b',
            'lock': r'\b(lock|locks|锁|锁定)\b',
            'deadlock': r'\b(deadlock|deadlocks|死锁)\b',
            'isolation_level': r'\b(isolation level|隔离级别)\b',
            'read_uncommitted': r'\b(read uncommitted|读未提交)\b',
            'read_committed': r'\b(read committed|读已提交)\b',
            'repeatable_read': r'\b(repeatable read|可重复读)\b',
            'serializable': r'\b(serializable|串行化)\b',
            'shared_lock': r'\b(shared lock|共享锁|s锁)\b',
            'exclusive_lock': r'\b(exclusive lock|排他锁|x锁)\b',
            'optimistic_lock': r'\b(optimistic lock|乐观锁)\b',
            'pessimistic_lock': r'\b(pessimistic lock|悲观锁)\b',
            
            # 索引
            'index': r'\b(index|indexes|indices|索引|目录)\b',
            'b_tree': r'\b(b-tree|b tree|b树)\b',
            'b_plus_tree': r'\b(b\+ tree|b\+树|b+树)\b',
            'hash_index': r'\b(hash index|hashing|哈希索引|哈希)\b',
            'clustered_index': r'\b(clustered index|聚簇索引)\b',
            'non_clustered_index': r'\b(non-clustered index|非聚簇索引)\b',
            'full_text_index': r'\b(full-text index|全文索引)\b',
            
            # 优化
            'query_optimization': r'\b(query optimization|查询优化|sql优化)\b',
            'execution_plan': r'\b(execution plan|执行计划)\b',
            'cost_estimation': r'\b(cost estimation|成本估算)\b',
            'performance': r'\b(performance|性能|效率)\b',
            'tuning': r'\b(tuning|调优)\b',
            
            # 高级主题
            'view': r'\b(view|views|视图|虚表)\b',
            'stored_procedure': r'\b(stored procedure|存储过程)\b',
            'trigger': r'\b(trigger|triggers|触发器)\b',
            'cursor': r'\b(cursor|游标)\b',
            'security': r'\b(security|安全)\b',
            'permission': r'\b(permission|permissions|权限)\b',
            'privilege': r'\b(privilege|privileges|特权)\b',
            
            # 备份与恢复
            'backup': r'\b(backup|backups|备份)\b',
            'recovery': r'\b(recovery|recover|恢复)\b',
            'log': r'\b(log|日志)\b',
            'wal': r'\b(wal|write-ahead logging)\b',
            'replication': r'\b(replication|复制)\b',
            'mirror': r'\b(mirror|镜像)\b',
            'raid': r'\b(raid)\b',
            
            # 数据仓库与数据挖掘
            'data_warehouse': r'\b(data warehouse|数据仓库)\b',
            'data_mining': r'\b(data mining|数据挖掘)\b',
            'olap': r'\b(olap|online analytical processing)\b',
            'oltp': r'\b(oltp|online transaction processing)\b',
            
            # 分布式与并行
            'distributed_database': r'\b(distributed database|分布式数据库)\b',
            'parallel_database': r'\b(parallel database|并行数据库)\b',
            
            # 数据压缩与加密
            'compression': r'\b(compression|压缩)\b',
            'encryption': r'\b(encryption|加密)\b'
        }
        
        return patterns
    
    def _build_entity_aliases(self) -> Dict[str, List[str]]:
        """构建实体别名映射
        
        Returns:
            实体别名映射字典
        """
        aliases = {
            'database': ['数据库', 'data management system', 'dbms', 'data base'],
            'sql': ['structured query language', '结构化查询语言', 'query language'],
            'transaction': ['事务', '交易', '数据库事务'],
            'acid': ['acid', '原子性一致性隔离性持久性'],
            'index': ['索引', '目录', '检索索引'],
            'normalization': ['规范化', '标准形式', 'normal form'],
            'constraint': ['约束', '限制', '完整性约束'],
            'integrity': ['完整性', '一致性', 'data integrity'],
            'lock': ['锁', '锁定', 'locking'],
            'deadlock': ['死锁', '死锁检测'],
            'backup': ['备份', '数据备份', 'database backup'],
            'recovery': ['恢复', '数据恢复', 'database recovery'],
            'optimization': ['优化', '调优', 'tuning', 'performance tuning'],
            'performance': ['性能', '效率', '执行效率'],
            'view': ['视图', '虚表', 'virtual table'],
            'stored_procedure': ['存储过程', 'stored procedure'],
            'trigger': ['触发器', 'database trigger'],
            'primary_key': ['主键', '主关键字', 'primary key'],
            'foreign_key': ['外键', '外关键字', 'foreign key'],
            'unique': ['唯一', 'unique constraint'],
            'not_null': ['非空', 'not null constraint'],
            'check': ['检查', 'check constraint'],
            '1nf': ['第一范式', 'first normal form'],
            '2nf': ['第二范式', 'second normal form'],
            '3nf': ['第三范式', 'third normal form'],
            'bcnf': ['bc范式', 'boyce-codd normal form', 'bcnf'],
            'b_tree': ['b树', 'b-tree', 'b tree'],
            'b_plus_tree': ['b+树', 'b+tree', 'b+ tree'],
            'hash_index': ['哈希索引', 'hashing', 'hash index'],
            'clustered_index': ['聚簇索引', 'clustered index'],
            'non_clustered_index': ['非聚簇索引', 'non-clustered index'],
            'full_text_index': ['全文索引', 'full-text index'],
            'query_optimization': ['查询优化', 'sql优化', 'query optimization'],
            'execution_plan': ['执行计划', 'execution plan'],
            'cost_estimation': ['成本估算', 'cost estimation'],
            'isolation_level': ['隔离级别', 'isolation level'],
            'atomicity': ['原子性', 'atomicity'],
            'consistency': ['一致性', 'consistency'],
            'isolation': ['隔离性', 'isolation'],
            'durability': ['持久性', 'durability'],
            'read_uncommitted': ['读未提交', 'read uncommitted'],
            'read_committed': ['读已提交', 'read committed'],
            'repeatable_read': ['可重复读', 'repeatable read'],
            'serializable': ['串行化', 'serializable'],
            'shared_lock': ['共享锁', 's锁', 'shared lock'],
            'exclusive_lock': ['排他锁', 'x锁', 'exclusive lock'],
            'optimistic_lock': ['乐观锁', 'optimistic locking'],
            'pessimistic_lock': ['悲观锁', 'pessimistic locking'],
            'data_warehouse': ['数据仓库', 'data warehouse'],
            'data_mining': ['数据挖掘', 'data mining'],
            'olap': ['olap', 'online analytical processing'],
            'oltp': ['oltp', 'online transaction processing'],
            'distributed_database': ['分布式数据库', 'distributed database'],
            'parallel_database': ['并行数据库', 'parallel database'],
            'compression': ['压缩', 'data compression'],
            'encryption': ['加密', 'data encryption']
        }
        
        return aliases
    
    def _load_knowledge_graph(self, kg_path: str) -> Dict[str, Any]:
        """加载知识图谱（支持两种格式）
        
        Args:
            kg_path: 知识图谱文件路径
            
        Returns:
            知识图谱数据
        """
        if os.path.exists(kg_path):
            try:
                with open(kg_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                if 'entities' in data:
                    return data
                else:
                    return self._convert_legacy_format(data)
            except Exception as e:
                print(f"加载知识图谱失败: {e}")
                return self._build_default_kg()
        else:
            return self._build_default_kg()
    
    def _convert_legacy_format(self, legacy_data: Dict[str, Any]) -> Dict[str, Any]:
        """将旧格式转换为新格式
        
        Args:
            legacy_data: 旧格式数据
            
        Returns:
            新格式数据
        """
        entities = {}
        relations = {}
        hierarchy = {}
        
        for node_id, node_data in legacy_data.items():
            if not isinstance(node_data, dict):
                continue
                
            metadata = node_data.get('metadata', {})
            entity_name = metadata.get('name', node_id)
            entity_category = metadata.get('category', 'unknown')
            
            entities[node_id] = {
                'name': entity_name,
                'content': node_data.get('content', ''),
                'category': entity_category,
                'aliases': [entity_name]
            }
            
            node_relations = node_data.get('relations', [])
            entity_relations = []
            
            for rel in node_relations:
                target_id = rel.get('target', '')
                rel_type = rel.get('type', 'related_to')
                weight = rel.get('weight', 1.0)
                
                target_data = legacy_data.get(target_id, {})
                target_metadata = target_data.get('metadata', {})
                target_name = target_metadata.get('name', target_id)
                
                entity_relations.append({
                    'target': target_id,
                    'target_name': target_name,
                    'type': rel_type,
                    'weight': weight
                })
            
            relations[node_id] = {
                'related_to': [rel['target'] for rel in entity_relations]
            }
        
        return {
            'entities': entities,
            'relations': relations,
            'hierarchy': hierarchy,
            'legacy_mode': True
        }
    
    def _build_default_kg(self) -> Dict[str, Any]:
        """构建默认知识图谱
        
        Returns:
            默认知识图谱数据
        """
        return {
            'entities': {
                'database': {
                    'name': 'Database',
                    'aliases': ['数据库', 'Database System', 'DBMS', '数据管理系统'],
                    'definition': 'A structured collection of data stored electronically.',
                    'category': 'core_concept'
                },
                'sql': {
                    'name': 'SQL',
                    'aliases': ['Structured Query Language', '结构化查询语言'],
                    'definition': 'A domain-specific language used in programming and designed for managing data held in a relational database management system.',
                    'category': 'language'
                },
                'transaction': {
                    'name': 'Transaction',
                    'aliases': ['事务'],
                    'definition': 'A sequence of operations performed as a single logical unit of work.',
                    'category': 'concept'
                },
                'acid': {
                    'name': 'ACID',
                    'aliases': [],
                    'definition': 'A set of properties of database transactions intended to guarantee data validity despite errors, power failures, and other mishaps.',
                    'category': 'property'
                },
                'optimization': {
                    'name': 'Optimization',
                    'aliases': ['优化', '调优', '性能优化'],
                    'definition': 'The process of making something (such as a design, system, or decision) as fully perfect, functional, or effective as possible.',
                    'category': 'process'
                },
                'performance': {
                    'name': 'Performance',
                    'aliases': ['性能', '效率', '执行效率'],
                    'definition': 'The manner in which or the efficiency with which a person or thing functions.',
                    'category': 'property'
                },
                'primary_key': {
                    'name': 'Primary Key',
                    'aliases': ['主键', '主关键字'],
                    'definition': 'A column or group of columns in a relational database table that uniquely identifies each row in the table.',
                    'category': 'constraint'
                },
                'foreign_key': {
                    'name': 'Foreign Key',
                    'aliases': ['外键', '外关键字'],
                    'definition': 'A column or group of columns in a relational database table that provides a link between data in two tables.',
                    'category': 'constraint'
                },
                '1nf': {
                    'name': 'First Normal Form',
                    'aliases': ['第一范式', '1NF'],
                    'definition': 'A database normalization form that requires that each column in a table contains atomic values and that there are no repeating groups.',
                    'category': 'normalization'
                },
                '2nf': {
                    'name': 'Second Normal Form',
                    'aliases': ['第二范式', '2NF'],
                    'definition': 'A database normalization form that requires that all non-primary key attributes are fully functionally dependent on the primary key.',
                    'category': 'normalization'
                },
                '3nf': {
                    'name': 'Third Normal Form',
                    'aliases': ['第三范式', '3NF'],
                    'definition': 'A database normalization form that requires that all non-primary key attributes are not transitively dependent on the primary key.',
                    'category': 'normalization'
                },
                'bcnf': {
                    'name': 'Boyce-Codd Normal Form',
                    'aliases': ['BC范式', 'BCNF'],
                    'definition': 'A database normalization form that requires that every determinant is a candidate key.',
                    'category': 'normalization'
                },
                'index': {
                    'name': 'Index',
                    'aliases': ['索引', '目录'],
                    'definition': 'A data structure that improves the speed of data retrieval operations on a database table at the cost of additional writes and storage space.',
                    'category': 'structure'
                },
                'constraint': {
                    'name': 'Constraint',
                    'aliases': ['约束', '限制'],
                    'definition': 'A rule that restricts the values that can be entered into a table column.',
                    'category': 'rule'
                },
                'normalization': {
                    'name': 'Normalization',
                    'aliases': ['规范化', '范式'],
                    'definition': 'The process of organizing data in a database to reduce redundancy and improve data integrity.',
                    'category': 'process'
                }
            },
            'relations': {
                'database': {
                    'part_of': ['data_management'],
                    'has_component': ['sql', 'transaction', 'schema', 'table', 'index', 'constraint'],
                    'related_to': ['data_warehouse', 'data_mining', 'performance', 'optimization']
                },
                'sql': {
                    'part_of': ['database'],
                    'has_operation': ['SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'ALTER', 'DROP'],
                    'related_to': ['query', 'transaction', 'optimization', 'performance']
                },
                'transaction': {
                    'has_property': ['ACID'],
                    'has_component': ['atomicity', 'consistency', 'isolation', 'durability'],
                    'related_to': ['lock', 'deadlock', 'isolation_level']
                },
                'optimization': {
                    'part_of': ['database', 'sql'],
                    'related_to': ['performance', 'index', 'query', 'execution_plan'],
                    'has_method': ['query_optimization', 'index_optimization', 'schema_optimization']
                },
                'performance': {
                    'part_of': ['database', 'sql'],
                    'related_to': ['optimization', 'index', 'hardware', 'query_design']
                },
                'primary_key': {
                    'part_of': ['constraint'],
                    'related_to': ['entity_integrity', 'table_design']
                },
                'foreign_key': {
                    'part_of': ['constraint'],
                    'related_to': ['referential_integrity', 'table_relationships']
                },
                'constraint': {
                    'part_of': ['database'],
                    'has_type': ['primary_key', 'foreign_key', 'unique', 'not_null', 'check'],
                    'related_to': ['integrity', 'schema']
                },
                'normalization': {
                    'has_component': ['1nf', '2nf', '3nf', 'bcnf'],
                    'related_to': ['functional_dependency', 'database_design']
                },
                'index': {
                    'part_of': ['database'],
                    'has_type': ['B-tree', 'hash', 'full-text', 'clustered', 'non-clustered'],
                    'related_to': ['optimization', 'performance']
                }
            },
            'hierarchy': {
                'database': ['relational_database', 'distributed_database', 'parallel_database'],
                'normalization': ['1nf', '2nf', '3nf', 'bcnf', '4nf', '5nf'],
                'lock': ['shared_lock', 'exclusive_lock', 'optimistic_lock', 'pessimistic_lock'],
                'constraint': ['primary_key', 'foreign_key', 'unique', 'not_null', 'check']
            }
        }
    
    def _build_networkx_graph(self):
        """构建NetworkX图结构
        
        Returns:
            NetworkX图对象
        """
        try:
            import networkx as nx
            graph = nx.Graph()
            
            # 添加所有实体作为节点
            for entity_id in self.knowledge_graph['entities'].keys():
                graph.add_node(entity_id)
            
            # 添加关系边
            if 'relations' in self.knowledge_graph:
                for entity_id, relations in self.knowledge_graph['relations'].items():
                    # 检查relations的类型
                    if isinstance(relations, list):
                        # 新格式：relations是列表
                        for rel in relations:
                            target_id = rel.get('target')
                            rel_type = rel.get('type', 'related_to')
                            if target_id and target_id in self.knowledge_graph['entities']:
                                graph.add_edge(entity_id, target_id, relation=rel_type)
                    elif isinstance(relations, dict):
                        # 旧格式：relations是字典
                        for relation_type, related_entities in relations.items():
                            for related_entity in related_entities:
                                if related_entity in self.knowledge_graph['entities']:
                                    graph.add_edge(entity_id, related_entity, relation=relation_type)
            
            print(f"NetworkX图构建完成，包含 {graph.number_of_nodes()} 个节点和 {graph.number_of_edges()} 条边")
            return graph
            
        except Exception as e:
            print(f"构建NetworkX图失败: {e}")
            return None
    
    def identify_entities(self, query: str) -> List[str]:
        """增强的实体识别
        
        Args:
            query: 查询文本
            
        Returns:
            识别出的实体列表
        """
        entities = []
        query_lower = query.lower()
        
        # 使用增强的实体模式进行匹配
        for entity_name, pattern in self.entity_patterns.items():
            # 尝试使用正则表达式匹配
            if re.search(pattern, query_lower, re.IGNORECASE):
                entities.append(entity_name)
            else:
                # 如果正则匹配失败，尝试简单的字符串匹配
                # 提取pattern中的所有可能的匹配词
                pattern_words = re.findall(r'\w+', pattern)
                for word in pattern_words:
                    if word.lower() in query_lower:
                        if entity_name not in entities:
                            entities.append(entity_name)
                        break
        
        # 使用别名进行匹配
        for entity_name, aliases in self.entity_aliases.items():
            for alias in aliases:
                if alias.lower() in query_lower:
                    if entity_name not in entities:
                        entities.append(entity_name)
                    break
        
        return entities
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """基于知识图谱的检索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            
        Returns:
            检索结果列表
        """
        # 识别查询中的实体
        entities = self.identify_entities(query)
        
        if not entities:
            return []
        
        # 扩展实体（获取相关实体）
        expanded_entities = self._expand_entities(entities)
        
        # 构建检索结果
        results = []
        for entity in expanded_entities:
            entity_info = self.knowledge_graph['entities'].get(entity, {})
            
            if entity_info:
                score = self._calculate_entity_score(entity, entities, query)
                result = {
                    'id': f"kg_{entity}",
                    'content': entity_info.get('definition', ''),
                    'metadata': {
                        'entity': entity,
                        'name': entity_info.get('name', entity),
                        'category': entity_info.get('category', 'unknown'),
                        'aliases': entity_info.get('aliases', []),
                        'source': 'knowledge_graph'
                    },
                    'score': score,
                    'similarity_score': score,
                    'combined_score': score,
                    'distance': 1.0 - score,
                    'similarity': score,
                    'metadata_relevance': score,
                    'keyword_match_score': score,
                    'content_relevance': score,
                    'document_quality': 1.0
                }
                results.append(result)
        
        # 排序并返回top_k
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]
    
    def _expand_entities(self, entities: List[str]) -> List[str]:
        """扩展实体（获取相关实体）
        
        Args:
            entities: 原始实体列表
            
        Returns:
            扩展后的实体列表
        """
        expanded = set(entities)
        
        for entity in entities:
            if 'relations' in self.knowledge_graph:
                relations = self.knowledge_graph['relations'].get(entity, [])
                
                # 检查relations的类型
                if isinstance(relations, list):
                    # 新格式：relations是列表
                    for rel in relations:
                        target_id = rel.get('target')
                        if target_id:
                            expanded.add(target_id)
                elif isinstance(relations, dict):
                    # 旧格式：relations是字典
                    for related in relations.get('part_of', []):
                        expanded.add(related)
                    
                    for related in relations.get('has_component', []):
                        expanded.add(related)
                    
                    for related in relations.get('related_to', []):
                        expanded.add(related)
                    
                    for related in relations.get('has_type', []):
                        expanded.add(related)
                    
                    for related in relations.get('has_property', []):
                        expanded.add(related)
            
            if 'hierarchy' in self.knowledge_graph:
                hierarchy = self.knowledge_graph['hierarchy'].get(entity, [])
                for related in hierarchy:
                    expanded.add(related)
        
        return list(expanded)
    
    def _calculate_entity_score(self, entity: str, query_entities: List[str], query: str) -> float:
        """计算实体相关度分数
        
        Args:
            entity: 实体名称
            query_entities: 查询中的实体列表
            query: 原始查询
            
        Returns:
            相关度分数（0-1）
        """
        score = 0.0
        
        if entity in query_entities:
            score += 1.0
        
        for query_entity in query_entities:
            if query_entity == entity:
                continue
            
            if 'relations' in self.knowledge_graph:
                relations = self.knowledge_graph['relations'].get(query_entity, [])
                
                # 检查relations的类型
                if isinstance(relations, list):
                    # 新格式：relations是列表
                    for rel in relations:
                        target_id = rel.get('target')
                        rel_type = rel.get('type', 'related_to')
                        if target_id == entity:
                            # 根据关系类型给予不同的分数
                            if rel_type == 'part_of':
                                score += 0.8
                            elif rel_type == 'has_component':
                                score += 0.7
                            elif rel_type == 'related_to':
                                score += 0.5
                            elif rel_type == 'has_type':
                                score += 0.6
                            elif rel_type == 'has_property':
                                score += 0.6
                            else:
                                score += 0.4
                elif isinstance(relations, dict):
                    # 旧格式：relations是字典
                    if entity in relations.get('part_of', []):
                        score += 0.8
                    elif entity in relations.get('has_component', []):
                        score += 0.7
                    elif entity in relations.get('related_to', []):
                        score += 0.5
                    elif entity in relations.get('has_type', []):
                        score += 0.6
                    elif entity in relations.get('has_property', []):
                        score += 0.6
        
        if 'hierarchy' in self.knowledge_graph:
            for query_entity in query_entities:
                hierarchy = self.knowledge_graph['hierarchy'].get(query_entity, [])
                if entity in hierarchy:
                    score += 0.5
        
        return min(score, 1.0)
    
    def get_related_concepts(self, query: str, depth: int = 2) -> List[str]:
        """获取与查询相关的概念
        
        Args:
            query: 查询文本
            depth: 搜索深度
            
        Returns:
            相关概念列表
        """
        if self.graph is None:
            return []
        
        related = set()
        
        # 首先识别查询中的实体
        entities = self.identify_entities(query)
        
        # 对于每个识别出的实体，获取其相关概念
        for entity in entities:
            if entity in self.graph.nodes():
                related.add(entity)
                try:
                    import networkx as nx
                    neighbors = nx.single_source_shortest_path_length(
                        self.graph, entity, cutoff=depth
                    )
                    related.update(neighbors.keys())
                except:
                    pass
        
        # 同时检查概念名称和别名是否在查询中
        for concept in self.graph.nodes():
            concept_info = self.knowledge_graph['entities'].get(concept, {})
            concept_name = concept_info.get('name', concept)
            aliases = concept_info.get('aliases', [])
            
            # 检查概念名称是否在查询中
            if concept_name in query:
                related.add(concept)
                try:
                    import networkx as nx
                    neighbors = nx.single_source_shortest_path_length(
                        self.graph, concept, cutoff=depth
                    )
                    related.update(neighbors.keys())
                except:
                    pass
            
            # 检查别名是否在查询中
            for alias in aliases:
                if alias in query:
                    related.add(concept)
                    try:
                        import networkx as nx
                        neighbors = nx.single_source_shortest_path_length(
                            self.graph, concept, cutoff=depth
                        )
                        related.update(neighbors.keys())
                    except:
                        pass
                    break
        
        return list(related)
    
    def enhance_query(self, query: str) -> str:
        """使用知识图谱增强查询
        
        Args:
            query: 原始查询
            
        Returns:
            增强后的查询
        """
        related_concepts = self.get_related_concepts(query)
        
        if related_concepts:
            enhanced = f"{query} {' '.join(related_concepts[:5])}"
            return enhanced
        
        return query


def get_unified_knowledge_graph(kg_path: Optional[str] = None, use_networkx: bool = True) -> UnifiedKnowledgeGraph:
    """获取统一知识图谱实例
    
    Args:
        kg_path: 知识图谱文件路径
        use_networkx: 是否使用NetworkX图结构
        
    Returns:
        统一知识图谱实例
    """
    return UnifiedKnowledgeGraph(kg_path, use_networkx)


if __name__ == "__main__":
    # 测试代码
    print("=" * 80)
    print("统一知识图谱测试")
    print("=" * 80)
    
    kg = UnifiedKnowledgeGraph()
    
    # 测试实体识别
    test_queries = [
        "什么是数据库索引？",
        "SQL中如何优化查询性能？",
        "数据库事务的ACID特性是什么？",
        "如何创建主键和外键？",
        "什么是第一范式？"
    ]
    
    print("\n1. 测试实体识别")
    print("-" * 80)
    for query in test_queries:
        entities = kg.identify_entities(query)
        print(f"查询: {query}")
        print(f"识别的实体: {entities}")
        print()
    
    # 测试知识图谱检索
    print("2. 测试知识图谱检索")
    print("-" * 80)
    for query in test_queries[:3]:
        results = kg.search(query, top_k=3)
        print(f"查询: {query}")
        print(f"结果数: {len(results)}")
        for i, result in enumerate(results, 1):
            print(f"  {i}. {result['metadata']['name']} (分数: {result['score']:.2f})")
        print()
    
    print("=" * 80)
    print("测试完成")
    print("=" * 80)
