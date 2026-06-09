"""
从向量数据库重新构建知识图谱

使用NLP技术从向量数据库的文档中提取实体和关系，
构建新的知识图谱并保存到 /chroma_db/knowledge_graph.json
"""

import os
import sys
import json
import re
import pickle
from typing import Dict, List, Any, Set, Tuple
from collections import defaultdict


class KnowledgeGraphBuilder:
    """知识图谱构建器
    
    从向量数据库中提取实体和关系，构建知识图谱
    """
    
    def __init__(self, db_path: str = "./chroma_db"):
        self.db_path = db_path
        
        # 数据库课程相关的核心实体模式
        self.entity_patterns = {
            # 基础概念
            'database': {
                'patterns': [r'\b(database|databases|数据库|数据管理系统|dbms)\b'],
                'category': 'core_concept',
                'aliases': ['数据库', 'DBMS', 'Data Management System']
            },
            'relational_model': {
                'patterns': [r'\b(relational model|关系模型|关系数据模型)\b'],
                'category': 'core_concept',
                'aliases': ['关系模型', 'Relational Data Model']
            },
            'er_model': {
                'patterns': [r'\b(er model|er模型|实体关系模型|entity-relationship)\b'],
                'category': 'core_concept',
                'aliases': ['ER模型', '实体关系模型']
            },
            
            # SQL相关
            'sql': {
                'patterns': [r'\b(sql|structured query language|结构化查询语言)\b'],
                'category': 'language',
                'aliases': ['SQL', 'Structured Query Language', '结构化查询语言']
            },
            'select': {
                'patterns': [r'\b(select|选择|查询语句)\b'],
                'category': 'sql_operation',
                'aliases': ['SELECT', '选择', '查询']
            },
            'insert': {
                'patterns': [r'\b(insert|插入|插入语句)\b'],
                'category': 'sql_operation',
                'aliases': ['INSERT', '插入']
            },
            'update': {
                'patterns': [r'\b(update|更新|更新语句)\b'],
                'category': 'sql_operation',
                'aliases': ['UPDATE', '更新']
            },
            'delete': {
                'patterns': [r'\b(delete|删除|删除语句)\b'],
                'category': 'sql_operation',
                'aliases': ['DELETE', '删除']
            },
            'create_table': {
                'patterns': [r'\b(create table|创建表)\b'],
                'category': 'sql_operation',
                'aliases': ['CREATE TABLE', '创建表']
            },
            'alter_table': {
                'patterns': [r'\b(alter table|修改表)\b'],
                'category': 'sql_operation',
                'aliases': ['ALTER TABLE', '修改表']
            },
            'drop_table': {
                'patterns': [r'\b(drop table|删除表)\b'],
                'category': 'sql_operation',
                'aliases': ['DROP TABLE', '删除表']
            },
            'join': {
                'patterns': [r'\b(join|连接|联接|inner join|left join|right join|outer join)\b'],
                'category': 'sql_operation',
                'aliases': ['JOIN', '连接', '联接']
            },
            'where': {
                'patterns': [r'\b(where|条件|筛选)\b'],
                'category': 'sql_clause',
                'aliases': ['WHERE', '条件子句']
            },
            'group_by': {
                'patterns': [r'\b(group by|分组|分组查询)\b'],
                'category': 'sql_clause',
                'aliases': ['GROUP BY', '分组']
            },
            'order_by': {
                'patterns': [r'\b(order by|排序|排序查询)\b'],
                'category': 'sql_clause',
                'aliases': ['ORDER BY', '排序']
            },
            'having': {
                'patterns': [r'\b(having|分组筛选)\b'],
                'category': 'sql_clause',
                'aliases': ['HAVING', '分组筛选']
            },
            
            # 完整性约束
            'primary_key': {
                'patterns': [r'\b(primary key|主键|主关键字|主码)\b'],
                'category': 'constraint',
                'aliases': ['Primary Key', '主键', '主关键字']
            },
            'foreign_key': {
                'patterns': [r'\b(foreign key|外键|外关键字|外码)\b'],
                'category': 'constraint',
                'aliases': ['Foreign Key', '外键', '外关键字']
            },
            'unique': {
                'patterns': [r'\b(unique|唯一约束|唯一性)\b'],
                'category': 'constraint',
                'aliases': ['UNIQUE', '唯一约束']
            },
            'not_null': {
                'patterns': [r'\b(not null|非空|非空约束)\b'],
                'category': 'constraint',
                'aliases': ['NOT NULL', '非空约束']
            },
            'check': {
                'patterns': [r'\b(check|检查约束|check约束)\b'],
                'category': 'constraint',
                'aliases': ['CHECK', '检查约束']
            },
            'entity_integrity': {
                'patterns': [r'\b(entity integrity|实体完整性)\b'],
                'category': 'integrity',
                'aliases': ['实体完整性', 'Entity Integrity']
            },
            'referential_integrity': {
                'patterns': [r'\b(referential integrity|参照完整性|引用完整性)\b'],
                'category': 'integrity',
                'aliases': ['参照完整性', 'Referential Integrity']
            },
            
            # 规范化
            'normalization': {
                'patterns': [r'\b(normalization|范式|规范化|标准形式|normal form)\b'],
                'category': 'normalization',
                'aliases': ['规范化', 'Normalization', '范式']
            },
            '1nf': {
                'patterns': [r'\b(1nf|first normal form|第一范式|1st nf)\b'],
                'category': 'normalization',
                'aliases': ['1NF', '第一范式', 'First Normal Form']
            },
            '2nf': {
                'patterns': [r'\b(2nf|second normal form|第二范式|2nd nf)\b'],
                'category': 'normalization',
                'aliases': ['2NF', '第二范式', 'Second Normal Form']
            },
            '3nf': {
                'patterns': [r'\b(3nf|third normal form|第三范式|3rd nf)\b'],
                'category': 'normalization',
                'aliases': ['3NF', '第三范式', 'Third Normal Form']
            },
            'bcnf': {
                'patterns': [r'\b(bcnf|boyce-codd normal form|bc范式|boyce-codd范式)\b'],
                'category': 'normalization',
                'aliases': ['BCNF', 'BC范式', 'Boyce-Codd Normal Form']
            },
            'functional_dependency': {
                'patterns': [r'\b(functional dependency|函数依赖|fd)\b'],
                'category': 'normalization',
                'aliases': ['函数依赖', 'Functional Dependency', 'FD']
            },
            
            # 事务
            'transaction': {
                'patterns': [r'\b(transaction|transactions|事务|交易)\b'],
                'category': 'transaction',
                'aliases': ['事务', 'Transaction']
            },
            'acid': {
                'patterns': [r'\b(acid|acid特性|acid属性)\b'],
                'category': 'transaction',
                'aliases': ['ACID', 'ACID特性']
            },
            'atomicity': {
                'patterns': [r'\b(atomicity|原子性)\b'],
                'category': 'transaction',
                'aliases': ['原子性', 'Atomicity']
            },
            'consistency': {
                'patterns': [r'\b(consistency|一致性)\b'],
                'category': 'transaction',
                'aliases': ['一致性', 'Consistency']
            },
            'isolation': {
                'patterns': [r'\b(isolation|隔离性)\b'],
                'category': 'transaction',
                'aliases': ['隔离性', 'Isolation']
            },
            'durability': {
                'patterns': [r'\b(durability|持久性)\b'],
                'category': 'transaction',
                'aliases': ['持久性', 'Durability']
            },
            
            # 并发控制
            'concurrency': {
                'patterns': [r'\b(concurrency|并发|并行|concurrency control)\b'],
                'category': 'concurrency',
                'aliases': ['并发控制', 'Concurrency Control']
            },
            'lock': {
                'patterns': [r'\b(lock|locks|锁|锁定|locking)\b'],
                'category': 'concurrency',
                'aliases': ['锁', 'Lock', '锁定']
            },
            'deadlock': {
                'patterns': [r'\b(deadlock|deadlocks|死锁)\b'],
                'category': 'concurrency',
                'aliases': ['死锁', 'Deadlock']
            },
            'isolation_level': {
                'patterns': [r'\b(isolation level|隔离级别)\b'],
                'category': 'concurrency',
                'aliases': ['隔离级别', 'Isolation Level']
            },
            'read_uncommitted': {
                'patterns': [r'\b(read uncommitted|读未提交)\b'],
                'category': 'concurrency',
                'aliases': ['读未提交', 'Read Uncommitted']
            },
            'read_committed': {
                'patterns': [r'\b(read committed|读已提交)\b'],
                'category': 'concurrency',
                'aliases': ['读已提交', 'Read Committed']
            },
            'repeatable_read': {
                'patterns': [r'\b(repeatable read|可重复读)\b'],
                'category': 'concurrency',
                'aliases': ['可重复读', 'Repeatable Read']
            },
            'serializable': {
                'patterns': [r'\b(serializable|串行化|可串行化)\b'],
                'category': 'concurrency',
                'aliases': ['串行化', 'Serializable']
            },
            
            # 索引
            'index': {
                'patterns': [r'\b(index|indexes|indices|索引)\b'],
                'category': 'index',
                'aliases': ['索引', 'Index']
            },
            'b_tree': {
                'patterns': [r'\b(b-tree|b tree|b树|btree)\b'],
                'category': 'index',
                'aliases': ['B树', 'B-Tree', 'B+树']
            },
            'hash_index': {
                'patterns': [r'\b(hash index|hashing|哈希索引|哈希)\b'],
                'category': 'index',
                'aliases': ['哈希索引', 'Hash Index']
            },
            'clustered_index': {
                'patterns': [r'\b(clustered index|聚簇索引)\b'],
                'category': 'index',
                'aliases': ['聚簇索引', 'Clustered Index']
            },
            
            # 查询优化
            'query_optimization': {
                'patterns': [r'\b(query optimization|查询优化|sql优化|optimizer)\b'],
                'category': 'optimization',
                'aliases': ['查询优化', 'Query Optimization']
            },
            'execution_plan': {
                'patterns': [r'\b(execution plan|执行计划|query plan)\b'],
                'category': 'optimization',
                'aliases': ['执行计划', 'Execution Plan']
            },
            
            # 数据库对象
            'table': {
                'patterns': [r'\b(table|tables|表|数据表)\b'],
                'category': 'database_object',
                'aliases': ['表', 'Table', '数据表']
            },
            'view': {
                'patterns': [r'\b(view|views|视图|虚表)\b'],
                'category': 'database_object',
                'aliases': ['视图', 'View', '虚表']
            },
            'trigger': {
                'patterns': [r'\b(trigger|triggers|触发器)\b'],
                'category': 'database_object',
                'aliases': ['触发器', 'Trigger']
            },
            'stored_procedure': {
                'patterns': [r'\b(stored procedure|存储过程|procedure)\b'],
                'category': 'database_object',
                'aliases': ['存储过程', 'Stored Procedure']
            },
            
            # 备份恢复
            'backup': {
                'patterns': [r'\b(backup|backups|备份)\b'],
                'category': 'recovery',
                'aliases': ['备份', 'Backup']
            },
            'recovery': {
                'patterns': [r'\b(recovery|recover|恢复|数据库恢复)\b'],
                'category': 'recovery',
                'aliases': ['恢复', 'Recovery']
            },
            'log': {
                'patterns': [r'\b(log|logs|日志|事务日志)\b'],
                'category': 'recovery',
                'aliases': ['日志', 'Log', '事务日志']
            },
            
            # 安全
            'security': {
                'patterns': [r'\b(security|安全|数据库安全|security control)\b'],
                'category': 'security',
                'aliases': ['安全', 'Security', '数据库安全']
            },
            'authorization': {
                'patterns': [r'\b(authorization|授权|权限控制)\b'],
                'category': 'security',
                'aliases': ['授权', 'Authorization']
            },
            'authentication': {
                'patterns': [r'\b(authentication|认证|身份验证)\b'],
                'category': 'security',
                'aliases': ['认证', 'Authentication']
            }
        }
        
        # 关系类型定义
        self.relation_types = {
            'is_a': '是一种',
            'part_of': '是...的一部分',
            'has_component': '包含组件',
            'has_property': '具有属性',
            'related_to': '相关于',
            'depends_on': '依赖于',
            'leads_to': '导致',
            'implements': '实现',
            'uses': '使用',
            'contains': '包含'
        }
        
        self.entities = {}
        self.relations = defaultdict(list)
        
    def extract_entities_from_text(self, text: str) -> Set[str]:
        """从文本中提取实体"""
        if not text:
            return set()
        
        found_entities = set()
        text_lower = text.lower()
        
        for entity_id, entity_info in self.entity_patterns.items():
            for pattern in entity_info['patterns']:
                try:
                    if re.search(pattern, text_lower, re.IGNORECASE):
                        found_entities.add(entity_id)
                        break
                except re.error:
                    continue
        
        return found_entities
    
    def extract_relations_from_text(self, text: str, entities: Set[str]) -> List[Tuple[str, str, str]]:
        """从文本中提取实体之间的关系
        
        Returns:
            关系列表，每个关系为 (source, target, relation_type)
        """
        if not text or not entities:
            return []
        
        relations = []
        text_lower = text.lower()
        
        # 基于共现和语义模式提取关系
        entity_list = list(entities)
        
        for i, entity1 in enumerate(entity_list):
            for entity2 in entity_list[i+1:]:
                # 检查两个实体是否在文本中同时出现
                # 并基于语义模式判断关系类型
                relation_type = self._infer_relation_type(entity1, entity2, text_lower)
                if relation_type:
                    relations.append((entity1, entity2, relation_type))
        
        return relations
    
    def _infer_relation_type(self, entity1: str, entity2: str, text: str) -> str:
        """推断两个实体之间的关系类型"""
        # 基于预定义的规则推断关系
        
        # SQL操作与SQL的关系
        if entity1 in ['select', 'insert', 'update', 'delete', 'create_table', 'alter_table', 'drop_table', 'join', 'where', 'group_by', 'order_by', 'having'] and entity2 == 'sql':
            return 'part_of'
        if entity2 in ['select', 'insert', 'update', 'delete', 'create_table', 'alter_table', 'drop_table', 'join', 'where', 'group_by', 'order_by', 'having'] and entity1 == 'sql':
            return 'has_component'
        
        # 约束与完整性的关系
        if entity1 in ['primary_key', 'foreign_key', 'unique', 'not_null', 'check'] and entity2 in ['entity_integrity', 'referential_integrity']:
            return 'implements'
        if entity2 in ['primary_key', 'foreign_key', 'unique', 'not_null', 'check'] and entity1 in ['entity_integrity', 'referential_integrity']:
            return 'implemented_by'
        
        # 范式与规范化的关系
        if entity1 in ['1nf', '2nf', '3nf', 'bcnf'] and entity2 == 'normalization':
            return 'part_of'
        if entity2 in ['1nf', '2nf', '3nf', 'bcnf'] and entity1 == 'normalization':
            return 'has_component'
        
        # ACID与事务的关系
        if entity1 in ['atomicity', 'consistency', 'isolation', 'durability'] and entity2 == 'acid':
            return 'part_of'
        if entity2 in ['atomicity', 'consistency', 'isolation', 'durability'] and entity1 == 'acid':
            return 'has_component'
        if entity1 == 'acid' and entity2 == 'transaction':
            return 'has_property'
        if entity2 == 'acid' and entity1 == 'transaction':
            return 'property_of'
        
        # 隔离级别与隔离性的关系
        if entity1 in ['read_uncommitted', 'read_committed', 'repeatable_read', 'serializable'] and entity2 == 'isolation':
            return 'implements'
        if entity2 in ['read_uncommitted', 'read_committed', 'repeatable_read', 'serializable'] and entity1 == 'isolation':
            return 'implemented_by'
        
        # 索引类型与索引的关系
        if entity1 in ['b_tree', 'hash_index', 'clustered_index'] and entity2 == 'index':
            return 'part_of'
        if entity2 in ['b_tree', 'hash_index', 'clustered_index'] and entity1 == 'index':
            return 'has_component'
        
        # 数据库对象与数据库的关系
        if entity1 in ['table', 'view', 'trigger', 'stored_procedure', 'index'] and entity2 == 'database':
            return 'part_of'
        if entity2 in ['table', 'view', 'trigger', 'stored_procedure', 'index'] and entity1 == 'database':
            return 'has_component'
        
        # 默认关系
        return 'related_to'
    
    def _load_from_parquet(self):
        """从parquet文件加载数据"""
        documents = []
        metadatas = []
        ids = []
        
        try:
            import pyarrow.parquet as pq
            
            embeddings_path = os.path.join(self.db_path, "chroma-embeddings.parquet")
            if not os.path.exists(embeddings_path):
                print(f"Parquet文件不存在: {embeddings_path}")
                return [], [], []
            
            table = pq.read_table(embeddings_path)
            df = table.to_pandas()
            
            print(f"从parquet加载了 {len(df)} 条记录")
            
            # 检查列名
            print(f"列名: {list(df.columns)}")
            
            # 提取文档和元数据
            for idx, row in df.iterrows():
                # 尝试不同的列名
                doc = None
                for col in ['document', 'text', 'content', 'string_value']:
                    if col in df.columns and row.get(col):
                        doc = row[col]
                        break
                
                if doc:
                    documents.append(str(doc))
                    ids.append(str(row.get('id', f'doc_{idx}')))
                    
                    # 提取元数据
                    metadata = {}
                    for col in ['metadata', 'metadatas']:
                        if col in df.columns and row.get(col):
                            try:
                                if isinstance(row[col], str):
                                    metadata = json.loads(row[col])
                                else:
                                    metadata = row[col]
                            except:
                                pass
                            break
                    
                    metadatas.append(metadata)
            
        except ImportError:
            print("pyarrow未安装，无法读取parquet文件")
            return [], [], []
        except Exception as e:
            print(f"从parquet加载数据时出错: {e}")
            import traceback
            traceback.print_exc()
            return [], [], []
        
        return documents, metadatas, ids
    
    def _load_from_pickle(self):
        """从pickle文件加载数据"""
        documents = []
        metadatas = []
        ids = []
        
        # 查找所有pickle文件（排除索引文件）
        for filename in os.listdir(self.db_path):
            if filename.endswith('.pkl') and not filename.startswith('index_') and 'uuid' not in filename:
                filepath = os.path.join(self.db_path, filename)
                try:
                    with open(filepath, 'rb') as f:
                        data = pickle.load(f)
                    
                    docs = data.get('documents', [])
                    mets = data.get('metadatas', [])
                    doc_ids = data.get('ids', [])
                    
                    documents.extend(docs)
                    metadatas.extend(mets)
                    ids.extend(doc_ids)
                    
                    print(f"从 {filename} 加载了 {len(docs)} 个文档")
                    
                except Exception as e:
                    print(f"加载 {filename} 时出错: {e}")
        
        return documents, metadatas, ids
    
    def build_from_vector_db(self):
        """从向量数据库构建知识图谱"""
        print("开始从向量数据库构建知识图谱...")
        
        # 尝试从parquet加载
        documents, metadatas, ids = self._load_from_parquet()
        
        # 如果parquet没有数据，尝试从pickle加载
        if not documents:
            print("\n尝试从pickle文件加载...")
            documents, metadatas, ids = self._load_from_pickle()
        
        if not documents:
            print("未找到向量数据库数据")
            return
        
        print(f"\n总共加载 {len(documents)} 个文档")
        
        # 处理每个文档
        for i, (doc, metadata, doc_id) in enumerate(zip(documents, metadatas, ids)):
            if not doc:
                continue
            
            # 提取实体
            entities = self.extract_entities_from_text(doc)
            
            if not entities:
                continue
            
            # 更新实体信息
            for entity_id in entities:
                if entity_id not in self.entities:
                    entity_info = self.entity_patterns[entity_id]
                    self.entities[entity_id] = {
                        'name': entity_info['aliases'][0] if entity_info['aliases'] else entity_id,
                        'aliases': entity_info['aliases'],
                        'category': entity_info['category'],
                        'definition': '',
                        'sources': []
                    }
                
                # 记录来源
                source_info = {
                    'doc_id': str(doc_id)
                }
                if metadata and isinstance(metadata, dict):
                    source_info['metadata'] = metadata
                
                self.entities[entity_id]['sources'].append(source_info)
            
            # 提取关系
            relations = self.extract_relations_from_text(doc, entities)
            for source, target, rel_type in relations:
                # 避免重复关系
                existing = [r for r in self.relations[source] if r['target'] == target]
                if not existing:
                    self.relations[source].append({
                        'target': target,
                        'type': rel_type
                    })
        
        print(f"\n实体提取完成: 共 {len(self.entities)} 个实体")
        print(f"关系提取完成: 共 {sum(len(rels) for rels in self.relations.values())} 个关系")
    
    def build_hierarchy(self) -> Dict[str, List[str]]:
        """构建实体层次结构"""
        hierarchy = defaultdict(list)
        
        # 基于类别构建层次
        category_entities = defaultdict(list)
        for entity_id, entity_info in self.entities.items():
            category = entity_info.get('category', 'unknown')
            category_entities[category].append(entity_id)
        
        # 为每个类别构建层次关系
        for category, entities in category_entities.items():
            if len(entities) > 1:
                # 简单的层次关系：第一个作为父节点
                parent = f"{category}_category"
                if parent not in self.entities:
                    self.entities[parent] = {
                        'name': f"{category.replace('_', ' ').title()}",
                        'aliases': [],
                        'category': 'category',
                        'definition': f'{category.replace("_", " ").title()} category',
                        'sources': []
                    }
                hierarchy[parent] = entities
        
        return dict(hierarchy)
    
    def save_knowledge_graph(self, output_path: str = None):
        """保存知识图谱到文件"""
        if output_path is None:
            output_path = os.path.join(self.db_path, "knowledge_graph.json")
        
        # 构建层次结构
        hierarchy = self.build_hierarchy()
        
        # 构建知识图谱数据
        kg_data = {
            'entities': self.entities,
            'relations': dict(self.relations),
            'hierarchy': hierarchy,
            'metadata': {
                'version': '2.0',
                'source': 'vector_db_extraction',
                'entity_count': len(self.entities),
                'relation_count': sum(len(rels) for rels in self.relations.values()),
                'categories': list(set(e.get('category', 'unknown') for e in self.entities.values()))
            }
        }
        
        # 保存到文件
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(kg_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n知识图谱已保存到: {output_path}")
        print(f"  实体数量: {kg_data['metadata']['entity_count']}")
        print(f"  关系数量: {kg_data['metadata']['relation_count']}")
        print(f"  类别: {kg_data['metadata']['categories']}")
        
        return output_path
    
    def convert_to_frontend_format(self, input_path: str = None, output_path: str = None):
        """转换为前端需要的格式"""
        if input_path is None:
            input_path = os.path.join(self.db_path, "knowledge_graph.json")
        if output_path is None:
            output_path = os.path.join(self.db_path, "knowledge_graph_frontend.json")
        
        # 加载知识图谱
        with open(input_path, 'r', encoding='utf-8') as f:
            kg_data = json.load(f)
        
        entities = kg_data.get('entities', {})
        relations = kg_data.get('relations', {})
        
        # 构建节点
        nodes = []
        links = []
        categories = []
        category_map = {}
        
        # 收集类别
        for entity_id, entity_info in entities.items():
            category = entity_info.get('category', 'unknown')
            if category not in category_map:
                category_map[category] = len(categories)
                categories.append({'name': category.replace('_', ' ').title()})
        
        # 构建节点
        entity_id_to_node_id = {}
        for i, (entity_id, entity_info) in enumerate(entities.items()):
            category = entity_info.get('category', 'unknown')
            category_idx = category_map.get(category, 0)
            
            # 根据类别计算symbolSize
            symbol_size = 40 if category_idx == 0 else 35 if category_idx == 1 else 30 if category_idx == 2 else 25
            
            node_id = str(i + 1)
            entity_id_to_node_id[entity_id] = node_id
            
            nodes.append({
                'id': node_id,
                'name': entity_info.get('name', entity_id),
                'category': category_idx,
                'symbolSize': symbol_size,
                'original_id': entity_id
            })
        
        # 构建链接
        for source_id, rel_list in relations.items():
            source_node_id = entity_id_to_node_id.get(source_id)
            
            if source_node_id:
                for rel in rel_list:
                    target_id = rel.get('target', '')
                    target_node_id = entity_id_to_node_id.get(target_id)
                    
                    if target_node_id:
                        links.append({
                            'source': source_node_id,
                            'target': target_node_id,
                            'name': self.relation_types.get(rel.get('type', 'related_to'), '相关')
                        })
        
        # 前端格式数据
        frontend_data = {
            'nodes': nodes,
            'links': links,
            'categories': categories
        }
        
        # 保存
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(frontend_data, f, ensure_ascii=False, indent=2)
        
        print(f"前端格式知识图谱已保存到: {output_path}")
        print(f"  节点数量: {len(nodes)}")
        print(f"  链接数量: {len(links)}")
        
        return output_path


def main():
    """主函数"""
    print("=" * 60)
    print("从向量数据库重新构建知识图谱")
    print("=" * 60)
    
    # 创建构建器
    builder = KnowledgeGraphBuilder(db_path="PyCharmMiscProject/chroma_db")
    
    # 从向量数据库构建
    builder.build_from_vector_db()
    
    # 保存知识图谱
    kg_path = builder.save_knowledge_graph()
    
    # 转换为前端格式
    frontend_path = builder.convert_to_frontend_format()
    
    print("\n" + "=" * 60)
    print("知识图谱构建完成!")
    print("=" * 60)
    print(f"知识图谱文件: {kg_path}")
    print(f"前端格式文件: {frontend_path}")


if __name__ == "__main__":
    main()
