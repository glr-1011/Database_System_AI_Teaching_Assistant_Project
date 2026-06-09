import os
import sys

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from typing import List, Dict, Optional, Any
import json
import re
from collections import defaultdict


class KnowledgeGraphAssistant:
    """知识图谱辅助检索器
    
    提供基于知识图谱的检索增强功能：
    1. 实体识别
    2. 关系推理
    3. 概念扩展
    4. 上下文增强
    """
    
    def __init__(self, kg_path: Optional[str] = None):
        """初始化知识图谱辅助器
        
        Args:
            kg_path: 知识图谱文件路径（可选）
        """
        self.kg_path = kg_path
        self.knowledge_graph = self._load_knowledge_graph(kg_path) if kg_path else self._build_default_kg()
        
        # 实体识别模式
        self.entity_patterns = {
            'database': r'\b(database|databases|数据库)\b',
            'sql': r'\b(sql|query|queries|查询)\b',
            'transaction': r'\b(transaction|transactions|事务)\b',
            'index': r'\b(index|indexes|indices|索引)\b',
            'normalization': r'\b(normalization|normal form|范式|规范化)\b',
            'constraint': r'\b(constraint|constraints|约束)\b',
            'integrity': r'\b(integrity|完整性)\b',
            'lock': r'\b(lock|locks|锁)\b',
            'deadlock': r'\b(deadlock|deadlocks|死锁)\b',
            'backup': r'\b(backup|backups|备份)\b',
            'recovery': r'\b(recovery|recover|恢复)\b',
            'optimization': r'\b(optimization|optimize|优化)\b',
            'performance': r'\b(performance|性能)\b',
            'schema': r'\b(schema|schemas|模式)\b',
            'table': r'\b(table|tables|表)\b',
            'view': r'\b(view|views|视图)\b',
            'trigger': r'\b(trigger|triggers|触发器)\b',
            'procedure': r'\b(procedure|procedures|存储过程)\b',
            'function': r'\b(function|functions|函数)\b',
            'primary_key': r'\b(primary key|primary keys|主键)\b',
            'foreign_key': r'\b(foreign key|foreign keys|外键)\b',
            'unique': r'\b(unique|唯一)\b',
            'not_null': r'\b(not null|非空)\b',
            'check': r'\b(check|检查)\b',
            'acid': r'\b(ACID|acid)\b',
            '1nf': r'\b(1NF|first normal form|第一范式)\b',
            '2nf': r'\b(2NF|second normal form|第二范式)\b',
            '3nf': r'\b(3NF|third normal form|第三范式)\b',
            'bcnf': r'\b(BCNF|Boyce-Codd normal form|BC范式)\b',
            'b_tree': r'\b(B-tree|B tree|B树)\b',
            'hash': r'\b(hash|hashing|哈希)\b',
            'clustered': r'\b(clustered|聚簇)\b',
            'non_clustered': r'\b(non-clustered|非聚簇)\b',
            'full_text': r'\b(full-text|全文)\b',
            'execution_plan': r'\b(execution plan|执行计划)\b',
            'cost_estimation': r'\b(cost estimation|成本估算)\b',
            'data_warehouse': r'\b(data warehouse|数据仓库)\b',
            'data_mining': r'\b(data mining|数据挖掘)\b',
            'olap': r'\b(OLAP|online analytical processing)\b',
            'oltp': r'\b(OLTP|online transaction processing)\b',
            'distributed': r'\b(distributed|分布式)\b',
            'parallel': r'\b(parallel|并行)\b',
            'replication': r'\b(replication|复制)\b',
            'mirror': r'\b(mirror|镜像)\b',
            'raid': r'\b(RAID|raid)\b',
            'compression': r'\b(compression|压缩)\b',
            'encryption': r'\b(encryption|加密)\b',
            'isolation_level': r'\b(isolation level|隔离级别)\b',
            'atomicity': r'\b(atomicity|原子性)\b',
            'consistency': r'\b(consistency|一致性)\b',
            'isolation': r'\b(isolation|隔离性)\b',
            'durability': r'\b(durability|持久性)\b'
        }
    
    def _load_knowledge_graph(self, kg_path: str) -> Dict[str, Any]:
        """加载知识图谱（支持两种格式）"""
        if os.path.exists(kg_path):
            try:
                with open(kg_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # 检查格式类型
                if 'entities' in data:
                    # 新格式：包含entities、relations、hierarchy
                    return data
                else:
                    # 旧格式：数字ID作为键，包含content、metadata、relations等
                    return self._convert_legacy_format(data)
            except Exception as e:
                print(f"加载知识图谱失败: {e}")
                return self._build_default_kg()
        else:
            return self._build_default_kg()
    
    def _convert_legacy_format(self, legacy_data: Dict[str, Any]) -> Dict[str, Any]:
        """将旧格式转换为新格式"""
        entities = {}
        relations = {}
        hierarchy = {}
        
        # 转换实体
        for node_id, node_data in legacy_data.items():
            if not isinstance(node_data, dict):
                continue
                
            # 提取实体信息
            metadata = node_data.get('metadata', {})
            entity_name = metadata.get('name', node_id)
            entity_category = metadata.get('category', 'unknown')
            
            entities[node_id] = {
                'name': entity_name,
                'content': node_data.get('content', ''),
                'category': entity_category,
                'aliases': [entity_name]  # 使用name作为别名
            }
            
            # 转换关系
            node_relations = node_data.get('relations', [])
            entity_relations = []
            
            for rel in node_relations:
                target_id = rel.get('target', '')
                rel_type = rel.get('type', 'related_to')
                weight = rel.get('weight', 1.0)
                
                # 获取目标实体名称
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
            'legacy_mode': True  # 标记为旧格式
        }
    
    def _build_default_kg(self) -> Dict[str, Any]:
        """构建默认知识图谱"""
        return {
            'entities': {
                'database': {
                    'name': 'Database',
                    'aliases': ['数据库', 'Database System', 'DBMS'],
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
                }
            },
            'relations': {
                'database': {
                    'part_of': ['data_management'],
                    'has_component': ['sql', 'transaction', 'schema', 'table'],
                    'related_to': ['data_warehouse', 'data_mining']
                },
                'sql': {
                    'part_of': ['database'],
                    'has_operation': ['SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'ALTER', 'DROP'],
                    'related_to': ['query', 'transaction']
                },
                'transaction': {
                    'has_property': ['ACID'],
                    'has_component': ['atomicity', 'consistency', 'isolation', 'durability'],
                    'related_to': ['lock', 'deadlock', 'isolation_level']
                },
                'normalization': {
                    'has_component': ['1NF', '2NF', '3NF', 'BCNF'],
                    'related_to': ['functional_dependency', 'database_design']
                },
                'index': {
                    'part_of': ['database'],
                    'has_type': ['B-tree', 'hash', 'full-text', 'clustered', 'non-clustered'],
                    'related_to': ['query_optimization', 'performance']
                },
                'constraint': {
                    'part_of': ['database'],
                    'has_type': ['primary_key', 'foreign_key', 'unique', 'not_null', 'check'],
                    'related_to': ['integrity', 'schema']
                }
            },
            'hierarchy': {
                'database': ['relational_database', 'distributed_database', 'parallel_database'],
                'normalization': ['1NF', '2NF', '3NF', 'BCNF', '4NF', '5NF'],
                'lock': ['shared_lock', 'exclusive_lock', 'optimistic_lock', 'pessimistic_lock']
            }
        }
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """基于知识图谱的检索（支持新旧格式）
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            
        Returns:
            检索结果列表
        """
        # 检查是否为旧格式
        is_legacy = self.knowledge_graph.get('legacy_mode', False)
        
        if is_legacy:
            return self._search_legacy(query, top_k)
        else:
            return self._search_new(query, top_k)
    
    def _search_legacy(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """旧格式知识图谱检索"""
        results = []
        query_lower = query.lower()
        
        # 遍历所有实体，查找匹配的
        for entity_id, entity_data in self.knowledge_graph['entities'].items():
            if not isinstance(entity_data, dict):
                continue
            
            # 获取实体名称和内容
            entity_name = entity_data.get('name', '')
            entity_content = entity_data.get('content', '')
            entity_aliases = entity_data.get('aliases', [entity_name])
            
            # 计算匹配分数
            score = 0.0
            
            # 检查实体名称是否在查询中
            if entity_name and entity_name.lower() in query_lower:
                score += 0.8
            
            # 检查别名是否在查询中
            for alias in entity_aliases:
                if alias and alias.lower() in query_lower:
                    score += 0.6
                    break
            
            # 检查内容是否包含查询关键词
            if entity_content:
                query_keywords = self._extract_query_keywords(query)
                for keyword in query_keywords:
                    if keyword in entity_content.lower():
                        score += 0.3
            
            # 如果有匹配，添加到结果
            if score > 0:
                result = {
                    'id': f"kg_{entity_id}",
                    'content': entity_content,
                    'metadata': {
                        'entity': entity_id,
                        'name': entity_name,
                        'category': entity_data.get('category', 'unknown'),
                        'aliases': entity_aliases,
                        'source': 'knowledge_graph'
                    },
                    'score': min(score, 1.0)
                }
                results.append(result)
        
        # 排序并返回top_k
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]
    
    def _search_new(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """新格式知识图谱检索"""
        # 识别查询中的实体
        entities = self._identify_entities(query)
        
        if not entities:
            return []
        
        # 扩展实体（获取相关实体）
        expanded_entities = self._expand_entities(entities)
        
        # 构建检索结果
        results = []
        for entity in expanded_entities:
            entity_info = self.knowledge_graph['entities'].get(entity, {})
            
            if entity_info:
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
                    'score': self._calculate_entity_score(entity, entities, query)
                }
                results.append(result)
        
        # 排序并返回top_k
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]
    
    def _extract_query_keywords(self, query: str) -> List[str]:
        """提取查询关键词"""
        import re
        keywords = []
        
        # 提取中文词组
        chinese_words = re.findall(r'[\u4e00-\u9fff]{2,6}', query)
        keywords.extend(chinese_words)
        
        # 提取英文单词
        english_words = re.findall(r'\b[a-zA-Z]{3,}\b', query)
        keywords.extend(english_words)
        
        # 数据库特定术语
        db_terms = ['sql', 'transaction', 'acid', 'index', 'normalization', 'constraint', 
                   'integrity', 'lock', 'deadlock', 'backup', 'recovery', 'optimization',
                   'schema', 'table', 'view', 'trigger', 'procedure', 'function',
                   'primary key', 'foreign key', 'unique', 'not null', 'check']
        
        for term in db_terms:
            if term in query.lower():
                keywords.append(term)
        
        return list(set(keywords))
    
    def _identify_entities(self, query: str) -> List[str]:
        """识别查询中的实体"""
        entities = []
        query_lower = query.lower()
        
        for entity_name, pattern in self.entity_patterns.items():
            if re.search(pattern, query_lower, re.IGNORECASE):
                entities.append(entity_name)
        
        return entities
    
    def _expand_entities(self, entities: List[str]) -> List[str]:
        """扩展实体（获取相关实体）"""
        expanded = set(entities)
        
        for entity in entities:
            # 获取相关实体
            relations = self.knowledge_graph['relations'].get(entity, {})
            
            # 添加part_of关系
            for related in relations.get('part_of', []):
                expanded.add(related)
            
            # 添加has_component关系
            for related in relations.get('has_component', []):
                expanded.add(related)
            
            # 添加related_to关系
            for related in relations.get('related_to', []):
                expanded.add(related)
            
            # 添加has_type关系
            for related in relations.get('has_type', []):
                expanded.add(related)
            
            # 添加has_property关系
            for related in relations.get('has_property', []):
                expanded.add(related)
            
            # 添加层次关系
            hierarchy = self.knowledge_graph['hierarchy'].get(entity, [])
            for related in hierarchy:
                expanded.add(related)
        
        return list(expanded)
    
    def _calculate_entity_score(self, 
                                entity: str, 
                                query_entities: List[str],
                                query: str) -> float:
        """计算实体相关度分数"""
        score = 0.0
        
        # 如果实体直接出现在查询中，给予高分
        if entity in query_entities:
            score += 1.0
        
        # 计算与查询实体的关系强度
        for query_entity in query_entities:
            if query_entity == entity:
                continue
            
            relations = self.knowledge_graph['relations'].get(query_entity, {})
            
            # 检查关系类型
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
        
        # 检查层次关系
        for query_entity in query_entities:
            hierarchy = self.knowledge_graph['hierarchy'].get(query_entity, [])
            if entity in hierarchy:
                score += 0.5
        
        return min(score, 1.0)
    
    def get_entity_info(self, entity: str) -> Optional[Dict[str, Any]]:
        """获取实体详细信息"""
        return self.knowledge_graph['entities'].get(entity)
    
    def get_related_entities(self, entity: str) -> List[str]:
        """获取相关实体"""
        relations = self.knowledge_graph['relations'].get(entity, {})
        
        related = []
        related.extend(relations.get('part_of', []))
        related.extend(relations.get('has_component', []))
        related.extend(relations.get('related_to', []))
        related.extend(relations.get('has_type', []))
        related.extend(relations.get('has_property', []))
        
        # 添加层次关系
        hierarchy = self.knowledge_graph['hierarchy'].get(entity, [])
        related.extend(hierarchy)
        
        return list(set(related))
    
    def save_knowledge_graph(self, path: str):
        """保存知识图谱"""
        try:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(self.knowledge_graph, f, ensure_ascii=False, indent=2)
            print(f"知识图谱已保存到: {path}")
        except Exception as e:
            print(f"保存知识图谱失败: {e}")
