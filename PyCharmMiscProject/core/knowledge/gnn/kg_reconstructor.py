"""
知识图谱重建模块

基于图神经网络重建和完善知识图谱。

主要功能：
1. 从文本提取实体和关系
2. 基于GNN预测新关系
3. 知识图谱补全
4. 知识图谱去噪
"""

import os
import re
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, field
import numpy as np
import logging
from collections import defaultdict

from .entity_embedder import GNNEntityEmbedder, EntityEmbeddingConfig
from .relation_reasoner import GNNRelationReasoner, RelationPredictionResult

logger = logging.getLogger(__name__)


@dataclass
class ReconstructionConfig:
    """知识图谱重建配置"""
    confidence_threshold: float = 0.6
    max_new_relations: int = 1000
    entity_extraction_method: str = 'hybrid'
    relation_prediction_batch_size: int = 256
    use_transitivity: bool = True
    use_symmetry: bool = True
    use_inverse: bool = True
    min_entity_frequency: int = 1
    max_path_length: int = 3
    dedup_threshold: float = 0.95
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'


class KnowledgeGraphReconstructor:
    """知识图谱重建器
    
    基于GNN重建和完善知识图谱，包括：
    1. 实体识别和链接
    2. 关系预测
    3. 图谱补全
    4. 图谱去噪
    
    Attributes:
        config: 配置对象
        embedder: 实体嵌入器
        reasoner: 关系推理器
    """
    
    def __init__(
        self,
        config: ReconstructionConfig,
        embedder: Optional[GNNEntityEmbedder] = None,
        reasoner: Optional[GNNRelationReasoner] = None
    ):
        self.config = config
        self.embedder = embedder
        self.reasoner = reasoner
        
        self.entities: Dict[str, Dict] = {}
        self.relations: Dict[str, Dict] = {}
        self.triples: List[Tuple[str, str, str]] = []
        
        self.entity_patterns = self._build_entity_patterns()
        self.relation_patterns = self._build_relation_patterns()
        
        self.entity_frequency: Dict[str, int] = defaultdict(int)
        self.relation_frequency: Dict[str, int] = defaultdict(int)
        
        logger.info("知识图谱重建器初始化完成")
    
    def _build_entity_patterns(self) -> Dict[str, List[str]]:
        """构建实体识别模式"""
        return {
            'sql_keyword': [
                'SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'ALTER', 'DROP',
                'JOIN', 'WHERE', 'GROUP BY', 'ORDER BY', 'HAVING', 'DISTINCT',
                'UNION', 'INTERSECT', 'EXCEPT', 'INNER', 'OUTER', 'LEFT', 'RIGHT',
                'PRIMARY KEY', 'FOREIGN KEY', 'UNIQUE', 'NOT NULL', 'CHECK',
                '选择', '插入', '更新', '删除', '创建', '修改', '连接', '查询'
            ],
            'database_concept': [
                'database', 'table', 'column', 'row', 'index', 'view', 'trigger',
                'stored procedure', 'cursor', 'transaction', 'lock', 'deadlock',
                '数据库', '表', '列', '行', '索引', '视图', '触发器', '存储过程', '游标', '事务', '锁', '死锁'
            ],
            'normalization': [
                '1NF', '2NF', '3NF', 'BCNF', '4NF', '5NF',
                'normalization', 'functional dependency', 'partial dependency', 'transitive dependency',
                '第一范式', '第二范式', '第三范式', 'BC范式', '规范化', '函数依赖', '部分依赖', '传递依赖'
            ],
            'transaction_property': [
                'ACID', 'atomicity', 'consistency', 'isolation', 'durability',
                '原子性', '一致性', '隔离性', '持久性'
            ],
            'concurrency': [
                'concurrency control', 'lock', 'shared lock', 'exclusive lock',
                'optimistic locking', 'pessimistic locking', 'isolation level',
                '并发控制', '共享锁', '排他锁', '乐观锁', '悲观锁', '隔离级别'
            ],
            'index_type': [
                'B-tree', 'B+ tree', 'hash index', 'clustered index', 'non-clustered index',
                'full-text index', 'bitmap index',
                'B树', 'B+树', '哈希索引', '聚簇索引', '非聚簇索引', '全文索引'
            ],
            'recovery': [
                'backup', 'recovery', 'log', 'checkpoint', 'WAL', 'replication',
                '备份', '恢复', '日志', '检查点', '复制'
            ]
        }
    
    def _build_relation_patterns(self) -> Dict[str, Dict]:
        """构建关系识别模式"""
        return {
            'is_a': {
                'patterns': [r'(.+?)是(.+?)的一种', r'(.+?)是一种(.+?)', r'(.+?)属于(.+?)'],
                'inverse': 'has_subtype'
            },
            'has_part': {
                'patterns': [r'(.+?)包含(.+?)', r'(.+?)包括(.+?)', r'(.+?)由(.+?)组成'],
                'inverse': 'part_of'
            },
            'uses': {
                'patterns': [r'(.+?)使用(.+?)', r'(.+?)采用(.+?)', r'(.+?)利用(.+?)'],
                'inverse': 'used_by'
            },
            'requires': {
                'patterns': [r'(.+?)需要(.+?)', r'(.+?)依赖(.+?)', r'(.+?)要求(.+?)'],
                'inverse': 'required_by'
            },
            'causes': {
                'patterns': [r'(.+?)导致(.+?)', r'(.+?)引起(.+?)', r'(.+?)产生(.+?)'],
                'inverse': 'caused_by'
            },
            'prevents': {
                'patterns': [r'(.+?)防止(.+?)', r'(.+?)避免(.+?)', r'(.+?)预防(.+?)'],
                'inverse': 'prevented_by'
            },
            'includes': {
                'patterns': [r'(.+?)包括(.+?)', r'(.+?)包含(.+?)', r'(.+?)有(.+?)'],
                'inverse': 'included_in'
            },
            'related_to': {
                'patterns': [r'(.+?)与(.+?)相关', r'(.+?)和(.+?)有关', r'(.+?)关联(.+?)'],
                'inverse': 'related_to'
            }
        }
    
    def extract_entities_from_text(
        self,
        text: str,
        use_gnn: bool = True
    ) -> List[Dict]:
        """从文本提取实体
        
        Args:
            text: 输入文本
            use_gnn: 是否使用GNN辅助识别
            
        Returns:
            提取的实体列表
        """
        entities = []
        text_lower = text.lower()
        
        for category, patterns in self.entity_patterns.items():
            for pattern in patterns:
                if pattern.lower() in text_lower:
                    entity = {
                        'name': pattern,
                        'category': category,
                        'source': 'pattern_match',
                        'confidence': 0.8
                    }
                    entities.append(entity)
                    self.entity_frequency[pattern] += 1
        
        if use_gnn and self.embedder is not None:
            gnn_entities = self._extract_entities_with_gnn(text)
            entities.extend(gnn_entities)
        
        seen = set()
        unique_entities = []
        for e in entities:
            key = e['name'].lower()
            if key not in seen:
                seen.add(key)
                unique_entities.append(e)
        
        return unique_entities
    
    def _extract_entities_with_gnn(self, text: str) -> List[Dict]:
        """使用GNN辅助提取实体"""
        entities = []
        
        if self.embedder is None:
            return entities
        
        for entity_name in self.embedder.entity2id.keys():
            if entity_name.lower() in text.lower():
                entity = {
                    'name': entity_name,
                    'category': 'gnn_identified',
                    'source': 'gnn_matching',
                    'confidence': 0.9
                }
                entities.append(entity)
                self.entity_frequency[entity_name] += 1
        
        return entities
    
    def extract_relations_from_text(
        self,
        text: str,
        entities: List[Dict]
    ) -> List[Tuple[str, str, str]]:
        """从文本提取关系
        
        Args:
            text: 输入文本
            entities: 已识别的实体列表
            
        Returns:
            提取的三元组列表
        """
        triples = []
        entity_names = [e['name'] for e in entities]
        
        for rel_type, rel_config in self.relation_patterns.items():
            for pattern in rel_config['patterns']:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                
                for match in matches:
                    groups = match.groups()
                    if len(groups) >= 2:
                        head = groups[0].strip()
                        tail = groups[1].strip()
                        
                        if head in entity_names or tail in entity_names:
                            triples.append((head, rel_type, tail))
                            self.relation_frequency[rel_type] += 1
        
        return triples
    
    def predict_new_relations(
        self,
        confidence_threshold: Optional[float] = None
    ) -> List[RelationPredictionResult]:
        """预测新关系
        
        Args:
            confidence_threshold: 置信度阈值
            
        Returns:
            预测的新关系列表
        """
        if self.reasoner is None:
            return []
        
        threshold = confidence_threshold or self.config.confidence_threshold
        new_relations = []
        
        entity_names = list(self.entities.keys())
        
        for i, entity1 in enumerate(entity_names):
            new_relations.extend(
                self.reasoner.infer_new_relations(
                    entity1,
                    confidence_threshold=threshold,
                    top_k=10
                )
            )
            
            if len(new_relations) >= self.config.max_new_relations:
                break
        
        new_relations.sort(key=lambda x: x.confidence, reverse=True)
        return new_relations[:self.config.max_new_relations]
    
    def complete_knowledge_graph(
        self,
        use_transitivity: Optional[bool] = None,
        use_symmetry: Optional[bool] = None,
        use_inverse: Optional[bool] = None
    ) -> List[Tuple[str, str, str]]:
        """知识图谱补全
        
        Args:
            use_transitivity: 是否使用传递性推理
            use_symmetry: 是否使用对称性推理
            use_inverse: 是否使用逆关系推理
            
        Returns:
            补全的三元组列表
        """
        use_transitivity = use_transitivity if use_transitivity is not None else self.config.use_transitivity
        use_symmetry = use_symmetry if use_symmetry is not None else self.config.use_symmetry
        use_inverse = use_inverse if use_inverse is not None else self.config.use_inverse
        
        new_triples = []
        
        if use_transitivity:
            new_triples.extend(self._apply_transitivity())
        
        if use_symmetry:
            new_triples.extend(self._apply_symmetry())
        
        if use_inverse:
            new_triples.extend(self._apply_inverse())
        
        unique_triples = list(set(new_triples) - set(self.triples))
        
        return unique_triples
    
    def _apply_transitivity(self) -> List[Tuple[str, str, str]]:
        """应用传递性推理"""
        new_triples = []
        
        transitive_relations = ['is_a', 'part_of', 'requires', 'causes']
        
        for rel in transitive_relations:
            rel_triples = [(h, t) for h, r, t in self.triples if r == rel]
            
            for h1, t1 in rel_triples:
                for h2, t2 in rel_triples:
                    if t1 == h2:
                        new_triple = (h1, rel, t2)
                        if new_triple not in self.triples:
                            new_triples.append(new_triple)
        
        return new_triples
    
    def _apply_symmetry(self) -> List[Tuple[str, str, str]]:
        """应用对称性推理"""
        new_triples = []
        
        symmetric_relations = ['related_to', 'similar_to', 'equivalent_to']
        
        for rel in symmetric_relations:
            for h, r, t in self.triples:
                if r == rel:
                    new_triple = (t, rel, h)
                    if new_triple not in self.triples:
                        new_triples.append(new_triple)
        
        return new_triples
    
    def _apply_inverse(self) -> List[Tuple[str, str, str]]:
        """应用逆关系推理"""
        new_triples = []
        
        for rel_type, rel_config in self.relation_patterns.items():
            inverse_rel = rel_config.get('inverse')
            if inverse_rel:
                for h, r, t in self.triples:
                    if r == rel_type:
                        new_triple = (t, inverse_rel, h)
                        if new_triple not in self.triples:
                            new_triples.append(new_triple)
        
        return new_triples
    
    def denoise_knowledge_graph(
        self,
        confidence_threshold: Optional[float] = None
    ) -> List[Tuple[str, str, str]]:
        """知识图谱去噪
        
        Args:
            confidence_threshold: 置信度阈值
            
        Returns:
            需要移除的三元组列表
        """
        if self.embedder is None:
            return []
        
        threshold = confidence_threshold or self.config.confidence_threshold
        noisy_triples = []
        
        for triple in self.triples:
            head, relation, tail = triple
            
            score = self.embedder.compute_triple_score(head, relation, tail)
            confidence = torch.sigmoid(torch.tensor(score)).item()
            
            if confidence < threshold:
                noisy_triples.append(triple)
        
        return noisy_triples
    
    def build_from_documents(
        self,
        documents: List[str],
        existing_entities: Optional[Dict[str, Dict]] = None,
        existing_relations: Optional[Dict[str, Dict]] = None,
        existing_triples: Optional[List[Tuple[str, str, str]]] = None
    ):
        """从文档构建知识图谱
        
        Args:
            documents: 文档列表
            existing_entities: 已有实体
            existing_relations: 已有关系
            existing_triples: 已有三元组
        """
        self.entities = existing_entities or {}
        self.relations = existing_relations or {}
        self.triples = existing_triples or []
        
        all_entities = []
        all_triples = []
        
        for doc in documents:
            entities = self.extract_entities_from_text(doc)
            all_entities.extend(entities)
            
            triples = self.extract_relations_from_text(doc, entities)
            all_triples.extend(triples)
        
        for entity in all_entities:
            name = entity['name']
            if name not in self.entities:
                self.entities[name] = entity
        
        for head, relation, tail in all_triples:
            if relation not in self.relations:
                self.relations[relation] = {
                    'name': relation,
                    'type': 'extracted'
                }
            
            triple = (head, relation, tail)
            if triple not in self.triples:
                self.triples.append(triple)
        
        logger.info(f"从文档构建知识图谱完成: {len(self.entities)}个实体, {len(self.relations)}个关系, {len(self.triples)}个三元组")
    
    def reconstruct(
        self,
        use_gnn_prediction: bool = True,
        use_completion: bool = True,
        use_denoising: bool = True
    ) -> Dict[str, Any]:
        """重建知识图谱
        
        Args:
            use_gnn_prediction: 是否使用GNN预测新关系
            use_completion: 是否进行图谱补全
            use_denoising: 是否进行图谱去噪
            
        Returns:
            重建结果统计
        """
        stats = {
            'original_entities': len(self.entities),
            'original_relations': len(self.relations),
            'original_triples': len(self.triples),
            'new_triples_from_gnn': 0,
            'new_triples_from_completion': 0,
            'removed_triples': 0
        }
        
        if use_gnn_prediction and self.reasoner is not None:
            new_relations = self.predict_new_relations()
            for result in new_relations:
                triple = (result.head_entity, result.relation, result.tail_entity)
                if triple not in self.triples:
                    self.triples.append(triple)
                    stats['new_triples_from_gnn'] += 1
        
        if use_completion:
            new_triples = self.complete_knowledge_graph()
            self.triples.extend(new_triples)
            stats['new_triples_from_completion'] = len(new_triples)
        
        if use_denoising:
            noisy_triples = self.denoise_knowledge_graph()
            for triple in noisy_triples:
                if triple in self.triples:
                    self.triples.remove(triple)
            stats['removed_triples'] = len(noisy_triples)
        
        stats['final_entities'] = len(self.entities)
        stats['final_relations'] = len(self.relations)
        stats['final_triples'] = len(self.triples)
        
        logger.info(f"知识图谱重建完成: {stats}")
        
        return stats
    
    def export_knowledge_graph(
        self,
        output_path: str,
        format: str = 'json'
    ):
        """导出知识图谱
        
        Args:
            output_path: 输出路径
            format: 导出格式 ('json', 'ttl', 'nt')
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        if format == 'json':
            data = {
                'entities': self.entities,
                'relations': self.relations,
                'triples': [
                    {'head': h, 'relation': r, 'tail': t}
                    for h, r, t in self.triples
                ]
            }
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        
        elif format == 'ttl':
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write('@prefix kg: <http://example.org/kg/> .\n\n')
                for h, r, t in self.triples:
                    f.write(f'kg:{h} kg:{r} kg:{t} .\n')
        
        elif format == 'nt':
            with open(output_path, 'w', encoding='utf-8') as f:
                for h, r, t in self.triples:
                    f.write(f'<http://example.org/kg/{h}> <http://example.org/kg/{r}> <http://example.org/kg/{t}> .\n')
        
        logger.info(f"知识图谱导出到: {output_path}")
    
    def get_entity_neighbors(
        self,
        entity: str,
        depth: int = 1
    ) -> Dict[str, List[Tuple[str, str]]]:
        """获取实体的邻居节点
        
        Args:
            entity: 实体名称
            depth: 搜索深度
            
        Returns:
            邻居节点字典
        """
        neighbors = defaultdict(list)
        
        for h, r, t in self.triples:
            if h == entity:
                neighbors[t].append((r, 'outgoing'))
            if t == entity:
                neighbors[h].append((r, 'incoming'))
        
        if depth > 1:
            all_neighbors = dict(neighbors)
            for neighbor in list(neighbors.keys()):
                sub_neighbors = self.get_entity_neighbors(neighbor, depth - 1)
                for sub_neighbor, relations in sub_neighbors.items():
                    if sub_neighbor != entity and sub_neighbor not in all_neighbors:
                        all_neighbors[sub_neighbor] = relations
            neighbors = all_neighbors
        
        return dict(neighbors)
    
    def get_entity_context(
        self,
        entity: str,
        context_size: int = 3
    ) -> str:
        """获取实体的上下文描述
        
        Args:
            entity: 实体名称
            context_size: 上下文大小
            
        Returns:
            上下文描述
        """
        neighbors = self.get_entity_neighbors(entity, depth=1)
        
        context_parts = [f"实体: {entity}"]
        
        outgoing = []
        incoming = []
        
        for neighbor, relations in neighbors.items():
            for rel, direction in relations:
                if direction == 'outgoing':
                    outgoing.append(f"{rel} -> {neighbor}")
                else:
                    incoming.append(f"{neighbor} -> {rel}")
        
        if outgoing:
            context_parts.append("出边关系: " + ", ".join(outgoing[:context_size]))
        if incoming:
            context_parts.append("入边关系: " + ", ".join(incoming[:context_size]))
        
        return "; ".join(context_parts)
