"""
GNN增强知识图谱

整合GNN实体嵌入、关系推理和知识图谱重建功能，
提供统一的知识图谱接口。

主要功能：
1. 实体识别与嵌入
2. 关系推理与预测
3. 知识图谱构建与补全
4. 查询与检索
"""

import os
import json
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Set, Union
from dataclasses import dataclass, field
import logging
from collections import defaultdict

from .gnn_models import KnowledgeGraphEncoder
from .entity_embedder import GNNEntityEmbedder, EntityEmbeddingConfig
from .relation_reasoner import GNNRelationReasoner, MultiHopReasoner, RelationPredictionResult
from .kg_reconstructor import KnowledgeGraphReconstructor, ReconstructionConfig

logger = logging.getLogger(__name__)


@dataclass
class GNNKGConfig:
    """GNN知识图谱配置"""
    embedding_dim: int = 256
    hidden_dim: int = 512
    num_layers: int = 3
    num_heads: int = 8
    dropout: float = 0.1
    gnn_type: str = 'rgcn'
    scoring_func: str = 'distmult'
    
    max_hops: int = 3
    path_limit: int = 100
    
    confidence_threshold: float = 0.6
    max_new_relations: int = 1000
    
    learning_rate: float = 0.001
    weight_decay: float = 1e-5
    batch_size: int = 512
    num_epochs: int = 100
    
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    checkpoint_path: Optional[str] = None
    
    auto_rebuild: bool = True
    use_pretrained_embeddings: bool = True


class GNNKnowledgeGraph:
    """GNN增强知识图谱
    
    整合了图神经网络的知识图谱系统，提供：
    1. 高质量的实体嵌入
    2. 多跳关系推理
    3. 知识图谱补全
    4. 实体识别增强
    
    Attributes:
        config: 配置对象
        embedder: 实体嵌入器
        reasoner: 关系推理器
        reconstructor: 知识图谱重建器
    """
    
    def __init__(
        self,
        config: Optional[GNNKGConfig] = None,
        kg_path: Optional[str] = None,
        pretrained_embeddings: Optional[Dict[str, np.ndarray]] = None
    ):
        """初始化GNN知识图谱
        
        Args:
            config: 配置对象
            kg_path: 知识图谱文件路径
            pretrained_embeddings: 预训练嵌入
        """
        self.config = config or GNNKGConfig()
        
        self.entities: Dict[str, Dict] = {}
        self.relations: Dict[str, Dict] = {}
        self.triples: List[Tuple[str, str, str]] = []
        
        self.entity2id: Dict[str, int] = {}
        self.relation2id: Dict[str, int] = {}
        self.id2entity: Dict[int, str] = {}
        self.id2relation: Dict[int, str] = {}
        
        self.embedder: Optional[GNNEntityEmbedder] = None
        self.reasoner: Optional[GNNRelationReasoner] = None
        self.reconstructor: Optional[KnowledgeGraphReconstructor] = None
        
        self._initialized = False
        
        if kg_path and os.path.exists(kg_path):
            self.load_knowledge_graph(kg_path)
        
        if pretrained_embeddings and self.entities:
            self._initialize_with_pretrained(pretrained_embeddings)
        
        logger.info(f"GNN知识图谱初始化完成")
    
    def add_entity(
        self,
        name: str,
        category: str = 'unknown',
        attributes: Optional[Dict] = None,
        definition: str = ''
    ) -> int:
        """添加实体
        
        Args:
            name: 实体名称
            category: 实体类别
            attributes: 实体属性
            definition: 实体定义
            
        Returns:
            实体ID
        """
        if name not in self.entities:
            entity_id = len(self.entities)
            self.entities[name] = {
                'name': name,
                'category': category,
                'attributes': attributes or {},
                'definition': definition
            }
            self.entity2id[name] = entity_id
            self.id2entity[entity_id] = name
        else:
            entity_id = self.entity2id[name]
            self.entities[name].update({
                'category': category,
                'attributes': attributes or {},
                'definition': definition
            })
        
        return entity_id
    
    def add_relation(
        self,
        name: str,
        relation_type: str = 'generic',
        inverse: Optional[str] = None,
        attributes: Optional[Dict] = None
    ) -> int:
        """添加关系
        
        Args:
            name: 关系名称
            relation_type: 关系类型
            inverse: 逆关系名称
            attributes: 关系属性
            
        Returns:
            关系ID
        """
        if name not in self.relations:
            relation_id = len(self.relations)
            self.relations[name] = {
                'name': name,
                'type': relation_type,
                'inverse': inverse,
                'attributes': attributes or {}
            }
            self.relation2id[name] = relation_id
            self.id2relation[relation_id] = name
        else:
            relation_id = self.relation2id[name]
        
        return relation_id
    
    def add_triple(
        self,
        head: str,
        relation: str,
        tail: str,
        weight: float = 1.0
    ) -> bool:
        """添加三元组
        
        Args:
            head: 头实体
            relation: 关系
            tail: 尾实体
            weight: 权重
            
        Returns:
            是否成功添加
        """
        if head not in self.entities:
            self.add_entity(head)
        if tail not in self.entities:
            self.add_entity(tail)
        if relation not in self.relations:
            self.add_relation(relation)
        
        triple = (head, relation, tail)
        if triple not in self.triples:
            self.triples.append(triple)
            return True
        return False
    
    def add_triples(self, triples: List[Tuple[str, str, str]]):
        """批量添加三元组
        
        Args:
            triples: 三元组列表
        """
        for head, relation, tail in triples:
            self.add_triple(head, relation, tail)
        
        logger.info(f"添加了 {len(triples)} 个三元组")
    
    def build_from_existing_kg(
        self,
        entities: Dict[str, Dict],
        relations: Dict[str, Dict],
        triples: List[Tuple[str, str, str]]
    ):
        """从现有知识图谱构建
        
        Args:
            entities: 实体字典
            relations: 关系字典
            triples: 三元组列表
        """
        self.entities = entities.copy()
        self.relations = relations.copy()
        self.triples = triples.copy()
        
        self.entity2id = {name: i for i, name in enumerate(entities.keys())}
        self.id2entity = {i: name for name, i in self.entity2id.items()}
        
        self.relation2id = {name: i for i, name in enumerate(relations.keys())}
        self.id2relation = {i: name for name, i in self.relation2id.items()}
        
        logger.info(f"从现有知识图谱构建: {len(self.entities)}个实体, {len(self.relations)}个关系, {len(self.triples)}个三元组")
    
    def initialize_gnn(self):
        """初始化GNN组件"""
        if not self.entities or not self.relations:
            logger.warning("无法初始化GNN: 缺少实体或关系")
            return
        
        embedding_config = EntityEmbeddingConfig(
            embedding_dim=self.config.embedding_dim,
            hidden_dim=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            num_heads=self.config.num_heads,
            dropout=self.config.dropout,
            gnn_type=self.config.gnn_type,
            scoring_func=self.config.scoring_func,
            device=self.config.device
        )
        
        self.embedder = GNNEntityEmbedder(
            config=embedding_config,
            entity2id=self.entity2id.copy(),
            relation2id=self.relation2id.copy()
        )
        
        self.reasoner = GNNRelationReasoner(
            embedder=self.embedder,
            hidden_dim=self.config.hidden_dim,
            dropout=self.config.dropout
        )
        
        self.reasoner.build_from_triples(self.triples)
        
        reconstruction_config = ReconstructionConfig(
            confidence_threshold=self.config.confidence_threshold,
            max_new_relations=self.config.max_new_relations,
            device=self.config.device
        )
        
        self.reconstructor = KnowledgeGraphReconstructor(
            config=reconstruction_config,
            embedder=self.embedder,
            reasoner=self.reasoner
        )
        
        self.reconstructor.entities = self.entities.copy()
        self.reconstructor.relations = self.relations.copy()
        self.reconstructor.triples = self.triples.copy()
        
        self._initialized = True
        logger.info("GNN组件初始化完成")
    
    def _initialize_with_pretrained(self, embeddings: Dict[str, np.ndarray]):
        """使用预训练嵌入初始化"""
        for entity_name in embeddings.keys():
            if entity_name not in self.entities:
                self.add_entity(entity_name)
        
        self.initialize_gnn()
        
        if self.embedder is not None:
            self.embedder._load_pretrained_embeddings(embeddings)
    
    def get_entity_embedding(self, entity: str) -> Optional[np.ndarray]:
        """获取实体嵌入
        
        Args:
            entity: 实体名称
            
        Returns:
            实体嵌入向量
        """
        if not self._initialized:
            self.initialize_gnn()
        
        if self.embedder is None:
            return None
        
        embedding = self.embedder.get_entity_embedding(entity)
        if embedding is not None:
            return embedding.cpu().numpy()
        return None
    
    def get_relation_embedding(self, relation: str) -> Optional[np.ndarray]:
        """获取关系嵌入
        
        Args:
            relation: 关系名称
            
        Returns:
            关系嵌入向量
        """
        if not self._initialized:
            self.initialize_gnn()
        
        if self.embedder is None:
            return None
        
        embedding = self.embedder.get_relation_embedding(relation)
        if embedding is not None:
            return embedding.cpu().numpy()
        return None
    
    def identify_entities(
        self,
        text: str,
        use_gnn: bool = True,
        threshold: float = 0.5
    ) -> List[Dict]:
        """识别文本中的实体
        
        Args:
            text: 输入文本
            use_gnn: 是否使用GNN增强
            threshold: 相似度阈值
            
        Returns:
            识别的实体列表
        """
        identified = []
        text_lower = text.lower()
        
        for entity_name, entity_data in self.entities.items():
            if entity_name.lower() in text_lower:
                identified.append({
                    'name': entity_name,
                    'category': entity_data.get('category', 'unknown'),
                    'match_type': 'exact',
                    'confidence': 1.0
                })
        
        if use_gnn and self._initialized and self.embedder is not None:
            try:
                from core.utils.embedding_model_manager import get_embedding_model
                model = get_embedding_model('BAAI/bge-large-zh')
                text_embedding = model.encode([text])[0]
                
                all_embeddings = self.embedder.get_all_entity_embeddings()
                if all_embeddings is not None:
                    from sklearn.metrics.pairwise import cosine_similarity
                    similarities = cosine_similarity([text_embedding], all_embeddings)[0]
                    
                    for i, sim in enumerate(similarities):
                        if sim >= threshold:
                            entity_name = self.id2entity.get(i)
                            if entity_name and not any(e['name'] == entity_name for e in identified):
                                identified.append({
                                    'name': entity_name,
                                    'category': self.entities[entity_name].get('category', 'unknown'),
                                    'match_type': 'semantic',
                                    'confidence': float(sim)
                                })
            except Exception as e:
                logger.warning(f"语义实体识别失败: {e}")
        
        identified.sort(key=lambda x: x['confidence'], reverse=True)
        return identified
    
    def get_related_entities(
        self,
        entity: str,
        relation_type: Optional[str] = None,
        depth: int = 1
    ) -> List[Dict]:
        """获取相关实体
        
        Args:
            entity: 实体名称
            relation_type: 关系类型过滤
            depth: 搜索深度
            
        Returns:
            相关实体列表
        """
        if entity not in self.entities:
            return []
        
        related = []
        visited = {entity}
        queue = [(entity, 0)]
        
        while queue:
            current, current_depth = queue.pop(0)
            
            if current_depth >= depth:
                continue
            
            for h, r, t in self.triples:
                neighbor = None
                direction = None
                
                if h == current:
                    neighbor = t
                    direction = 'outgoing'
                elif t == current:
                    neighbor = h
                    direction = 'incoming'
                
                if neighbor and neighbor not in visited:
                    if relation_type and r != relation_type:
                        continue
                    
                    related.append({
                        'name': neighbor,
                        'relation': r,
                        'direction': direction,
                        'depth': current_depth + 1,
                        'category': self.entities.get(neighbor, {}).get('category', 'unknown')
                    })
                    
                    visited.add(neighbor)
                    queue.append((neighbor, current_depth + 1))
        
        return related
    
    def reason_relation(
        self,
        entity1: str,
        entity2: str,
        max_hops: Optional[int] = None
    ) -> List[RelationPredictionResult]:
        """推理两个实体之间的关系
        
        Args:
            entity1: 第一个实体
            entity2: 第二个实体
            max_hops: 最大跳数
            
        Returns:
            推理结果列表
        """
        if not self._initialized:
            self.initialize_gnn()
        
        if self.reasoner is None:
            return []
        
        max_hops = max_hops or self.config.max_hops
        return self.reasoner.reason_multi_hop(entity1, entity2, max_hops)
    
    def predict_relation(
        self,
        head: str,
        tail: str,
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """预测两个实体之间的关系
        
        Args:
            head: 头实体
            tail: 尾实体
            top_k: 返回数量
            
        Returns:
            预测的关系和得分列表
        """
        if not self._initialized:
            self.initialize_gnn()
        
        if self.reasoner is None:
            return []
        
        return self.reasoner.predict_relation(head, tail, top_k)
    
    def predict_tail_entities(
        self,
        head: str,
        relation: str,
        top_k: int = 10
    ) -> List[Tuple[str, float]]:
        """预测尾实体
        
        Args:
            head: 头实体
            relation: 关系
            top_k: 返回数量
            
        Returns:
            预测的尾实体和得分列表
        """
        if not self._initialized:
            self.initialize_gnn()
        
        if self.reasoner is None:
            return []
        
        return self.reasoner.predict_tail_entities(head, relation, top_k)
    
    def complete_knowledge_graph(
        self,
        use_gnn: bool = True,
        use_rules: bool = True
    ) -> Dict[str, Any]:
        """补全知识图谱
        
        Args:
            use_gnn: 是否使用GNN预测
            use_rules: 是否使用规则推理
            
        Returns:
            补全统计
        """
        if not self._initialized:
            self.initialize_gnn()
        
        stats = {
            'original_triples': len(self.triples),
            'new_triples_gnn': 0,
            'new_triples_rules': 0
        }
        
        if use_gnn and self.reconstructor is not None:
            new_relations = self.reconstructor.predict_new_relations()
            for result in new_relations:
                triple = (result.head_entity, result.relation, result.tail_entity)
                if triple not in self.triples:
                    self.triples.append(triple)
                    stats['new_triples_gnn'] += 1
        
        if use_rules and self.reconstructor is not None:
            new_triples = self.reconstructor.complete_knowledge_graph()
            for triple in new_triples:
                if triple not in self.triples:
                    self.triples.append(triple)
                    stats['new_triples_rules'] += 1
        
        stats['final_triples'] = len(self.triples)
        
        if self.reasoner is not None:
            self.reasoner.build_from_triples(self.triples)
        
        logger.info(f"知识图谱补全完成: {stats}")
        return stats
    
    def compute_entity_similarity(
        self,
        entity1: str,
        entity2: str
    ) -> float:
        """计算实体相似度
        
        Args:
            entity1: 第一个实体
            entity2: 第二个实体
            
        Returns:
            相似度分数
        """
        if not self._initialized:
            self.initialize_gnn()
        
        if self.embedder is None:
            return 0.0
        
        return self.embedder.compute_entity_similarity(entity1, entity2)
    
    def find_similar_entities(
        self,
        entity: str,
        top_k: int = 10
    ) -> List[Tuple[str, float]]:
        """查找相似实体
        
        Args:
            entity: 目标实体
            top_k: 返回数量
            
        Returns:
            相似实体列表
        """
        if not self._initialized:
            self.initialize_gnn()
        
        if self.embedder is None:
            return []
        
        return self.embedder.find_similar_entities(entity, top_k)
    
    def get_entity_context(
        self,
        entity: str,
        include_definition: bool = True,
        include_relations: bool = True,
        max_relations: int = 5
    ) -> str:
        """获取实体的上下文描述
        
        Args:
            entity: 实体名称
            include_definition: 是否包含定义
            include_relations: 是否包含关系
            max_relations: 最大关系数量
            
        Returns:
            上下文描述
        """
        if entity not in self.entities:
            return f"未知实体: {entity}"
        
        parts = []
        entity_data = self.entities[entity]
        
        parts.append(f"实体: {entity}")
        
        if include_definition and entity_data.get('definition'):
            parts.append(f"定义: {entity_data['definition']}")
        
        if entity_data.get('category'):
            parts.append(f"类别: {entity_data['category']}")
        
        if include_relations:
            related = self.get_related_entities(entity, depth=1)
            if related:
                relations = []
                for r in related[:max_relations]:
                    if r['direction'] == 'outgoing':
                        relations.append(f"{r['relation']} -> {r['name']}")
                    else:
                        relations.append(f"{r['name']} -> {r['relation']}")
                parts.append(f"关系: {', '.join(relations)}")
        
        return "; ".join(parts)
    
    def save(self, path: str):
        """保存知识图谱
        
        Args:
            path: 保存路径
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        data = {
            'entities': self.entities,
            'relations': self.relations,
            'triples': [
                {'head': h, 'relation': r, 'tail': t}
                for h, r, t in self.triples
            ],
            'config': self.config.__dict__
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        if self.embedder is not None:
            embedder_path = path.replace('.json', '_embedder.pt')
            self.embedder.save(embedder_path)
        
        logger.info(f"知识图谱保存到: {path}")
    
    def load(self, path: str):
        """加载知识图谱
        
        Args:
            path: 文件路径
        """
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.entities = data.get('entities', {})
        self.relations = data.get('relations', {})
        self.triples = [
            (t['head'], t['relation'], t['tail'])
            for t in data.get('triples', [])
        ]
        
        self.entity2id = {name: i for i, name in enumerate(self.entities.keys())}
        self.id2entity = {i: name for name, i in self.entity2id.items()}
        
        self.relation2id = {name: i for i, name in enumerate(self.relations.keys())}
        self.id2relation = {i: name for name, i in self.relation2id.items()}
        
        embedder_path = path.replace('.json', '_embedder.pt')
        if os.path.exists(embedder_path):
            self.embedder = GNNEntityEmbedder.load(embedder_path)
            if self.reasoner is not None:
                self.reasoner.embedder = self.embedder
                self.reasoner.build_from_triples(self.triples)
        
        logger.info(f"知识图谱从 {path} 加载完成")
    
    def load_knowledge_graph(self, path: str):
        """加载知识图谱文件"""
        self.load(path)
    
    def export_embeddings(self, output_path: str):
        """导出实体嵌入
        
        Args:
            output_path: 输出路径
        """
        if self.embedder is not None:
            self.embedder.export_embeddings(output_path)
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取知识图谱统计信息
        
        Returns:
            统计信息字典
        """
        stats = {
            'num_entities': len(self.entities),
            'num_relations': len(self.relations),
            'num_triples': len(self.triples),
            'gnn_initialized': self._initialized,
            'entity_categories': defaultdict(int),
            'relation_types': defaultdict(int)
        }
        
        for entity_data in self.entities.values():
            category = entity_data.get('category', 'unknown')
            stats['entity_categories'][category] += 1
        
        for relation_data in self.relations.values():
            rel_type = relation_data.get('type', 'unknown')
            stats['relation_types'][rel_type] += 1
        
        stats['entity_categories'] = dict(stats['entity_categories'])
        stats['relation_types'] = dict(stats['relation_types'])
        
        return stats
    
    def __repr__(self) -> str:
        return f"GNNKnowledgeGraph(entities={len(self.entities)}, relations={len(self.relations)}, triples={len(self.triples)})"
