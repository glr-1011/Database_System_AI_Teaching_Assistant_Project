"""
GNN实体嵌入模块

使用图神经网络学习实体的嵌入表示，捕获图结构信息和实体间关系。

主要功能：
1. 从知识图谱构建图数据
2. 使用GNN编码器学习实体嵌入
3. 支持预训练和微调
4. 实体相似度计算
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
import numpy as np
import logging
from collections import defaultdict

from .gnn_models import KnowledgeGraphEncoder, GraphEncoder

logger = logging.getLogger(__name__)


@dataclass
class EntityEmbeddingConfig:
    """实体嵌入配置"""
    embedding_dim: int = 256
    hidden_dim: int = 512
    num_layers: int = 3
    num_heads: int = 8
    dropout: float = 0.1
    gnn_type: str = 'rgcn'
    scoring_func: str = 'distmult'
    margin: float = 1.0
    learning_rate: float = 0.001
    weight_decay: float = 1e-5
    batch_size: int = 512
    num_epochs: int = 100
    num_neg_samples: int = 10
    use_entity_features: bool = True
    entity_feature_dim: Optional[int] = None
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    checkpoint_path: Optional[str] = None


class GNNEntityEmbedder(nn.Module):
    """GNN实体嵌入器
    
    使用图神经网络学习实体的嵌入表示，能够：
    1. 捕获图结构信息
    2. 学习实体间的关系
    3. 支持多跳推理
    4. 提供高质量的实体嵌入
    
    Attributes:
        config: 配置对象
        encoder: 知识图谱编码器
        entity2id: 实体到ID的映射
        relation2id: 关系到ID的映射
    """
    
    def __init__(
        self,
        config: EntityEmbeddingConfig,
        entity2id: Optional[Dict[str, int]] = None,
        relation2id: Optional[Dict[str, int]] = None,
        pretrained_embeddings: Optional[Dict[str, np.ndarray]] = None
    ):
        super().__init__()
        self.config = config
        self.device = torch.device(config.device)
        
        self.entity2id = entity2id or {}
        self.relation2id = relation2id or {}
        self.id2entity = {v: k for k, v in self.entity2id.items()}
        self.id2relation = {v: k for k, v in self.relation2id.items()}
        
        self.num_entities = len(self.entity2id)
        self.num_relations = len(self.relation2id)
        
        self._build_model()
        
        if pretrained_embeddings is not None:
            self._load_pretrained_embeddings(pretrained_embeddings)
        
        self.to(self.device)
        
        logger.info(f"GNN实体嵌入器初始化完成: {self.num_entities}个实体, {self.num_relations}个关系")
    
    def _build_model(self):
        """构建模型"""
        if self.num_entities == 0:
            self.encoder = None
            return
        
        self.encoder = KnowledgeGraphEncoder(
            num_entities=self.num_entities,
            num_relations=self.num_relations,
            embedding_dim=self.config.embedding_dim,
            hidden_dim=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            num_heads=self.config.num_heads,
            dropout=self.config.dropout,
            use_entity_features=self.config.use_entity_features,
            entity_feature_dim=self.config.entity_feature_dim
        )
        
        self.entity_feature_proj = None
        if self.config.use_entity_features and self.config.entity_feature_dim:
            self.entity_feature_proj = nn.Linear(
                self.config.entity_feature_dim,
                self.config.embedding_dim
            )
    
    def _load_pretrained_embeddings(self, embeddings: Dict[str, np.ndarray]):
        """加载预训练嵌入"""
        if self.encoder is None:
            return
        
        with torch.no_grad():
            for entity, emb in embeddings.items():
                if entity in self.entity2id:
                    entity_id = self.entity2id[entity]
                    if isinstance(emb, np.ndarray):
                        emb = torch.from_numpy(emb).float()
                    self.encoder.entity_embeddings.weight[entity_id] = emb
        
        logger.info(f"加载了 {len(embeddings)} 个预训练实体嵌入")
    
    def forward(
        self,
        entity_ids: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        entity_features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播
        
        Args:
            entity_ids: 实体ID张量
            edge_index: 边索引 [2, num_edges]
            edge_type: 边类型 [num_edges]
            entity_features: 实体特征
            
        Returns:
            entity_embeddings: 实体嵌入
            relation_embeddings: 关系嵌入
        """
        if self.encoder is None:
            raise ValueError("模型未初始化，请先添加实体和关系")
        
        return self.encoder(entity_ids, edge_index, edge_type, entity_features)
    
    def get_entity_embedding(self, entity: Union[str, int]) -> Optional[torch.Tensor]:
        """获取实体嵌入
        
        Args:
            entity: 实体名称或ID
            
        Returns:
            实体嵌入向量
        """
        if self.encoder is None:
            return None
        
        if isinstance(entity, str):
            if entity not in self.entity2id:
                return None
            entity_id = self.entity2id[entity]
        else:
            entity_id = entity
        
        if entity_id >= self.num_entities:
            return None
        
        return self.encoder.get_entity_embedding(entity_id).squeeze(0).detach()
    
    def get_relation_embedding(self, relation: Union[str, int]) -> Optional[torch.Tensor]:
        """获取关系嵌入
        
        Args:
            relation: 关系名称或ID
            
        Returns:
            关系嵌入向量
        """
        if self.encoder is None:
            return None
        
        if isinstance(relation, str):
            if relation not in self.relation2id:
                return None
            relation_id = self.relation2id[relation]
        else:
            relation_id = relation
        
        if relation_id >= self.num_relations:
            return None
        
        return self.encoder.get_relation_embedding(relation_id).squeeze(0).detach()
    
    def compute_entity_similarity(
        self,
        entity1: Union[str, int],
        entity2: Union[str, int],
        metric: str = 'cosine'
    ) -> float:
        """计算实体相似度
        
        Args:
            entity1: 第一个实体
            entity2: 第二个实体
            metric: 相似度度量 ('cosine', 'euclidean', 'dot')
            
        Returns:
            相似度分数
        """
        emb1 = self.get_entity_embedding(entity1)
        emb2 = self.get_entity_embedding(entity2)
        
        if emb1 is None or emb2 is None:
            return 0.0
        
        if metric == 'cosine':
            similarity = F.cosine_similarity(emb1.unsqueeze(0), emb2.unsqueeze(0)).item()
        elif metric == 'euclidean':
            similarity = -torch.norm(emb1 - emb2, p=2).item()
        elif metric == 'dot':
            similarity = torch.dot(emb1, emb2).item()
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        return similarity
    
    def find_similar_entities(
        self,
        entity: Union[str, int],
        top_k: int = 10,
        exclude_self: bool = True
    ) -> List[Tuple[str, float]]:
        """查找相似实体
        
        Args:
            entity: 目标实体
            top_k: 返回数量
            exclude_self: 是否排除自身
            
        Returns:
            相似实体列表 [(entity_name, similarity), ...]
        """
        if self.encoder is None:
            return []
        
        target_emb = self.get_entity_embedding(entity)
        if target_emb is None:
            return []
        
        target_id = self.entity2id.get(entity) if isinstance(entity, str) else entity
        
        all_embeddings = self.encoder.entity_embeddings.weight.data
        
        similarities = F.cosine_similarity(
            target_emb.unsqueeze(0),
            all_embeddings
        )
        
        top_indices = torch.argsort(similarities, descending=True)[:top_k + 1]
        
        results = []
        for idx in top_indices:
            idx = idx.item()
            if exclude_self and idx == target_id:
                continue
            
            entity_name = self.id2entity.get(idx, f"entity_{idx}")
            similarity = similarities[idx].item()
            results.append((entity_name, similarity))
            
            if len(results) >= top_k:
                break
        
        return results
    
    def add_entities(self, entities: List[str]) -> Dict[str, int]:
        """添加新实体
        
        Args:
            entities: 实体名称列表
            
        Returns:
            新添加的实体ID映射
        """
        new_entity2id = {}
        for entity in entities:
            if entity not in self.entity2id:
                entity_id = self.num_entities
                self.entity2id[entity] = entity_id
                self.id2entity[entity_id] = entity
                self.num_entities += 1
                new_entity2id[entity] = entity_id
        
        if new_entity2id:
            self._rebuild_model()
        
        return new_entity2id
    
    def add_relations(self, relations: List[str]) -> Dict[str, int]:
        """添加新关系
        
        Args:
            relations: 关系名称列表
            
        Returns:
            新添加的关系ID映射
        """
        new_relation2id = {}
        for relation in relations:
            if relation not in self.relation2id:
                relation_id = self.num_relations
                self.relation2id[relation] = relation_id
                self.id2relation[relation_id] = relation
                self.num_relations += 1
                new_relation2id[relation] = relation_id
        
        if new_relation2id:
            self._rebuild_model()
        
        return new_relation2id
    
    def _rebuild_model(self):
        """重建模型（当实体或关系数量变化时）"""
        old_state = None
        if self.encoder is not None:
            old_state = {
                'entity_embeddings': self.encoder.entity_embeddings.weight.data.clone(),
                'relation_embeddings': self.encoder.relation_embeddings.weight.data.clone()
            }
        
        self._build_model()
        
        if old_state is not None and self.encoder is not None:
            with torch.no_grad():
                min_entities = min(old_state['entity_embeddings'].size(0), self.num_entities)
                min_relations = min(old_state['relation_embeddings'].size(0), self.num_relations)
                
                self.encoder.entity_embeddings.weight.data[:min_entities] = \
                    old_state['entity_embeddings'][:min_entities]
                self.encoder.relation_embeddings.weight.data[:min_relations] = \
                    old_state['relation_embeddings'][:min_relations]
    
    def build_graph_from_kg(
        self,
        triples: List[Tuple[str, str, str]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """从知识图谱三元组构建图数据
        
        Args:
            triples: 三元组列表 [(head, relation, tail), ...]
            
        Returns:
            entity_ids: 实体ID张量
            edge_index: 边索引
            edge_type: 边类型
        """
        edges = []
        edge_types = []
        
        for head, relation, tail in triples:
            if head in self.entity2id and tail in self.entity2id and relation in self.relation2id:
                head_id = self.entity2id[head]
                tail_id = self.entity2id[tail]
                relation_id = self.relation2id[relation]
                
                edges.append([head_id, tail_id])
                edge_types.append(relation_id)
        
        if not edges:
            entity_ids = torch.arange(self.num_entities, device=self.device)
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=self.device)
            edge_type = torch.zeros(0, dtype=torch.long, device=self.device)
            return entity_ids, edge_index, edge_type
        
        edge_index = torch.tensor(edges, dtype=torch.long, device=self.device).t()
        edge_type = torch.tensor(edge_types, dtype=torch.long, device=self.device)
        entity_ids = torch.arange(self.num_entities, device=self.device)
        
        return entity_ids, edge_index, edge_type
    
    def compute_triple_score(
        self,
        head: Union[str, int],
        relation: Union[str, int],
        tail: Union[str, int]
    ) -> float:
        """计算三元组得分
        
        Args:
            head: 头实体
            relation: 关系
            tail: 尾实体
            
        Returns:
            三元组得分
        """
        head_emb = self.get_entity_embedding(head)
        rel_emb = self.get_relation_embedding(relation)
        tail_emb = self.get_entity_embedding(tail)
        
        if head_emb is None or rel_emb is None or tail_emb is None:
            return 0.0
        
        score = self.encoder.compute_triple_score(
            head_emb.unsqueeze(0),
            rel_emb.unsqueeze(0),
            tail_emb.unsqueeze(0),
            self.config.scoring_func
        )
        
        return score.item()
    
    def save(self, path: str):
        """保存模型
        
        Args:
            path: 保存路径
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        state = {
            'config': self.config.__dict__,
            'entity2id': self.entity2id,
            'relation2id': self.relation2id,
            'num_entities': self.num_entities,
            'num_relations': self.num_relations,
            'model_state_dict': self.state_dict() if self.encoder is not None else None
        }
        
        torch.save(state, path)
        logger.info(f"模型保存到: {path}")
    
    @classmethod
    def load(cls, path: str, device: str = 'auto') -> 'GNNEntityEmbedder':
        """加载模型
        
        Args:
            path: 模型路径
            device: 设备
            
        Returns:
            加载的模型
        """
        state = torch.load(path, map_location='cpu')
        
        config = EntityEmbeddingConfig(**state['config'])
        if device != 'auto':
            config.device = device
        
        model = cls(
            config=config,
            entity2id=state['entity2id'],
            relation2id=state['relation2id']
        )
        
        if state['model_state_dict'] is not None:
            model.load_state_dict(state['model_state_dict'])
        
        model.to(model.device)
        logger.info(f"模型从 {path} 加载完成")
        
        return model
    
    def export_embeddings(self, output_path: str):
        """导出实体嵌入
        
        Args:
            output_path: 输出文件路径
        """
        if self.encoder is None:
            return
        
        embeddings = {}
        for entity_name, entity_id in self.entity2id.items():
            emb = self.get_entity_embedding(entity_id)
            if emb is not None:
                embeddings[entity_name] = emb.cpu().numpy()
        
        np.savez(output_path, **embeddings)
        logger.info(f"导出 {len(embeddings)} 个实体嵌入到: {output_path}")
    
    def get_all_entity_embeddings(self) -> Optional[np.ndarray]:
        """获取所有实体嵌入
        
        Returns:
            实体嵌入矩阵 [num_entities, embedding_dim]
        """
        if self.encoder is None:
            return None
        
        return self.encoder.entity_embeddings.weight.data.cpu().numpy()
    
    def get_all_relation_embeddings(self) -> Optional[np.ndarray]:
        """获取所有关系嵌入
        
        Returns:
            关系嵌入矩阵 [num_relations, embedding_dim]
        """
        if self.encoder is None:
            return None
        
        return self.encoder.relation_embeddings.weight.data.cpu().numpy()
