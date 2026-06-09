"""
GNN关系推理模块

提供基于图神经网络的关系推理能力，支持多跳推理和关系预测。

主要功能：
1. 多跳关系推理
2. 关系路径发现
3. 关系预测
4. 实体链接预测
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, field
import numpy as np
import logging
from collections import defaultdict
import heapq

from .gnn_models import KnowledgeGraphEncoder
from .entity_embedder import GNNEntityEmbedder

logger = logging.getLogger(__name__)


@dataclass
class RelationPredictionResult:
    """关系预测结果"""
    head_entity: str
    relation: str
    tail_entity: str
    score: float
    confidence: float
    reasoning_path: List[Tuple[str, str]]
    metadata: Dict[str, Any] = field(default_factory=dict)


class MultiHopReasoner(nn.Module):
    """多跳关系推理器
    
    支持在知识图谱上进行多跳推理，发现实体间的隐含关系。
    
    特性：
    1. BFS/DFS路径搜索
    2. 基于嵌入的路径评分
    3. 关系组合推理
    4. 路径约束推理
    
    Attributes:
        embedder: 实体嵌入器
        max_hops: 最大跳数
        path_limit: 路径数量限制
    """
    
    def __init__(
        self,
        embedder: GNNEntityEmbedder,
        max_hops: int = 3,
        path_limit: int = 100
    ):
        super().__init__()
        self.embedder = embedder
        self.max_hops = max_hops
        self.path_limit = path_limit
        
        self.adj_list = defaultdict(list)
        self.reverse_adj_list = defaultdict(list)
        self.relation2id = embedder.relation2id
        self.id2relation = embedder.id2relation
        self.entity2id = embedder.entity2id
        self.id2entity = embedder.id2entity
    
    def build_adjacency_lists(
        self,
        triples: List[Tuple[str, str, str]]
    ):
        """构建邻接表
        
        Args:
            triples: 三元组列表 [(head, relation, tail), ...]
        """
        self.adj_list = defaultdict(list)
        self.reverse_adj_list = defaultdict(list)
        
        for head, relation, tail in triples:
            if head in self.entity2id and tail in self.entity2id:
                head_id = self.entity2id[head]
                tail_id = self.entity2id[tail]
                rel_id = self.relation2id.get(relation, -1)
                
                if rel_id >= 0:
                    self.adj_list[head_id].append((tail_id, rel_id))
                    self.reverse_adj_list[tail_id].append((head_id, rel_id))
        
        logger.info(f"构建邻接表完成: {len(self.adj_list)}个节点有出边")
    
    def find_paths(
        self,
        source: str,
        target: str,
        max_hops: Optional[int] = None,
        strategy: str = 'bfs'
    ) -> List[List[Tuple[str, str, str]]]:
        """查找两个实体之间的路径
        
        Args:
            source: 起始实体
            target: 目标实体
            max_hops: 最大跳数
            strategy: 搜索策略 ('bfs', 'dfs', 'bidirectional')
            
        Returns:
            路径列表，每条路径是三元组列表
        """
        if source not in self.entity2id or target not in self.entity2id:
            return []
        
        max_hops = max_hops or self.max_hops
        source_id = self.entity2id[source]
        target_id = self.entity2id[target]
        
        if strategy == 'bfs':
            return self._bfs_search(source_id, target_id, max_hops)
        elif strategy == 'dfs':
            return self._dfs_search(source_id, target_id, max_hops)
        elif strategy == 'bidirectional':
            return self._bidirectional_search(source_id, target_id, max_hops)
        else:
            return self._bfs_search(source_id, target_id, max_hops)
    
    def _bfs_search(
        self,
        source_id: int,
        target_id: int,
        max_hops: int
    ) -> List[List[Tuple[str, str, str]]]:
        """BFS路径搜索"""
        paths = []
        queue = [(source_id, [], set([source_id]))]
        
        while queue and len(paths) < self.path_limit:
            current_id, path, visited = queue.pop(0)
            
            if current_id == target_id:
                paths.append(path)
                continue
            
            if len(path) >= max_hops:
                continue
            
            for neighbor_id, rel_id in self.adj_list[current_id]:
                if neighbor_id not in visited:
                    new_path = path + [(current_id, rel_id, neighbor_id)]
                    new_visited = visited | {neighbor_id}
                    queue.append((neighbor_id, new_path, new_visited))
        
        return self._convert_paths_to_triples(paths)
    
    def _dfs_search(
        self,
        source_id: int,
        target_id: int,
        max_hops: int
    ) -> List[List[Tuple[str, str, str]]]:
        """DFS路径搜索"""
        paths = []
        
        def dfs(current_id: int, path: List, visited: Set):
            if len(paths) >= self.path_limit:
                return
            
            if current_id == target_id:
                paths.append(path.copy())
                return
            
            if len(path) >= max_hops:
                return
            
            for neighbor_id, rel_id in self.adj_list[current_id]:
                if neighbor_id not in visited:
                    visited.add(neighbor_id)
                    path.append((current_id, rel_id, neighbor_id))
                    dfs(neighbor_id, path, visited)
                    path.pop()
                    visited.remove(neighbor_id)
        
        dfs(source_id, [], {source_id})
        return self._convert_paths_to_triples(paths)
    
    def _bidirectional_search(
        self,
        source_id: int,
        target_id: int,
        max_hops: int
    ) -> List[List[Tuple[str, str, str]]]:
        """双向搜索"""
        forward_visited = {source_id: [[]]}
        backward_visited = {target_id: [[]]}
        
        forward_queue = [source_id]
        backward_queue = [target_id]
        
        paths = []
        
        for hop in range(max_hops):
            new_forward_queue = []
            for node_id in forward_queue:
                for neighbor_id, rel_id in self.adj_list[node_id]:
                    if neighbor_id not in forward_visited:
                        forward_visited[neighbor_id] = []
                    for path in forward_visited[node_id]:
                        new_path = path + [(node_id, rel_id, neighbor_id)]
                        forward_visited[neighbor_id].append(new_path)
                    new_forward_queue.append(neighbor_id)
            
            forward_queue = new_forward_queue
            
            meeting_points = set(forward_visited.keys()) & set(backward_visited.keys())
            for meeting in meeting_points:
                for fwd_path in forward_visited[meeting]:
                    for bwd_path in backward_visited[meeting]:
                        full_path = fwd_path + self._reverse_path(bwd_path)
                        paths.append(full_path)
            
            if paths:
                break
            
            new_backward_queue = []
            for node_id in backward_queue:
                for neighbor_id, rel_id in self.reverse_adj_list[node_id]:
                    if neighbor_id not in backward_visited:
                        backward_visited[neighbor_id] = []
                    for path in backward_visited[node_id]:
                        new_path = path + [(neighbor_id, rel_id, node_id)]
                        backward_visited[neighbor_id].append(new_path)
                    new_backward_queue.append(neighbor_id)
            
            backward_queue = new_backward_queue
        
        return self._convert_paths_to_triples(paths[:self.path_limit])
    
    def _reverse_path(self, path: List) -> List:
        """反转路径"""
        reversed_path = []
        for head_id, rel_id, tail_id in reversed(path):
            reversed_path.append((tail_id, rel_id, head_id))
        return reversed_path
    
    def _convert_paths_to_triples(
        self,
        paths: List[List[Tuple[int, int, int]]]
    ) -> List[List[Tuple[str, str, str]]]:
        """将ID路径转换为名称路径"""
        result = []
        for path in paths:
            triple_path = []
            for head_id, rel_id, tail_id in path:
                head_name = self.id2entity.get(head_id, f"entity_{head_id}")
                rel_name = self.id2relation.get(rel_id, f"relation_{rel_id}")
                tail_name = self.id2entity.get(tail_id, f"entity_{tail_id}")
                triple_path.append((head_name, rel_name, tail_name))
            result.append(triple_path)
        return result
    
    def score_path(self, path: List[Tuple[str, str, str]]) -> float:
        """计算路径得分
        
        Args:
            path: 路径三元组列表
            
        Returns:
            路径得分
        """
        if not path:
            return 0.0
        
        score = 1.0
        
        for head, relation, tail in path:
            triple_score = self.embedder.compute_triple_score(head, relation, tail)
            score *= (triple_score + 1.0) / 2.0
        
        length_penalty = 0.9 ** len(path)
        score *= length_penalty
        
        return score
    
    def find_reasoning_paths(
        self,
        source: str,
        target: str,
        top_k: int = 5
    ) -> List[Tuple[List[Tuple[str, str, str]], float]]:
        """查找推理路径并排序
        
        Args:
            source: 起始实体
            target: 目标实体
            top_k: 返回数量
            
        Returns:
            排序后的路径和得分列表
        """
        paths = self.find_paths(source, target)
        
        scored_paths = []
        for path in paths:
            score = self.score_path(path)
            scored_paths.append((path, score))
        
        scored_paths.sort(key=lambda x: x[1], reverse=True)
        
        return scored_paths[:top_k]


class GNNRelationReasoner(nn.Module):
    """GNN关系推理器
    
    结合GNN嵌入和规则推理，提供强大的关系推理能力。
    
    特性：
    1. 关系预测
    2. 实体链接预测
    3. 多跳推理
    4. 规则学习
    
    Attributes:
        embedder: 实体嵌入器
        multi_hop_reasoner: 多跳推理器
        relation_predictor: 关系预测网络
    """
    
    def __init__(
        self,
        embedder: GNNEntityEmbedder,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.embedder = embedder
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        
        self.multi_hop_reasoner = MultiHopReasoner(embedder)
        
        embedding_dim = embedder.config.embedding_dim
        
        self.relation_predictor = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedder.num_relations)
        )
        
        self.link_predictor = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        self.device = embedder.device
        self.to(self.device)
        
        logger.info(f"GNN关系推理器初始化完成")
    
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
        head_emb = self.embedder.get_entity_embedding(head)
        tail_emb = self.embedder.get_entity_embedding(tail)
        
        if head_emb is None or tail_emb is None:
            return []
        
        combined = torch.cat([head_emb, tail_emb], dim=-1).unsqueeze(0)
        
        with torch.no_grad():
            scores = self.relation_predictor(combined).squeeze(0)
            probs = F.softmax(scores, dim=-1)
        
        top_indices = torch.argsort(probs, descending=True)[:top_k]
        
        results = []
        for idx in top_indices:
            rel_name = self.embedder.id2relation.get(idx.item(), f"relation_{idx.item()}")
            prob = probs[idx].item()
            results.append((rel_name, prob))
        
        return results
    
    def predict_tail_entities(
        self,
        head: str,
        relation: str,
        top_k: int = 10
    ) -> List[Tuple[str, float]]:
        """预测给定头实体和关系的尾实体
        
        Args:
            head: 头实体
            relation: 关系
            top_k: 返回数量
            
        Returns:
            预测的尾实体和得分列表
        """
        head_emb = self.embedder.get_entity_embedding(head)
        rel_emb = self.embedder.get_relation_embedding(relation)
        
        if head_emb is None or rel_emb is None:
            return []
        
        all_entity_embs = self.embedder.encoder.entity_embeddings.weight.data
        
        scores = self.embedder.encoder.compute_triple_score(
            head_emb.unsqueeze(0).expand(all_entity_embs.size(0), -1),
            rel_emb.unsqueeze(0).expand(all_entity_embs.size(0), -1),
            all_entity_embs,
            self.embedder.config.scoring_func
        )
        
        top_indices = torch.argsort(scores, descending=True)[:top_k]
        
        results = []
        for idx in top_indices:
            entity_name = self.embedder.id2entity.get(idx.item(), f"entity_{idx.item()}")
            score = scores[idx].item()
            results.append((entity_name, score))
        
        return results
    
    def predict_head_entities(
        self,
        relation: str,
        tail: str,
        top_k: int = 10
    ) -> List[Tuple[str, float]]:
        """预测给定关系和尾实体的头实体
        
        Args:
            relation: 关系
            tail: 尾实体
            top_k: 返回数量
            
        Returns:
            预测的头实体和得分列表
        """
        tail_emb = self.embedder.get_entity_embedding(tail)
        rel_emb = self.embedder.get_relation_embedding(relation)
        
        if tail_emb is None or rel_emb is None:
            return []
        
        all_entity_embs = self.embedder.encoder.entity_embeddings.weight.data
        
        scores = self.embedder.encoder.compute_triple_score(
            all_entity_embs,
            rel_emb.unsqueeze(0).expand(all_entity_embs.size(0), -1),
            tail_emb.unsqueeze(0).expand(all_entity_embs.size(0), -1),
            self.embedder.config.scoring_func
        )
        
        top_indices = torch.argsort(scores, descending=True)[:top_k]
        
        results = []
        for idx in top_indices:
            entity_name = self.embedder.id2entity.get(idx.item(), f"entity_{idx.item()}")
            score = scores[idx].item()
            results.append((entity_name, score))
        
        return results
    
    def reason_multi_hop(
        self,
        source: str,
        target: str,
        max_hops: int = 3
    ) -> List[RelationPredictionResult]:
        """多跳关系推理
        
        Args:
            source: 起始实体
            target: 目标实体
            max_hops: 最大跳数
            
        Returns:
            推理结果列表
        """
        paths_with_scores = self.multi_hop_reasoner.find_reasoning_paths(
            source, target, top_k=10
        )
        
        results = []
        for path, score in paths_with_scores:
            if not path:
                continue
            
            reasoning_path = [(triple[0], triple[1]) for triple in path]
            
            result = RelationPredictionResult(
                head_entity=source,
                relation=path[0][1] if path else "unknown",
                tail_entity=target,
                score=score,
                confidence=min(1.0, score * 1.5),
                reasoning_path=reasoning_path,
                metadata={
                    'path_length': len(path),
                    'path': path
                }
            )
            results.append(result)
        
        return results
    
    def infer_new_relations(
        self,
        entity: str,
        confidence_threshold: float = 0.5,
        top_k: int = 10
    ) -> List[RelationPredictionResult]:
        """推断实体的新关系
        
        Args:
            entity: 目标实体
            confidence_threshold: 置信度阈值
            top_k: 返回数量
            
        Returns:
            推断的新关系列表
        """
        entity_emb = self.embedder.get_entity_embedding(entity)
        if entity_emb is None:
            return []
        
        all_entity_embs = self.embedder.encoder.entity_embeddings.weight.data
        all_relation_embs = self.embedder.encoder.relation_embeddings.weight.data
        
        results = []
        entity_id = self.embedder.entity2id.get(entity)
        
        for rel_id in range(self.embedder.num_relations):
            rel_name = self.embedder.id2relation.get(rel_id, f"relation_{rel_id}")
            rel_emb = all_relation_embs[rel_id]
            
            tail_scores = self.embedder.encoder.compute_triple_score(
                entity_emb.unsqueeze(0).expand(all_entity_embs.size(0), -1),
                rel_emb.unsqueeze(0).expand(all_entity_embs.size(0), -1),
                all_entity_embs,
                self.embedder.config.scoring_func
            )
            
            top_tail_indices = torch.argsort(tail_scores, descending=True)[:top_k]
            
            for idx in top_tail_indices:
                if idx.item() == entity_id:
                    continue
                
                tail_name = self.embedder.id2entity.get(idx.item(), f"entity_{idx.item()}")
                score = tail_scores[idx].item()
                confidence = torch.sigmoid(torch.tensor(score)).item()
                
                if confidence >= confidence_threshold:
                    results.append(RelationPredictionResult(
                        head_entity=entity,
                        relation=rel_name,
                        tail_entity=tail_name,
                        score=score,
                        confidence=confidence,
                        reasoning_path=[(entity, rel_name)],
                        metadata={'direction': 'forward'}
                    ))
        
        results.sort(key=lambda x: x.confidence, reverse=True)
        return results[:top_k]
    
    def build_from_triples(self, triples: List[Tuple[str, str, str]]):
        """从三元组构建推理器
        
        Args:
            triples: 三元组列表
        """
        self.multi_hop_reasoner.build_adjacency_lists(triples)
        logger.info(f"推理器构建完成，基于 {len(triples)} 个三元组")
    
    def forward(
        self,
        head_emb: torch.Tensor,
        tail_emb: torch.Tensor
    ) -> torch.Tensor:
        """前向传播
        
        Args:
            head_emb: 头实体嵌入
            tail_emb: 尾实体嵌入
            
        Returns:
            关系预测得分
        """
        combined = torch.cat([head_emb, tail_emb], dim=-1)
        return self.relation_predictor(combined)
