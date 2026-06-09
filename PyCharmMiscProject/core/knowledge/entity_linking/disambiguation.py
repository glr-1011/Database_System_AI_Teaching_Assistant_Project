"""
实体歧义处理模块

处理实体链接中的歧义问题，支持多种消歧策略。

主要功能：
1. 基于上下文的实体消歧
2. 基于实体共现的消歧
3. 基于知识图谱结构的消歧
4. 多实体联合消歧
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, field
from collections import defaultdict
import logging

from sentence_transformers import SentenceTransformer, util
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class DisambiguationContext:
    """消歧上下文"""
    text: str
    position: int  # 实体在文本中的位置
    surrounding_entities: List[str] = field(default_factory=list)
    domain_hints: List[str] = field(default_factory=list)


@dataclass
class EntitySense:
    """实体义项"""
    sense_id: str
    sense_name: str
    description: str
    entity_type: str
    frequency: float  # 先验频率
    related_entities: List[str] = field(default_factory=list)


@dataclass
class DisambiguationResult:
    """消歧结果"""
    mention: str
    selected_sense: EntitySense
    confidence: float
    all_senses: List[EntitySense]
    scores: Dict[str, float]
    method: str


class EntityDisambiguator:
    """实体消歧器
    
    提供多种实体消歧策略：
    1. 上下文嵌入相似度
    2. 实体共现图
    3. 知识图谱结构
    4. 多实体联合推理
    
    Attributes:
        embedding_model: 句子嵌入模型
        sense_inventory: 实体义项库
        cooccurrence_graph: 实体共现图
    """
    
    def __init__(
        self,
        embedding_model: Optional[SentenceTransformer] = None,
        model_name: str = "BAAI/bge-m3",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """初始化实体消歧器
        
        Args:
            embedding_model: 预加载的嵌入模型
            model_name: 嵌入模型名称
            device: 计算设备
        """
        self.device = device
        
        # 加载嵌入模型
        if embedding_model is not None:
            self.embedding_model = embedding_model
        else:
            logger.info(f"加载嵌入模型: {model_name}")
            from core.utils.embedding_model_manager import get_embedding_model
            self.embedding_model = get_embedding_model(model_name)
        
        # 实体义项库
        self.sense_inventory: Dict[str, List[EntitySense]] = defaultdict(list)
        
        # 实体共现图
        self.cooccurrence_graph: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        
        # 实体嵌入缓存
        self.sense_embeddings: Dict[str, torch.Tensor] = {}
        
        # 知识图谱连接
        self.knowledge_graph = None
        
        logger.info("实体消歧器初始化完成")
    
    def build_sense_inventory(
        self,
        entity_senses: List[Dict[str, Any]]
    ):
        """构建实体义项库
        
        Args:
            entity_senses: 实体义项列表
        """
        logger.info(f"构建实体义项库: {len(entity_senses)}个义项")
        
        for sense_data in entity_senses:
            mention = sense_data.get('mention', '').lower()
            
            sense = EntitySense(
                sense_id=sense_data.get('sense_id', ''),
                sense_name=sense_data.get('sense_name', ''),
                description=sense_data.get('description', ''),
                entity_type=sense_data.get('type', 'unknown'),
                frequency=sense_data.get('frequency', 0.5),
                related_entities=sense_data.get('related_entities', [])
            )
            
            self.sense_inventory[mention].append(sense)
            
            # 预计算嵌入
            sense_text = f"{sense.sense_name}: {sense.description}"
            embedding = self.embedding_model.encode(
                sense_text,
                convert_to_tensor=True,
                device=self.device
            )
            self.sense_embeddings[sense.sense_id] = embedding
        
        logger.info(f"义项库构建完成: {len(self.sense_inventory)}个提及")
    
    def build_cooccurrence_graph(
        self,
        documents: List[List[str]]
    ):
        """构建实体共现图
        
        Args:
            documents: 文档列表，每个文档是实体ID列表
        """
        logger.info(f"构建实体共现图: {len(documents)}个文档")
        
        for doc in documents:
            # 统计共现
            for i, entity1 in enumerate(doc):
                for entity2 in doc[i+1:]:
                    self.cooccurrence_graph[entity1][entity2] += 1
                    self.cooccurrence_graph[entity2][entity1] += 1
        
        # 归一化
        for entity1 in self.cooccurrence_graph:
            total = sum(self.cooccurrence_graph[entity1].values())
            if total > 0:
                for entity2 in self.cooccurrence_graph[entity1]:
                    self.cooccurrence_graph[entity1][entity2] /= total
        
        logger.info(f"共现图构建完成")
    
    def disambiguate(
        self,
        mention: str,
        context: DisambiguationContext,
        method: str = "context_embedding"
    ) -> DisambiguationResult:
        """执行实体消歧
        
        Args:
            mention: 实体提及
            context: 消歧上下文
            method: 消歧方法
            
        Returns:
            消歧结果
        """
        mention_lower = mention.lower()
        
        # 获取候选义项
        senses = self.sense_inventory.get(mention_lower, [])
        
        if not senses:
            # 创建默认义项
            default_sense = EntitySense(
                sense_id=f"{mention}_default",
                sense_name=mention,
                description="",
                entity_type="unknown",
                frequency=1.0
            )
            return DisambiguationResult(
                mention=mention,
                selected_sense=default_sense,
                confidence=0.5,
                all_senses=[default_sense],
                scores={default_sense.sense_id: 0.5},
                method="default"
            )
        
        if len(senses) == 1:
            return DisambiguationResult(
                mention=mention,
                selected_sense=senses[0],
                confidence=1.0,
                all_senses=senses,
                scores={senses[0].sense_id: 1.0},
                method="single_sense"
            )
        
        # 根据方法选择消歧策略
        if method == "context_embedding":
            scores = self._context_embedding_disambiguation(senses, context)
        elif method == "cooccurrence":
            scores = self._cooccurrence_disambiguation(senses, context)
        elif method == "graph_structure":
            scores = self._graph_structure_disambiguation(senses, context)
        elif method == "combined":
            scores = self._combined_disambiguation(senses, context)
        else:
            scores = self._context_embedding_disambiguation(senses, context)
        
        # 选择最佳义项
        best_sense_id = max(scores, key=scores.get)
        best_sense = next(s for s in senses if s.sense_id == best_sense_id)
        confidence = scores[best_sense_id]
        
        return DisambiguationResult(
            mention=mention,
            selected_sense=best_sense,
            confidence=confidence,
            all_senses=senses,
            scores=scores,
            method=method
        )
    
    def disambiguate_batch(
        self,
        mentions: List[str],
        contexts: List[DisambiguationContext],
        method: str = "context_embedding"
    ) -> List[DisambiguationResult]:
        """批量消歧
        
        Args:
            mentions: 实体提及列表
            contexts: 上下文列表
            method: 消歧方法
            
        Returns:
            消歧结果列表
        """
        results = []
        for mention, context in zip(mentions, contexts):
            result = self.disambiguate(mention, context, method)
            results.append(result)
        return results
    
    def joint_disambiguation(
        self,
        mentions: List[str],
        context_text: str,
        method: str = "collective"
    ) -> List[DisambiguationResult]:
        """联合消歧（多实体同时消歧）
        
        Args:
            mentions: 实体提及列表
            context_text: 上下文文本
            method: 消歧方法
            
        Returns:
            消歧结果列表
        """
        # 为每个提及找到候选义项
        mention_candidates = []
        for mention in mentions:
            mention_lower = mention.lower()
            senses = self.sense_inventory.get(mention_lower, [])
            if senses:
                mention_candidates.append((mention, senses))
        
        if not mention_candidates:
            return []
        
        # 使用PageRank-like算法进行联合消歧
        if method == "collective":
            return self._collective_disambiguation(mention_candidates, context_text)
        else:
            # 独立消歧
            results = []
            for mention, _ in mention_candidates:
                context = DisambiguationContext(
                    text=context_text,
                    position=context_text.lower().find(mention.lower()),
                    surrounding_entities=[m for m in mentions if m != mention]
                )
                result = self.disambiguate(mention, context, method)
                results.append(result)
            return results
    
    def _context_embedding_disambiguation(
        self,
        senses: List[EntitySense],
        context: DisambiguationContext
    ) -> Dict[str, float]:
        """基于上下文嵌入的消歧
        
        Args:
            senses: 候选义项
            context: 上下文
            
        Returns:
            义项得分字典
        """
        # 计算上下文嵌入
        context_embedding = self.embedding_model.encode(
            context.text,
            convert_to_tensor=True,
            device=self.device
        )
        
        scores = {}
        for sense in senses:
            # 获取义项嵌入
            sense_embedding = self.sense_embeddings.get(sense.sense_id)
            
            if sense_embedding is not None:
                # 计算相似度
                similarity = util.cos_sim(context_embedding, sense_embedding).item()
                
                # 结合先验频率
                score = similarity * 0.7 + sense.frequency * 0.3
                scores[sense.sense_id] = score
            else:
                scores[sense.sense_id] = sense.frequency
        
        return scores
    
    def _cooccurrence_disambiguation(
        self,
        senses: List[EntitySense],
        context: DisambiguationContext
    ) -> Dict[str, float]:
        """基于共现图的消歧
        
        Args:
            senses: 候选义项
            context: 上下文
            
        Returns:
            义项得分字典
        """
        scores = {}
        
        for sense in senses:
            score = sense.frequency  # 基础分数
            
            # 检查与周围实体的共现
            for surrounding in context.surrounding_entities:
                cooccur_score = self.cooccurrence_graph.get(sense.sense_id, {}).get(surrounding, 0)
                score += cooccur_score * 0.5
            
            scores[sense.sense_id] = score
        
        # 归一化
        total = sum(scores.values())
        if total > 0:
            scores = {k: v/total for k, v in scores.items()}
        
        return scores
    
    def _graph_structure_disambiguation(
        self,
        senses: List[EntitySense],
        context: DisambiguationContext
    ) -> Dict[str, float]:
        """基于知识图谱结构的消歧
        
        Args:
            senses: 候选义项
            context: 上下文
            
        Returns:
            义项得分字典
        """
        scores = {}
        
        for sense in senses:
            score = sense.frequency
            
            # 检查与周围实体在KG中的连接
            for surrounding in context.surrounding_entities:
                # 这里应该查询知识图谱获取关系
                # 简化处理：检查related_entities
                if surrounding in sense.related_entities:
                    score += 0.3
            
            scores[sense.sense_id] = score
        
        # 归一化
        total = sum(scores.values())
        if total > 0:
            scores = {k: v/total for k, v in scores.items()}
        
        return scores
    
    def _combined_disambiguation(
        self,
        senses: List[EntitySense],
        context: DisambiguationContext
    ) -> Dict[str, float]:
        """组合消歧（综合多种方法）
        
        Args:
            senses: 候选义项
            context: 上下文
            
        Returns:
            义项得分字典
        """
        # 获取各方法分数
        context_scores = self._context_embedding_disambiguation(senses, context)
        cooccur_scores = self._cooccurrence_disambiguation(senses, context)
        graph_scores = self._graph_structure_disambiguation(senses, context)
        
        # 加权组合
        scores = {}
        for sense in senses:
            sid = sense.sense_id
            scores[sid] = (
                context_scores.get(sid, 0) * 0.5 +
                cooccur_scores.get(sid, 0) * 0.3 +
                graph_scores.get(sid, 0) * 0.2
            )
        
        return scores
    
    def _collective_disambiguation(
        self,
        mention_candidates: List[Tuple[str, List[EntitySense]]],
        context_text: str
    ) -> List[DisambiguationResult]:
        """集体消歧（多实体联合推理）
        
        Args:
            mention_candidates: 提及和候选义项列表
            context_text: 上下文文本
            
        Returns:
            消歧结果列表
        """
        # 计算上下文嵌入
        context_embedding = self.embedding_model.encode(
            context_text,
            convert_to_tensor=True,
            device=self.device
        )
        
        results = []
        
        for mention, senses in mention_candidates:
            # 计算每个义项的分数
            scores = {}
            
            for sense in senses:
                # 上下文相似度
                sense_embedding = self.sense_embeddings.get(sense.sense_id)
                if sense_embedding is not None:
                    context_sim = util.cos_sim(context_embedding, sense_embedding).item()
                else:
                    context_sim = 0.5
                
                # 与其他已消歧实体的关联
                coherence_score = 0
                for other_result in results:
                    other_sense = other_result.selected_sense
                    if other_sense.sense_id in sense.related_entities:
                        coherence_score += 0.2
                
                # 综合分数
                scores[sense.sense_id] = context_sim * 0.6 + sense.frequency * 0.2 + coherence_score * 0.2
            
            # 选择最佳义项
            best_sense_id = max(scores, key=scores.get)
            best_sense = next(s for s in senses if s.sense_id == best_sense_id)
            confidence = scores[best_sense_id]
            
            result = DisambiguationResult(
                mention=mention,
                selected_sense=best_sense,
                confidence=confidence,
                all_senses=senses,
                scores=scores,
                method="collective"
            )
            results.append(result)
        
        return results
    
    def add_sense(self, mention: str, sense: EntitySense):
        """添加实体义项
        
        Args:
            mention: 实体提及
            sense: 义项信息
        """
        mention_lower = mention.lower()
        self.sense_inventory[mention_lower].append(sense)
        
        # 预计算嵌入
        sense_text = f"{sense.sense_name}: {sense.description}"
        embedding = self.embedding_model.encode(
            sense_text,
            convert_to_tensor=True,
            device=self.device
        )
        self.sense_embeddings[sense.sense_id] = embedding
        
        logger.info(f"添加义项: {mention} -> {sense.sense_name}")
    
    def get_senses(self, mention: str) -> List[EntitySense]:
        """获取实体的所有义项
        
        Args:
            mention: 实体提及
            
        Returns:
            义项列表
        """
        return self.sense_inventory.get(mention.lower(), [])