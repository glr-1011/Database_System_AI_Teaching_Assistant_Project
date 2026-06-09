"""
语义相似度实体链接模块

使用语义相似度进行实体链接，支持模糊匹配和实体歧义处理。

主要功能：
1. 基于嵌入的语义相似度计算
2. 多策略实体候选生成
3. 上下文感知的实体消歧
4. 置信度评估
"""

import os
import json
import re
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Set, Union
from dataclasses import dataclass, field
from collections import defaultdict
import logging
from enum import Enum

from sentence_transformers import SentenceTransformer, util
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class LinkingStrategy(Enum):
    """实体链接策略"""
    EXACT = "exact"           # 精确匹配
    SEMANTIC = "semantic"     # 语义相似度
    FUZZY = "fuzzy"          # 模糊匹配
    HYBRID = "hybrid"        # 混合策略


@dataclass
class EntityLinkingConfig:
    """实体链接配置"""
    # 模型配置
    embedding_model: str = r"model_cache\BAAI_bge-m3"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 相似度阈值
    exact_match_threshold: float = 0.95
    semantic_threshold: float = 0.75
    fuzzy_threshold: float = 0.60
    candidate_threshold: float = 0.50
    
    # 候选实体配置
    max_candidates: int = 10
    min_candidates: int = 3
    
    # 消歧配置
    use_context_disambiguation: bool = True
    context_window: int = 50  # 上下文窗口大小（词数）
    
    # 缓存配置
    cache_embeddings: bool = True
    cache_path: Optional[str] = None
    
    # 多语言支持
    support_multilingual: bool = True


@dataclass
class EntityCandidate:
    """实体候选"""
    entity_id: str
    entity_name: str
    entity_type: str
    score: float
    confidence: float
    match_type: str  # exact, semantic, fuzzy
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EntityLinkingResult:
    """实体链接结果"""
    mention: str  # 原始提及
    entity_id: Optional[str]
    entity_name: Optional[str]
    confidence: float
    candidates: List[EntityCandidate]
    disambiguation_info: Optional[Dict[str, Any]] = None
    linking_strategy: str = ""


class SemanticEntityLinker:
    """语义实体链接器
    
    基于语义相似度的实体链接系统，特点：
    1. 多策略候选生成（精确、语义、模糊）
    2. 上下文感知的实体消歧
    3. 置信度评估和阈值控制
    4. 支持多语言实体
    
    Attributes:
        config: 配置对象
        embedding_model: 句子嵌入模型
        entity_embeddings: 实体嵌入缓存
        entity_catalog: 实体目录
    """
    
    def __init__(self, config: Optional[EntityLinkingConfig] = None):
        """初始化语义实体链接器
        
        Args:
            config: 配置对象
        """
        self.config = config or EntityLinkingConfig()
        self.device = torch.device(self.config.device)
        
        # 加载嵌入模型
        logger.info(f"加载嵌入模型: {self.config.embedding_model}")
        from core.utils.embedding_model_manager import get_embedding_model
        self.embedding_model = get_embedding_model(self.config.embedding_model)
        
        # 实体数据
        self.entity_catalog: Dict[str, Dict] = {}  # entity_id -> entity_info
        self.entity_name_to_id: Dict[str, str] = {}  # name -> entity_id
        self.entity_aliases: Dict[str, List[str]] = defaultdict(list)  # entity_id -> aliases
        
        # 嵌入缓存
        self.entity_embeddings: Optional[torch.Tensor] = None
        self.entity_id_list: List[str] = []
        
        # 加载缓存
        if self.config.cache_path and os.path.exists(self.config.cache_path):
            self._load_cache()
        
        logger.info("语义实体链接器初始化完成")
    
    def build_entity_catalog(
        self,
        entities: List[Dict[str, Any]],
        save_cache: bool = True
    ):
        """构建实体目录
        
        Args:
            entities: 实体列表，每个实体包含id, name, type等
            save_cache: 是否保存缓存
        """
        logger.info(f"构建实体目录: {len(entities)}个实体")
        
        entity_texts = []
        self.entity_id_list = []
        
        for entity in entities:
            entity_id = entity.get('id') or entity.get('entity_id')
            entity_name = entity.get('name') or entity.get('entity_name')
            
            if not entity_id or not entity_name:
                continue
            
            # 存储实体信息
            self.entity_catalog[entity_id] = entity
            self.entity_name_to_id[entity_name.lower()] = entity_id
            
            # 收集别名
            aliases = entity.get('aliases', [])
            self.entity_aliases[entity_id] = aliases
            for alias in aliases:
                self.entity_name_to_id[alias.lower()] = entity_id
            
            # 构建用于嵌入的文本
            text_parts = [entity_name]
            text_parts.extend(aliases)
            if 'description' in entity:
                text_parts.append(entity['description'])
            
            entity_text = " | ".join(text_parts)
            entity_texts.append(entity_text)
            self.entity_id_list.append(entity_id)
        
        # 计算实体嵌入
        logger.info("计算实体嵌入...")
        embeddings = self.embedding_model.encode(
            entity_texts,
            convert_to_tensor=True,
            show_progress_bar=True,
            device=self.config.device
        )
        
        self.entity_embeddings = embeddings
        
        if save_cache and self.config.cache_path:
            self._save_cache()
        
        logger.info(f"实体目录构建完成: {len(self.entity_catalog)}个实体")
    
    def link(
        self,
        mention: str,
        context: Optional[str] = None,
        strategy: LinkingStrategy = LinkingStrategy.HYBRID,
        entity_type: Optional[str] = None
    ) -> EntityLinkingResult:
        """执行实体链接
        
        Args:
            mention: 待链接的实体提及
            context: 上下文文本（用于消歧）
            strategy: 链接策略
            entity_type: 限制实体类型
            
        Returns:
            实体链接结果
        """
        mention = mention.strip()
        
        # 生成候选实体
        candidates = self._generate_candidates(
            mention,
            strategy=strategy,
            entity_type=entity_type
        )
        
        if not candidates:
            return EntityLinkingResult(
                mention=mention,
                entity_id=None,
                entity_name=None,
                confidence=0.0,
                candidates=[],
                linking_strategy=strategy.value
            )
        
        # 实体消歧
        if len(candidates) > 1 and context and self.config.use_context_disambiguation:
            candidates = self._disambiguate(candidates, mention, context)
            disambiguation_info = {"method": "context_aware", "context_used": True}
        else:
            disambiguation_info = None
        
        # 选择最佳候选
        best_candidate = candidates[0]
        
        return EntityLinkingResult(
            mention=mention,
            entity_id=best_candidate.entity_id,
            entity_name=best_candidate.entity_name,
            confidence=best_candidate.confidence,
            candidates=candidates,
            disambiguation_info=disambiguation_info,
            linking_strategy=strategy.value
        )
    
    def link_batch(
        self,
        mentions: List[str],
        contexts: Optional[List[str]] = None,
        strategy: LinkingStrategy = LinkingStrategy.HYBRID
    ) -> List[EntityLinkingResult]:
        """批量实体链接
        
        Args:
            mentions: 实体提及列表
            contexts: 上下文列表（可选）
            strategy: 链接策略
            
        Returns:
            实体链接结果列表
        """
        results = []
        contexts = contexts or [None] * len(mentions)
        
        for mention, context in zip(mentions, contexts):
            result = self.link(mention, context, strategy)
            results.append(result)
        
        return results
    
    def _generate_candidates(
        self,
        mention: str,
        strategy: LinkingStrategy,
        entity_type: Optional[str] = None
    ) -> List[EntityCandidate]:
        """生成候选实体
        
        Args:
            mention: 实体提及
            strategy: 链接策略
            entity_type: 实体类型过滤
            
        Returns:
            候选实体列表
        """
        candidates = []
        mention_lower = mention.lower()
        
        # 1. 精确匹配
        if strategy in [LinkingStrategy.EXACT, LinkingStrategy.HYBRID]:
            exact_candidates = self._exact_match(mention, entity_type)
            candidates.extend(exact_candidates)
        
        # 2. 语义相似度匹配
        if strategy in [LinkingStrategy.SEMANTIC, LinkingStrategy.HYBRID]:
            semantic_candidates = self._semantic_match(mention, entity_type)
            candidates.extend(semantic_candidates)
        
        # 3. 模糊匹配
        if strategy in [LinkingStrategy.FUZZY, LinkingStrategy.HYBRID]:
            fuzzy_candidates = self._fuzzy_match(mention, entity_type)
            candidates.extend(fuzzy_candidates)
        
        # 去重并排序
        seen_ids = set()
        unique_candidates = []
        for cand in candidates:
            if cand.entity_id not in seen_ids:
                seen_ids.add(cand.entity_id)
                unique_candidates.append(cand)
        
        # 按分数排序
        unique_candidates.sort(key=lambda x: x.score, reverse=True)
        
        # 限制候选数量
        return unique_candidates[:self.config.max_candidates]
    
    def _exact_match(
        self,
        mention: str,
        entity_type: Optional[str] = None
    ) -> List[EntityCandidate]:
        """精确匹配
        
        Args:
            mention: 实体提及
            entity_type: 实体类型过滤
            
        Returns:
            候选实体列表
        """
        candidates = []
        mention_lower = mention.lower()
        
        # 检查名称匹配
        if mention_lower in self.entity_name_to_id:
            entity_id = self.entity_name_to_id[mention_lower]
            entity = self.entity_catalog.get(entity_id)
            
            if entity and (not entity_type or entity.get('type') == entity_type):
                candidates.append(EntityCandidate(
                    entity_id=entity_id,
                    entity_name=entity.get('name', mention),
                    entity_type=entity.get('type', 'unknown'),
                    score=1.0,
                    confidence=1.0,
                    match_type="exact",
                    metadata=entity
                ))
        
        return candidates
    
    def _semantic_match(
        self,
        mention: str,
        entity_type: Optional[str] = None
    ) -> List[EntityCandidate]:
        """语义相似度匹配
        
        Args:
            mention: 实体提及
            entity_type: 实体类型过滤
            
        Returns:
            候选实体列表
        """
        if self.entity_embeddings is None or len(self.entity_id_list) == 0:
            return []
        
        # 计算提及的嵌入
        mention_embedding = self.embedding_model.encode(
            mention,
            convert_to_tensor=True,
            device=self.config.device
        )
        
        # 计算相似度
        similarities = util.cos_sim(mention_embedding, self.entity_embeddings)[0]
        
        # 筛选候选
        candidates = []
        for idx, sim_score in enumerate(similarities):
            score = sim_score.item()
            
            if score >= self.config.semantic_threshold:
                entity_id = self.entity_id_list[idx]
                entity = self.entity_catalog.get(entity_id)
                
                if entity and (not entity_type or entity.get('type') == entity_type):
                    # 计算置信度
                    confidence = self._calculate_confidence(score, "semantic")
                    
                    candidates.append(EntityCandidate(
                        entity_id=entity_id,
                        entity_name=entity.get('name', ''),
                        entity_type=entity.get('type', 'unknown'),
                        score=score,
                        confidence=confidence,
                        match_type="semantic",
                        metadata=entity
                    ))
        
        return candidates
    
    def _fuzzy_match(
        self,
        mention: str,
        entity_type: Optional[str] = None
    ) -> List[EntityCandidate]:
        """模糊匹配（基于字符级相似度）
        
        Args:
            mention: 实体提及
            entity_type: 实体类型过滤
            
        Returns:
            候选实体列表
        """
        from difflib import SequenceMatcher
        
        candidates = []
        mention_lower = mention.lower()
        
        for entity_id, entity in self.entity_catalog.items():
            if entity_type and entity.get('type') != entity_type:
                continue
            
            # 检查名称相似度
            entity_name = entity.get('name', '')
            name_score = SequenceMatcher(None, mention_lower, entity_name.lower()).ratio()
            
            # 检查别名相似度
            max_score = name_score
            for alias in self.entity_aliases.get(entity_id, []):
                alias_score = SequenceMatcher(None, mention_lower, alias.lower()).ratio()
                max_score = max(max_score, alias_score)
            
            if max_score >= self.config.fuzzy_threshold:
                confidence = self._calculate_confidence(max_score, "fuzzy")
                
                candidates.append(EntityCandidate(
                    entity_id=entity_id,
                    entity_name=entity_name,
                    entity_type=entity.get('type', 'unknown'),
                    score=max_score,
                    confidence=confidence,
                    match_type="fuzzy",
                    metadata=entity
                ))
        
        return candidates
    
    def _disambiguate(
        self,
        candidates: List[EntityCandidate],
        mention: str,
        context: str
    ) -> List[EntityCandidate]:
        """实体消歧
        
        Args:
            candidates: 候选实体列表
            mention: 实体提及
            context: 上下文
            
        Returns:
            消歧后的候选列表
        """
        if not context or len(candidates) <= 1:
            return candidates
        
        # 计算上下文嵌入
        context_embedding = self.embedding_model.encode(
            context,
            convert_to_tensor=True,
            device=self.config.device
        )
        
        # 为每个候选计算上下文相似度
        scored_candidates = []
        for candidate in candidates:
            entity = self.entity_catalog.get(candidate.entity_id, {})
            
            # 构建实体描述文本
            entity_text_parts = [candidate.entity_name]
            if 'description' in entity:
                entity_text_parts.append(entity['description'])
            if 'related_terms' in entity:
                entity_text_parts.extend(entity['related_terms'])
            
            entity_text = " ".join(entity_text_parts)
            
            # 计算与上下文的相似度
            entity_embedding = self.embedding_model.encode(
                entity_text,
                convert_to_tensor=True,
                device=self.config.device
            )
            
            context_sim = util.cos_sim(context_embedding, entity_embedding).item()
            
            # 综合得分 = 原始分数 * 0.6 + 上下文相似度 * 0.4
            combined_score = candidate.score * 0.6 + context_sim * 0.4
            
            # 更新置信度
            new_confidence = self._calculate_confidence(combined_score, candidate.match_type)
            
            new_candidate = EntityCandidate(
                entity_id=candidate.entity_id,
                entity_name=candidate.entity_name,
                entity_type=candidate.entity_type,
                score=combined_score,
                confidence=new_confidence,
                match_type=candidate.match_type,
                metadata={**candidate.metadata, "context_similarity": context_sim}
            )
            
            scored_candidates.append(new_candidate)
        
        # 重新排序
        scored_candidates.sort(key=lambda x: x.score, reverse=True)
        
        return scored_candidates
    
    def _calculate_confidence(self, score: float, match_type: str) -> float:
        """计算置信度
        
        Args:
            score: 原始分数
            match_type: 匹配类型
            
        Returns:
            置信度分数
        """
        # 基础置信度 = 分数
        confidence = score
        
        # 根据匹配类型调整
        if match_type == "exact":
            confidence = min(1.0, confidence * 1.0)
        elif match_type == "semantic":
            confidence = min(1.0, confidence * 0.95)
        elif match_type == "fuzzy":
            confidence = min(1.0, confidence * 0.85)
        
        return confidence
    
    def add_entity(self, entity: Dict[str, Any], save_cache: bool = True):
        """添加新实体
        
        Args:
            entity: 实体信息
            save_cache: 是否保存缓存
        """
        entity_id = entity.get('id') or entity.get('entity_id')
        entity_name = entity.get('name') or entity.get('entity_name')
        
        if not entity_id or not entity_name:
            logger.warning(f"实体缺少必要字段: {entity}")
            return
        
        # 添加到目录
        self.entity_catalog[entity_id] = entity
        self.entity_name_to_id[entity_name.lower()] = entity_id
        
        # 处理别名
        aliases = entity.get('aliases', [])
        self.entity_aliases[entity_id] = aliases
        for alias in aliases:
            self.entity_name_to_id[alias.lower()] = entity_id
        
        # 重新计算嵌入（简化处理：追加）
        text_parts = [entity_name]
        text_parts.extend(aliases)
        if 'description' in entity:
            text_parts.append(entity['description'])
        
        entity_text = " | ".join(text_parts)
        new_embedding = self.embedding_model.encode(
            entity_text,
            convert_to_tensor=True,
            device=self.config.device
        )
        
        if self.entity_embeddings is not None:
            self.entity_embeddings = torch.cat([
                self.entity_embeddings,
                new_embedding.unsqueeze(0)
            ], dim=0)
        else:
            self.entity_embeddings = new_embedding.unsqueeze(0)
        
        self.entity_id_list.append(entity_id)
        
        if save_cache and self.config.cache_path:
            self._save_cache()
        
        logger.info(f"添加实体: {entity_name} ({entity_id})")
    
    def _save_cache(self):
        """保存缓存"""
        if not self.config.cache_path:
            return
        
        cache_data = {
            'entity_catalog': self.entity_catalog,
            'entity_name_to_id': self.entity_name_to_id,
            'entity_aliases': dict(self.entity_aliases),
            'entity_id_list': self.entity_id_list,
            'embeddings': self.entity_embeddings.cpu().numpy() if self.entity_embeddings is not None else None
        }
        
        os.makedirs(os.path.dirname(self.config.cache_path), exist_ok=True)
        np.savez(
            self.config.cache_path,
            **{k: v for k, v in cache_data.items() if v is not None}
        )
        
        logger.info(f"缓存已保存: {self.config.cache_path}")
    
    def _load_cache(self):
        """加载缓存"""
        try:
            cache_data = np.load(self.config.cache_path, allow_pickle=True)
            
            self.entity_catalog = cache_data['entity_catalog'].item()
            self.entity_name_to_id = cache_data['entity_name_to_id'].item()
            self.entity_aliases = defaultdict(list, cache_data['entity_aliases'].item())
            self.entity_id_list = cache_data['entity_id_list'].tolist()
            
            if 'embeddings' in cache_data:
                self.entity_embeddings = torch.from_numpy(
                    cache_data['embeddings']
                ).to(self.config.device)
            
            logger.info(f"缓存已加载: {len(self.entity_catalog)}个实体")
        except Exception as e:
            logger.error(f"加载缓存失败: {e}")
    
    def get_entity_info(self, entity_id: str) -> Optional[Dict[str, Any]]:
        """获取实体信息
        
        Args:
            entity_id: 实体ID
            
        Returns:
            实体信息
        """
        return self.entity_catalog.get(entity_id)
    
    def get_similar_entities(
        self,
        entity_id: str,
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """获取相似实体
        
        Args:
            entity_id: 实体ID
            top_k: 返回数量
            
        Returns:
            (实体ID, 相似度)列表
        """
        if entity_id not in self.entity_id_list:
            return []
        
        idx = self.entity_id_list.index(entity_id)
        entity_embedding = self.entity_embeddings[idx:idx+1]
        
        # 计算相似度
        similarities = util.cos_sim(entity_embedding, self.entity_embeddings)[0]
        
        # 获取top-k（排除自身）
        top_indices = similarities.argsort(descending=True)[1:top_k+1]
        
        results = []
        for idx in top_indices:
            sim_entity_id = self.entity_id_list[idx]
            sim_score = similarities[idx].item()
            results.append((sim_entity_id, sim_score))
        
        return results