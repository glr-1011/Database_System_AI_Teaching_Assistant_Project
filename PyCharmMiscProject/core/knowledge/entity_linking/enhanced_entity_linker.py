"""
增强型实体链接器

整合语义相似度、模糊匹配、实体消歧和强化学习路径优化的完整实体链接系统。

主要功能：
1. 统一实体链接接口
2. 多策略融合
3. 知识图谱集成
4. 多跳查询优化
"""

import os
import json
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, field
from collections import defaultdict
import logging

try:
    from .semantic_entity_linker import (
        SemanticEntityLinker, EntityLinkingConfig,
        EntityLinkingResult, EntityCandidate, LinkingStrategy
    )
    from .fuzzy_matcher import FuzzyEntityMatcher, FuzzyMatchResult
    from .disambiguation import (
        EntityDisambiguator, DisambiguationContext,
        DisambiguationResult
    )
    from .rl_path_optimizer import (
        RLPathOptimizer, PathEnvironment, PathOptimizationConfig, PathResult
    )
except ImportError:
    from semantic_entity_linker import (
        SemanticEntityLinker, EntityLinkingConfig,
        EntityLinkingResult, EntityCandidate, LinkingStrategy
    )
    from fuzzy_matcher import FuzzyEntityMatcher, FuzzyMatchResult
    from disambiguation import (
        EntityDisambiguator, DisambiguationContext,
        DisambiguationResult
    )
    from rl_path_optimizer import (
        RLPathOptimizer, PathEnvironment, PathOptimizationConfig, PathResult
    )

logger = logging.getLogger(__name__)


@dataclass
class EnhancedLinkingResult:
    """增强链接结果"""
    mention: str
    entity_id: Optional[str]
    entity_name: Optional[str]
    confidence: float
    linking_method: str
    semantic_result: Optional[EntityLinkingResult] = None
    fuzzy_results: List[FuzzyMatchResult] = field(default_factory=list)
    disambiguation_result: Optional[DisambiguationResult] = None
    path_result: Optional[PathResult] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MultiHopQueryResult:
    """多跳查询结果"""
    query: str
    start_entity: str
    paths: List[PathResult]
    aggregated_answer: Optional[str]
    confidence: float
    reasoning_chain: List[str]


class EnhancedEntityLinker:
    """增强型实体链接器
    
    整合多种技术的完整实体链接解决方案：
    1. 语义相似度匹配
    2. 模糊匹配
    3. 实体消歧
    4. 强化学习路径优化
    
    Attributes:
        semantic_linker: 语义链接器
        fuzzy_matcher: 模糊匹配器
        disambiguator: 实体消歧器
        path_optimizer: 路径优化器
        knowledge_graph: 知识图谱
    """
    
    def __init__(
        self,
        entity_linking_config: Optional[EntityLinkingConfig] = None,
        path_config: Optional[PathOptimizationConfig] = None,
        knowledge_graph: Optional[Any] = None,
        embedding_model: Optional[Any] = None
    ):
        """初始化增强型实体链接器
        
        Args:
            entity_linking_config: 实体链接配置
            path_config: 路径优化配置
            knowledge_graph: 知识图谱
            embedding_model: 嵌入模型
        """
        # 初始化各组件
        self.semantic_linker = SemanticEntityLinker(entity_linking_config)
        self.fuzzy_matcher = FuzzyEntityMatcher()
        self.disambiguator = EntityDisambiguator(embedding_model=embedding_model)
        self.path_optimizer = RLPathOptimizer(path_config)
        
        self.knowledge_graph = knowledge_graph
        
        # 统计信息
        self.linking_stats = {
            'total_queries': 0,
            'semantic_success': 0,
            'fuzzy_success': 0,
            'disambiguation_needed': 0,
            'path_optimization_used': 0
        }
        
        logger.info("增强型实体链接器初始化完成")
    
    def build_entity_database(
        self,
        entities: List[Dict[str, Any]],
        entity_senses: Optional[List[Dict]] = None
    ):
        """构建实体数据库
        
        Args:
            entities: 实体列表
            entity_senses: 实体义项列表
        """
        logger.info(f"构建实体数据库: {len(entities)}个实体")
        
        # 构建语义链接器索引
        self.semantic_linker.build_entity_catalog(entities)
        
        # 构建模糊匹配器索引
        self.fuzzy_matcher.build_index(entities)
        
        # 构建消歧义项库
        if entity_senses:
            self.disambiguator.build_sense_inventory(entity_senses)
        
        logger.info("实体数据库构建完成")
    
    def link(
        self,
        mention: str,
        context: Optional[str] = None,
        use_fuzzy: bool = True,
        use_disambiguation: bool = True,
        entity_type: Optional[str] = None
    ) -> EnhancedLinkingResult:
        """执行实体链接
        
        Args:
            mention: 实体提及
            context: 上下文
            use_fuzzy: 是否使用模糊匹配
            use_disambiguation: 是否使用消歧
            entity_type: 实体类型过滤
            
        Returns:
            增强链接结果
        """
        self.linking_stats['total_queries'] += 1
        
        # 1. 语义链接
        semantic_result = self.semantic_linker.link(
            mention, context, LinkingStrategy.HYBRID, entity_type
        )
        
        # 如果语义链接成功且置信度高，直接返回
        if semantic_result.confidence >= 0.9:
            self.linking_stats['semantic_success'] += 1
            return EnhancedLinkingResult(
                mention=mention,
                entity_id=semantic_result.entity_id,
                entity_name=semantic_result.entity_name,
                confidence=semantic_result.confidence,
                linking_method="semantic_direct",
                semantic_result=semantic_result
            )
        
        # 2. 模糊匹配
        fuzzy_results = []
        if use_fuzzy and semantic_result.confidence < 0.8:
            fuzzy_results = self.fuzzy_matcher.match(mention, top_k=5)
            
            if fuzzy_results and fuzzy_results[0].score >= 0.85:
                self.linking_stats['fuzzy_success'] += 1
                best_fuzzy = fuzzy_results[0]
                
                return EnhancedLinkingResult(
                    mention=mention,
                    entity_id=best_fuzzy.entity_id,
                    entity_name=best_fuzzy.entity_name,
                    confidence=best_fuzzy.score,
                    linking_method="fuzzy",
                    semantic_result=semantic_result,
                    fuzzy_results=fuzzy_results
                )
        
        # 3. 实体消歧
        disambiguation_result = None
        if use_disambiguation and context:
            # 收集候选
            all_candidates = list(semantic_result.candidates)
            
            # 添加模糊匹配结果作为候选
            for fuzzy_result in fuzzy_results:
                candidate = EntityCandidate(
                    entity_id=fuzzy_result.entity_id,
                    entity_name=fuzzy_result.entity_name,
                    entity_type="unknown",
                    score=fuzzy_result.score,
                    confidence=fuzzy_result.score,
                    match_type=fuzzy_result.match_method
                )
                if not any(c.entity_id == candidate.entity_id for c in all_candidates):
                    all_candidates.append(candidate)
            
            if len(all_candidates) > 1:
                self.linking_stats['disambiguation_needed'] += 1
                
                # 构建消歧上下文
                dis_context = DisambiguationContext(
                    text=context,
                    position=context.find(mention) if mention in context else 0,
                    surrounding_entities=[]  # 可以添加周围实体
                )
                
                # 执行消歧
                # 简化处理：选择分数最高的候选
                best_candidate = max(all_candidates, key=lambda x: x.score)
                
                return EnhancedLinkingResult(
                    mention=mention,
                    entity_id=best_candidate.entity_id,
                    entity_name=best_candidate.entity_name,
                    confidence=best_candidate.confidence * 0.9,  # 消歧降低置信度
                    linking_method="disambiguation",
                    semantic_result=semantic_result,
                    fuzzy_results=fuzzy_results,
                    disambiguation_result=disambiguation_result
                )
        
        # 返回语义链接结果（即使置信度不高）
        return EnhancedLinkingResult(
            mention=mention,
            entity_id=semantic_result.entity_id,
            entity_name=semantic_result.entity_name,
            confidence=semantic_result.confidence,
            linking_method="semantic",
            semantic_result=semantic_result,
            fuzzy_results=fuzzy_results
        )
    
    def link_batch(
        self,
        mentions: List[str],
        contexts: Optional[List[str]] = None,
        **kwargs
    ) -> List[EnhancedLinkingResult]:
        """批量实体链接
        
        Args:
            mentions: 提及列表
            contexts: 上下文列表
            **kwargs: 其他参数
            
        Returns:
            链接结果列表
        """
        contexts = contexts or [None] * len(mentions)
        results = []
        
        for mention, context in zip(mentions, contexts):
            result = self.link(mention, context, **kwargs)
            results.append(result)
        
        return results
    
    def multi_hop_query(
        self,
        query: str,
        start_entity: str,
        max_hops: int = 3,
        use_rl: bool = True
    ) -> MultiHopQueryResult:
        """执行多跳查询
        
        Args:
            query: 查询文本
            start_entity: 起始实体
            max_hops: 最大跳数
            use_rl: 是否使用强化学习优化
            
        Returns:
            多跳查询结果
        """
        self.linking_stats['path_optimization_used'] += 1
        
        if use_rl and self.knowledge_graph:
            # 使用强化学习优化
            environment = PathEnvironment(
                self.knowledge_graph,
                self.semantic_linker.embedding_model,
                self.path_optimizer.config
            )
            
            # 执行路径优化
            path_result = self.path_optimizer.optimize_path(
                environment,
                start_entity,
                query,
                max_steps=max_hops * 10
            )
            
            # 构建推理链
            reasoning_chain = [
                f"步骤{i+1}: {step}"
                for i, step in enumerate(path_result.reasoning_chain)
            ]
            
            return MultiHopQueryResult(
                query=query,
                start_entity=start_entity,
                paths=[path_result],
                aggregated_answer=path_result.end_entity,
                confidence=path_result.confidence,
                reasoning_chain=reasoning_chain
            )
        else:
            # 使用传统BFS搜索
            paths = self._bfs_search(start_entity, query, max_hops)
            
            return MultiHopQueryResult(
                query=query,
                start_entity=start_entity,
                paths=paths,
                aggregated_answer=paths[0].end_entity if paths else None,
                confidence=paths[0].confidence if paths else 0.0,
                reasoning_chain=[f"步骤{i+1}: {step}" for i, step in enumerate(paths[0].reasoning_chain)] if paths else []
            )
    
    def _bfs_search(
        self,
        start_entity: str,
        query: str,
        max_hops: int
    ) -> List[PathResult]:
        """BFS搜索路径
        
        Args:
            start_entity: 起始实体
            query: 查询
            max_hops: 最大跳数
            
        Returns:
            路径结果列表
        """
        if not self.knowledge_graph:
            return []
        
        # 计算查询嵌入
        query_embedding = self.semantic_linker.embedding_model.encode(query)
        
        # BFS
        from collections import deque
        queue = deque([(start_entity, [], 0)])
        visited = {start_entity}
        results = []
        
        while queue and len(results) < 5:
            current, path, depth = queue.popleft()
            
            if depth >= max_hops:
                continue
            
            # 获取邻居
            neighbors = []
            if hasattr(self.knowledge_graph, 'get_neighbors'):
                neighbors = self.knowledge_graph.get_neighbors(current)
            
            for neighbor in neighbors:
                if neighbor not in visited:
                    visited.add(neighbor)
                    
                    # 获取关系
                    relation = None
                    if hasattr(self.knowledge_graph, 'get_relation'):
                        relation = self.knowledge_graph.get_relation(current, neighbor)
                    
                    new_path = path + [(current, relation or 'related', neighbor)]
                    
                    # 评估路径
                    path_text = " ".join([f"{h} {r} {t}" for h, r, t in new_path])
                    path_embedding = self.semantic_linker.embedding_model.encode(path_text)
                    
                    similarity = np.dot(query_embedding, path_embedding) / (
                        np.linalg.norm(query_embedding) * np.linalg.norm(path_embedding) + 1e-8
                    )
                    
                    if similarity > 0.6:
                        results.append(PathResult(
                            start_entity=start_entity,
                            end_entity=neighbor,
                            path=new_path,
                            confidence=similarity,
                            relevance_score=similarity,
                            reasoning_chain=[f"{h} -{r}-> {t}" for h, r, t in new_path]
                        ))
                    
                    queue.append((neighbor, new_path, depth + 1))
        
        # 排序
        results.sort(key=lambda x: x.confidence, reverse=True)
        return results[:3]
    
    def train_path_optimizer(
        self,
        training_data: List[Dict[str, Any]],
        epochs: int = 10
    ) -> Dict[str, List[float]]:
        """训练路径优化器
        
        Args:
            training_data: 训练数据
            epochs: 训练轮数
            
        Returns:
            训练历史
        """
        history = {
            'critic_loss': [],
            'actor_loss': [],
            'epsilon': []
        }
        
        for epoch in range(epochs):
            epoch_critic_losses = []
            epoch_actor_losses = []
            
            for sample in training_data:
                query = sample.get('query', '')
                start_entity = sample.get('start_entity', '')
                target_entities = set(sample.get('target_entities', []))
                
                # 创建环境
                environment = PathEnvironment(
                    self.knowledge_graph,
                    self.semantic_linker.embedding_model,
                    self.path_optimizer.config
                )
                
                # 重置环境
                state = environment.reset(start_entity, query, target_entities)
                
                # 执行episode
                for step in range(50):
                    valid_actions = environment.get_valid_actions()
                    action = self.path_optimizer.select_action(
                        state, valid_actions, training=True
                    )
                    
                    # 选择下一个实体
                    next_entity = None
                    if action.name == 'EXPAND':
                        neighbors = environment._get_neighbors(state.current_entity)
                        if neighbors:
                            next_entity = np.random.choice(neighbors)
                    
                    # 执行动作
                    next_state, reward, done, info = environment.step(action, next_entity)
                    
                    # 存储经验
                    self.path_optimizer.store_experience(
                        state, action, reward, next_state, done
                    )
                    
                    # 训练
                    stats = self.path_optimizer.train_step()
                    if stats:
                        epoch_critic_losses.append(stats.get('critic_loss', 0))
                        epoch_actor_losses.append(stats.get('actor_loss', 0))
                    
                    state = next_state
                    
                    if done:
                        break
            
            # 记录历史
            if epoch_critic_losses:
                history['critic_loss'].append(np.mean(epoch_critic_losses))
            if epoch_actor_losses:
                history['actor_loss'].append(np.mean(epoch_actor_losses))
            history['epsilon'].append(self.path_optimizer.epsilon)
            
            logger.info(f"Epoch {epoch+1}/{epochs}: "
                       f"critic_loss={history['critic_loss'][-1] if history['critic_loss'] else 0:.4f}, "
                       f"epsilon={self.path_optimizer.epsilon:.4f}")
        
        return history
    
    def get_linking_stats(self) -> Dict[str, Any]:
        """获取链接统计信息
        
        Returns:
            统计信息
        """
        stats = self.linking_stats.copy()
        
        if stats['total_queries'] > 0:
            stats['semantic_success_rate'] = stats['semantic_success'] / stats['total_queries']
            stats['fuzzy_success_rate'] = stats['fuzzy_success'] / stats['total_queries']
            stats['disambiguation_rate'] = stats['disambiguation_needed'] / stats['total_queries']
        
        return stats
    
    def save(self, directory: str):
        """保存模型
        
        Args:
            directory: 保存目录
        """
        os.makedirs(directory, exist_ok=True)
        
        # 保存路径优化器
        self.path_optimizer.save_model(os.path.join(directory, 'path_optimizer.pt'))
        
        # 保存统计信息
        with open(os.path.join(directory, 'stats.json'), 'w') as f:
            json.dump(self.linking_stats, f)
        
        logger.info(f"模型已保存到: {directory}")
    
    def load(self, directory: str):
        """加载模型
        
        Args:
            directory: 模型目录
        """
        # 加载路径优化器
        path_optimizer_file = os.path.join(directory, 'path_optimizer.pt')
        if os.path.exists(path_optimizer_file):
            self.path_optimizer.load_model(path_optimizer_file)
        
        # 加载统计信息
        stats_file = os.path.join(directory, 'stats.json')
        if os.path.exists(stats_file):
            with open(stats_file, 'r') as f:
                self.linking_stats = json.load(f)
        
        logger.info(f"模型已从 {directory} 加载")