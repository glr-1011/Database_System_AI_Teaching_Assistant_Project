"""
知识图谱集成模块

将实体链接增强功能集成到现有知识图谱系统中。

主要功能：
1. 与现有知识图谱的集成
2. 实体识别增强
3. 查询处理增强
4. 检索结果增强
"""

import os
import sys
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, field
import logging

# 添加项目路径
try:
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
except:
    pass

try:
    from .enhanced_entity_linker import EnhancedEntityLinker, EnhancedLinkingResult, MultiHopQueryResult
    from .semantic_entity_linker import EntityLinkingConfig
    from .rl_path_optimizer import PathOptimizationConfig
except ImportError:
    from enhanced_entity_linker import EnhancedEntityLinker, EnhancedLinkingResult, MultiHopQueryResult
    from semantic_entity_linker import EntityLinkingConfig
    from rl_path_optimizer import PathOptimizationConfig

logger = logging.getLogger(__name__)


@dataclass
class IntegratedQueryResult:
    """集成查询结果"""
    query: str
    linked_entities: List[EnhancedLinkingResult]
    multi_hop_results: Optional[MultiHopQueryResult]
    related_concepts: List[str]
    reasoning_path: List[str]
    confidence: float


class KnowledgeGraphEntityLinker:
    """知识图谱实体链接器
    
    将增强实体链接功能集成到知识图谱系统中。
    
    Attributes:
        enhanced_linker: 增强实体链接器
        knowledge_graph: 知识图谱
        entity_cache: 实体缓存
    """
    
    def __init__(
        self,
        knowledge_graph: Optional[Any] = None,
        cache_dir: Optional[str] = None
    ):
        """初始化知识图谱实体链接器
        
        Args:
            knowledge_graph: 知识图谱实例
            cache_dir: 缓存目录
        """
        # 初始化增强链接器
        entity_config = EntityLinkingConfig(
            semantic_threshold=0.7,
            fuzzy_threshold=0.6,
            max_candidates=10,
            use_context_disambiguation=True
        )
        
        path_config = PathOptimizationConfig(
            max_path_length=5,
            max_branches=10,
            learning_rate=1e-4
        )
        
        self.enhanced_linker = EnhancedEntityLinker(
            entity_linking_config=entity_config,
            path_config=path_config,
            knowledge_graph=knowledge_graph
        )
        
        self.knowledge_graph = knowledge_graph
        self.cache_dir = cache_dir
        
        # 实体缓存
        self.entity_cache: Dict[str, Dict] = {}
        self.linking_cache: Dict[str, EnhancedLinkingResult] = {}
        
        logger.info("知识图谱实体链接器初始化完成")
    
    def initialize_from_knowledge_graph(self):
        """从现有知识图谱初始化实体数据库"""
        
        if self.knowledge_graph is None:
            logger.warning("知识图谱未提供，无法初始化")
            return
        
        logger.info("从知识图谱初始化实体数据库...")
        
        # 提取实体
        entities = self._extract_entities_from_kg()
        
        # 提取实体义项
        entity_senses = self._extract_entity_senses_from_kg()
        
        # 构建数据库
        self.enhanced_linker.build_entity_database(entities, entity_senses)
        
        logger.info(f"从知识图谱提取了 {len(entities)} 个实体")
    
    def _extract_entities_from_kg(self) -> List[Dict[str, Any]]:
        """从知识图谱提取实体
        
        Returns:
            实体列表
        """
        entities = []
        
        if self.knowledge_graph is None:
            return entities
        
        # 尝试不同的知识图谱接口
        try:
            # 方法1: 使用 entities 属性
            if hasattr(self.knowledge_graph, 'entities'):
                kg_entities = self.knowledge_graph.entities
                
                for entity_id, entity_data in kg_entities.items():
                    entity = {
                        'id': entity_id,
                        'name': entity_data.get('name', entity_id),
                        'type': entity_data.get('type', 'unknown'),
                        'description': entity_data.get('description', ''),
                        'aliases': entity_data.get('aliases', []),
                        'related_terms': entity_data.get('related_terms', [])
                    }
                    entities.append(entity)
            
            # 方法2: 使用 get_entities 方法
            elif hasattr(self.knowledge_graph, 'get_entities'):
                kg_entities = self.knowledge_graph.get_entities()
                
                for entity_data in kg_entities:
                    entity = {
                        'id': entity_data.get('id') or entity_data.get('entity_id'),
                        'name': entity_data.get('name') or entity_data.get('entity_name'),
                        'type': entity_data.get('type', 'unknown'),
                        'description': entity_data.get('description', ''),
                        'aliases': entity_data.get('aliases', []),
                        'related_terms': entity_data.get('related_terms', [])
                    }
                    if entity['id'] and entity['name']:
                        entities.append(entity)
            
            # 方法3: 使用 graph 属性 (NetworkX)
            elif hasattr(self.knowledge_graph, 'graph'):
                import networkx as nx
                
                graph = self.knowledge_graph.graph
                if isinstance(graph, nx.Graph):
                    for node_id in graph.nodes():
                        node_data = graph.nodes[node_id]
                        entity = {
                            'id': str(node_id),
                            'name': node_data.get('name', str(node_id)),
                            'type': node_data.get('type', 'unknown'),
                            'description': node_data.get('description', ''),
                            'aliases': node_data.get('aliases', []),
                            'related_terms': list(graph.neighbors(node_id))
                        }
                        entities.append(entity)
        
        except Exception as e:
            logger.error(f"提取实体时出错: {e}")
        
        return entities
    
    def _extract_entity_senses_from_kg(self) -> List[Dict[str, Any]]:
        """从知识图谱提取实体义项
        
        Returns:
            实体义项列表
        """
        senses = []
        
        # 这里可以根据知识图谱的结构提取实体义项
        # 简化处理：返回空列表
        
        return senses
    
    def link_entities_in_text(
        self,
        text: str,
        extract_mentions: bool = True
    ) -> List[EnhancedLinkingResult]:
        """在文本中链接实体
        
        Args:
            text: 输入文本
            extract_mentions: 是否自动提取实体提及
            
        Returns:
            实体链接结果列表
        """
        # 提取实体提及
        if extract_mentions:
            mentions = self._extract_mentions(text)
        else:
            # 将整个文本作为单个提及
            mentions = [text]
        
        # 链接实体
        results = []
        for mention in mentions:
            # 检查缓存
            cache_key = f"{mention}:{text[:50]}"
            if cache_key in self.linking_cache:
                results.append(self.linking_cache[cache_key])
                continue
            
            # 执行链接
            result = self.enhanced_linker.link(
                mention,
                context=text,
                use_fuzzy=True,
                use_disambiguation=True
            )
            
            # 缓存结果
            self.linking_cache[cache_key] = result
            results.append(result)
        
        return results
    
    def _extract_mentions(self, text: str) -> List[str]:
        """提取实体提及
        
        Args:
            text: 输入文本
            
        Returns:
            实体提及列表
        """
        mentions = []
        
        # 使用实体目录进行匹配
        if hasattr(self.enhanced_linker.semantic_linker, 'entity_name_to_id'):
            entity_names = self.enhanced_linker.semantic_linker.entity_name_to_id.keys()
            
            text_lower = text.lower()
            for name in entity_names:
                if name in text_lower:
                    # 找到匹配的提及
                    # 获取原始大小写
                    idx = text_lower.find(name)
                    if idx >= 0:
                        mention = text[idx:idx+len(name)]
                        mentions.append(mention)
        
        # 去重
        mentions = list(set(mentions))
        
        # 如果没有找到，返回整个文本
        if not mentions:
            mentions = [text]
        
        return mentions
    
    def process_query(
        self,
        query: str,
        use_multi_hop: bool = True,
        max_hops: int = 3
    ) -> IntegratedQueryResult:
        """处理查询
        
        Args:
            query: 查询文本
            use_multi_hop: 是否使用多跳查询
            max_hops: 最大跳数
            
        Returns:
            集成查询结果
        """
        # 1. 链接查询中的实体
        linked_entities = self.link_entities_in_text(query)
        
        # 2. 多跳查询
        multi_hop_results = None
        if use_multi_hop and linked_entities:
            # 选择置信度最高的实体作为起点
            best_entity = max(
                linked_entities,
                key=lambda x: x.confidence if x.entity_id else 0
            )
            
            if best_entity.entity_id:
                multi_hop_results = self.enhanced_linker.multi_hop_query(
                    query,
                    best_entity.entity_id,
                    max_hops=max_hops,
                    use_rl=True
                )
        
        # 3. 获取相关概念
        related_concepts = self._get_related_concepts(linked_entities)
        
        # 4. 构建推理路径
        reasoning_path = self._build_reasoning_path(linked_entities, multi_hop_results)
        
        # 5. 计算整体置信度
        confidence = self._calculate_overall_confidence(linked_entities, multi_hop_results)
        
        return IntegratedQueryResult(
            query=query,
            linked_entities=linked_entities,
            multi_hop_results=multi_hop_results,
            related_concepts=related_concepts,
            reasoning_path=reasoning_path,
            confidence=confidence
        )
    
    def _get_related_concepts(
        self,
        linked_entities: List[EnhancedLinkingResult]
    ) -> List[str]:
        """获取相关概念
        
        Args:
            linked_entities: 链接的实体
            
        Returns:
            相关概念列表
        """
        related = []
        
        for result in linked_entities:
            if result.entity_id and self.knowledge_graph:
                # 从知识图谱获取相关实体
                try:
                    if hasattr(self.knowledge_graph, 'get_related'):
                        related_entities = self.knowledge_graph.get_related(result.entity_id)
                        related.extend(related_entities)
                    elif hasattr(self.knowledge_graph, 'get_neighbors'):
                        neighbors = self.knowledge_graph.get_neighbors(result.entity_id)
                        related.extend(neighbors)
                except:
                    pass
        
        return list(set(related))[:10]  # 限制数量
    
    def _build_reasoning_path(
        self,
        linked_entities: List[EnhancedLinkingResult],
        multi_hop_results: Optional[MultiHopQueryResult]
    ) -> List[str]:
        """构建推理路径
        
        Args:
            linked_entities: 链接的实体
            multi_hop_results: 多跳查询结果
            
        Returns:
            推理路径
        """
        path = []
        
        # 添加实体链接信息
        for result in linked_entities:
            if result.entity_id:
                path.append(f"识别实体: '{result.mention}' -> {result.entity_name}")
        
        # 添加多跳查询路径
        if multi_hop_results and multi_hop_results.reasoning_chain:
            path.extend(multi_hop_results.reasoning_chain)
        
        return path
    
    def _calculate_overall_confidence(
        self,
        linked_entities: List[EnhancedLinkingResult],
        multi_hop_results: Optional[MultiHopQueryResult]
    ) -> float:
        """计算整体置信度
        
        Args:
            linked_entities: 链接的实体
            multi_hop_results: 多跳查询结果
            
        Returns:
            整体置信度
        """
        if not linked_entities:
            return 0.0
        
        # 实体链接置信度
        entity_confidences = [
            e.confidence for e in linked_entities if e.entity_id
        ]
        
        if not entity_confidences:
            return 0.0
        
        avg_entity_conf = sum(entity_confidences) / len(entity_confidences)
        
        # 多跳查询置信度
        if multi_hop_results:
            return (avg_entity_conf + multi_hop_results.confidence) / 2
        
        return avg_entity_conf
    
    def enhance_retrieval_results(
        self,
        query: str,
        retrieval_results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """增强检索结果
        
        Args:
            query: 查询
            retrieval_results: 原始检索结果
            
        Returns:
            增强后的检索结果
        """
        # 处理查询
        query_result = self.process_query(query, use_multi_hop=True)
        
        # 增强每个检索结果
        enhanced_results = []
        for result in retrieval_results:
            enhanced = result.copy()
            
            # 添加实体链接信息
            enhanced['linked_entities'] = [
                {
                    'mention': e.mention,
                    'entity_id': e.entity_id,
                    'entity_name': e.entity_name,
                    'confidence': e.confidence
                }
                for e in query_result.linked_entities if e.entity_id
            ]
            
            # 添加推理路径
            enhanced['reasoning_path'] = query_result.reasoning_path
            
            # 添加相关概念
            enhanced['related_concepts'] = query_result.related_concepts
            
            enhanced_results.append(enhanced)
        
        return enhanced_results
    
    def save(self, directory: str):
        """保存模型
        
        Args:
            directory: 保存目录
        """
        self.enhanced_linker.save(directory)
        logger.info(f"知识图谱实体链接器已保存到: {directory}")
    
    def load(self, directory: str):
        """加载模型
        
        Args:
            directory: 模型目录
        """
        self.enhanced_linker.load(directory)
        logger.info(f"知识图谱实体链接器已从 {directory} 加载")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息
        
        Returns:
            统计信息
        """
        stats = self.enhanced_linker.get_linking_stats()
        stats['cache_size'] = len(self.linking_cache)
        return stats


def integrate_with_existing_kg(kg_instance: Any) -> KnowledgeGraphEntityLinker:
    """与现有知识图谱集成的便捷函数
    
    Args:
        kg_instance: 现有知识图谱实例
        
    Returns:
        知识图谱实体链接器
    """
    linker = KnowledgeGraphEntityLinker(knowledge_graph=kg_instance)
    linker.initialize_from_knowledge_graph()
    return linker