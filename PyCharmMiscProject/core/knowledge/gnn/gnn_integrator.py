"""
GNN知识图谱集成器

将GNN增强的知识图谱集成到现有检索系统中。

主要功能：
1. 与现有知识图谱整合
2. 增强实体识别
3. 改进检索相关性
4. 提供关系推理能力
"""

import os
import json
import logging
from typing import Dict, List, Optional, Tuple, Any, Set
from collections import defaultdict
import numpy as np

from .gnn_knowledge_graph import GNNKnowledgeGraph, GNNKGConfig

logger = logging.getLogger(__name__)


class GNNKGIntegrator:
    """GNN知识图谱集成器
    
    将GNN增强的知识图谱与现有系统集成。
    
    Attributes:
        gnn_kg: GNN知识图谱实例
        enhanced_kg: 增强知识图谱实例
    """
    
    def __init__(
        self,
        gnn_kg: Optional[GNNKnowledgeGraph] = None,
        config: Optional[GNNKGConfig] = None
    ):
        """初始化集成器
        
        Args:
            gnn_kg: GNN知识图谱实例
            config: 配置对象
        """
        self.gnn_kg = gnn_kg or GNNKnowledgeGraph(config)
        self.enhanced_kg = None
        
        self._entity_cache: Dict[str, Dict] = {}
        self._relation_cache: Dict[str, List] = {}
        
        logger.info("GNN知识图谱集成器初始化完成")
    
    def integrate_with_enhanced_kg(self, enhanced_kg):
        """与增强知识图谱集成
        
        Args:
            enhanced_kg: EnhancedKnowledgeGraph实例
        """
        self.enhanced_kg = enhanced_kg
        
        if hasattr(enhanced_kg, 'entities') and enhanced_kg.entities:
            for entity_id, entity_data in enhanced_kg.entities.items():
                entity_name = entity_data.get('name', entity_id)
                self.gnn_kg.add_entity(
                    name=entity_name,
                    category=entity_data.get('category', 'unknown'),
                    definition=entity_data.get('definition', ''),
                    attributes=entity_data.get('attributes', {})
                )
        
        if hasattr(enhanced_kg, 'relations') and enhanced_kg.relations:
            for source_id, relations in enhanced_kg.relations.items():
                source_name = enhanced_kg.entities.get(source_id, {}).get('name', source_id)
                for rel in relations:
                    target_id = rel.get('target')
                    rel_type = rel.get('type')
                    target_name = enhanced_kg.entities.get(target_id, {}).get('name', target_id)
                    
                    if source_name and target_name and rel_type:
                        self.gnn_kg.add_triple(source_name, rel_type, target_name)
        
        self.gnn_kg.initialize_gnn()
        
        logger.info(f"与增强知识图谱集成完成: {len(self.gnn_kg.entities)}个实体, {len(self.gnn_kg.triples)}个三元组")
    
    def enhance_entity_recognition(
        self,
        text: str,
        use_gnn: bool = True,
        threshold: float = 0.5
    ) -> List[Dict]:
        """增强实体识别
        
        Args:
            text: 输入文本
            use_gnn: 是否使用GNN
            threshold: 相似度阈值
            
        Returns:
            识别的实体列表
        """
        entities = []
        
        if self.enhanced_kg and hasattr(self.enhanced_kg, 'identify_entities'):
            entities = self.enhanced_kg.identify_entities(text, use_semantic=True)
        
        if use_gnn:
            gnn_entities = self.gnn_kg.identify_entities(text, use_gnn=True, threshold=threshold)
            
            for gnn_entity in gnn_entities:
                if not any(e.get('name') == gnn_entity['name'] for e in entities):
                    entities.append(gnn_entity)
        
        entities.sort(key=lambda x: x.get('confidence', 0), reverse=True)
        
        return entities
    
    def get_enhanced_entity_context(
        self,
        entity: str,
        include_related: bool = True,
        include_reasoning: bool = True
    ) -> str:
        """获取增强的实体上下文
        
        Args:
            entity: 实体名称
            include_related: 是否包含相关实体
            include_reasoning: 是否包含推理结果
            
        Returns:
            增强的上下文描述
        """
        context_parts = []
        
        context_parts.append(self.gnn_kg.get_entity_context(entity))
        
        if include_related:
            similar = self.gnn_kg.find_similar_entities(entity, top_k=3)
            if similar:
                similar_names = [f"{name}({score:.2f})" for name, score in similar]
                context_parts.append(f"相似实体: {', '.join(similar_names)}")
        
        if include_reasoning:
            related = self.gnn_kg.get_related_entities(entity, depth=2)
            if related:
                relations = defaultdict(list)
                for r in related[:5]:
                    relations[r['relation']].append(r['name'])
                
                rel_strs = []
                for rel, names in relations.items():
                    rel_strs.append(f"{rel}: {', '.join(names[:2])}")
                context_parts.append(f"关系推理: {'; '.join(rel_strs)}")
        
        return "; ".join(context_parts)
    
    def enhance_retrieval_results(
        self,
        query: str,
        results: List[Dict],
        top_k: int = 10
    ) -> List[Dict]:
        """增强检索结果
        
        Args:
            query: 查询文本
            results: 原始检索结果
            top_k: 返回数量
            
        Returns:
            增强的检索结果
        """
        query_entities = self.enhance_entity_recognition(query)
        query_entity_names = {e['name'] for e in query_entities}
        
        enhanced_results = []
        
        for result in results:
            enhanced = result.copy()
            
            content = result.get('content', '')
            result_entities = self.enhance_entity_recognition(content)
            
            entity_overlap = len(query_entity_names & {e['name'] for e in result_entities})
            entity_boost = min(0.2, entity_overlap * 0.05)
            
            if 'score' in enhanced:
                enhanced['original_score'] = enhanced['score']
                enhanced['score'] = min(1.0, enhanced['score'] + entity_boost)
            
            enhanced['matched_entities'] = [e['name'] for e in result_entities if e['name'] in query_entity_names]
            enhanced['all_entities'] = [e['name'] for e in result_entities]
            
            if query_entities and result_entities:
                query_emb = self.gnn_kg.get_entity_embedding(query_entities[0]['name'])
                result_emb = self.gnn_kg.get_entity_embedding(result_entities[0]['name'])
                
                if query_emb is not None and result_emb is not None:
                    from numpy import dot
                    from numpy.linalg import norm
                    semantic_sim = dot(query_emb, result_emb) / (norm(query_emb) * norm(result_emb) + 1e-10)
                    enhanced['semantic_similarity'] = float(semantic_sim)
            
            enhanced_results.append(enhanced)
        
        enhanced_results.sort(key=lambda x: x.get('score', 0), reverse=True)
        
        return enhanced_results[:top_k]
    
    def get_related_knowledge(
        self,
        entities: List[str],
        max_depth: int = 2
    ) -> Dict[str, Any]:
        """获取相关知识
        
        Args:
            entities: 实体列表
            max_depth: 最大搜索深度
            
        Returns:
            相关知识字典
        """
        knowledge = {
            'entities': {},
            'relations': [],
            'reasoning_paths': []
        }
        
        for entity in entities:
            if entity in self.gnn_kg.entities:
                knowledge['entities'][entity] = self.gnn_kg.entities[entity]
                
                related = self.gnn_kg.get_related_entities(entity, depth=max_depth)
                for r in related:
                    knowledge['relations'].append({
                        'source': entity,
                        'target': r['name'],
                        'relation': r['relation'],
                        'direction': r['direction']
                    })
        
        if len(entities) >= 2:
            for i, e1 in enumerate(entities):
                for e2 in entities[i+1:]:
                    paths = self.gnn_kg.reason_relation(e1, e2)
                    for path in paths[:3]:
                        knowledge['reasoning_paths'].append({
                            'from': e1,
                            'to': e2,
                            'path': path.reasoning_path,
                            'confidence': path.confidence
                        })
        
        return knowledge
    
    def suggest_query_expansion(
        self,
        query: str,
        max_expansions: int = 5
    ) -> List[str]:
        """建议查询扩展
        
        Args:
            query: 原始查询
            max_expansions: 最大扩展数量
            
        Returns:
            扩展查询列表
        """
        expansions = []
        
        entities = self.enhance_entity_recognition(query)
        
        for entity_data in entities[:2]:
            entity = entity_data['name']
            
            similar = self.gnn_kg.find_similar_entities(entity, top_k=2)
            for sim_entity, score in similar:
                if sim_entity != entity and score > 0.7:
                    expanded = query.replace(entity, sim_entity)
                    if expanded != query:
                        expansions.append(expanded)
            
            related = self.gnn_kg.get_related_entities(entity, depth=1)
            for rel in related[:2]:
                if rel['direction'] == 'outgoing':
                    expansions.append(f"{query} {rel['name']}")
        
        return expansions[:max_expansions]
    
    def build_from_documents(
        self,
        documents: List[str],
        existing_entities: Optional[Dict] = None,
        existing_relations: Optional[Dict] = None
    ):
        """从文档构建知识图谱
        
        Args:
            documents: 文档列表
            existing_entities: 已有实体
            existing_relations: 已有关系
        """
        if existing_entities:
            for entity_id, entity_data in existing_entities.items():
                entity_name = entity_data.get('name', entity_id)
                self.gnn_kg.add_entity(
                    name=entity_name,
                    category=entity_data.get('category', 'unknown'),
                    definition=entity_data.get('definition', ''),
                    attributes=entity_data.get('attributes', {})
                )
        
        if existing_relations:
            for source_id, relations in existing_relations.items():
                source_name = existing_entities.get(source_id, {}).get('name', source_id) if existing_entities else source_id
                for rel in relations:
                    target_id = rel.get('target')
                    rel_type = rel.get('type')
                    target_name = existing_entities.get(target_id, {}).get('name', target_id) if existing_entities else target_id
                    
                    if source_name and target_name and rel_type:
                        self.gnn_kg.add_triple(source_name, rel_type, target_name)
        
        for doc in documents:
            entities = self.enhance_entity_recognition(doc, use_gnn=False)
            
            for i, e1 in enumerate(entities):
                for e2 in entities[i+1:]:
                    predicted = self.gnn_kg.predict_relation(e1['name'], e2['name'], top_k=1)
                    if predicted:
                        rel, score = predicted[0]
                        if score > 0.5:
                            self.gnn_kg.add_triple(e1['name'], rel, e2['name'])
        
        self.gnn_kg.initialize_gnn()
        
        logger.info(f"从文档构建知识图谱完成: {len(self.gnn_kg.entities)}个实体, {len(self.gnn_kg.triples)}个三元组")
    
    def save(self, path: str):
        """保存集成器状态
        
        Args:
            path: 保存路径
        """
        self.gnn_kg.save(path)
        logger.info(f"集成器状态保存到: {path}")
    
    def load(self, path: str):
        """加载集成器状态
        
        Args:
            path: 文件路径
        """
        self.gnn_kg.load(path)
        logger.info(f"集成器状态从 {path} 加载完成")
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息
        
        Returns:
            统计信息字典
        """
        stats = self.gnn_kg.get_statistics()
        stats['enhanced_kg_integrated'] = self.enhanced_kg is not None
        return stats


def create_gnn_kg_from_enhanced_kg(enhanced_kg, config: Optional[GNNKGConfig] = None) -> GNNKnowledgeGraph:
    """从增强知识图谱创建GNN知识图谱
    
    Args:
        enhanced_kg: EnhancedKnowledgeGraph实例
        config: 配置对象
        
    Returns:
        GNNKnowledgeGraph实例
    """
    integrator = GNNKGIntegrator(config=config)
    integrator.integrate_with_enhanced_kg(enhanced_kg)
    return integrator.gnn_kg
