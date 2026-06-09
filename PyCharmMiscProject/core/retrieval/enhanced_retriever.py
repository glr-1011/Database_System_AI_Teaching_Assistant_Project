"""
增强检索模块

功能：
1. 多步骤检索策略
2. 查询分解和重组
3. 智能权重配置
4. 结果融合和重排序
5. 与QueryPreprocessor集成
"""

import os
import sys
import io
import time
import numpy as np
from typing import List, Dict, Optional, Any, Tuple, Set
from collections import defaultdict
from dataclasses import dataclass

# 设置UTF-8编码（修复终端乱码问题）
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
os.environ['PYTHONIOENCODING'] = 'utf-8'

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from core.retrieval.query_preprocessor import QueryPreprocessor, ProcessedQuery, get_query_preprocessor


@dataclass
class RetrievalResult:
    """检索结果"""
    content: str
    metadata: Dict[str, Any]
    score: float
    source: str
    retrieval_step: str  # 来自哪个检索步骤


class EnhancedRetriever:
    """增强检索器
    
    实现多步骤检索策略：
    1. 粗粒度检索 - 使用预处理后的查询进行初步检索
    2. 细粒度检索 - 使用子查询进行精确检索
    3. 融合重排序 - 融合多个检索结果并重新排序
    4. 后处理优化 - 根据查询类型调整权重
    """
    
    def __init__(self, vector_store, knowledge_graph=None):
        """初始化增强检索器
        
        Args:
            vector_store: 向量存储实例
            knowledge_graph: 知识图谱实例（可选）
        """
        self.vector_store = vector_store
        self.knowledge_graph = knowledge_graph
        
        # 查询预处理器
        self.query_preprocessor = get_query_preprocessor()
        
        # 查询类型权重配置
        self.query_type_weights = self._init_query_type_weights()
        
        # 检索配置 - 优化版（降低检索数量以提高响应速度）
        self.config = {
            'coarse_top_k': 15,  # 降低粗粒度检索数量，减少计算负担
            'fine_top_k': 8,     # 降低细粒度检索数量
            'final_top_k': 5,    # 降低最终结果数量
            'similarity_threshold': 0.3,  # 提高相似度阈值，过滤低质量结果
            'enable_multistep': True,
            'enable_reranking': True,
            'diversity_weight': 0.10,  # 降低多样性权重，优先相关性
        }
    
    def _init_query_type_weights(self) -> Dict[str, Dict[str, float]]:
        """初始化查询类型权重配置
        
        针对不同查询类型配置不同的权重：
        - semantic: 语义相似度权重
        - keyword: 关键词匹配权重
        - metadata: 元数据相关性权重
        - quality: 文档质量权重
        - position: 位置权重（越靠前越高）
        """
        return {
            'concept': {
                'semantic': 0.45,
                'keyword': 0.25,
                'metadata': 0.20,
                'quality': 0.10,
                'position': 0.05
            },
            'comparison': {
                'semantic': 0.40,
                'keyword': 0.30,
                'metadata': 0.15,
                'quality': 0.10,
                'position': 0.05
            },
            'syntax': {
                'semantic': 0.35,
                'keyword': 0.35,
                'metadata': 0.15,
                'quality': 0.10,
                'position': 0.05
            },
            'explanation': {
                'semantic': 0.50,
                'keyword': 0.20,
                'metadata': 0.15,
                'quality': 0.10,
                'position': 0.05
            },
            'example': {
                'semantic': 0.40,
                'keyword': 0.30,
                'metadata': 0.15,
                'quality': 0.10,
                'position': 0.05
            },
            'application': {
                'semantic': 0.40,
                'keyword': 0.25,
                'metadata': 0.20,
                'quality': 0.10,
                'position': 0.05
            },
            'complex': {
                'semantic': 0.35,
                'keyword': 0.30,
                'metadata': 0.20,
                'quality': 0.10,
                'position': 0.05
            },
            'other': {
                'semantic': 0.45,
                'keyword': 0.25,
                'metadata': 0.15,
                'quality': 0.10,
                'position': 0.05
            }
        }
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> Dict[str, Any]:
        """执行增强检索
        
        Args:
            query: 用户查询
            top_k: 返回结果数量
            **kwargs: 其他参数
            
        Returns:
            检索结果字典
        """
        start_time = time.time()
        
        # 步骤1: 预处理查询
        processed_query = self.query_preprocessor.preprocess(query)
        
        # 步骤2: 多步骤检索
        if self.config['enable_multistep']:
            results = self._multistep_retrieval(processed_query)
        else:
            results = self._single_step_retrieval(processed_query)
        
        # 步骤3: 融合和重排序
        if self.config['enable_reranking']:
            results = self._rerank_results(results, processed_query)
        
        # 步骤4: 根据查询类型调整分数
        results = self._apply_query_type_weights(results, processed_query.query_type)
        
        # 步骤5: 选择Top-K结果
        final_results = results[:top_k]
        
        # 构建返回结果
        execution_time = time.time() - start_time
        
        return {
            'query': query,
            'processed_query': {
                'cleaned_query': processed_query.cleaned_query,
                'query_type': processed_query.query_type,
                'keywords': processed_query.keywords,
                'expanded_keywords': processed_query.expanded_keywords,
                'language': processed_query.language
            },
            'results': [
                {
                    'content': r.content,
                    'metadata': r.metadata,
                    'score': r.score,
                    'source': r.source
                }
                for r in final_results
            ],
            'total_candidates': len(results),
            'execution_time': execution_time
        }
    
    def _multistep_retrieval(self, processed_query: ProcessedQuery) -> List[RetrievalResult]:
        """多步骤检索 - 优化版
        
        优化策略：
        1. 减少扩展查询数量（最多2个）
        2. 减少子查询数量（最多2个）
        3. 提高阈值过滤，减少低质量结果
        4. 优先使用翻译后的英文查询进行检索
        
        步骤：
        1. 粗粒度检索 - 使用原始查询和翻译后的英文查询
        2. 细粒度检索 - 使用子查询（仅复杂查询）
        3. 结果融合
        """
        all_results = []
        
        # 步骤1: 粗粒度检索（使用原始查询和翻译后的英文查询）
        expanded_queries = [processed_query.cleaned_query]
        # 如果有翻译后的英文查询，添加到检索列表
        if processed_query.english_query and processed_query.english_query != processed_query.cleaned_query:
            expanded_queries.append(processed_query.english_query)
        
        print(f"检索查询列表: {expanded_queries}")
        
        for exp_query in expanded_queries:
            results = self._vector_search(exp_query, top_k=self.config['coarse_top_k'])
            for r in results:
                # 应用阈值过滤，只保留高相关性结果
                score = r.get('combined_score', r.get('similarity', r.get('score', 0)))
                if score >= self.config['similarity_threshold']:
                    all_results.append(RetrievalResult(
                        content=r['content'],
                        metadata=r['metadata'],
                        score=score,
                        source='coarse',
                        retrieval_step='coarse'
                    ))
        
        # 步骤2: 细粒度检索（仅对复杂查询使用子查询）
        if processed_query.complexity in ['complex', 'comparison'] and processed_query.sub_queries:
            for sub_query in processed_query.sub_queries[:2]:  # 最多2个子查询
                results = self._vector_search(sub_query, top_k=self.config['fine_top_k'])
                for r in results:
                    # 应用阈值过滤，只保留高相关性结果
                    score = r.get('combined_score', r.get('similarity', r.get('score', 0))) * 1.1  # 子查询结果加权
                    if score >= 0.5:
                        all_results.append(RetrievalResult(
                            content=r['content'],
                            metadata=r['metadata'],
                            score=score,
                            source='fine',
                            retrieval_step='fine'
                        ))
        
        # 去重
        seen_contents = set()
        unique_results = []
        for r in all_results:
            content_hash = hash(str(r.content[:100]))  # 使用前100个字符作为去重键
            if content_hash not in seen_contents:
                seen_contents.add(content_hash)
                unique_results.append(r)
        
        return unique_results
    
    def _single_step_retrieval(self, processed_query: ProcessedQuery) -> List[RetrievalResult]:
        """单步骤检索（基础检索）"""
        results = self._vector_search(
            processed_query.cleaned_query,
            top_k=self.config['coarse_top_k']
        )
        
        return [
            RetrievalResult(
                content=r['content'],
                metadata=r['metadata'],
                score=r.get('combined_score', r.get('similarity', r.get('score', 0))),
                source='single',
                retrieval_step='single'
            )
            for r in results
        ]
    
    def _vector_search(self, query: str, top_k: int) -> List[Dict]:
        """向量搜索"""
        try:
            if hasattr(self.vector_store, 'similarity_search'):
                return self.vector_store.similarity_search(
                    query,
                    top_k=top_k,
                    similarity_threshold=self.config['similarity_threshold']
                )
            elif hasattr(self.vector_store, 'search'):
                return self.vector_store.search(
                    query,
                    top_k=top_k,
                    similarity_threshold=self.config['similarity_threshold']
                )
            else:
                return []
        except Exception as e:
            print(f"向量搜索失败: {e}")
            return []
    
    def _keyword_search(self, processed_query: ProcessedQuery) -> List[RetrievalResult]:
        """关键词搜索
        
        使用扩展后的关键词进行精确匹配
        """
        results = []
        
        # 获取所有关键词（包括同义词）
        all_keywords = set(processed_query.expanded_keywords)
        for syns in processed_query.synonyms.values():
            all_keywords.update(syns)
        
        # 在向量存储中搜索（如果支持关键词搜索）
        if hasattr(self.vector_store, 'keyword_search'):
            try:
                for keyword in list(all_keywords)[:5]:  # 最多5个关键词
                    keyword_results = self.vector_store.keyword_search(
                        keyword,
                        top_k=5
                    )
                    for r in keyword_results:
                        results.append(RetrievalResult(
                            content=r['content'],
                            metadata=r['metadata'],
                            score=r.get('score', 0.5) * 1.2,  # 关键词匹配加权
                            source='keyword',
                            retrieval_step='keyword'
                        ))
            except Exception as e:
                print(f"关键词搜索失败: {e}")
        
        return results
    
    def _rerank_results(self, results: List[RetrievalResult], 
                       processed_query: ProcessedQuery) -> List[RetrievalResult]:
        """重排序结果 - 优化版
        
        使用改进的MMR（Maximal Marginal Relevance）算法平衡相关性和多样性
        """
        if not results:
            return results
        
        # 计算相关性分数
        for r in results:
            # 基础分数
            base_score = r.score
            
            # 关键词匹配加分
            keyword_bonus = self._calculate_keyword_match_score(
                r.content, processed_query
            )
            
            # 元数据相关性加分
            metadata_bonus = self._calculate_metadata_relevance(
                r.metadata, processed_query
            )
            
            # 文档质量加分
            quality_bonus = self._calculate_document_quality(r)
            
            # 综合分数 - 优化版
            r.score = base_score + keyword_bonus * 0.25 + metadata_bonus * 0.15 + quality_bonus * 0.1
        
        # MMR重排序 - 优化版
        selected = []
        candidates = results.copy()
        
        # 根据查询类型调整多样性权重
        query_type = processed_query.query_type
        if query_type in ['concept', 'explanation']:
            # 概念和解释类查询：降低多样性，提高相关性
            diversity_weight = max(0.1, self.config['diversity_weight'] * 0.8)
        elif query_type in ['comparison', 'example']:
            # 对比和示例类查询：提高多样性
            diversity_weight = min(0.3, self.config['diversity_weight'] * 1.2)
        else:
            # 其他类型：使用默认权重
            diversity_weight = self.config['diversity_weight']
        
        while candidates and len(selected) < self.config['coarse_top_k']:
            if not selected:
                # 选择第一个：相关性最高
                best = max(candidates, key=lambda x: x.score)
            else:
                # MMR选择：平衡相关性和多样性
                best_mmr_score = -float('inf')
                best = None
                
                for candidate in candidates:
                    # 相关性部分
                    relevance = candidate.score
                    
                    # 多样性部分（与已选结果的相似度）
                    max_sim = 0
                    for s in selected:
                        sim = self._calculate_content_similarity(candidate.content, s.content)
                        max_sim = max(max_sim, sim)
                    
                    # 改进的MMR分数计算
                    # 动态调整多样性惩罚，避免过度惩罚高相关性结果
                    diversity_penalty = diversity_weight * max_sim
                    # 对高相关性结果减少多样性惩罚
                    if relevance > 0.8:
                        diversity_penalty *= 0.7
                    elif relevance > 0.6:
                        diversity_penalty *= 0.85
                    
                    mmr_score = (1 - diversity_weight) * relevance - diversity_penalty
                    
                    if mmr_score > best_mmr_score:
                        best_mmr_score = mmr_score
                        best = candidate
            
            if best:
                selected.append(best)
                candidates.remove(best)
        
        return selected
    
    def _calculate_keyword_match_score(self, content: str, 
                                      processed_query: ProcessedQuery) -> float:
        """计算关键词匹配分数"""
        content_lower = content.lower()
        
        # 检查原始关键词
        match_count = 0
        for keyword in processed_query.keywords:
            if keyword.lower() in content_lower:
                match_count += 1
        
        # 检查扩展关键词
        for keyword in processed_query.expanded_keywords:
            if keyword.lower() in content_lower:
                match_count += 0.5
        
        # 检查同义词
        for keyword, syns in processed_query.synonyms.items():
            for syn in syns:
                if syn.lower() in content_lower:
                    match_count += 0.3
        
        # 归一化
        total_keywords = len(processed_query.keywords) + \
                        len(processed_query.expanded_keywords) * 0.5 + \
                        sum(len(syns) for syns in processed_query.synonyms.values()) * 0.3
        
        return min(match_count / max(total_keywords, 1), 1.0)
    
    def _calculate_metadata_relevance(self, metadata: Dict, 
                                     processed_query: ProcessedQuery) -> float:
        """计算元数据相关性"""
        score = 0.0
        
        # 检查元数据中的关键词字段
        if 'keywords' in metadata:
            meta_keywords = metadata['keywords']
            if isinstance(meta_keywords, str):
                meta_keywords = meta_keywords.split(',')
            
            for keyword in processed_query.keywords:
                if any(keyword.lower() in mk.lower() for mk in meta_keywords):
                    score += 0.2
        
        # 检查概括字段
        if 'summary' in metadata:
            summary = metadata['summary'].lower()
            for keyword in processed_query.keywords:
                if keyword.lower() in summary:
                    score += 0.1
        
        # 检查来源
        if 'source' in metadata:
            source = metadata['source'].lower()
            # 如果查询包含特定章节，优先返回该章节的内容
            for keyword in processed_query.keywords:
                if keyword.lower() in source:
                    score += 0.1
        
        return min(score, 1.0)
    
    def _calculate_document_quality(self, result: RetrievalResult) -> float:
        """计算文档质量分数"""
        score = 0.0
        
        # 内容长度（适中为佳）
        content_length = len(result.content)
        if 100 <= content_length <= 1000:
            score += 0.3
        elif content_length > 1000:
            score += 0.2
        else:
            score += 0.1
        
        # 来源完整性
        if result.metadata.get('source'):
            score += 0.2
        if result.metadata.get('chapter'):
            score += 0.1
        if result.metadata.get('page'):
            score += 0.1
        
        # 检索步骤加权
        if result.retrieval_step == 'fine':
            score += 0.2
        elif result.retrieval_step == 'keyword':
            score += 0.15
        
        return min(score, 1.0)
    
    def _calculate_content_similarity(self, content1: str, content2: str) -> float:
        """计算两个内容的相似度（用于MMR）"""
        # 使用简单的Jaccard相似度
        words1 = set(content1.lower().split())
        words2 = set(content2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1 & words2
        union = words1 | words2
        
        return len(intersection) / len(union)
    
    def _apply_query_type_weights(self, results: List[RetrievalResult], 
                                 query_type: str) -> List[RetrievalResult]:
        """应用查询类型权重"""
        weights = self.query_type_weights.get(query_type, self.query_type_weights['other'])
        
        for i, result in enumerate(results):
            # 基础分数
            base_score = result.score
            
            # 位置权重（越靠前越高）
            position_weight = weights['position'] * (1.0 - i / max(len(results), 1))
            
            # 应用权重调整
            result.score = base_score * (1 + position_weight)
        
        # 重新排序
        results.sort(key=lambda x: x.score, reverse=True)
        
        return results
    
    def set_query_type_weights(self, query_type: str, weights: Dict[str, float]):
        """设置查询类型权重
        
        Args:
            query_type: 查询类型
            weights: 权重字典，包含semantic, keyword, metadata, quality, position
        """
        self.query_type_weights[query_type] = weights
    
    def update_config(self, **kwargs):
        """更新配置"""
        self.config.update(kwargs)


# 单例模式
_enhanced_retriever_instance = None


def get_enhanced_retriever(vector_store=None, knowledge_graph=None) -> EnhancedRetriever:
    """获取全局增强检索器实例"""
    global _enhanced_retriever_instance
    if _enhanced_retriever_instance is None:
        if vector_store is None:
            raise ValueError("首次创建需要提供vector_store")
        _enhanced_retriever_instance = EnhancedRetriever(vector_store, knowledge_graph)
    return _enhanced_retriever_instance
