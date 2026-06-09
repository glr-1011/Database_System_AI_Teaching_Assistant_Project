"""
智能去重模块

提供语义感知的去重策略，在过滤重复内容的同时保留有价值的相关内容。
支持分层去重、主题感知去重和语义相似度计算。
"""

import numpy as np
from typing import List, Dict, Set, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import hashlib
import logging

logger = logging.getLogger(__name__)


class SimilarityLevel(Enum):
    """相似度级别"""
    EXACT_DUPLICATE = 0.95      # 完全重复
    HIGHLY_SIMILAR = 0.85       # 高度相似
    MODERATELY_SIMILAR = 0.70   # 中度相似
    LOW_SIMILARITY = 0.50       # 低相似度
    DIFFERENT = 0.00            # 不同


@dataclass
class DedupConfig:
    """去重配置"""
    exact_duplicate_threshold: float = 0.95    # 完全重复阈值
    high_similarity_threshold: float = 0.85    # 高度相似阈值
    moderate_similarity_threshold: float = 0.70  # 中度相似阈值
    min_diversity_ratio: float = 0.3           # 最小多样性比例
    preserve_top_k: int = 3                    # 始终保留前K个结果
    use_semantic_similarity: bool = True       # 是否使用语义相似度


class SmartDeduplicator:
    """智能去重器
    
    实现语义感知的分层去重策略：
    1. 完全重复：直接删除
    2. 高度相似：保留分数最高的
    3. 中度相似：根据多样性决定是否保留
    4. 低相似度：保留
    
    Attributes:
        config: 去重配置
        embedding_model: 嵌入模型（用于语义相似度）
    """
    
    def __init__(self, config: Optional[DedupConfig] = None, embedding_model=None):
        """初始化智能去重器
        
        Args:
            config: 去重配置
            embedding_model: 嵌入模型实例
        """
        self.config = config or DedupConfig()
        self.embedding_model = embedding_model
        self._content_cache: Dict[str, str] = {}  # 内容哈希缓存
    
    def deduplicate(self, results: List[Dict], preserve_diversity: bool = True) -> List[Dict]:
        """执行智能去重
        
        Args:
            results: 检索结果列表
            preserve_diversity: 是否保持结果多样性
            
        Returns:
            去重后的结果列表
        """
        if not results:
            return []
        
        if len(results) <= 1:
            return results
        
        # 按分数排序
        sorted_results = sorted(results, key=lambda x: x.get('score', 0), reverse=True)
        
        # 分层去重
        filtered_results = []
        seen_content_hashes: Set[str] = set()
        seen_embeddings: List[Tuple[np.ndarray, Dict]] = []
        
        for i, result in enumerate(sorted_results):
            content = result.get('content', '')
            if not content:
                continue
            
            # 第一层：完全重复检测（基于哈希）
            content_hash = self._compute_hash(content)
            if content_hash in seen_content_hashes:
                logger.debug(f"过滤完全重复内容: {content[:50]}...")
                continue
            
            # 第二层：语义相似度检测
            if self.config.use_semantic_similarity and self.embedding_model:
                is_duplicate, similarity = self._check_semantic_duplicate(
                    content, seen_embeddings
                )
                
                if is_duplicate:
                    logger.debug(f"过滤语义重复内容 (相似度: {similarity:.3f}): {content[:50]}...")
                    continue
                
                # 如果是中度相似，根据多样性决定是否保留
                if similarity > self.config.moderate_similarity_threshold:
                    if preserve_diversity and not self._should_preserve_for_diversity(
                        result, filtered_results
                    ):
                        logger.debug(f"过滤中度相似内容 (相似度: {similarity:.3f}): {content[:50]}...")
                        continue
            else:
                # 使用文本相似度作为备选
                is_duplicate = self._check_text_duplicate(content, filtered_results)
                if is_duplicate:
                    continue
            
            # 保留结果
            filtered_results.append(result)
            seen_content_hashes.add(content_hash)
            
            # 缓存嵌入向量
            if self.embedding_model:
                try:
                    embedding = self.embedding_model.encode([content])[0]
                    seen_embeddings.append((embedding, result))
                except Exception as e:
                    logger.warning(f"嵌入计算失败: {e}")
            
            # 检查是否达到最小多样性要求
            if preserve_diversity and len(filtered_results) >= self.config.preserve_top_k:
                diversity_ratio = self._calculate_diversity_ratio(filtered_results)
                if diversity_ratio < self.config.min_diversity_ratio:
                    # 多样性不足，继续添加不同内容
                    continue
        
        return filtered_results
    
    def _compute_hash(self, content: str) -> str:
        """计算内容的哈希值
        
        Args:
            content: 内容文本
            
        Returns:
            哈希字符串
        """
        # 规范化内容（去除多余空格，转小写）
        normalized = ' '.join(content.lower().split())
        return hashlib.md5(normalized.encode('utf-8')).hexdigest()
    
    def _check_semantic_duplicate(self, content: str, 
                                  seen_embeddings: List[Tuple[np.ndarray, Dict]]) -> Tuple[bool, float]:
        """检查语义重复
        
        Args:
            content: 待检查内容
            seen_embeddings: 已见内容的嵌入向量列表
            
        Returns:
            (是否重复, 最高相似度)
        """
        if not self.embedding_model or not seen_embeddings:
            return False, 0.0
        
        try:
            # 计算当前内容的嵌入
            content_embedding = self.embedding_model.encode([content])[0]
            
            max_similarity = 0.0
            
            for seen_embedding, seen_result in seen_embeddings:
                # 计算余弦相似度
                similarity = self._cosine_similarity(content_embedding, seen_embedding)
                max_similarity = max(max_similarity, similarity)
                
                # 检查是否完全重复
                if similarity >= self.config.exact_duplicate_threshold:
                    return True, similarity
                
                # 检查是否高度相似（保留分数更高的）
                if similarity >= self.config.high_similarity_threshold:
                    # 如果当前内容分数更高，不视为重复（后续会替换）
                    current_score = 0  # 需要在调用处传入
                    seen_score = seen_result.get('score', 0)
                    # 这里简化处理，假设列表已按分数排序
                    return True, similarity
            
            return False, max_similarity
            
        except Exception as e:
            logger.warning(f"语义相似度计算失败: {e}")
            return False, 0.0
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算余弦相似度
        
        Args:
            vec1: 向量1
            vec2: 向量2
            
        Returns:
            余弦相似度
        """
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(np.dot(vec1, vec2) / (norm1 * norm2))
    
    def _check_text_duplicate(self, content: str, existing_results: List[Dict]) -> bool:
        """基于文本相似度的重复检测（备选方案）
        
        Args:
            content: 待检查内容
            existing_results: 已保留的结果
            
        Returns:
            是否重复
        """
        content_lower = content.lower()
        content_words = set(content_lower.split())
        
        for existing in existing_results:
            existing_content = existing.get('content', '').lower()
            existing_words = set(existing_content.split())
            
            # 计算Jaccard相似度
            if content_words and existing_words:
                intersection = len(content_words & existing_words)
                union = len(content_words | existing_words)
                similarity = intersection / union if union > 0 else 0.0
                
                if similarity >= self.config.high_similarity_threshold:
                    return True
        
        return False
    
    def _should_preserve_for_diversity(self, candidate: Dict, 
                                       selected_results: List[Dict]) -> bool:
        """判断是否应为了多样性而保留
        
        Args:
            candidate: 候选结果
            selected_results: 已选结果
            
        Returns:
            是否应保留
        """
        if len(selected_results) < self.config.preserve_top_k:
            return True
        
        # 检查候选结果是否来自不同源
        candidate_source = candidate.get('source', 'unknown')
        existing_sources = set(r.get('source', 'unknown') for r in selected_results)
        
        # 如果来自新源，优先保留
        if candidate_source not in existing_sources:
            return True
        
        # 检查内容类型多样性
        candidate_type = candidate.get('type', 'unknown')
        existing_types = set(r.get('type', 'unknown') for r in selected_results)
        
        if candidate_type not in existing_types:
            return True
        
        return False
    
    def _calculate_diversity_ratio(self, results: List[Dict]) -> float:
        """计算结果多样性比例
        
        Args:
            results: 结果列表
            
        Returns:
            多样性比例 (0-1)
        """
        if len(results) <= 1:
            return 1.0
        
        # 基于来源和类型计算多样性
        sources = set(r.get('source', 'unknown') for r in results)
        types = set(r.get('type', 'unknown') for r in results)
        
        # 多样性 = (不同源数 + 不同类型数) / (2 * 结果数)
        diversity = (len(sources) + len(types)) / (2 * len(results))
        
        return diversity
    
    def deduplicate_by_clusters(self, results: List[Dict], 
                                n_clusters: int = 5) -> List[Dict]:
        """基于聚类的去重
        
        将结果聚类，从每个聚类中选择代表性结果
        
        Args:
            results: 结果列表
            n_clusters: 聚类数量
            
        Returns:
            去重后的结果
        """
        if not results or len(results) <= n_clusters:
            return results
        
        if not self.embedding_model:
            # 没有嵌入模型，使用普通去重
            return self.deduplicate(results)
        
        try:
            from sklearn.cluster import KMeans
            
            # 计算嵌入向量
            embeddings = []
            valid_results = []
            
            for result in results:
                content = result.get('content', '')
                if content:
                    try:
                        embedding = self.embedding_model.encode([content])[0]
                        embeddings.append(embedding)
                        valid_results.append(result)
                    except Exception as e:
                        logger.warning(f"嵌入计算失败: {e}")
            
            if len(valid_results) <= n_clusters:
                return valid_results
            
            # K-Means聚类
            embeddings_array = np.array(embeddings)
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(embeddings_array)
            
            # 从每个聚类中选择分数最高的结果
            selected_results = []
            for cluster_id in range(n_clusters):
                cluster_results = [
                    valid_results[i] for i in range(len(valid_results))
                    if labels[i] == cluster_id
                ]
                
                if cluster_results:
                    # 选择分数最高的
                    best_result = max(cluster_results, key=lambda x: x.get('score', 0))
                    selected_results.append(best_result)
            
            # 按分数排序
            selected_results.sort(key=lambda x: x.get('score', 0), reverse=True)
            
            return selected_results
            
        except ImportError:
            logger.warning("sklearn未安装，使用普通去重")
            return self.deduplicate(results)
        except Exception as e:
            logger.error(f"聚类去重失败: {e}")
            return self.deduplicate(results)


class ResultDiversifier:
    """结果多样化器
    
    通过MMR(Maximal Marginal Relevance)算法增加结果多样性
    """
    
    def __init__(self, lambda_param: float = 0.5, embedding_model=None):
        """初始化多样化器
        
        Args:
            lambda_param: 相关性和多样性的平衡参数
            embedding_model: 嵌入模型
        """
        self.lambda_param = lambda_param
        self.embedding_model = embedding_model
    
    def diversify(self, results: List[Dict], top_k: int = 10) -> List[Dict]:
        """使用MMR算法增加多样性
        
        Args:
            results: 原始结果列表
            top_k: 返回结果数量
            
        Returns:
            多样化后的结果
        """
        if not results or len(results) <= 1:
            return results
        
        if not self.embedding_model:
            # 没有嵌入模型，直接返回前K个
            return results[:top_k]
        
        try:
            # 计算所有结果的嵌入向量
            embeddings = []
            valid_results = []
            
            for result in results:
                content = result.get('content', '')
                if content:
                    try:
                        embedding = self.embedding_model.encode([content])[0]
                        embeddings.append(embedding)
                        valid_results.append(result)
                    except Exception as e:
                        logger.warning(f"嵌入计算失败: {e}")
            
            if len(valid_results) <= top_k:
                return valid_results
            
            # MMR算法
            selected_indices = []
            remaining_indices = list(range(len(valid_results)))
            
            # 首先选择分数最高的
            first_idx = max(remaining_indices, 
                          key=lambda i: valid_results[i].get('score', 0))
            selected_indices.append(first_idx)
            remaining_indices.remove(first_idx)
            
            # 迭代选择
            while len(selected_indices) < top_k and remaining_indices:
                mmr_scores = []
                
                for idx in remaining_indices:
                    # 相关性分数
                    relevance = valid_results[idx].get('score', 0)
                    
                    # 多样性分数（与已选结果的最大相似度）
                    max_similarity = 0.0
                    for selected_idx in selected_indices:
                        similarity = self._cosine_similarity(
                            embeddings[idx], embeddings[selected_idx]
                        )
                        max_similarity = max(max_similarity, similarity)
                    
                    # MMR分数
                    mmr_score = (self.lambda_param * relevance - 
                                (1 - self.lambda_param) * max_similarity)
                    mmr_scores.append((idx, mmr_score))
                
                # 选择MMR分数最高的
                best_idx = max(mmr_scores, key=lambda x: x[1])[0]
                selected_indices.append(best_idx)
                remaining_indices.remove(best_idx)
            
            # 返回选中的结果
            return [valid_results[i] for i in selected_indices]
            
        except Exception as e:
            logger.error(f"MMR多样化失败: {e}")
            return results[:top_k]
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算余弦相似度"""
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(np.dot(vec1, vec2) / (norm1 * norm2))


# 便捷函数
def smart_deduplicate(results: List[Dict], 
                     embedding_model=None,
                     preserve_diversity: bool = True) -> List[Dict]:
    """便捷去重函数
    
    Args:
        results: 结果列表
        embedding_model: 嵌入模型
        preserve_diversity: 是否保持多样性
        
    Returns:
        去重后的结果
    """
    config = DedupConfig(use_semantic_similarity=(embedding_model is not None))
    deduplicator = SmartDeduplicator(config=config, embedding_model=embedding_model)
    return deduplicator.deduplicate(results, preserve_diversity)


def diversify_results(results: List[Dict], 
                     top_k: int = 10,
                     embedding_model=None,
                     lambda_param: float = 0.5) -> List[Dict]:
    """便捷多样化函数
    
    Args:
        results: 结果列表
        top_k: 返回数量
        embedding_model: 嵌入模型
        lambda_param: MMR参数
        
    Returns:
        多样化后的结果
    """
    diversifier = ResultDiversifier(lambda_param=lambda_param, embedding_model=embedding_model)
    return diversifier.diversify(results, top_k)


if __name__ == "__main__":
    # 测试代码
    print("=" * 80)
    print("智能去重模块测试")
    print("=" * 80)
    
    # 测试数据
    test_results = [
        {'content': 'SQL是结构化查询语言，用于数据库操作', 'score': 0.9, 'source': 'vector'},
        {'content': 'SQL是一种结构化查询语言', 'score': 0.85, 'source': 'vector'},  # 相似
        {'content': '数据库索引可以提高查询性能', 'score': 0.8, 'source': 'kg'},
        {'content': '索引能够加速数据库查询', 'score': 0.75, 'source': 'kg'},  # 相似
        {'content': '事务具有ACID特性', 'score': 0.7, 'source': 'structured'},
        {'content': '完全重复的内容', 'score': 0.6, 'source': 'vector'},
        {'content': '完全重复的内容', 'score': 0.65, 'source': 'vector'},  # 完全重复
    ]
    
    print(f"原始结果数: {len(test_results)}")
    print()
    
    # 测试文本去重
    print("1. 文本去重测试")
    print("-" * 80)
    config = DedupConfig(use_semantic_similarity=False)
    deduplicator = SmartDeduplicator(config=config)
    text_deduped = deduplicator.deduplicate(test_results)
    print(f"去重后结果数: {len(text_deduped)}")
    for i, result in enumerate(text_deduped, 1):
        print(f"  {i}. [{result['source']}] {result['content'][:30]}... (分数: {result['score']})")
    
    print("\n" + "=" * 80)
    print("测试完成")
    print("=" * 80)
