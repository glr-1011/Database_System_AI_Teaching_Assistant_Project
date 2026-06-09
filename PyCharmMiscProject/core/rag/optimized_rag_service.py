"""
优化的RAG检索器

针对向量检索和其他核心接口的性能优化：
1. 减少不必要的查询扩展
2. 优化检索参数
3. 实现智能缓存
4. 支持快速检索模式
5. 批量处理优化
"""

import time
import logging
from typing import Dict, Any, List, Optional, Tuple
from functools import lru_cache
import hashlib

logger = logging.getLogger(__name__)


class OptimizedRAGRetriever:
    """优化的RAG检索器"""
    
    def __init__(self, base_retriever, use_cache: bool = True):
        """
        初始化优化的RAG检索器
        
        Args:
            base_retriever: 基础检索器实例
            use_cache: 是否使用缓存
        """
        self.base_retriever = base_retriever
        self.use_cache = use_cache
        
        # 检索缓存
        self.retrieval_cache = {}
        self.cache_size = 500
        
        # 性能统计
        self.stats = {
            'total_retrievals': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'avg_retrieval_time': 0.0
        }
        
        # 优化配置
        self.optimized_config = {
            'fast_mode': False,  # 快速模式：减少检索深度
            'cache_enabled': use_cache,
            'query_expansion_threshold': 0.7,  # 查询扩展阈值
            'max_results': 5,  # 最大结果数
            'min_similarity': 0.3  # 最小相似度
        }
    
    def _generate_cache_key(self, query: str, **kwargs) -> str:
        """生成缓存键"""
        key_data = f"{query}:{str(sorted(kwargs.items()))}"
        return hashlib.md5(key_data.encode('utf-8')).hexdigest()
    
    def _should_use_query_expansion(self, query: str) -> bool:
        """判断是否需要查询扩展"""
        # 简单查询不需要扩展
        if len(query) < 10:
            return False
        
        # 包含特定关键词的查询需要扩展
        expansion_keywords = ['什么是', '如何', '为什么', '怎么', '区别', '对比']
        return any(keyword in query for keyword in expansion_keywords)
    
    def _optimize_query(self, query: str) -> str:
        """优化查询"""
        # 移除多余空格
        optimized = ' '.join(query.split())
        
        # 移除标点符号（保留中文标点）
        import re
        optimized = re.sub(r'[^\w\s\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]', '', optimized)
        
        return optimized.strip()
    
    def _filter_results(self, results: List[Dict[str, Any]], 
                       min_similarity: float = 0.3,
                       max_results: int = 5) -> List[Dict[str, Any]]:
        """过滤和排序结果"""
        # 按相似度过滤
        filtered = [
            result for result in results 
            if result.get('score', 0) >= min_similarity
        ]
        
        # 按相似度排序
        filtered.sort(key=lambda x: x.get('score', 0), reverse=True)
        
        # 限制结果数量
        return filtered[:max_results]
    
    def retrieve(self, query: str, 
                top_k: int = 5,
                use_query_expansion: bool = True,
                use_knowledge_graph: bool = False,
                similarity_threshold: Optional[float] = None,
                fast_mode: bool = False,
                **kwargs) -> Dict[str, Any]:
        """优化的检索方法
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            use_query_expansion: 是否使用查询扩展
            use_knowledge_graph: 是否使用知识图谱
            similarity_threshold: 相似度阈值
            fast_mode: 快速模式（减少处理时间）
            **kwargs: 其他参数
            
        Returns:
            检索结果字典
        """
        start_time = time.time()
        self.stats['total_retrievals'] += 1
        
        try:
            # 优化查询
            optimized_query = self._optimize_query(query)
            
            # 生成缓存键
            cache_key = self._generate_cache_key(
                optimized_query,
                top_k=top_k,
                use_query_expansion=use_query_expansion,
                fast_mode=fast_mode
            )
            
            # 检查缓存
            if self.use_cache and cache_key in self.retrieval_cache:
                self.stats['cache_hits'] += 1
                logger.info(f"缓存命中 - 查询: {query[:50]}...")
                return self.retrieval_cache[cache_key]
            
            self.stats['cache_misses'] += 1
            
            # 决定是否使用查询扩展
            should_expand = use_query_expansion and self._should_use_query_expansion(optimized_query)
            
            # 快速模式配置
            if fast_mode or self.optimized_config['fast_mode']:
                top_k = min(top_k, 3)  # 减少结果数量
                use_knowledge_graph = False  # 禁用知识图谱
                similarity_threshold = similarity_threshold or 0.4  # 提高阈值
            
            # 设置默认相似度阈值
            if similarity_threshold is None:
                similarity_threshold = self.optimized_config['min_similarity']
            
            # 调用基础检索器
            logger.info(f"开始检索 - 查询: {query[:50]}..., 扩展: {should_expand}")
            
            result = self.base_retriever.retrieve(
                query=optimized_query,
                top_k=top_k,
                use_query_expansion=should_expand,
                use_knowledge_graph=use_knowledge_graph,
                similarity_threshold=similarity_threshold,
                **kwargs
            )
            
            # 过滤和优化结果
            if 'results' in result:
                result['results'] = self._filter_results(
                    result['results'],
                    min_similarity=similarity_threshold,
                    max_results=top_k
                )
            
            # 添加性能信息
            retrieval_time = time.time() - start_time
            result['retrieval_time'] = retrieval_time
            result['optimized'] = True
            result['cache_hit'] = False
            
            # 更新平均检索时间
            if self.stats['total_retrievals'] > 0:
                self.stats['avg_retrieval_time'] = (
                    self.stats['avg_retrieval_time'] * (self.stats['total_retrievals'] - 1) + retrieval_time
                ) / self.stats['total_retrievals']
            
            # 缓存结果
            if self.use_cache:
                self._cache_result(cache_key, result)
            
            logger.info(f"检索完成 - 耗时: {retrieval_time:.3f}秒, 结果数: {len(result.get('results', []))}")
            
            return result
            
        except Exception as e:
            logger.error(f"检索失败: {str(e)}", exc_info=True)
            
            # 返回空结果
            return {
                'query': query,
                'results': [],
                'sources': [],
                'expanded_queries': [],
                'retrieval_time': time.time() - start_time,
                'error': str(e)
            }
    
    def _cache_result(self, cache_key: str, result: Dict[str, Any]):
        """缓存检索结果"""
        # 如果缓存已满，删除最旧的条目
        if len(self.retrieval_cache) >= self.cache_size:
            oldest_key = next(iter(self.retrieval_cache))
            del self.retrieval_cache[oldest_key]
        
        self.retrieval_cache[cache_key] = result
    
    def batch_retrieve(self, queries: List[str], **kwargs) -> List[Dict[str, Any]]:
        """批量检索
        
        Args:
            queries: 查询列表
            **kwargs: 检索参数
            
        Returns:
            检索结果列表
        """
        results = []
        for query in queries:
            result = self.retrieve(query, **kwargs)
            results.append(result)
        return results
    
    def clear_cache(self):
        """清空缓存"""
        self.retrieval_cache.clear()
        logger.info("检索缓存已清空")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        cache_hit_rate = 0.0
        if self.stats['total_retrievals'] > 0:
            cache_hit_rate = self.stats['cache_hits'] / self.stats['total_retrievals']
        
        return {
            'total_retrievals': self.stats['total_retrievals'],
            'cache_hits': self.stats['cache_hits'],
            'cache_misses': self.stats['cache_misses'],
            'cache_hit_rate': cache_hit_rate,
            'avg_retrieval_time': self.stats['avg_retrieval_time'],
            'cache_size': len(self.retrieval_cache),
            'config': self.optimized_config
        }
    
    def set_fast_mode(self, enabled: bool):
        """设置快速模式"""
        self.optimized_config['fast_mode'] = enabled
        logger.info(f"快速模式: {'启用' if enabled else '禁用'}")
    
    def set_config(self, **kwargs):
        """设置配置"""
        for key, value in kwargs.items():
            if key in self.optimized_config:
                self.optimized_config[key] = value
                logger.info(f"配置更新 - {key}: {value}")


class OptimizedRAGService:
    """优化的RAG服务"""
    
    def __init__(self, base_rag_service, use_optimized_retriever: bool = True):
        """
        初始化优化的RAG服务
        
        Args:
            base_rag_service: 基础RAG服务
            use_optimized_retriever: 是否使用优化的检索器
        """
        self.base_rag_service = base_rag_service
        
        if use_optimized_retriever:
            self.optimized_retriever = OptimizedRAGRetriever(
                base_rag_service.retriever,
                use_cache=True
            )
            # 替换基础检索器
            self.base_rag_service.retriever = self.optimized_retriever
            logger.info("已启用优化的检索器")
        else:
            self.optimized_retriever = None
    
    def answer_question(self, question: str, student_id: str = "anonymous", 
                       context: str = "", fast_mode: bool = False,
                       **kwargs) -> Dict[str, Any]:
        """优化的问答方法
        
        Args:
            question: 问题文本
            student_id: 学生ID
            context: 上下文
            fast_mode: 快速模式
            **kwargs: 其他参数
            
        Returns:
            回答结果
        """
        start_time = time.time()
        
        try:
            # 设置快速模式
            if self.optimized_retriever and fast_mode:
                self.optimized_retriever.set_fast_mode(True)
            
            # 调用基础服务
            result = self.base_rag_service.answer_question(
                question=question,
                student_id=student_id,
                context=context,
                **kwargs
            )
            
            # 添加性能信息
            total_time = time.time() - start_time
            result['total_time'] = total_time
            result['fast_mode'] = fast_mode
            
            # 恢复正常模式
            if self.optimized_retriever:
                self.optimized_retriever.set_fast_mode(False)
            
            logger.info(f"问答完成 - 耗时: {total_time:.3f}秒, 快速模式: {fast_mode}")
            
            return result
            
        except Exception as e:
            logger.error(f"问答失败: {str(e)}", exc_info=True)
            
            # 恢复正常模式
            if self.optimized_retriever:
                self.optimized_retriever.set_fast_mode(False)
            
            raise
    
    def get_service_info(self) -> Dict[str, Any]:
        """获取服务信息"""
        base_info = self.base_rag_service.get_service_info()
        
        if self.optimized_retriever:
            base_info['optimized_retriever_stats'] = self.optimized_retriever.get_stats()
        
        return base_info
    
    def clear_caches(self):
        """清空所有缓存"""
        if self.optimized_retriever:
            self.optimized_retriever.clear_cache()
        logger.info("所有缓存已清空")


def create_optimized_rag_service(base_rag_service, use_cache: bool = True) -> OptimizedRAGService:
    """创建优化的RAG服务
    
    Args:
        base_rag_service: 基础RAG服务
        use_cache: 是否使用缓存
        
    Returns:
        优化的RAG服务实例
    """
    return OptimizedRAGService(base_rag_service, use_cache)