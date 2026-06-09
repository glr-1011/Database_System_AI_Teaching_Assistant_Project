"""
RAG缓存装饰器

为RAG服务提供智能缓存机制，包括：
1. 查询结果缓存 - 缓存常见问题的回答
2. 检索结果缓存 - 缓存向量检索结果
3. 智能缓存键生成 - 根据问题类型生成缓存键
4. 缓存预热 - 预加载常见问题
5. 缓存统计 - 监控缓存命中率
"""

import functools
import hashlib
import json
import time
from typing import Dict, Any, Optional, Callable, List
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class RAGCache:
    """RAG专用缓存"""
    
    def __init__(self, max_size: int = 500, ttl: int = 3600):
        """
        初始化RAG缓存
        
        Args:
            max_size: 最大缓存项数量
            ttl: 默认过期时间（秒）
        """
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.max_size = max_size
        self.default_ttl = ttl
        
        # 统计信息
        self.stats = {
            'hits': 0,
            'misses': 0,
            'total_queries': 0
        }
    
    def generate_cache_key(self, question: str, student_id: str = "", session_id: str = "") -> str:
        """生成缓存键
        
        Args:
            question: 问题文本
            student_id: 学生ID（可选）
            session_id: 会话ID（可选）
            
        Returns:
            缓存键（MD5哈希）
        """
        # 标准化问题文本
        normalized_question = self._normalize_question(question)
        
        # 构建键字符串
        key_parts = [normalized_question]
        if student_id:
            key_parts.append(student_id)
        if session_id:
            key_parts.append(session_id)
        
        key_string = "|".join(key_parts)
        
        # 生成MD5哈希
        return hashlib.md5(key_string.encode('utf-8')).hexdigest()
    
    def _normalize_question(self, question: str) -> str:
        """标准化问题文本
        
        Args:
            question: 原始问题
            
        Returns:
            标准化后的问题
        """
        # 转换为小写
        normalized = question.lower().strip()
        
        # 移除多余空格
        normalized = " ".join(normalized.split())
        
        # 移除标点符号（保留中文标点）
        import re
        normalized = re.sub(r'[^\w\s\u4e00-\u9fff]', '', normalized)
        
        return normalized
    
    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """获取缓存值
        
        Args:
            key: 缓存键
            
        Returns:
            缓存值（如果存在且未过期）
        """
        if key in self.cache:
            item = self.cache[key]
            
            # 检查是否过期
            if time.time() < item['expires_at']:
                self.stats['hits'] += 1
                self.stats['total_queries'] += 1
                logger.debug(f"缓存命中: {key[:20]}...")
                return item['value']
            else:
                # 缓存已过期，删除
                del self.cache[key]
        
        self.stats['misses'] += 1
        self.stats['total_queries'] += 1
        return None
    
    def set(self, key: str, value: Dict[str, Any], ttl: Optional[int] = None) -> None:
        """设置缓存值
        
        Args:
            key: 缓存键
            value: 缓存值
            ttl: 过期时间（秒），默认使用default_ttl
        """
        if len(self.cache) >= self.max_size:
            # 缓存已满，删除最旧的项
            oldest_key = min(self.cache.keys(), key=lambda k: self.cache[k]['created_at'])
            del self.cache[oldest_key]
            logger.debug(f"缓存已满，删除最旧项: {oldest_key[:20]}...")
        
        try:
            size = len(json.dumps(value, default=str))
        except Exception as e:
            logger.warning(f"无法序列化缓存值: {e}")
            size = 0
        
        self.cache[key] = {
            'value': value,
            'created_at': time.time(),
            'expires_at': time.time() + (ttl or self.default_ttl),
            'size': size
        }
    
    def clear(self) -> None:
        """清空缓存"""
        self.cache.clear()
        self.stats = {'hits': 0, 'misses': 0, 'total_queries': 0}
        logger.info("缓存已清空")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计信息
        
        Returns:
            统计信息字典
        """
        hit_rate = 0
        if self.stats['total_queries'] > 0:
            hit_rate = (self.stats['hits'] / self.stats['total_queries']) * 100
        
        return {
            'hits': self.stats['hits'],
            'misses': self.stats['misses'],
            'total_queries': self.stats['total_queries'],
            'hit_rate': hit_rate,
            'cache_size': len(self.cache),
            'max_size': self.max_size
        }
    
    def preload(self, common_questions: List[Dict[str, str]]) -> None:
        """预加载常见问题
        
        Args:
            common_questions: 常见问题列表，每个元素包含question和answer
        """
        logger.info(f"开始预加载 {len(common_questions)} 个常见问题...")
        
        for item in common_questions:
            question = item.get('question', '')
            answer = item.get('answer', '')
            
            if question and answer:
                key = self.generate_cache_key(question)
                self.set(key, {'answer': answer}, ttl=7200)  # 2小时
        
        logger.info(f"预加载完成，缓存大小: {len(self.cache)}")


# 创建全局RAG缓存实例
rag_cache = RAGCache(max_size=500, ttl=3600)


def rag_cached(func: Callable) -> Callable:
    """RAG缓存装饰器
    
    自动缓存RAG服务的回答结果。
    
    使用示例：
        @rag_cached
        def answer_question(self, question: str, student_id: str) -> Dict[str, Any]:
            # RAG逻辑
            pass
    """
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        # 提取参数
        question = kwargs.get('question', args[0] if args else '')
        student_id = kwargs.get('student_id', args[1] if len(args) > 1 else '')
        session_id = kwargs.get('session_id', args[2] if len(args) > 2 else '')
        
        # 生成缓存键
        cache_key = rag_cache.generate_cache_key(question, student_id, session_id)
        
        # 尝试从缓存获取
        cached_result = rag_cache.get(cache_key)
        if cached_result is not None:
            # 添加缓存标记
            cached_result['from_cache'] = True
            cached_result['cached_at'] = datetime.now().isoformat()
            logger.info(f"从缓存返回回答: {question[:30]}...")
            return cached_result
        
        # 执行函数
        result = func(self, *args, **kwargs)
        
        # 缓存结果
        if result and 'answer' in result:
            rag_cache.set(cache_key, result)
            logger.info(f"结果已缓存: {question[:30]}...")
        
        return result
    
    return wrapper


def retrieval_cached(func: Callable) -> Callable:
    """检索缓存装饰器
    
    专门用于缓存向量检索结果。
    """
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        # 提取参数
        query = kwargs.get('query', args[0] if args else '')
        top_k = kwargs.get('top_k', args[1] if len(args) > 1 else 5)
        
        # 生成缓存键
        cache_key = f"retrieval_{rag_cache.generate_cache_key(query)}_{top_k}"
        
        # 尝试从缓存获取
        cached_result = rag_cache.get(cache_key)
        if cached_result is not None:
            logger.debug(f"检索缓存命中: {query[:30]}...")
            return cached_result
        
        # 执行函数
        result = func(self, *args, **kwargs)
        
        # 缓存结果
        if result:
            rag_cache.set(cache_key, result, ttl=1800)  # 30分钟
        
        return result
    
    return wrapper
