"""
优化的缓存机制

针对现有缓存机制的问题进行重新设计：
1. 简化缓存键生成策略，提高命中率
2. 实现智能缓存预热
3. 增加缓存命中率统计和监控
4. 优化缓存淘汰策略
5. 支持分层缓存和批量操作
"""

import json
import time
import hashlib
import threading
import re
from typing import Dict, Any, Optional, List, Callable, Tuple
from datetime import datetime, timedelta
from collections import OrderedDict
import logging

logger = logging.getLogger(__name__)


class OptimizedCacheItem:
    """优化的缓存项"""
    
    def __init__(self, key: str, value: Any, ttl: int = 3600, access_count: int = 0):
        """
        初始化缓存项
        
        Args:
            key: 缓存键
            value: 缓存值
            ttl: 过期时间（秒），默认1小时
            access_count: 访问次数
        """
        self.key = key
        self.value = value
        self.created_at = time.time()
        self.last_accessed = time.time()
        self.ttl = ttl
        self.access_count = access_count
        self.size = self._calculate_size()
    
    def _calculate_size(self) -> int:
        """计算缓存项大小（字节）"""
        try:
            return len(json.dumps(self.value).encode('utf-8'))
        except:
            return len(str(self.value))
    
    def is_expired(self) -> bool:
        """检查缓存项是否过期"""
        return time.time() > self.created_at + self.ttl
    
    def access(self):
        """记录访问"""
        self.access_count += 1
        self.last_accessed = time.time()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "key": self.key,
            "value": self.value,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "ttl": self.ttl,
            "access_count": self.access_count,
            "size": self.size
        }


class OptimizedMemoryCache:
    """优化的内存缓存"""
    
    def __init__(self, max_size: int = 1000, max_memory_mb: int = 100, default_ttl: int = 3600):
        """
        初始化优化的内存缓存
        
        Args:
            max_size: 最大缓存项数量
            max_memory_mb: 最大内存使用量（MB）
            default_ttl: 默认过期时间（秒）
        """
        self.cache: OrderedDict[str, OptimizedCacheItem] = OrderedDict()
        self.max_size = max_size
        self.max_memory = max_memory_mb * 1024 * 1024  # 转换为字节
        self.default_ttl = default_ttl
        self.lock = threading.RLock()
        
        # 统计信息
        self.stats = {
            'hits': 0,
            'misses': 0,
            'evictions': 0,
            'expirations': 0
        }
    
    def _simplify_key(self, key: str) -> str:
        """简化缓存键，提高命中率"""
        # 移除时间戳等变化的部分
        simplified = key
        simplified = re.sub(r'timestamp=\d+', '', simplified)
        simplified = re.sub(r'time=\d+', '', simplified)
        simplified = re.sub(r'date=\d{4}-\d{2}-\d{2}', '', simplified)
        simplified = re.sub(r'\s+', '', simplified)  # 移除多余空格
        return simplified
    
    def _generate_hash_key(self, key: str) -> str:
        """生成哈希键，避免键过长"""
        if len(key) > 100:
            return hashlib.md5(key.encode('utf-8')).hexdigest()
        return key
    
    def _evict_items(self, count: int = 1):
        """淘汰缓存项（LRU策略）"""
        for _ in range(count):
            if not self.cache:
                break
            
            # 淘汰最久未使用的项
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
            self.stats['evictions'] += 1
    
    def _check_memory_limit(self):
        """检查内存限制"""
        total_size = sum(item.size for item in self.cache.values())
        if total_size > self.max_memory:
            # 计算需要淘汰的项数
            excess = total_size - self.max_memory
            avg_size = total_size / len(self.cache) if self.cache else 1
            evict_count = int(excess / avg_size) + 1
            self._evict_items(evict_count)
    
    def get(self, key: str) -> Optional[Any]:
        """
        获取缓存值
        
        Args:
            key: 缓存键
            
        Returns:
            缓存值，如果不存在或已过期则返回None
        """
        with self.lock:
            # 简化键
            simplified_key = self._simplify_key(key)
            hash_key = self._generate_hash_key(simplified_key)
            
            if hash_key not in self.cache:
                self.stats['misses'] += 1
                return None
            
            item = self.cache[hash_key]
            
            # 检查是否过期
            if item.is_expired():
                del self.cache[hash_key]
                self.stats['expirations'] += 1
                self.stats['misses'] += 1
                return None
            
            # 记录访问并移动到末尾（LRU）
            item.access()
            self.cache.move_to_end(hash_key)
            self.stats['hits'] += 1
            
            return item.value
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """
        设置缓存值
        
        Args:
            key: 缓存键
            value: 缓存值
            ttl: 过期时间（秒），None表示使用默认值
            
        Returns:
            是否设置成功
        """
        with self.lock:
            try:
                # 简化键
                simplified_key = self._simplify_key(key)
                hash_key = self._generate_hash_key(simplified_key)
                
                # 检查缓存大小限制
                if len(self.cache) >= self.max_size and hash_key not in self.cache:
                    self._evict_items(1)
                
                # 创建缓存项
                item_ttl = ttl if ttl is not None else self.default_ttl
                item = OptimizedCacheItem(hash_key, value, item_ttl)
                
                # 设置缓存
                self.cache[hash_key] = item
                self.cache.move_to_end(hash_key)
                
                # 检查内存限制
                self._check_memory_limit()
                
                return True
            except Exception as e:
                logger.error(f"设置缓存失败: {str(e)}")
                return False
    
    def delete(self, key: str) -> bool:
        """
        删除缓存
        
        Args:
            key: 缓存键
            
        Returns:
            是否删除成功
        """
        with self.lock:
            simplified_key = self._simplify_key(key)
            hash_key = self._generate_hash_key(simplified_key)
            
            if hash_key in self.cache:
                del self.cache[hash_key]
                return True
            return False
    
    def clear(self) -> None:
        """清空缓存"""
        with self.lock:
            self.cache.clear()
            self.stats = {
                'hits': 0,
                'misses': 0,
                'evictions': 0,
                'expirations': 0
            }
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取缓存统计信息
        
        Returns:
            统计信息字典
        """
        with self.lock:
            total_requests = self.stats['hits'] + self.stats['misses']
            hit_rate = self.stats['hits'] / total_requests if total_requests > 0 else 0
            
            total_size = sum(item.size for item in self.cache.values())
            
            # 计算过期项数量
            expired_count = sum(1 for item in self.cache.values() if item.is_expired())
            
            return {
                "size": len(self.cache),
                "max_size": self.max_size,
                "memory_usage_mb": total_size / (1024 * 1024),
                "max_memory_mb": self.max_memory / (1024 * 1024),
                "expired_count": expired_count,
                "hits": self.stats['hits'],
                "misses": self.stats['misses'],
                "hit_rate": hit_rate,
                "evictions": self.stats['evictions'],
                "expirations": self.stats['expirations']
            }
    
    def cleanup(self) -> int:
        """
        清理过期缓存
        
        Returns:
            清理的缓存项数量
        """
        with self.lock:
            expired_keys = [
                key for key, item in self.cache.items() 
                if item.is_expired()
            ]
            
            for key in expired_keys:
                del self.cache[key]
                self.stats['expirations'] += 1
            
            return len(expired_keys)
    
    def warmup(self, data: Dict[str, Tuple[Any, int]]):
        """
        缓存预热
        
        Args:
            data: 预热数据字典 {key: (value, ttl)}
        """
        with self.lock:
            for key, (value, ttl) in data.items():
                try:
                    self.set(key, value, ttl)
                except Exception as e:
                    logger.error(f"缓存预热失败 - 键: {key}, 错误: {str(e)}")
    
    def get_hot_keys(self, top_n: int = 10) -> List[Dict[str, Any]]:
        """
        获取热门缓存键
        
        Args:
            top_n: 返回前N个热门键
            
        Returns:
            热门键列表
        """
        with self.lock:
            sorted_items = sorted(
                self.cache.values(),
                key=lambda x: x.access_count,
                reverse=True
            )
            
            return [
                {
                    'key': item.key,
                    'access_count': item.access_count,
                    'size': item.size,
                    'last_accessed': datetime.fromtimestamp(item.last_accessed).isoformat()
                }
                for item in sorted_items[:top_n]
            ]


class OptimizedMultiLevelCache:
    """优化的多级缓存"""
    
    def __init__(self, 
                 memory_max_size: int = 1000, 
                 memory_max_memory_mb: int = 100,
                 memory_ttl: int = 3600, 
                 persistent_dir: str = ".cache",
                 persistent_ttl: int = 86400):
        """
        初始化优化的多级缓存
        
        Args:
            memory_max_size: 内存缓存最大数量
            memory_max_memory_mb: 内存缓存最大内存（MB）
            memory_ttl: 内存缓存过期时间（秒）
            persistent_dir: 持久化缓存目录
            persistent_ttl: 持久化缓存过期时间（秒）
        """
        self.memory_cache = OptimizedMemoryCache(memory_max_size, memory_max_memory_mb, memory_ttl)
        self.persistent_cache = PersistentCache(persistent_dir, persistent_ttl)
        self.lock = threading.RLock()
        
        # 启动定期清理线程
        self._start_cleanup_thread()
    
    def _start_cleanup_thread(self):
        """启动定期清理线程"""
        def cleanup_task():
            while True:
                time.sleep(1800)  # 每30分钟清理一次
                try:
                    self.memory_cache.cleanup()
                    self.persistent_cache.cleanup()
                except Exception as e:
                    logger.error(f"缓存清理失败: {str(e)}")
        
        thread = threading.Thread(target=cleanup_task, daemon=True)
        thread.start()
    
    def get(self, key: str) -> Optional[Any]:
        """
        获取缓存值
        
        先从内存缓存获取，如果不存在则从持久化缓存获取，
        如果从持久化缓存获取到，则同时更新到内存缓存
        
        Args:
            key: 缓存键
            
        Returns:
            缓存值，如果不存在或已过期则返回None
        """
        with self.lock:
            # 先从内存缓存获取
            value = self.memory_cache.get(key)
            if value is not None:
                return value
            
            # 从持久化缓存获取
            value = self.persistent_cache.get(key)
            if value is not None:
                # 更新到内存缓存
                self.memory_cache.set(key, value)
            
            return value
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """
        设置缓存值
        
        同时设置到内存缓存和持久化缓存
        
        Args:
            key: 缓存键
            value: 缓存值
            ttl: 过期时间（秒），None表示使用默认值
            
        Returns:
            是否设置成功
        """
        with self.lock:
            memory_success = self.memory_cache.set(key, value, ttl)
            persistent_success = self.persistent_cache.set(key, value, ttl)
            return memory_success or persistent_success
    
    def delete(self, key: str) -> bool:
        """
        删除缓存
        
        同时从内存缓存和持久化缓存删除
        
        Args:
            key: 缓存键
            
        Returns:
            是否删除成功
        """
        with self.lock:
            memory_deleted = self.memory_cache.delete(key)
            persistent_deleted = self.persistent_cache.delete(key)
            return memory_deleted or persistent_deleted
    
    def clear(self) -> None:
        """
        清空缓存
        
        同时清空内存缓存和持久化缓存
        """
        with self.lock:
            self.memory_cache.clear()
            self.persistent_cache.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取缓存统计信息
        
        Returns:
            统计信息字典
        """
        with self.lock:
            return {
                "memory": self.memory_cache.get_stats(),
                "persistent": self.persistent_cache.get_stats()
            }
    
    def cleanup(self) -> Dict[str, int]:
        """
        清理过期缓存
        
        Returns:
            清理的缓存项数量
        """
        with self.lock:
            memory_cleaned = self.memory_cache.cleanup()
            persistent_cleaned = self.persistent_cache.cleanup()
            return {
                "memory": memory_cleaned,
                "persistent": persistent_cleaned
            }
    
    def warmup(self, data: Dict[str, Tuple[Any, int]]):
        """
        缓存预热
        
        Args:
            data: 预热数据字典 {key: (value, ttl)}
        """
        with self.lock:
            self.memory_cache.warmup(data)
    
    def get_hot_keys(self, top_n: int = 10) -> List[Dict[str, Any]]:
        """
        获取热门缓存键
        
        Args:
            top_n: 返回前N个热门键
            
        Returns:
            热门键列表
        """
        with self.lock:
            return self.memory_cache.get_hot_keys(top_n)


# 导入原有的持久化缓存类
from infrastructure.cache.multi_level_cache import PersistentCache


# 全局优化的多级缓存实例
optimized_cache = OptimizedMultiLevelCache()


# 优化的缓存键生成函数
def generate_optimized_cache_key(prefix: str, **kwargs) -> str:
    """
    生成优化的缓存键
    
    Args:
        prefix: 缓存键前缀
        **kwargs: 缓存键参数
        
    Returns:
        缓存键
    """
    # 只包含关键参数，排除时间戳等变化参数
    key_params = {}
    for key, value in sorted(kwargs.items()):
        if value is not None and key not in ['timestamp', 'time', 'date']:
            # 限制参数长度
            if isinstance(value, str) and len(value) > 50:
                value = value[:50] + "..."
            key_params[key] = value
    
    parts = [prefix]
    for key, value in sorted(key_params.items()):
        parts.append(f"{key}={value}")
    
    return ":".join(parts)


# 优化的缓存装饰器
def optimized_cacheable(prefix: str, ttl: int = 3600):
    """
    优化的缓存装饰器
    
    Args:
        prefix: 缓存键前缀
        ttl: 过期时间（秒）
        
    Returns:
        装饰器函数
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            # 生成缓存键
            cache_key = generate_optimized_cache_key(prefix, *args, **kwargs)
            
            # 尝试从缓存获取
            cached_value = optimized_cache.get(cache_key)
            if cached_value is not None:
                return cached_value
            
            # 执行函数
            result = func(*args, **kwargs)
            
            # 缓存结果
            optimized_cache.set(cache_key, result, ttl)
            
            return result
        return wrapper
    return decorator