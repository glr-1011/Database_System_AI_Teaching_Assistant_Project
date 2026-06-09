import functools
from typing import Dict, Any, Optional, Callable
import time


class Cache:
    """简单的内存缓存实现"""
    
    def __init__(self, max_size: int = 1000, expiration_seconds: int = 3600):
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.max_size = max_size
        self.expiration_seconds = expiration_seconds
    
    def get(self, key: str) -> Optional[Any]:
        """获取缓存值"""
        if key in self.cache:
            item = self.cache[key]
            if time.time() < item['expires_at']:
                return item['value']
            else:
                # 缓存已过期，删除
                del self.cache[key]
        return None
    
    def set(self, key: str, value: Any) -> None:
        """设置缓存值"""
        if len(self.cache) >= self.max_size:
            # 缓存已满，删除最早的项
            oldest_key = min(self.cache.keys(), key=lambda k: self.cache[k]['created_at'])
            del self.cache[oldest_key]
        
        self.cache[key] = {
            'value': value,
            'created_at': time.time(),
            'expires_at': time.time() + self.expiration_seconds
        }
    
    def clear(self) -> None:
        """清空缓存"""
        self.cache.clear()
    
    def size(self) -> int:
        """获取缓存大小"""
        return len(self.cache)


# 创建全局缓存实例
retrieval_cache = Cache(max_size=1000, expiration_seconds=3600)


def cached(func: Callable) -> Callable:
    """缓存装饰器"""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # 生成缓存键
        key_parts = [func.__name__]
        key_parts.extend(str(arg) for arg in args)
        key_parts.extend(f"{k}={v}" for k, v in sorted(kwargs.items()))
        cache_key = "_".join(key_parts)
        
        # 尝试从缓存获取
        cached_value = retrieval_cache.get(cache_key)
        if cached_value is not None:
            return cached_value
        
        # 执行函数
        result = func(*args, **kwargs)
        
        # 缓存结果
        retrieval_cache.set(cache_key, result)
        
        return result
    
    return wrapper