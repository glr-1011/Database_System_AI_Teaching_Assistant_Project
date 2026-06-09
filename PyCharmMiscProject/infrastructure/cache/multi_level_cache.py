"""
多级缓存模块

实现内存缓存和持久化缓存的多级缓存系统，用于缓存问答结果、知识图谱等数据。

主要功能：
1. 内存缓存 - 快速访问频繁使用的数据
2. 持久化缓存 - 使用文件存储缓存数据，确保重启后缓存仍然有效
3. 缓存过期机制 - 自动清理过期缓存
4. 缓存统计 - 提供缓存使用情况的统计信息
"""

import json
import os
import time
import threading
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta


class CacheItem:
    """缓存项"""
    
    def __init__(self, value: Any, ttl: int = 3600):
        """
        初始化缓存项
        
        Args:
            value: 缓存值
            ttl: 过期时间（秒），默认1小时
        """
        self.value = value
        self.created_at = time.time()
        self.ttl = ttl
    
    def is_expired(self) -> bool:
        """检查缓存项是否过期"""
        return time.time() > self.created_at + self.ttl
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "value": self.value,
            "created_at": self.created_at,
            "ttl": self.ttl
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CacheItem':
        """从字典创建缓存项"""
        item = cls(data["value"], data["ttl"])
        item.created_at = data["created_at"]
        return item


class MemoryCache:
    """内存缓存"""
    
    def __init__(self, max_size: int = 1000, default_ttl: int = 3600):
        """
        初始化内存缓存
        
        Args:
            max_size: 最大缓存数量
            default_ttl: 默认过期时间（秒）
        """
        self.cache: Dict[str, CacheItem] = {}
        self.max_size = max_size
        self.default_ttl = default_ttl
        self.access_order: List[str] = []
        self.lock = threading.RLock()
    
    def get(self, key: str) -> Optional[Any]:
        """
        获取缓存值
        
        Args:
            key: 缓存键
            
        Returns:
            缓存值，如果不存在或已过期则返回None
        """
        with self.lock:
            if key not in self.cache:
                return None
            
            item = self.cache[key]
            if item.is_expired():
                del self.cache[key]
                if key in self.access_order:
                    self.access_order.remove(key)
                return None
            
            # 更新访问顺序
            if key in self.access_order:
                self.access_order.remove(key)
            self.access_order.append(key)
            
            return item.value
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """
        设置缓存值
        
        Args:
            key: 缓存键
            value: 缓存值
            ttl: 过期时间（秒），None表示使用默认值
        """
        with self.lock:
            # 如果缓存已满，删除最旧的
            if len(self.cache) >= self.max_size and key not in self.cache:
                oldest_key = self.access_order.pop(0)
                del self.cache[oldest_key]
            
            # 设置缓存
            item_ttl = ttl if ttl is not None else self.default_ttl
            self.cache[key] = CacheItem(value, item_ttl)
            
            # 更新访问顺序
            if key in self.access_order:
                self.access_order.remove(key)
            self.access_order.append(key)
    
    def delete(self, key: str) -> bool:
        """
        删除缓存
        
        Args:
            key: 缓存键
            
        Returns:
            是否删除成功
        """
        with self.lock:
            if key in self.cache:
                del self.cache[key]
                if key in self.access_order:
                    self.access_order.remove(key)
                return True
            return False
    
    def clear(self) -> None:
        """清空缓存"""
        with self.lock:
            self.cache.clear()
            self.access_order.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取缓存统计信息
        
        Returns:
            统计信息字典
        """
        with self.lock:
            # 计算过期项数量
            expired_count = sum(1 for item in self.cache.values() if item.is_expired())
            
            return {
                "size": len(self.cache),
                "max_size": self.max_size,
                "expired_count": expired_count,
                "usage_percent": len(self.cache) / self.max_size * 100 if self.max_size > 0 else 0
            }
    
    def cleanup(self) -> int:
        """
        清理过期缓存
        
        Returns:
            清理的缓存项数量
        """
        with self.lock:
            expired_keys = [key for key, item in self.cache.items() if item.is_expired()]
            for key in expired_keys:
                del self.cache[key]
                if key in self.access_order:
                    self.access_order.remove(key)
            return len(expired_keys)


class PersistentCache:
    """持久化缓存"""
    
    def __init__(self, cache_dir: str = ".cache", default_ttl: int = 86400):
        """
        初始化持久化缓存
        
        Args:
            cache_dir: 缓存目录
            default_ttl: 默认过期时间（秒），默认24小时
        """
        self.cache_dir = cache_dir
        self.default_ttl = default_ttl
        self.lock = threading.RLock()
        
        # 创建缓存目录
        os.makedirs(self.cache_dir, exist_ok=True)
    
    def _get_cache_file(self, key: str) -> str:
        """
        获取缓存文件路径
        
        Args:
            key: 缓存键
            
        Returns:
            缓存文件路径
        """
        # 生成安全的文件名
        safe_key = key.replace('/', '_').replace('\\', '_').replace(':', '_')
        return os.path.join(self.cache_dir, f"cache_{safe_key}.json")
    
    def get(self, key: str) -> Optional[Any]:
        """
        获取缓存值
        
        Args:
            key: 缓存键
            
        Returns:
            缓存值，如果不存在或已过期则返回None
        """
        with self.lock:
            cache_file = self._get_cache_file(key)
            if not os.path.exists(cache_file):
                return None
            
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                item = CacheItem.from_dict(data)
                if item.is_expired():
                    os.remove(cache_file)
                    return None
                
                return item.value
            except Exception:
                # 如果文件损坏，删除它
                if os.path.exists(cache_file):
                    try:
                        os.remove(cache_file)
                    except:
                        pass
                return None
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """
        设置缓存值
        
        Args:
            key: 缓存键
            value: 缓存值
            ttl: 过期时间（秒），None表示使用默认值
        """
        with self.lock:
            cache_file = self._get_cache_file(key)
            item_ttl = ttl if ttl is not None else self.default_ttl
            item = CacheItem(value, item_ttl)
            
            try:
                with open(cache_file, 'w', encoding='utf-8') as f:
                    json.dump(item.to_dict(), f, ensure_ascii=False, indent=2)
            except Exception:
                # 忽略写入错误
                pass
    
    def delete(self, key: str) -> bool:
        """
        删除缓存
        
        Args:
            key: 缓存键
            
        Returns:
            是否删除成功
        """
        with self.lock:
            cache_file = self._get_cache_file(key)
            if os.path.exists(cache_file):
                try:
                    os.remove(cache_file)
                    return True
                except:
                    return False
            return False
    
    def clear(self) -> None:
        """
        清空缓存
        """
        with self.lock:
            try:
                for file in os.listdir(self.cache_dir):
                    if file.startswith('cache_') and file.endswith('.json'):
                        file_path = os.path.join(self.cache_dir, file)
                        try:
                            os.remove(file_path)
                        except:
                            pass
            except Exception:
                pass
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取缓存统计信息
        
        Returns:
            统计信息字典
        """
        with self.lock:
            try:
                files = [f for f in os.listdir(self.cache_dir) if f.startswith('cache_') and f.endswith('.json')]
                valid_count = 0
                expired_count = 0
                
                for file in files:
                    file_path = os.path.join(self.cache_dir, file)
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                        item = CacheItem.from_dict(data)
                        if item.is_expired():
                            expired_count += 1
                        else:
                            valid_count += 1
                    except:
                        expired_count += 1
                
                return {
                    "total_count": len(files),
                    "valid_count": valid_count,
                    "expired_count": expired_count
                }
            except Exception:
                return {
                    "total_count": 0,
                    "valid_count": 0,
                    "expired_count": 0
                }
    
    def cleanup(self) -> int:
        """
        清理过期缓存
        
        Returns:
            清理的缓存项数量
        """
        with self.lock:
            try:
                files = [f for f in os.listdir(self.cache_dir) if f.startswith('cache_') and f.endswith('.json')]
                cleaned_count = 0
                
                for file in files:
                    file_path = os.path.join(self.cache_dir, file)
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                        item = CacheItem.from_dict(data)
                        if item.is_expired():
                            os.remove(file_path)
                            cleaned_count += 1
                    except:
                        # 删除损坏的文件
                        try:
                            os.remove(file_path)
                            cleaned_count += 1
                        except:
                            pass
                
                return cleaned_count
            except Exception:
                return 0


class MultiLevelCache:
    """多级缓存"""
    
    def __init__(self, 
                 memory_max_size: int = 1000, 
                 memory_ttl: int = 3600, 
                 persistent_dir: str = ".cache",
                 persistent_ttl: int = 86400):
        """
        初始化多级缓存
        
        Args:
            memory_max_size: 内存缓存最大数量
            memory_ttl: 内存缓存过期时间（秒）
            persistent_dir: 持久化缓存目录
            persistent_ttl: 持久化缓存过期时间（秒）
        """
        self.memory_cache = MemoryCache(memory_max_size, memory_ttl)
        self.persistent_cache = PersistentCache(persistent_dir, persistent_ttl)
        self.lock = threading.RLock()
        
        # 启动定期清理线程
        self._start_cleanup_thread()
    
    def _start_cleanup_thread(self):
        """启动定期清理线程"""
        def cleanup_task():
            while True:
                time.sleep(3600)  # 每小时清理一次
                try:
                    self.memory_cache.cleanup()
                    self.persistent_cache.cleanup()
                except Exception:
                    pass
        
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
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """
        设置缓存值
        
        同时设置到内存缓存和持久化缓存
        
        Args:
            key: 缓存键
            value: 缓存值
            ttl: 过期时间（秒），None表示使用默认值
        """
        with self.lock:
            self.memory_cache.set(key, value, ttl)
            self.persistent_cache.set(key, value, ttl)
    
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


# 全局多级缓存实例
multi_level_cache = MultiLevelCache()


# 缓存键生成函数
def generate_cache_key(prefix: str, **kwargs) -> str:
    """
    生成缓存键
    
    Args:
        prefix: 缓存键前缀
        **kwargs: 缓存键参数
        
    Returns:
        缓存键
    """
    parts = [prefix]
    for key, value in sorted(kwargs.items()):
        if value is not None:
            parts.append(f"{key}={value}")
    return ":".join(parts)


# 缓存装饰器
def cacheable(prefix: str, ttl: int = 3600):
    """
    缓存装饰器
    
    Args:
        prefix: 缓存键前缀
        ttl: 过期时间（秒）
        
    Returns:
        装饰器函数
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            # 生成缓存键
            cache_key = generate_cache_key(prefix, *args, **kwargs)
            
            # 尝试从缓存获取
            cached_value = multi_level_cache.get(cache_key)
            if cached_value is not None:
                return cached_value
            
            # 执行函数
            result = func(*args, **kwargs)
            
            # 缓存结果
            multi_level_cache.set(cache_key, result, ttl)
            
            return result
        return wrapper
    return decorator
