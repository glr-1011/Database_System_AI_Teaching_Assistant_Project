"""
嵌入模型管理器

提供全局统一的模型管理，确保模型只加载一次，所有组件共享同一个模型实例。
支持模型缓存和线程安全。
"""

import os
import threading
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class EmbeddingModelManager:
    """嵌入模型管理器（单例模式）
    
    确保所有组件使用同一个模型实例，避免重复加载。
    支持线程安全和模型缓存。
    
    Attributes:
        _instance: 单例实例
        _lock: 线程锁
        _models: 模型缓存字典
        _default_model: 默认模型名称
    """
    
    _instance = None
    _lock = threading.Lock()
    _models: Dict[str, Any] = {}
    _default_model = "BAAI/bge-m3"  # 统一使用BAAI/bge-m3
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def get_model(self, model_name: Optional[str] = None, cache_dir: Optional[str] = None):
        """获取模型实例
        
        如果模型已加载，直接返回缓存的实例；
        如果模型未加载，加载并缓存。
        
        Args:
            model_name: 模型名称，默认使用BAAI/bge-large-zh
            cache_dir: 模型缓存目录
            
        Returns:
            模型实例
        """
        if model_name is None:
            model_name = self._default_model
        
        # 检查缓存
        if model_name in self._models:
            logger.info(f"使用缓存的模型: {model_name}")
            return self._models[model_name]
        
        # 加载模型
        with self._lock:
            # 双重检查
            if model_name in self._models:
                return self._models[model_name]
            
            try:
                from sentence_transformers import SentenceTransformer
                
                # 尝试加载本地缓存
                local_model = self._load_local_model(model_name, cache_dir)
                if local_model:
                    self._models[model_name] = local_model
                    logger.info(f"成功加载本地模型: {model_name}")
                    return local_model
                
                # 从网络下载
                logger.info(f"从网络下载模型: {model_name}")
                model = SentenceTransformer(model_name, cache_folder=cache_dir)
                self._models[model_name] = model
                logger.info(f"成功加载模型: {model_name}")
                return model
                
            except Exception as e:
                logger.error(f"加载模型 {model_name} 失败: {e}")
                # 如果指定模型加载失败，尝试加载默认模型
                if model_name != self._default_model:
                    logger.info(f"尝试加载默认模型: {self._default_model}")
                    return self.get_model(self._default_model, cache_dir)
                raise
    
    def _load_local_model(self, model_name: str, cache_dir: Optional[str] = None):
        """尝试加载本地缓存的模型
        
        Args:
            model_name: 模型名称
            cache_dir: 缓存目录
            
        Returns:
            模型实例或None
        """
        from sentence_transformers import SentenceTransformer
        
        # 可能的本地路径
        local_paths = []
        safe_name = model_name.replace("/", "_")
        
        # 1. 环境变量指定的路径（优先）
        env_cache = os.environ.get("SENTENCE_TRANSFORMERS_HOME")
        if env_cache:
            local_paths.append(os.path.join(env_cache, safe_name))
        
        # 2. 指定的cache_dir
        if cache_dir:
            local_paths.append(os.path.join(cache_dir, safe_name))
        
        # 3. 项目根目录的model_cache
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        local_paths.append(os.path.join(project_root, "data", "cache", "model_cache", safe_name))
        
        # 4. 上级目录的model_cache（通常包含实际的模型文件）
        parent_dir = os.path.dirname(project_root)
        parent_model_cache = os.path.join(parent_dir, "model_cache", safe_name)
        if os.path.exists(parent_model_cache):
            local_paths.append(parent_model_cache)
        
        # 5. core目录下的model_cache (向后兼容)
        local_paths.append(os.path.join(project_root, "core", "model_cache", safe_name))
        
        # 6. 项目根目录下的model_cache
        project_model_cache = os.path.join(project_root, "model_cache", safe_name)
        if os.path.exists(project_model_cache):
            local_paths.append(project_model_cache)
        
        # 7. 特殊处理BAAI/bge-m3模型
        if model_name == "BAAI/bge-m3":
            # 尝试从上级目录model_cache/BAAI_bge-m3目录加载
            bge_m3_parent_path = os.path.join(parent_dir, "model_cache", "BAAI_bge-m3")
            if os.path.exists(bge_m3_parent_path):
                local_paths.append(bge_m3_parent_path)
            
            # 尝试从data/cache/model_cache/BAAI_bge-m3目录加载
            bge_m3_path = os.path.join(project_root, "data", "cache", "model_cache", "BAAI_bge-m3")
            if os.path.exists(bge_m3_path):
                local_paths.append(bge_m3_path)
            
            # 尝试从model_cache/models--BAAI--bge-m3/snapshots目录加载 (向后兼容)
            snapshots_path = os.path.join(project_root, "model_cache", "models--BAAI--bge-m3", "snapshots")
            if os.path.exists(snapshots_path):
                for subdir in os.listdir(snapshots_path):
                    snapshot_path = os.path.join(snapshots_path, subdir)
                    if os.path.isdir(snapshot_path):
                        local_paths.append(snapshot_path)
            
            # 尝试从上级目录model_cache/models--BAAI--bge-m3/snapshots目录加载
            parent_snapshots_path = os.path.join(parent_dir, "model_cache", "models--BAAI--bge-m3", "snapshots")
            if os.path.exists(parent_snapshots_path):
                for subdir in os.listdir(parent_snapshots_path):
                    snapshot_path = os.path.join(parent_snapshots_path, subdir)
                    if os.path.isdir(snapshot_path):
                        local_paths.append(snapshot_path)
            
            # 尝试从core/model_cache/models--BAAI--bge-m3/snapshots目录加载 (向后兼容)
            snapshots_path_core = os.path.join(project_root, "core", "model_cache", "models--BAAI--bge-m3", "snapshots")
            if os.path.exists(snapshots_path_core):
                for subdir in os.listdir(snapshots_path_core):
                    snapshot_path = os.path.join(snapshots_path_core, subdir)
                    if os.path.isdir(snapshot_path):
                        local_paths.append(snapshot_path)
        
        # 尝试加载
        for local_path in local_paths:
            if os.path.exists(local_path):
                try:
                    config_path = os.path.join(local_path, "config.json")
                    if os.path.exists(config_path):
                        model = SentenceTransformer(local_path)
                        # 测试模型
                        test_embedding = model.encode(["测试"])
                        if test_embedding is not None and len(test_embedding) > 0:
                            return model
                except Exception as e:
                    logger.warning(f"本地模型 {local_path} 加载失败: {e}")
                    continue
        
        return None
    
    def clear_cache(self, model_name: Optional[str] = None):
        """清除模型缓存
        
        Args:
            model_name: 要清除的模型名称，None表示清除所有
        """
        with self._lock:
            if model_name is None:
                self._models.clear()
                logger.info("清除所有模型缓存")
            elif model_name in self._models:
                del self._models[model_name]
                logger.info(f"清除模型缓存: {model_name}")
    
    def get_cached_models(self) -> list:
        """获取已缓存的模型列表
        
        Returns:
            模型名称列表
        """
        return list(self._models.keys())
    
    @property
    def default_model(self) -> str:
        """获取默认模型名称"""
        return self._default_model


# 全局模型管理器实例
_model_manager = None


def get_model_manager() -> EmbeddingModelManager:
    """获取全局模型管理器实例
    
    Returns:
        EmbeddingModelManager实例
    """
    global _model_manager
    if _model_manager is None:
        _model_manager = EmbeddingModelManager()
    return _model_manager


def get_embedding_model(model_name: Optional[str] = None, cache_dir: Optional[str] = None):
    """获取嵌入模型（便捷函数）
    
    Args:
        model_name: 模型名称，默认使用BAAI/bge-large-zh
        cache_dir: 模型缓存目录
        
    Returns:
        模型实例
    """
    manager = get_model_manager()
    return manager.get_model(model_name, cache_dir)


# 向后兼容的别名
EmbeddingManager = EmbeddingModelManager


if __name__ == "__main__":
    # 测试代码
    print("=" * 80)
    print("嵌入模型管理器测试")
    print("=" * 80)
    
    # 获取模型管理器
    manager = get_model_manager()
    print(f"默认模型: {manager.default_model}")
    
    # 测试单例模式
    manager2 = get_model_manager()
    print(f"单例测试: {manager is manager2}")
    
    # 测试模型加载
    try:
        model = manager.get_model()
        print(f"模型加载成功")
        print(f"缓存的模型: {manager.get_cached_models()}")
        
        # 测试编码
        embeddings = model.encode(["这是一个测试"])
        print(f"嵌入维度: {len(embeddings[0])}")
        
    except Exception as e:
        print(f"模型加载失败: {e}")
    
    print("=" * 80)
    print("测试完成")
    print("=" * 80)
