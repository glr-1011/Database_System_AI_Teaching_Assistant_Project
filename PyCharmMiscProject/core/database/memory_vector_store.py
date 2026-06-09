"""
持久化向量存储模块

功能：
1. 向量存储和管理 - 支持文档、元数据、嵌入向量的持久化存储
2. FAISS加速 - 使用FAISS进行高效的向量检索
3. 增量更新 - 支持增量添加文档，避免重建整个索引
4. 多种检索策略 - 支持相似度搜索、高级搜索、重排序等
5. 查询类型识别 - 根据查询类型动态调整权重
6. 元数据过滤 - 支持基于元数据的过滤和相关性计算

优化特性：
- FAISS索引加速（支持IVF、HNSW等索引类型）
- 增量索引更新（避免全量重建）
- Cross-Encoder重排序（提高检索精度）
- MMR多样性算法（提高结果多样性）
- 智能缓存机制（提高查询性能）
"""

from typing import List, Dict, Optional, Any
import os
import hashlib
import numpy as np
import pickle
import json
import asyncio
import logging
import tempfile
import shutil
from datetime import datetime
import time

from core.utils.nlp_utils import nlp_utils
from core.retrieval.lightweight_reranker import LightweightReranker, get_lightweight_reranker

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

logger = logging.getLogger(__name__)

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.info("提示: 安装 faiss-cpu 或 faiss-gpu 可启用FAISS加速: pip install faiss-cpu")


class SemanticEmbeddingFunction:
    """语义嵌入函数（支持中英双语模型）- 优化版
    
    使用全局的 EmbeddingModelManager 单例来管理模型，确保模型只加载一次。
    """
    
    BILINGUAL_MODELS = ["BAAI/bge-m3", "BAAI/bge-large-zh"]
    
    def __init__(self, model_name: str = None, cache_dir: str = None):
        # 优先使用更强大的bge-m3模型
        self.model_name = model_name or "BAAI/bge-m3"
        
        self.cache_dir = cache_dir
        self.is_bilingual = "m3" in self.model_name.lower() or "zh" in self.model_name.lower()
        self.embedding_cache = {}  # 添加嵌入缓存，提高性能
        
        # 使用全局模型管理器获取模型，确保模型只加载一次
        self._load_model_with_manager()
    
    def _load_model_with_manager(self):
        """使用全局模型管理器加载模型"""
        try:
            from core.utils.embedding_model_manager import get_embedding_model
            
            # 使用全局模型管理器获取模型
            self.model = get_embedding_model(self.model_name, self.cache_dir)
            logger.info(f"成功通过模型管理器加载模型: {self.model_name}")
            
            # 验证模型
            test_embedding = self.model.encode(["测试"])
            if test_embedding is not None and len(test_embedding) > 0:
                logger.info(f"模型验证成功，嵌入维度: {len(test_embedding[0])}")
            else:
                raise Exception("模型验证失败")
                
        except Exception as e:
            logger.warning(f"通过模型管理器加载模型失败: {e}")
            # 降级到备用加载方式
            self._fallback_load_model()
    
    def _fallback_load_model(self):
        """备用模型加载方式（当模型管理器不可用时）"""
        logger.info("使用备用方式加载模型")
        
        models_to_try = [self.model_name]
        
        if self.model_name not in self.BILINGUAL_MODELS:
            models_to_try.extend(["BAAI/bge-m3", "BAAI/bge-large-zh"])
        elif self.model_name == "BAAI/bge-m3":
            models_to_try.append("BAAI/bge-large-zh")
        elif self.model_name == "BAAI/bge-large-zh":
            models_to_try.append("BAAI/bge-m3")
        
        for model_name in models_to_try:
            if self._try_load_model(model_name):
                self.is_bilingual = "m3" in model_name.lower() or "zh" in model_name.lower()
                return
        
        logger.warning("所有嵌入模型加载失败，使用简单哈希嵌入")
        self.model = None
    
    def _try_load_model(self, model_name: str) -> bool:
        """尝试加载指定的模型（备用方法）"""
        try:
            from sentence_transformers import SentenceTransformer
            
            local_model_paths = []
            
            if self.cache_dir:
                safe_model_name = model_name.replace("/", "_")
                local_path = os.path.join(self.cache_dir, safe_model_name)
                if os.path.exists(local_path):
                    local_model_paths.append(local_path)
            
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            
            api_cache = os.path.join(project_root, "api", "model_cache", model_name.replace("/", "_"))
            if os.path.exists(api_cache):
                local_model_paths.append(api_cache)
            
            chroma_cache = os.path.join(project_root, "chroma_db", "model_cache", model_name.replace("/", "_"))
            if os.path.exists(chroma_cache):
                local_model_paths.append(chroma_cache)
            
            parent_cache = os.path.join(os.path.dirname(project_root), "model_cache", model_name.replace("/", "_"))
            if os.path.exists(parent_cache):
                local_model_paths.append(parent_cache)
            
            for local_path in local_model_paths:
                try:
                    config_path = os.path.join(local_path, "config.json")
                    if os.path.exists(config_path):
                        model = SentenceTransformer(local_path)
                        test_embedding = model.encode(["测试"])
                        if test_embedding is not None and len(test_embedding) > 0:
                            self.model = model
                            logger.info(f"成功加载本地缓存模型: {local_path}")
                            return True
                except Exception:
                    continue
            
            logger.info(f"尝试从网络下载模型: {model_name}")
            if self.cache_dir:
                model = SentenceTransformer(model_name, cache_folder=self.cache_dir)
            else:
                model = SentenceTransformer(model_name)
            
            test_embedding = model.encode(["测试"])
            if test_embedding is not None and len(test_embedding) > 0:
                self.model = model
                logger.info(f"成功加载语义嵌入模型: {model_name}")
                return True
            else:
                return False
        except ImportError:
            logger.warning("sentence_transformers未安装")
            return False
        except Exception as e:
            logger.warning(f"加载模型 {model_name} 失败: {e}")
            return False
    
    def __call__(self, input: List[str]) -> List[List[float]]:
        """生成嵌入向量 - 优化版"""
        # 处理非字符串类型的输入
        processed_input = []
        for item in input:
            if isinstance(item, str):
                processed_input.append(item)
            elif isinstance(item, dict) and 'content' in item:
                processed_input.append(item['content'])
            else:
                processed_input.append(str(item))
        
        # 检查缓存
        cached_embeddings = []
        uncached_inputs = []
        uncached_indices = []
        
        for i, text in enumerate(processed_input):
            if text in self.embedding_cache:
                cached_embeddings.append((i, self.embedding_cache[text]))
            else:
                uncached_inputs.append(text)
                uncached_indices.append(i)
        
        # 为未缓存的输入生成嵌入
        if uncached_inputs and self.model is not None:
            try:
                new_embeddings = self.model.encode(
                    uncached_inputs,
                    batch_size=32,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                    # 添加更多参数以提高语义理解
                    convert_to_numpy=True,
                    device=None  # 自动选择设备
                )
                
                # 更新缓存
                for text, embedding in zip(uncached_inputs, new_embeddings):
                    self.embedding_cache[text] = embedding.tolist()
                
                # 限制缓存大小
                if len(self.embedding_cache) > 10000:
                    # 保留最近使用的缓存
                    recent_keys = list(self.embedding_cache.keys())[-5000:]
                    self.embedding_cache = {k: self.embedding_cache[k] for k in recent_keys}
            except Exception as e:
                logger.warning(f"语义嵌入失败，使用简单哈希: {e}")
                new_embeddings = None
        else:
            new_embeddings = None
        
        # 构建最终结果
        result = [None] * len(processed_input)
        
        # 添加缓存的嵌入
        for idx, embedding in cached_embeddings:
            result[idx] = embedding
        
        # 添加新生成的嵌入
        if new_embeddings is not None:
            for i, idx in enumerate(uncached_indices):
                result[idx] = new_embeddings[i].tolist()
        
        # 对于失败的嵌入，使用哈希作为备用
        for i, embedding in enumerate(result):
            if embedding is None:
                result[i] = self._simple_hash_embedding([processed_input[i]])[0]
        
        return result
    
    def _simple_hash_embedding(self, input: List[str]) -> List[List[float]]:
        """简单哈希嵌入（备用方案）"""
        embeddings = []
        for text in input:
            # 确保text是字符串
            if not isinstance(text, str):
                text = str(text)
            text_bytes = text.encode('utf-8')
            hash_obj = hashlib.sha256(text_bytes)
            hash_bytes = hash_obj.digest()
            
            embedding = []
            for i in range(0, len(hash_bytes), 4):
                if i + 4 <= len(hash_bytes):
                    value = int.from_bytes(hash_bytes[i:i+4], byteorder='big', signed=True)
                    embedding.append(value / 2147483647.0)
            
            while len(embedding) < 1024:
                embedding.extend(embedding[:min(len(embedding), 1024 - len(embedding))])
            
            embedding = embedding[:1024]
            
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = [x / norm for x in embedding]
            
            embeddings.append(embedding)
        
        return embeddings


class MemoryVectorStore:
    """持久化向量存储（基于文件存储，不依赖ChromaDB）- 改进版：支持FAISS加速和增量更新"""
    
    def __init__(self, 
                 db_path: str = "./memory_db",
                 collection_name: str = "database_course",
                 embedding_model: str = "BAAI/bge-large-zh",
                 auto_save: bool = True,
                 use_faiss: bool = True,
                 use_incremental_index: bool = True):
        self.db_path = db_path
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.auto_save = auto_save
        self.use_faiss = use_faiss and FAISS_AVAILABLE
        self.use_incremental_index = use_incremental_index and self.use_faiss
        
        # 内存存储
        self.documents = []
        self.metadatas = []
        self.ids = []
        self.embeddings = []
        
        # FAISS索引
        self.faiss_index = None
        self.faiss_index_path = os.path.join(db_path, f"{collection_name}_faiss.index")
        
        # 增量更新支持
        self.pending_additions = []
        self.pending_deletions = []
        self.last_index_update = None
        
        # 查询结果缓存
        self.query_cache = {}
        self.cache_max_size = 1000  # 缓存最大条目数
        self.cache_expiry_time = 3600  # 缓存过期时间（秒）
        
        # 性能监控
        self.performance_metrics = {
            'total_queries': 0,
            'total_time': 0.0,
            'cache_hits': 0,
            'cache_misses': 0,
            'avg_query_time': 0.0,
            'query_times': []
        }
        
        # 嵌入函数
        # 首先尝试从环境变量获取模型缓存路径
        cache_dir = os.environ.get("SENTENCE_TRANSFORMERS_HOME")
        if not cache_dir:
            # 尝试多个可能的模型缓存路径
            possible_cache_paths = []
            
            # 1. db_path的上级目录
            db_parent = os.path.dirname(os.path.abspath(db_path))
            possible_cache_paths.append(os.path.join(db_parent, "model_cache"))
            
            # 2. 项目根目录
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            possible_cache_paths.append(os.path.join(project_root, "model_cache"))
            
            # 3. 上级目录的model_cache
            project_parent = os.path.dirname(project_root)
            possible_cache_paths.append(os.path.join(project_parent, "model_cache"))
            
            # 4. 当前目录的model_cache
            possible_cache_paths.append(os.path.join(os.getcwd(), "model_cache"))
            
            # 选择第一个存在的路径
            for path in possible_cache_paths:
                if os.path.exists(path):
                    cache_dir = path
                    break
            
            # 如果都不存在，使用db_path的上级目录
            if not cache_dir:
                cache_dir = os.path.join(db_parent, "model_cache")
        
        logger.info(f"使用模型缓存路径: {cache_dir}")
        
        # 设置环境变量，让SentenceTransformer也使用这个缓存路径
        os.environ["SENTENCE_TRANSFORMERS_HOME"] = cache_dir
        
        self.embedding_function = SemanticEmbeddingFunction(model_name=embedding_model, cache_dir=cache_dir)
        
        # 初始化轻量级重排序器
        self.lightweight_reranker = get_lightweight_reranker()
        
        # 确保目录存在
        os.makedirs(db_path, exist_ok=True)
        
        # 异步初始化标志
        self._initialized = False
        self._initialization_lock = None
        
        # 尝试加载已保存的数据
        self._load()
        
        # 初始化或加载FAISS索引
        if self.use_faiss:
            self._init_faiss_index()
        
        self._initialized = True
        
        logger.info("持久化向量存储初始化成功")
        logger.info(f"数据库路径: {db_path}")
        logger.info(f"已加载文档数: {len(self.documents)}")
        if self.use_faiss:
            logger.info("FAISS加速: 已启用")
            if self.use_incremental_index:
                logger.info("增量索引: 已启用")
        else:
            logger.info("FAISS加速: 未启用")
    
    async def async_init(self):
        """异步初始化方法
        
        在后台异步加载模型和索引，提高系统启动速度
        """
        if self._initialized:
            return
        
        if self._initialization_lock is None:
            self._initialization_lock = asyncio.Lock()
        
        async with self._initialization_lock:
            if self._initialized:
                return
            
            logger.info("开始异步初始化向量存储...")
            
            # 在后台线程中加载模型
            loop = asyncio.get_event_loop()
            
            # 异步加载嵌入模型
            if self.embedding_function.model is None:
                await loop.run_in_executor(None, self.embedding_function._load_model)
            
            # 异步初始化FAISS索引
            if self.use_faiss and self.faiss_index is None:
                await loop.run_in_executor(None, self._init_faiss_index)
            
            self._initialized = True
            logger.info("异步初始化完成")
    
    async def ensure_initialized(self):
        """确保向量存储已初始化"""
        if not self._initialized:
            await self.async_init()
    
    def _get_embedding_dimension(self) -> int:
        """获取当前嵌入模型的维度
        
        Returns:
            嵌入向量维度
        """
        # 优先从实际嵌入向量获取维度
        if self.embeddings and len(self.embeddings) > 0:
            return len(self.embeddings[0])
        
        # 根据模型名称推断维度
        model_dimensions = {
            "BAAI/bge-m3": 1024,  # BAAI/bge-m3实际为1024维，之前错误地设置为768维
            "BAAI/bge-large-zh": 1024,
            "BAAI/bge-base-zh": 768,
            "all-MiniLM-L6-v2": 384,
            "all-mpnet-base-v2": 768
        }
        
        for model_name, dim in model_dimensions.items():
            if model_name.lower() in self.embedding_model.lower():
                return dim
        
        # 默认使用1024维
        return 1024
    
    def _init_faiss_index(self):
        """初始化FAISS索引（根据实际模型维度动态调整）"""
        try:
            # 动态获取嵌入维度
            dimension = self._get_embedding_dimension()
            logger.info(f"检测到嵌入维度: {dimension}")
            
            if not self.embeddings:
                # 如果没有嵌入向量，创建空的FAISS索引
                self.faiss_index = self._create_optimized_faiss_index(dimension)
                logger.info(f"FAISS索引已创建（维度: {dimension})")
            else:
                # 如果有嵌入向量，构建FAISS索引
                embeddings_array = np.array(self.embeddings, dtype=np.float32)
                
                # 验证维度
                if embeddings_array.shape[1] != dimension:
                    logger.warning(f"嵌入维度不匹配，期望{dimension}维，实际{embeddings_array.shape[1]}维")
                    # 使用实际维度
                    dimension = embeddings_array.shape[1]
                    logger.info(f"使用实际嵌入维度: {dimension}维")
                
                # 尝试加载已保存的FAISS索引
                if os.path.exists(self.faiss_index_path):
                    try:
                        # 使用临时文件避免路径编码问题
                        temp_dir = tempfile.gettempdir()
                        temp_index_path = os.path.join(temp_dir, f"faiss_index_{self.collection_name}_load.index")
                        # 复制到临时文件
                        shutil.copy2(self.faiss_index_path, temp_index_path)
                        # 从临时文件加载
                        self.faiss_index = faiss.read_index(temp_index_path)
                        # 清理临时文件
                        try:
                            os.remove(temp_index_path)
                        except:
                            pass
                        # 验证索引维度
                        if self.faiss_index.d != dimension:
                            logger.warning(f"保存的FAISS索引维度({self.faiss_index.d})不匹配，重新构建")
                            raise Exception("维度不匹配")
                        logger.info(f"FAISS索引已从文件加载（维度: {dimension})")
                    except Exception as e:
                        logger.warning(f"FAISS索引加载失败，重新构建: {e}")
                        self.faiss_index = self._create_optimized_faiss_index(dimension)
                        # 只添加维度正确的嵌入向量
                        valid_embeddings = []
                        for emb in self.embeddings:
                            if len(emb) == dimension:
                                valid_embeddings.append(emb)
                        if valid_embeddings:
                            valid_embeddings_array = np.array(valid_embeddings, dtype=np.float32)
                            self.faiss_index.add(valid_embeddings_array)
                        self._save_faiss_index()
                else:
                    # 创建新的FAISS索引
                    self.faiss_index = self._create_optimized_faiss_index(dimension)
                    # 只添加维度正确的嵌入向量
                    valid_embeddings = []
                    for emb in self.embeddings:
                        if len(emb) == dimension:
                            valid_embeddings.append(emb)
                    if valid_embeddings:
                        valid_embeddings_array = np.array(valid_embeddings, dtype=np.float32)
                        self.faiss_index.add(valid_embeddings_array)
                    self._save_faiss_index()
                    logger.info(f"FAISS索引已构建（维度: {dimension}，文档数: {len(valid_embeddings)})")
        except Exception as e:
            logger.warning(f"FAISS索引初始化失败: {e}")
            self.use_faiss = False
    
    def _create_optimized_faiss_index(self, dimension: int) -> faiss.Index:
        """创建优化的FAISS索引
        
        根据文档数量选择合适的索引类型：
        - 文档数 < 1000: 使用 IndexFlatIP（精确搜索）
        - 文档数 1000-5000: 使用 IVF32,Flat（平衡速度和精度）
        - 文档数 5000-20000: 使用 IVF64,Flat（更快的搜索速度）
        - 文档数 > 20000: 使用 IVF128,Flat（大规模数据的最佳性能）
        
        Args:
            dimension: 嵌入向量维度
            
        Returns:
            优化的FAISS索引
        """
        doc_count = len(self.embeddings)
        
        if doc_count < 1000:
            # 小规模数据使用精确搜索
            return faiss.IndexFlatIP(dimension)
        elif doc_count < 5000:
            # 中等规模数据使用IVF32
            nlist = 32
            index = faiss.IndexIVFFlat(faiss.IndexFlatIP(dimension), dimension, nlist, faiss.METRIC_INNER_PRODUCT)
            # 训练索引
            if doc_count >= nlist:
                embeddings_array = np.array(self.embeddings, dtype=np.float32)
                index.train(embeddings_array)
            return index
        elif doc_count < 20000:
            # 较大规模数据使用IVF64
            nlist = 64
            index = faiss.IndexIVFFlat(faiss.IndexFlatIP(dimension), dimension, nlist, faiss.METRIC_INNER_PRODUCT)
            # 训练索引
            if doc_count >= nlist:
                embeddings_array = np.array(self.embeddings, dtype=np.float32)
                index.train(embeddings_array)
            return index
        else:
            # 大规模数据使用IVF128
            nlist = 128
            index = faiss.IndexIVFFlat(faiss.IndexFlatIP(dimension), dimension, nlist, faiss.METRIC_INNER_PRODUCT)
            # 训练索引
            if doc_count >= nlist:
                embeddings_array = np.array(self.embeddings, dtype=np.float32)
                index.train(embeddings_array)
            return index
    
    def _save_faiss_index(self):
        """保存FAISS索引"""
        try:
            if self.faiss_index:
                # 确保目录存在
                os.makedirs(os.path.dirname(self.faiss_index_path), exist_ok=True)
                # 使用临时文件避免路径编码问题
                temp_dir = tempfile.gettempdir()
                temp_index_path = os.path.join(temp_dir, f"faiss_index_{self.collection_name}.index")
                # 先写入临时文件
                faiss.write_index(self.faiss_index, temp_index_path)
                # 然后移动到目标位置
                shutil.move(temp_index_path, self.faiss_index_path)
        except Exception as e:
            logger.warning(f"FAISS索引保存失败: {e}")
    
    def _rebuild_faiss_index(self):
        """重建FAISS索引"""
        if not self.use_faiss:
            return
        
        try:
            if self.embeddings:
                embeddings_array = np.array(self.embeddings, dtype=np.float32)
                dimension = embeddings_array.shape[1]
                
                # 根据文档数量选择合适的索引类型
                self.faiss_index = self._create_optimized_faiss_index(dimension)
                
                # 添加所有向量
                self.faiss_index.add(embeddings_array)
                self._save_faiss_index()
                logger.info(f"FAISS索引已重建（文档数: {len(self.documents)})")
        except Exception as e:
            logger.warning(f"FAISS索引重建失败: {e}")
            self.use_faiss = False
    
    def add_documents(self, 
                     documents: List[str],
                     metadatas: Optional[List[Dict]] = None,
                     ids: Optional[List[str]] = None) -> bool:
        """添加文档（自动为元数据添加关键词属性，支持增量索引更新）"""
        try:
            if metadatas is None:
                metadatas = [{} for _ in documents]
            
            if ids is None:
                # 处理非字符串类型的文档
                ids = []
                for i, doc in enumerate(documents):
                    if isinstance(doc, str):
                        doc_hash = hash(doc) % 1000000
                    elif isinstance(doc, dict) and 'content' in doc:
                        doc_hash = hash(doc['content']) % 1000000
                    else:
                        doc_hash = hash(str(doc)) % 1000000
                    ids.append(f"doc_{i}_{doc_hash}")
            
            embeddings = self.embedding_function(documents)
            
            for doc, metadata, doc_id, embedding in zip(documents, metadatas, ids, embeddings):
                # 如果keywords不存在或为空，则提取关键词
                if 'keywords' not in metadata or not metadata.get('keywords'):
                    metadata['keywords'] = self._extract_keywords_for_metadata(doc)
                # 归一化向量
                normalized_embedding = self._normalize_vector(embedding)
                self.documents.append(doc)
                self.metadatas.append(metadata)
                self.ids.append(doc_id)
                self.embeddings.append(normalized_embedding)
            
            if self.auto_save:
                self._save()
            
            # 增量更新FAISS索引
            if self.use_incremental_index:
                self._incremental_update_faiss_index()
            else:
                self._rebuild_faiss_index()
            
            logger.info(f"成功添加 {len(documents)} 个文档")
            return True
        except Exception as e:
            logger.error(f"添加文档时出错: {e}")
            return False
    
    def _incremental_update_faiss_index(self):
        """增量更新FAISS索引
        
        只对新添加的向量进行索引更新，避免重建整个索引
        """
        try:
            if not self.use_faiss or not self.faiss_index:
                return
            
            # 获取新添加的文档数量
            new_doc_count = len(self.documents)
            if self.faiss_index.ntotal == new_doc_count:
                return
            
            # 计算需要添加的向量数量
            vectors_to_add = new_doc_count - self.faiss_index.ntotal
            if vectors_to_add <= 0:
                return
            
            # 获取新添加的向量
            new_vectors = self.embeddings[-vectors_to_add:]
            new_vectors_array = np.array(new_vectors, dtype=np.float32)
            
            # 对于IVF索引，需要先训练
            if hasattr(self.faiss_index, 'is_trained') and not self.faiss_index.is_trained:
                if len(new_vectors_array) >= getattr(self.faiss_index, 'nlist', 16):
                    self.faiss_index.train(new_vectors_array)
            
            # 增量添加向量
            self.faiss_index.add(new_vectors_array)
            
            # 保存更新后的索引
            self._save_faiss_index()
            
            self.last_index_update = datetime.now().isoformat()
            logger.info(f"FAISS索引增量更新完成，新增 {vectors_to_add} 个向量")
            
        except Exception as e:
            logger.warning(f"FAISS索引增量更新失败: {e}，将重建索引")
            self._rebuild_faiss_index()
    
    def similarity_search(self, 
                         query: str,
                         top_k: int = 5,
                         similarity_threshold: Optional[float] = None,
                         where: Optional[Dict] = None,
                         timeout: Optional[float] = 15.0) -> List[Dict]:
        """相似度搜索 - 改进版：支持FAISS加速和文档类型过滤
        
        算法流程：
        1. 检查查询结果缓存
        2. 生成查询向量（使用BAAI/bge-large-zh 1024维模型）
        3. 使用FAISS进行快速向量检索（如果可用）
        4. 计算综合分数 = 语义相似度 + 元数据相关性 + 关键词匹配 + 文档质量
        5. 根据查询类型动态调整权重
        6. 过滤无关内容并返回结果
        7. 更新查询结果缓存
        
        权重策略：
        - concept类：语义30% + 元数据40% + 关键词15% + 内容10% + 质量5%
        - comparison类：语义40% + 元数据25% + 关键词20% + 内容10% + 质量5%
        - explanation类：语义25% + 元数据20% + 关键词20% + 内容30% + 质量5%
        - application类：语义20% + 元数据15% + 关键词35% + 内容25% + 质量5%
        - example类：语义20% + 元数据15% + 关键词40% + 内容20% + 质量5%
        - other类：语义30% + 元数据25% + 关键词25% + 内容15% + 质量5%
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            similarity_threshold: 相似度阈值（可选）
            where: 元数据过滤条件（可选）
            timeout: 超时时间（秒），默认5秒
            
        Returns:
            检索结果列表，每个结果包含content, metadata, similarity, combined_score等字段
        """
        import time
        
        # 开始计时
        start_time = time.time()
        
        # 生成缓存键
        cache_key = self._generate_cache_key(query, top_k, similarity_threshold, where)
        
        # 检查缓存
        cached_result = self._get_cached_result(cache_key)
        if cached_result is not None:
            # 缓存命中
            self.performance_metrics['cache_hits'] += 1
            self.performance_metrics['total_queries'] += 1
            
            # 计算查询时间
            query_time = time.time() - start_time
            self.performance_metrics['total_time'] += query_time
            self.performance_metrics['query_times'].append(query_time)
            
            # 更新平均查询时间
            if self.performance_metrics['total_queries'] > 0:
                self.performance_metrics['avg_query_time'] = (
                    self.performance_metrics['total_time'] / self.performance_metrics['total_queries']
                )
            
            logger.debug(f"使用缓存的查询结果: {query[:50]}...")
            return cached_result
        
        # 缓存未命中
        self.performance_metrics['cache_misses'] += 1
        
        import concurrent.futures
        
        def _search():
            if not self.documents:
                return []
            
            # 生成查询向量并归一化
            query_vector = self.embedding_function([query])[0]
            query_vector = self._normalize_vector(query_vector)
            query_lower = query.lower()
            
            # 使用FAISS加速检索
            if self.use_faiss and self.faiss_index:
                # 使用FAISS进行快速检索
                query_vector_np = np.array([query_vector], dtype=np.float32)
                search_k = min(top_k * 20, len(self.documents))  # 增加检索数量，确保元数据相关性高的文档也能被检索到
                
                # 设置nprobe参数以平衡速度和精度
                if hasattr(self.faiss_index, 'nprobe'):
                    # 对于IVF索引，根据nlist动态设置合适的nprobe
                    # nprobe越大，检索精度越高，但速度越慢
                    # 设置为nlist的一半可以在精度和速度之间取得良好平衡
                    nlist = getattr(self.faiss_index, 'nlist', 16)
                    # 动态调整nprobe，根据nlist的大小设置合理值
                    # 将nprobe设置为nlist的一半，确保检索到更多相关文档
                    if nlist <= 32:
                        self.faiss_index.nprobe = min(16, nlist)  # IVF32: 访问50%的列表
                    elif nlist <= 64:
                        self.faiss_index.nprobe = min(32, nlist)  # IVF64: 访问50%的列表
                    else:
                        self.faiss_index.nprobe = min(64, nlist)  # IVF128+: 访问至少50%的列表
                    logger.debug(f"FAISS nprobe设置为: {self.faiss_index.nprobe}, nlist: {nlist}")
                
                # FAISS搜索
                similarities, indices = self.faiss_index.search(query_vector_np, search_k)
                
                # 构建结果列表
                results = []
                for i in range(search_k):
                    idx = indices[0][i]
                    # 对于IndexFlatIP，返回的是内积
                    # 如果向量已归一化，内积等于余弦相似度
                    # 确保相似度在合理范围内
                    similarity = float(similarities[0][i])
                    # 对于归一化向量，内积范围是[-1, 1]
                    # 使用改进的归一化方法：增强高相似度区域的区分度
                    if similarity >= 0:
                        # 正相似度：使用幂函数增强区分度，让高相似度更加明显
                        similarity = 0.5 + 0.5 * (similarity ** 0.7)
                    else:
                        # 负相似度：线性映射到[0, 0.5]
                        similarity = 0.5 * (1 + similarity)
                    similarity = max(0.0, min(1.0, similarity))
                    
                    if idx < 0 or idx >= len(self.documents):
                        continue
                    
                    doc = self.documents[idx]
                    metadata = self.metadatas[idx]
                    doc_id = self.ids[idx]
                    doc_vector = self.embeddings[idx]
                    
                    # 应用元数据过滤
                    if where:
                        match = True
                        for key, value in where.items():
                            if metadata.get(key) != value:
                                match = False
                                break
                        if not match:
                            continue
                    
                    distance = 1.0 - similarity
                    
                    metadata_relevance = self._calculate_metadata_relevance(metadata, query, doc)
                    
                    keyword_match_score = self._calculate_keyword_match(doc, query, metadata)
                    
                    document_quality = self._evaluate_document_quality(doc, metadata)
                    
                    # 计算内容相关性
                    content_relevance = self._calculate_content_relevance(doc, query)
                    
                    query_type = self._classify_query_type(query)
                    
                    # 优化的综合分数计算，根据评估结果调整权重分配
                    if query_type == 'concept':
                        # 概念类：提高语义相似度权重，降低元数据相关性权重
                        combined_score = 0.45 * similarity + 0.15 * metadata_relevance + 0.15 * keyword_match_score + 0.20 * content_relevance + 0.05 * document_quality
                    elif query_type == 'comparison':
                        # 对比类：提高语义相似度和内容相关性
                        combined_score = 0.45 * similarity + 0.15 * metadata_relevance + 0.15 * keyword_match_score + 0.20 * content_relevance + 0.05 * document_quality
                    elif query_type == 'explanation':
                        # 解释类：提高语义相似度和内容相关性
                        combined_score = 0.40 * similarity + 0.15 * metadata_relevance + 0.15 * keyword_match_score + 0.25 * content_relevance + 0.05 * document_quality
                    elif query_type == 'application':
                        # 应用类：提高语义相似度和关键词匹配
                        combined_score = 0.35 * similarity + 0.15 * metadata_relevance + 0.25 * keyword_match_score + 0.20 * content_relevance + 0.05 * document_quality
                    elif query_type == 'example':
                        # 示例类：提高语义相似度和关键词匹配
                        combined_score = 0.35 * similarity + 0.15 * metadata_relevance + 0.30 * keyword_match_score + 0.15 * content_relevance + 0.05 * document_quality
                    else:
                        # 其他类型：平衡权重，以语义相似度为主
                        combined_score = 0.40 * similarity + 0.20 * metadata_relevance + 0.15 * keyword_match_score + 0.20 * content_relevance + 0.05 * document_quality
                    
                    if self._is_irrelevant_content(doc, query):
                        combined_score *= 0.8  # 优化无关内容惩罚，避免过度惩罚
                    
                    # 确保综合分数在合理范围内
                    combined_score = max(0.0, min(1.0, combined_score))
                    
                    results.append({
                        'content': doc,
                        'metadata': metadata,
                        'id': doc_id,
                        'distance': distance,
                        'similarity': similarity,
                        'metadata_relevance': metadata_relevance,
                        'keyword_match_score': keyword_match_score,
                        'content_relevance': content_relevance,
                        'document_quality': document_quality,
                        'combined_score': combined_score
                    })
            else:
                # 使用传统方法计算相似度
                results = []
                # 限制传统方法的检索数量，提高性能
                max_docs = min(top_k * 5, len(self.documents))
                for i, (doc, metadata, doc_id, doc_vector) in enumerate(zip(
                    self.documents[:max_docs], self.metadatas[:max_docs], self.ids[:max_docs], self.embeddings[:max_docs]
                )):
                    # 应用元数据过滤
                    if where:
                        match = True
                        for key, value in where.items():
                            if metadata.get(key) != value:
                                match = False
                                break
                        if not match:
                            continue
                    
                    similarity = self._cosine_similarity(query_vector, doc_vector)
                    # 对于归一化向量，余弦相似度范围是[-1, 1]
                    # 使用更适合的归一化方式
                    if similarity >= 0:
                        # 正相似度：使用平方根增强区分度
                        similarity = 0.5 + 0.5 * np.sqrt(similarity)
                    else:
                        # 负相似度：线性映射到[0, 0.5]
                        similarity = 0.5 * (1 + similarity)
                    similarity = max(0.0, min(1.0, similarity))
                    
                    distance = 1.0 - similarity
                    
                    metadata_relevance = self._calculate_metadata_relevance(metadata, query, doc)
                    
                    keyword_match_score = self._calculate_keyword_match(doc, query, metadata)
                    
                    document_quality = self._evaluate_document_quality(doc, metadata)
                    
                    # 计算内容相关性
                    content_relevance = self._calculate_content_relevance(doc, query)
                    
                    query_type = self._classify_query_type(query)
                    
                    # 优化的综合分数计算，根据评估结果调整权重分配
                    if query_type == 'concept':
                        # 概念类：提高语义相似度权重，降低元数据相关性权重
                        combined_score = 0.45 * similarity + 0.15 * metadata_relevance + 0.15 * keyword_match_score + 0.20 * content_relevance + 0.05 * document_quality
                    elif query_type == 'comparison':
                        # 对比类：提高语义相似度和内容相关性
                        combined_score = 0.45 * similarity + 0.15 * metadata_relevance + 0.15 * keyword_match_score + 0.20 * content_relevance + 0.05 * document_quality
                    elif query_type == 'explanation':
                        # 解释类：提高语义相似度和内容相关性
                        combined_score = 0.40 * similarity + 0.15 * metadata_relevance + 0.15 * keyword_match_score + 0.25 * content_relevance + 0.05 * document_quality
                    elif query_type == 'application':
                        # 应用类：提高语义相似度和关键词匹配
                        combined_score = 0.35 * similarity + 0.15 * metadata_relevance + 0.25 * keyword_match_score + 0.20 * content_relevance + 0.05 * document_quality
                    elif query_type == 'example':
                        # 示例类：提高语义相似度和关键词匹配
                        combined_score = 0.35 * similarity + 0.15 * metadata_relevance + 0.30 * keyword_match_score + 0.15 * content_relevance + 0.05 * document_quality
                    else:
                        # 其他类型：平衡权重，以语义相似度为主
                        combined_score = 0.40 * similarity + 0.20 * metadata_relevance + 0.15 * keyword_match_score + 0.20 * content_relevance + 0.05 * document_quality
                    
                    if self._is_irrelevant_content(doc, query):
                        combined_score *= 0.8  # 优化无关内容惩罚，避免过度惩罚
                    
                    # 确保综合分数在合理范围内
                    combined_score = max(0.0, min(1.0, combined_score))
                    
                    results.append({
                        'content': doc,
                        'metadata': metadata,
                        'id': doc_id,
                        'distance': distance,
                        'similarity': similarity,
                        'metadata_relevance': metadata_relevance,
                        'keyword_match_score': keyword_match_score,
                        'content_relevance': content_relevance,
                        'document_quality': document_quality,
                        'combined_score': combined_score
                    })
            
            results.sort(key=lambda x: x['combined_score'], reverse=True)
            
            # 动态调整相似度阈值，确保结果相关性
            # 根据查询类型设置不同的阈值
            query_type = self._classify_query_type(query)
            
            if similarity_threshold is not None:
                threshold = similarity_threshold
            else:
                # 根据查询类型设置默认阈值 - 优化版
                threshold_mapping = {
                    'concept': 0.25,      # 概念类：进一步降低阈值，提高召回率
                    'comparison': 0.28,   # 对比类：降低阈值
                    'application': 0.35,   # 应用类：降低阈值
                    'explanation': 0.28,   # 解释类：降低阈值
                    'example': 0.35       # 示例类：降低阈值
                }
                threshold = threshold_mapping.get(query_type, 0.3)
            
            logger.info(f"查询类型: {query_type}, 使用阈值: {threshold}")
            
            if threshold is not None:
                filtered_results = []
                for result in results:
                    if result['combined_score'] >= threshold:
                        filtered_results.append(result)
                return filtered_results[:top_k]
            
            return results[:top_k]
        
        try:
            # 使用线程池执行搜索，支持超时
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_search)
                try:
                    results = future.result(timeout=timeout)
                    # 更新缓存
                    self._update_cache(cache_key, results)
                    
                    # 计算查询时间
                    query_time = time.time() - start_time
                    
                    # 更新性能指标
                    self.performance_metrics['total_queries'] += 1
                    self.performance_metrics['total_time'] += query_time
                    self.performance_metrics['query_times'].append(query_time)
                    
                    # 更新平均查询时间
                    if self.performance_metrics['total_queries'] > 0:
                        self.performance_metrics['avg_query_time'] = (
                            self.performance_metrics['total_time'] / self.performance_metrics['total_queries']
                        )
                    
                    # 记录性能指标
                    logger.debug(
                        f"查询性能: 时间={query_time:.4f}秒, "
                        f"缓存命中={self.performance_metrics['cache_hits']}, "
                        f"缓存未命中={self.performance_metrics['cache_misses']}, "
                        f"平均查询时间={self.performance_metrics['avg_query_time']:.4f}秒"
                    )
                    
                    return results
                except concurrent.futures.TimeoutError:
                    logger.warning(f"搜索超时（{timeout}秒），返回空结果")
                    return []
        except Exception as e:
            import traceback
            logger.error(f"搜索时出错: {e}")
            logger.error(traceback.format_exc())
            return []
    
    def _calculate_metadata_relevance(self, metadata: Dict, query: str, content: str = None) -> float:
        """计算元数据相关性分数 - 增强版：充分利用所有元数据属性
        
        算法原理：
        1. 充分利用数据库中的所有元数据属性
        2. 为不同类型的元数据分配不同的权重
        3. 特别重视内容概括、章节信息等重要字段
        4. 改进相关性计算逻辑，提高准确性
        
        Args:
            metadata: 文档元数据
            query: 查询文本
            content: 文档内容（可选）
            
        Returns:
            元数据相关性分数（0-1）
        """
        if not metadata:
            return 0.0
        
        query_lower = query.lower()
        relevance_score = 0.0
        matched_fields = 0
        
        # 元数据字段权重映射
        field_weights = {
            'content_summary': 0.6,  # 内容概括，最重要
            'summary': 0.5,         # 摘要
            'title': 0.5,           # 标题
            'keywords': 0.4,         # 关键词
            'topics': 0.3,           # 主题
            'tags': 0.3,             # 标签
            'subjects': 0.3,         # 学科
            'chapter': 0.3,          # 章节信息
            'section': 0.2,          # 节信息
            'course': 0.2,           # 课程信息
            'source': 0.1,           # 来源
            'author': 0.1,           # 作者
            'language': 0.1,         # 语言
            'page': 0.05             # 页码
        }
        
        # 处理所有元数据字段
        for key, value in metadata.items():
            weight = field_weights.get(key, 0.1)  # 默认权重
            
            if isinstance(value, str):
                value_lower = value.lower()
                # 检查查询是否在值中
                if query_lower in value_lower:
                    relevance_score += weight * 1.0
                    matched_fields += 1
                # 检查值是否在查询中
                elif value_lower in query_lower:
                    relevance_score += weight * 0.8
                    matched_fields += 1
                # 检查关键词匹配
                elif key in ['keywords', 'tags', 'topics']:
                    try:
                        keywords = value.split(',') if isinstance(value, str) else value
                        for keyword in keywords:
                            if isinstance(keyword, str) and keyword.strip().lower() in query_lower:
                                relevance_score += weight * 0.6
                                matched_fields += 1
                                break
                    except:
                        pass
            elif isinstance(value, list):
                # 处理列表类型的元数据
                for item in value:
                    if isinstance(item, str):
                        item_lower = item.lower()
                        if query_lower in item_lower or item_lower in query_lower:
                            relevance_score += weight * 0.8
                            matched_fields += 1
                            break
            elif isinstance(value, (int, float)):
                # 处理数值类型的元数据（如章节号）
                if str(value) in query:
                    relevance_score += weight * 0.5
                    matched_fields += 1
        
        # 计算相关性分数
        if matched_fields > 0:
            # 归一化处理
            max_possible_score = sum(field_weights.values())
            relevance_score = min(1.0, relevance_score / max_possible_score * 1.5)
        
        # 确保分数在0-1范围内
        return max(0.0, min(1.0, relevance_score))
    
    def similarity_search_with_scores(self, 
                                    query: str,
                                    top_k: int = 5) -> List[Dict]:
        """带分数的相似度搜索"""
        results = self.similarity_search(query, top_k)
        
        for result in results:
            result['similarity_score'] = result['similarity']
        
        return results
    
    def get_document_by_id(self, doc_id: str) -> Optional[Dict]:
        """根据ID获取文档"""
        try:
            if doc_id in self.ids:
                index = self.ids.index(doc_id)
                return {
                    'content': self.documents[index],
                    'metadata': self.metadatas[index],
                    'id': doc_id
                }
            return None
        except Exception as e:
            logger.error(f"获取文档时出错: {e}")
            return None
    
    def update_document(self, doc_id: str, document: Optional[str] = None, metadata: Optional[Dict] = None) -> bool:
        """更新文档内容或元数据
        
        Args:
            doc_id: 文档ID
            document: 新的文档内容（可选）
            metadata: 新的元数据（可选）
            
        Returns:
            是否更新成功
        """
        try:
            if doc_id not in self.ids:
                return False
            
            index = self.ids.index(doc_id)
            
            if document is not None:
                self.documents[index] = document
                # 重新计算嵌入
                new_embedding = self.embedding_function([document])[0]
                new_embedding = self._normalize_vector(new_embedding)
                self.embeddings[index] = new_embedding
                
                # 重新提取关键词
                if metadata is None:
                    metadata = self.metadatas[index]
                if 'keywords' not in metadata or not metadata.get('keywords'):
                    metadata['keywords'] = self._extract_keywords_for_metadata(document)
            
            if metadata is not None:
                self.metadatas[index] = metadata
            
            if self.auto_save:
                self._save()
            
            # 重建FAISS索引
            self._rebuild_faiss_index()
            
            logger.info(f"成功更新文档: {doc_id}")
            return True
        except Exception as e:
            logger.error(f"更新文档时出错: {e}")
            return False

    def hybrid_search(self, query: str, top_k: int = 5, vector_weight: float = None) -> List[Dict]:
        """混合检索策略：结合向量检索和关键词检索（改进版：动态权重调整）
        
        算法原理：
        1. 执行向量检索，获取基于语义相似度的结果
        2. 执行关键词检索，获取基于关键词匹配的结果
        3. 合并结果，根据权重计算最终分数
        4. 去重并排序，返回最相关的结果
        
        改进点：
        - 动态权重调整：根据查询类型自动调整向量检索和关键词检索的权重
        - 智能权重选择：concept=0.5, comparison=0.6, application=0.4, explanation=0.5, example=0.4
        - 性能优化：前检索减少文档数量，缓存查询向量，并行计算，预计算
        - 高效关键词匹配：只处理向量检索返回的文档，减少计算量
        - 简化合并逻辑：直接使用向量检索结果，只对有关键词匹配的文档进行分数调整
        - 超时保护：添加超时检测，避免长时间运行
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            vector_weight: 向量检索的权重（0-1），如果为None则根据查询类型自动选择
            
        Returns:
            混合检索结果列表
        """
        try:
            start_time = time.time()
            max_execution_time = 15.0  # 增加最大执行时间到15秒，确保混合检索能完成
            
            # 根据查询类型动态调整权重
            if vector_weight is None:
                query_type = self._classify_query_type(query)
                
                # 根据查询类型设置默认权重
                weight_mapping = {
                    'concept': 0.5,      # 概念类：平衡向量和关键词
                    'comparison': 0.6,   # 对比类：偏向向量检索
                    'application': 0.4,   # 应用类：偏向关键词检索
                    'explanation': 0.5,   # 解释类：平衡
                    'example': 0.4       # 示例类：偏向关键词检索
                }
                
                vector_weight = weight_mapping.get(query_type, 0.5)
                logger.info(f"查询类型: {query_type}, 动态权重: vector_weight={vector_weight}")
            
            # 1. 执行向量检索（获取初始结果，用于限制后续处理的文档数量）
            # 使用较长的超时时间，确保检索能完成
            vector_results = self.similarity_search(query, top_k * 2, timeout=15.0)
            
            if time.time() - start_time > max_execution_time:
                logger.warning(f"混合检索执行超时，回退到向量检索结果")
                return vector_results[:top_k]
            
            # 2. 执行关键词检索 - 只处理向量检索返回的文档，大幅减少计算量
            keyword_scores = {}
            query_keywords = self._extract_keywords(query)
            
            if query_keywords and vector_results:
                # 优化：只处理向量检索返回的前10个文档，进一步减少计算量
                for result in vector_results[:10]:
                    doc_id = result['id']
                    if doc_id in self.ids:
                        index = self.ids.index(doc_id)
                        doc = self.documents[index]
                        metadata = self.metadatas[index]
                        
                        # 计算关键词匹配分数
                        keyword_match_score = self._calculate_keyword_match(doc, query, metadata)
                        if keyword_match_score > 0.3:
                            # 计算元数据相关性
                            metadata_relevance = self._calculate_metadata_relevance(metadata, query, doc)
                            # 计算关键词综合分数
                            keyword_combined_score = 0.8 * keyword_match_score + 0.2 * metadata_relevance
                            keyword_scores[doc_id] = keyword_combined_score
            
            # 3. 合并结果 - 简化逻辑，直接使用向量检索结果
            for result in vector_results:
                doc_id = result['id']
                if doc_id in keyword_scores:
                    # 只有在有关键词匹配的情况下才调整分数
                    vector_score = result['combined_score']
                    keyword_score = keyword_scores[doc_id]
                    # 计算最终分数
                    merged_score = vector_weight * vector_score + (1 - vector_weight) * keyword_score
                    result['combined_score'] = merged_score
                    result['retrieval_type'] = 'hybrid'
                    result['vector_score'] = vector_score
                    result['keyword_score'] = keyword_score
                else:
                    result['retrieval_type'] = 'vector'
            
            # 4. 排序并返回结果
            sorted_results = sorted(vector_results, key=lambda x: x['combined_score'], reverse=True)
            
            # 记录性能
            end_time = time.time()
            logger.info(f"混合检索执行时间: {end_time - start_time:.4f}秒")
            
            return sorted_results[:top_k]
        except Exception as e:
            logger.error(f"混合检索时出错: {e}")
            # 出错时回退到向量检索
            return self.similarity_search(query, top_k)
    
    def record_relevance_feedback(self, query: str, doc_id: str, relevance: float) -> bool:
        """记录相关性反馈
        
        记录用户对检索结果的相关性反馈，用于后续优化检索策略
        
        Args:
            query: 查询文本
            doc_id: 文档ID
            relevance: 相关性分数（0-1）
            
        Returns:
            是否记录成功
        """
        try:
            # 这里可以实现反馈记录逻辑
            # 例如：存储到数据库、更新权重、调整模型参数等
            logger.info(f"记录相关性反馈: query='{query}', doc_id='{doc_id}', relevance={relevance}")
            
            # 简单实现：在内存中记录反馈
            if not hasattr(self, '_feedback_history'):
                self._feedback_history = []
            
            self._feedback_history.append({
                'query': query,
                'doc_id': doc_id,
                'relevance': relevance,
                'timestamp': datetime.now().isoformat()
            })
            
            # 限制历史记录数量
            if len(self._feedback_history) > 1000:
                self._feedback_history = self._feedback_history[-1000:]
            
            return True
        except Exception as e:
            logger.error(f"记录相关性反馈时出错: {e}")
            return False
    
    def get_relevance_feedback_stats(self) -> Dict[str, Any]:
        """获取相关性反馈统计信息
        
        Returns:
            反馈统计信息
        """
        if not hasattr(self, '_feedback_history'):
            return {
                'total_feedback': 0,
                'average_relevance': 0.0,
                'feedback_history': []
            }
        
        total_feedback = len(self._feedback_history)
        if total_feedback == 0:
            return {
                'total_feedback': 0,
                'average_relevance': 0.0,
                'feedback_history': []
            }
        
        average_relevance = sum(item['relevance'] for item in self._feedback_history) / total_feedback
        
        return {
            'total_feedback': total_feedback,
            'average_relevance': average_relevance,
            'feedback_history': self._feedback_history[-10:]  # 返回最近10条反馈
        }
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """获取集合统计信息"""
        return {
            'collection_name': self.collection_name,
            'document_count': len(self.documents),
            'db_path': self.db_path
        }
    
    def clear_collection(self) -> bool:
        """清空集合"""
        try:
            self.documents = []
            self.metadatas = []
            self.ids = []
            self.embeddings = []
            
            # 清空FAISS索引
            if self.faiss_index is not None:
                self.faiss_index = None
            
            # 自动保存
            if self.auto_save:
                self._save()
            
            logger.info("集合已清空")
            return True
        except Exception as e:
            logger.error(f"清空集合时出错: {e}")
            return False
    
    def _normalize_vector(self, vector: List[float]) -> List[float]:
        """归一化向量"""
        try:
            vec_np = np.array(vector)
            norm = np.linalg.norm(vec_np)
            if norm == 0:
                return vector
            return (vec_np / norm).tolist()
        except Exception as e:
            logger.warning(f"向量归一化失败: {e}")
            return vector

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """计算余弦相似度（改进版：确保向量归一化）"""
        try:
            vec1_np = np.array(vec1, dtype=np.float32)
            vec2_np = np.array(vec2, dtype=np.float32)
            
            norm1 = np.linalg.norm(vec1_np)
            norm2 = np.linalg.norm(vec2_np)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            vec1_normalized = vec1_np / norm1
            vec2_normalized = vec2_np / norm2
            
            dot_product = np.dot(vec1_normalized, vec2_normalized)
            
            similarity = float(dot_product)
            return max(-1.0, min(1.0, similarity))
        except Exception as e:
            logger.error(f"计算相似度时出错: {e}")
            return 0.0
    
    def _generate_cache_key(self, query: str, top_k: int, similarity_threshold: Optional[float], where: Optional[Dict]) -> str:
        """生成查询缓存键
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            similarity_threshold: 相似度阈值
            where: 元数据过滤条件
            
        Returns:
            缓存键
        """
        import hashlib
        
        cache_data = {
            'query': query,
            'top_k': top_k,
            'similarity_threshold': similarity_threshold,
            'where': where
        }
        
        # 转换为字符串并计算哈希
        cache_string = str(cache_data)
        hash_obj = hashlib.md5(cache_string.encode('utf-8'))
        return hash_obj.hexdigest()
    
    def _get_cached_result(self, cache_key: str) -> Optional[List[Dict]]:
        """获取缓存的查询结果
        
        Args:
            cache_key: 缓存键
            
        Returns:
            缓存的结果，如果不存在或已过期则返回None
        """
        if cache_key not in self.query_cache:
            return None
        
        cache_entry = self.query_cache[cache_key]
        timestamp = cache_entry['timestamp']
        results = cache_entry['results']
        
        # 检查是否过期
        if datetime.now().timestamp() - timestamp > self.cache_expiry_time:
            # 清理过期缓存
            del self.query_cache[cache_key]
            return None
        
        return results
    
    def _update_cache(self, cache_key: str, results: List[Dict]):
        """更新缓存
        
        Args:
            cache_key: 缓存键
            results: 查询结果
        """
        # 清理过期缓存
        self._clean_expired_cache()
        
        # 如果缓存已满，删除最旧的条目
        if len(self.query_cache) >= self.cache_max_size:
            # 找出最早的条目
            oldest_key = min(self.query_cache, key=lambda k: self.query_cache[k]['timestamp'])
            del self.query_cache[oldest_key]
        
        # 更新缓存
        self.query_cache[cache_key] = {
            'timestamp': datetime.now().timestamp(),
            'results': results
        }
    
    def _clean_expired_cache(self):
        """清理过期的缓存条目
        """
        current_time = datetime.now().timestamp()
        expired_keys = []
        
        for key, entry in self.query_cache.items():
            if current_time - entry['timestamp'] > self.cache_expiry_time:
                expired_keys.append(key)
        
        for key in expired_keys:
            del self.query_cache[key]
    
    def _save(self) -> bool:
        """保存数据到文件"""
        try:
            data = {
                'documents': self.documents,
                'metadatas': self.metadatas,
                'ids': self.ids,
                'embeddings': self.embeddings,
                'collection_name': self.collection_name,
                'embedding_model': self.embedding_model
            }
            
            # 保存到pickle文件（使用协议4以保证向后兼容性）
            save_path = os.path.join(self.db_path, f"{self.collection_name}.pkl")
            with open(save_path, 'wb') as f:
                # 使用协议4以确保Python 3.8之前的版本也能读取
                pickle.dump(data, f, protocol=4)
            
            # 同时保存一个JSON格式的元数据文件（便于查看）
            metadata_path = os.path.join(self.db_path, f"{self.collection_name}_metadata.json")
            metadata = {
                'collection_name': self.collection_name,
                'document_count': len(self.documents),
                'embedding_model': self.embedding_model,
                'db_path': self.db_path
            }
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
            
            return True
        except Exception as e:
            logger.error(f"保存数据时出错: {e}")
            return False
    
    def _load(self) -> bool:
        """从文件加载数据"""
        try:
            # 首先尝试加载主文件名
            save_path = os.path.join(self.db_path, f"{self.collection_name}.pkl")
            
            # 如果主文件不存在，尝试加载main.pkl（兼容旧的ChromaDB格式）
            if not os.path.exists(save_path):
                main_path = os.path.join(self.db_path, "main.pkl")
                if os.path.exists(main_path):
                    logger.info(f"未找到 {self.collection_name}.pkl，尝试加载 main.pkl")
                    save_path = main_path
                else:
                    # 尝试backup.pkl
                    backup_path = os.path.join(self.db_path, "backup.pkl")
                    if os.path.exists(backup_path):
                        logger.info(f"未找到 {self.collection_name}.pkl，尝试加载 backup.pkl")
                        save_path = backup_path
            
            if not os.path.exists(save_path):
                logger.info(f"未找到已保存的数据文件: {save_path}")
                return False
            
            # 尝试加载pickle文件，处理不同协议版本
            data = None
            try:
                with open(save_path, 'rb') as f:
                    data = pickle.load(f)
            except pickle.UnpicklingError as e:
                logger.warning(f"pickle加载失败: {e}")
                # 尝试使用不同协议版本加载
                try:
                    with open(save_path, 'rb') as f:
                        # 尝试使用protocol=5（Python 3.8+）
                        data = pickle.load(f, fix_imports=True, encoding='latin1')
                except Exception as e2:
                    logger.warning(f"使用latin1编码加载失败: {e2}")
                    # 尝试其他方法
                    try:
                        import pickle5
                        with open(save_path, 'rb') as f:
                            data = pickle5.load(f)
                        logger.info("使用pickle5成功加载数据")
                    except (ImportError, Exception) as e3:
                        logger.error(f"所有加载方法都失败: {e3}")
                        return False
            
            if data is None:
                logger.error("无法加载pickle数据")
                return False
            
            self.documents = data.get('documents', [])
            self.metadatas = data.get('metadatas', [])
            self.ids = data.get('ids', [])
            self.embeddings = data.get('embeddings', [])
            
            # 从pickle数据中读取嵌入模型（兼容旧的ChromaDB格式）
            stored_model_from_pickle = data.get('embedding_model', '')
            
            # 检查metadata.json文件（新格式）
            metadata_path = os.path.join(self.db_path, f"{self.collection_name}_metadata.json")
            stored_model = ""
            
            # 优先从pickle文件读取模型（兼容旧的ChromaDB格式）
            if stored_model_from_pickle:
                stored_model = stored_model_from_pickle
            elif os.path.exists(metadata_path):
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    stored_metadata = json.load(f)
                    stored_model = stored_metadata.get('embedding_model', '')
                    
            if stored_model and stored_model != self.embedding_model:
                logger.warning("检测到嵌入模型不匹配:")
                logger.warning(f"数据库模型: {stored_model}")
                logger.warning(f"请求模型: {self.embedding_model}")
                logger.warning("将使用数据库模型进行查询")
                
                # 尝试多个可能的模型缓存路径
                cache_dir = os.environ.get("SENTENCE_TRANSFORMERS_HOME")
                if not cache_dir:
                    # 尝试多个可能的模型缓存路径
                    possible_cache_paths = []
                    
                    # 1. db_path的上级目录
                    db_parent = os.path.dirname(os.path.abspath(self.db_path))
                    possible_cache_paths.append(os.path.join(db_parent, "model_cache"))
                    
                    # 2. 项目根目录
                    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                    possible_cache_paths.append(os.path.join(project_root, "model_cache"))
                    
                    # 3. 上级目录的model_cache
                    project_parent = os.path.dirname(project_root)
                    possible_cache_paths.append(os.path.join(project_parent, "model_cache"))
                    
                    # 4. 当前目录的model_cache
                    possible_cache_paths.append(os.path.join(os.getcwd(), "model_cache"))
                    
                    # 选择第一个存在的路径
                    for path in possible_cache_paths:
                        if os.path.exists(path):
                            cache_dir = path
                            break
                
                self.embedding_function = SemanticEmbeddingFunction(
                    model_name=stored_model, 
                    cache_dir=cache_dir
                )
                self.embedding_model = stored_model
            
            logger.info(f"成功加载 {len(self.documents)} 个文档")
            return True
        except Exception as e:
            logger.error(f"加载数据时出错: {e}")
            return False
    
    def save(self) -> bool:
        """手动保存数据"""
        return self._save()
    
    def load(self) -> bool:
        """手动加载数据"""
        return self._load()
    
    def update_keywords_for_all(self) -> int:
        """为所有现有文档更新关键词属性
        
        Returns:
            更新的文档数量
        """
        updated_count = 0
        for i, (doc, metadata) in enumerate(zip(self.documents, self.metadatas)):
            if 'keywords' not in metadata:
                metadata['keywords'] = self._extract_keywords_for_metadata(doc)
                updated_count += 1
        
        if updated_count > 0 and self.auto_save:
            self._save()
            logger.info(f"已为 {updated_count} 个文档更新关键词属性")
        
        return updated_count
    
    def get_all_metadatas(self) -> List[Dict]:
        """获取所有元数据"""
        return self.metadatas
    
    def get_all_documents(self, limit: int = None) -> List[Dict]:
        """获取所有文档（返回字典列表格式）
        
        Args:
            limit: 限制数量，None表示不限制
            
        Returns:
            文档列表，每个文档包含 id, content, metadata
        """
        documents = []
        for i, (doc, metadata, doc_id) in enumerate(zip(
            self.documents,
            self.metadatas,
            self.ids
        )):
            if limit is not None and i >= limit:
                break
            documents.append({
                'id': doc_id,
                'content': doc,
                'metadata': metadata
            })
        return documents
    
    def _calculate_keyword_match(self, doc, query: str, metadata: Dict = None) -> float:
        """计算关键词匹配分数 - 优化版：平衡性能和质量
        
        算法原理：
        1. 优先使用元数据中预提取的关键词（提高性能）
        2. 如果元数据关键词匹配失败，检查文档内容（提高准确性）
        3. 计算查询关键词与文档关键词的匹配比例
        4. 匹配比例 = 匹配的关键词数 / 查询关键词总数
        5. 增加基本的同义词匹配，提高检索质量
        
        优化点：
        - 优先检查元数据关键词，提高性能
        - 元数据匹配失败时回退到文档内容匹配，提高准确性
        - 简化匹配逻辑，只进行精确匹配和基本同义词匹配
        - 移除权重计算，使用简单的匹配比例
        
        Args:
            doc: 文档内容（字符串或字典）
            query: 查询文本
            metadata: 文档元数据（可选，包含预提取的关键词）
            
        Returns:
            关键词匹配分数（0-1）
        """
        # 预处理文档内容
        doc_str = doc
        if isinstance(doc, dict):
            doc_str = doc.get('content', '')
            if metadata is None:
                metadata = doc.get('metadata', {})
        elif not isinstance(doc, str):
            return 0.0
        
        if not isinstance(query, str):
            return 0.0
        
        # 提取查询关键词
        query_keywords = self._extract_keywords(query)
        
        if not query_keywords:
            return 0.0
        
        # 初始化变量
        matched_keywords = 0
        
        # 基本同义词映射
        synonyms = {
            '主键': ['primary key', 'primary_key'],
            '外键': ['foreign key', 'foreign_key'],
            '索引': ['index'],
            '视图': ['view'],
            '事务': ['transaction'],
            '连接': ['join'],
            '查询': ['select', 'query'],
            '表': ['table'],
            '数据库': ['database', 'db'],
            '关系': ['relation'],
            '实体': ['entity'],
            '属性': ['attribute'],
            '完整性': ['integrity'],
            '约束': ['constraint'],
            '规范化': ['normalization'],
            '范式': ['normal form'],
            '并发': ['concurrency'],
            '锁': ['lock'],
            'acid': ['原子性', '一致性', '隔离性', '持久性'],
        }
        
        # 1. 优先检查元数据关键词（性能更高）
        if metadata and 'keywords' in metadata:
            doc_keywords = metadata['keywords']
            if doc_keywords:
                try:
                    # 将文档关键词转换为小写集合，提高匹配速度
                    doc_keywords_lower = set()
                    for kw in doc_keywords:
                        if isinstance(kw, str):
                            doc_keywords_lower.add(kw.lower())
                    
                    # 检查每个查询关键词
                    for keyword in query_keywords:
                        keyword_lower = keyword.lower()
                        
                        # 精确匹配
                        if keyword_lower in doc_keywords_lower:
                            matched_keywords += 1
                        else:
                            # 基本同义词匹配
                            for key, syns in synonyms.items():
                                if keyword_lower == key.lower():
                                    for syn in syns:
                                        if syn.lower() in doc_keywords_lower:
                                            matched_keywords += 1
                                            break
                                    break
                                elif keyword_lower in [s.lower() for s in syns]:
                                    if key.lower() in doc_keywords_lower:
                                        matched_keywords += 1
                                        break
                except:
                    pass
        
        # 2. 如果元数据匹配失败，检查文档内容
        if matched_keywords == 0 and doc_str:
            doc_str_lower = doc_str.lower()
            
            for keyword in query_keywords:
                keyword_lower = keyword.lower()
                
                # 检查文档内容
                if keyword_lower in doc_str_lower:
                    matched_keywords += 1
                else:
                    # 同义词匹配
                    for key, syns in synonyms.items():
                        if keyword_lower == key.lower():
                            for syn in syns:
                                if syn.lower() in doc_str_lower:
                                    matched_keywords += 1
                                    break
                            break
                        elif keyword_lower in [s.lower() for s in syns]:
                            if key.lower() in doc_str_lower:
                                matched_keywords += 1
                                break
        
        if matched_keywords > 0:
            # 计算简单的匹配比例
            match_ratio = matched_keywords / len(query_keywords)
            return min(1.0, match_ratio)
        
        return 0.0
    
    def _extract_keywords(self, text: str) -> List[str]:
        """提取关键词（优化版：与元数据关键词提取方式一致）
        
        Args:
            text: 文本内容
            
        Returns:
            关键词列表
        """
        if not isinstance(text, str):
            return []
        return nlp_utils._extract_keywords(text)
    
    def _fuzzy_match_keyword(self, keyword: str, text: str) -> bool:
        """模糊关键词匹配（支持部分匹配和编辑距离）
        
        Args:
            keyword: 要匹配的关键词
            text: 文本内容
            
        Returns:
            是否匹配
        """
        if not isinstance(keyword, str) or not isinstance(text, str):
            return False
        
        keyword_lower = keyword.lower()
        text_lower = text.lower()
        
        # 精确匹配
        if keyword_lower in text_lower:
            return True
        
        # 部分匹配（至少3个字符）
        if len(keyword_lower) >= 3:
            for i in range(len(text_lower) - len(keyword_lower) + 1):
                substring = text_lower[i:i+len(keyword_lower)]
                # 使用简单的编辑距离判断
                if self._levenshtein_distance(keyword_lower, substring) <= 1:
                    return True
        
        return False
    
    def _levenshtein_distance(self, s1: str, s2: str) -> int:
        """计算编辑距离（Levenshtein Distance）
        
        Args:
            s1: 字符串1
            s2: 字符串2
            
        Returns:
            编辑距离
        """
        if len(s1) < len(s2):
            return self._levenshtein_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def _extract_keywords_for_metadata(self, text: str) -> List[str]:
        """为元数据提取关键词（用于优化检索性能）
        
        提取领域关键词并存储到元数据中，避免在检索时反复计算
        增强了英文术语匹配和中英文映射能力，提高关键词提取的准确性
        
        Args:
            text: 文本内容
            
        Returns:
            关键词列表
        """
        import re
        from core.utils.nlp_utils import nlp_utils
        
        # 处理非字符串类型的输入
        if not isinstance(text, str):
            if isinstance(text, dict) and 'content' in text:
                text = text['content']
            else:
                text = str(text)
        text_lower = text.lower()
        
        # 领域关键词集合 - 增加更多专业术语
        domain_keywords = {
            '数据库', '数据库系统', '数据库管理系统', 'dbms', '数据模型', '关系模型',
            '实体', '属性', '关系', '元组', '字段', '记录', '表', '模式', '实例',
            'sql', '结构化查询语言', 'dml', 'ddl', 'dcl', '查询', '插入', '更新', '删除',
            'create', 'select', 'insert', 'update', 'delete', 'where', 'join', 'on', 'from',
            'as', 'group', 'by', 'order', 'limit', 'offset', 'having', 'values', 'set',
            'alter', 'drop', 'truncate', 'rename', 'commit', 'rollback', 'savepoint', 'grant', 'revoke',
            'and', 'or', 'not', 'in', 'like', 'between', 'is', 'null', 'exists',
            'any', 'all', 'some', 'unique', 'distinct', 'case', 'when', 'then', 'else',
            'end', 'with', 'as', 'over', 'partition', 'by',
            'count', 'sum', 'avg', 'max', 'min', 'distinct', 'upper', 'lower', 'concat',
            'substring', 'length', 'trim', 'round', 'now', 'current_date', 'current_time', 'cast', 'convert',
            '完整性', '实体完整性', '参照完整性', '用户定义完整性', '约束', '主键', '外键',
            '唯一约束', '非空约束', '检查约束',
            '索引', 'b树索引', '哈希索引', '全文索引', '聚簇索引', '非聚簇索引', '索引优化',
            '查询优化', '性能优化', '执行计划', '成本估算',
            '范式', '第一范式', '第二范式', '第三范式', 'bc范式', '第四范式', '第五范式',
            '1nf', '2nf', '3nf', 'bcnf', '4nf', '5nf',
            '数据库设计', '概念设计', '逻辑设计', '物理设计', 'er图', '实体关系图',
            '事务', 'acid', '原子性', '一致性', '隔离性', '持久性', '并发控制', '锁',
            '死锁', '活锁', '串行化', '可重复读', '读提交', '读未提交', '快照隔离',
            '存储', '文件', '页', '块', '缓冲区', '缓存', '日志', '恢复', '备份',
            '复制', '镜像', 'raid', '数据压缩', '数据加密',
            '分布式数据库', '并行数据库', '数据仓库', '数据挖掘', 'olap', 'oltp',
            '大数据', 'nosql', 'mongodb', 'redis', 'cassandra', 'hbase', '数据湖',
            '视图', '存储过程', '触发器', '游标', '安全', '权限', '角色', '用户', '授权', '回收权限',
            '规范化', '函数依赖', '部分依赖', '传递依赖', '多值依赖', '数据冗余', '更新异常',
            '连接', '内连接', '外连接', '左连接', '右连接', '全连接', '交叉连接', '自连接',
            'inner join', 'left join', 'right join', 'full join', 'cross join', 'self join',
            'primary key', 'foreign key', 'candidate key', 'super key', 'composite key',
            '主键', '外键', '候选键', '超键', '复合键',
            'database', 'database system', 'database management system', 'data model', 'relational model',
            'entity', 'attribute', 'relationship', 'tuple', 'field', 'record', 'table', 'schema', 'instance',
            'structured query language', 'data manipulation language', 'data definition language', 'data control language',
            'query', 'insert', 'update', 'delete', 'create', 'alter', 'drop', 'truncate', 'rename',
            'commit', 'rollback', 'savepoint', 'grant', 'revoke', 'where', 'join', 'on', 'from',
            'as', 'group', 'by', 'order', 'limit', 'offset', 'having', 'values', 'set',
            'and', 'or', 'not', 'in', 'like', 'between', 'is', 'null', 'exists',
            'any', 'all', 'some', 'unique', 'distinct', 'case', 'when', 'then', 'else', 'end',
            'with', 'over', 'partition', 'count', 'sum', 'avg', 'max', 'min', 'upper', 'lower',
            'concat', 'substring', 'length', 'trim', 'round', 'now', 'current_date', 'current_time',
            'cast', 'convert', 'integrity', 'entity integrity', 'referential integrity', 'user-defined integrity',
            'constraint', 'primary key', 'foreign key', 'unique constraint', 'not null constraint', 'check constraint',
            'index', 'b-tree index', 'hash index', 'full-text index', 'clustered index', 'non-clustered index',
            'query optimization', 'performance optimization', 'execution plan', 'cost estimation',
            'normal form', 'first normal form', 'second normal form', 'third normal form', 'boyce-codd normal form',
            'fourth normal form', 'fifth normal form', 'database design', 'conceptual design', 'logical design',
            'physical design', 'er diagram', 'entity-relationship diagram', 'transaction', 'atomicity', 'consistency',
            'isolation', 'durability', 'concurrency control', 'lock', 'deadlock', 'livelock', 'serializable',
            'repeatable read', 'read committed', 'read uncommitted', 'snapshot isolation', 'storage', 'file',
            'page', 'block', 'buffer', 'cache', 'log', 'recovery', 'backup', 'replication', 'mirroring',
            'raid', 'data compression', 'data encryption', 'distributed database', 'parallel database',
            'data warehouse', 'data mining', 'online analytical processing', 'online transaction processing',
            'big data', 'nosql', 'mongodb', 'redis', 'cassandra', 'hbase', 'data lake', 'view',
            'stored procedure', 'trigger', 'cursor', 'security', 'permission', 'role', 'user', 'authorization',
            'revoke permission', 'normalization', 'functional dependency', 'partial dependency',
            'transitive dependency', 'multivalued dependency', 'data redundancy', 'update anomaly',
            'join', 'inner join', 'outer join', 'left join', 'right join', 'full join', 'cross join', 'self join',
            # 新增术语
            '数据字典', '数据目录', '元数据', '数据治理', '数据质量', '数据集成',
            '数据迁移', '数据同步', '数据备份', '数据恢复', '灾难恢复',
            '数据库管理员', 'dba', '数据库架构师', '数据模型师',
            '查询计划', '执行引擎', '存储引擎', '索引结构', '查询处理器',
            '事务管理器', '锁管理器', '日志管理器', '恢复管理器',
            '数据类型', '数据结构', '数据组织', '数据存储', '数据访问',
            '数据安全性', '数据完整性', '数据一致性', '数据可靠性', '数据可用性',
            'database administrator', 'database architect', 'data modeler', 'query plan', 'execution engine',
            'storage engine', 'index structure', 'query processor', 'transaction manager', 'lock manager',
            'log manager', 'recovery manager', 'data dictionary', 'data catalog', 'data governance',
            'data quality', 'data integration', 'data migration', 'data synchronization', 'data security'
        }
        
        # 提取关键词
        found_keywords = []
        
        # 1. 提取映射表中的术语（中英文双向映射）
        for cn_term, en_term in nlp_utils.cn_en_mapping.items():
            # 中文术语匹配
            if cn_term in text:
                found_keywords.append(cn_term)
            # 英文术语匹配
            if en_term in text:
                found_keywords.append(en_term)
        
        # 2. 提取领域关键词
        for kw in domain_keywords:
            if kw.lower() in text_lower:
                if kw not in found_keywords:
                    found_keywords.append(kw)
        
        # 3. 提取SQL关键字（只提取有意义的关键字）
        sql_keywords = {
            'SELECT', 'FROM', 'WHERE', 'JOIN', 'LEFT', 'RIGHT', 'INNER', 'OUTER',
            'GROUP', 'ORDER', 'HAVING', 'LIMIT', 'INSERT', 'UPDATE', 'DELETE', 
            'CREATE', 'ALTER', 'DROP', 'TRUNCATE', 'INDEX', 'VIEW', 'PROCEDURE', 
            'FUNCTION', 'TRIGGER', 'DATABASE', 'TABLE', 'COLUMN', 'CONSTRAINT', 
            'PRIMARY', 'FOREIGN', 'UNIQUE', 'CHECK'
        }
        for keyword in sql_keywords:
            if keyword in text:
                if keyword not in found_keywords:
                    found_keywords.append(keyword)
        
        # 4. 过滤非知识点词汇
        # 编程语言名称（非数据库领域知识点）
        programming_languages = {'python', 'java', 'php', 'go', 'c', 'c++', 'javascript', 'ruby', 'scala'}
        # 通用词汇（非知识点）
        general_words = {'维护', '工具', '性能', '优化', '开发', '人员', '架构师', '工程师', '学习', '能力', '技术', '问题', '原理', '设计', '实现', '方法', '过程', '系统', '功能', '基础', '高级', '核心', '重要', '关键', '概念', '理论', '实践', '应用', '案例', '例子', '示例', '练习', '作业', '考试', '课程', '教程', '文档', '资料', '手册', '指南', '介绍', '概述', '总结', '回顾', '展望', '发展', '趋势', '历史', '现状', '未来', '挑战', '机遇', '解决方案', '策略', '技巧', '经验', '建议', '注意', '提示', '警告', '错误', '异常', '故障', '问题', '修复', '调试', '测试', '验证', '确认', '检查', '分析', '研究', '探讨', '讨论', '思考', '理解', '掌握', '熟悉', '了解', '认识', '知道', '明白', '清楚', '掌握', '精通', '学会', '运用', '使用', '操作', '实践', '执行', '运行', '启动', '停止', '配置', '安装', '部署', '发布', '更新', '升级', '版本', '版本号', '发布日期', '作者', '来源', '参考', '引用', '链接', '网址', '邮箱', '电话', '地址', '时间', '日期', '年份', '月份', '天数', '小时', '分钟', '秒钟', '编号', '序号', '名称', '标题', '副标题', '摘要', '目录', '章节', '页码', '附录', '索引', '注释', '说明', '备注', '注意事项', '版权', '声明', '许可', '协议', '条款', '条件', '规则', '规范', '标准', '要求', '需求', '目标', '目的', '意义', '价值', '重要性', '必要性', '可行性', '可能性', '可行性', '适用性', '实用性', '有效性', '效率', '效果', '结果', '结论', '发现', '观察', '分析', '研究', '调查', '评估', '评价', '比较', '对比', '差异', '区别', '联系', '关系', '影响', '作用', '效果', '结果', '产出', '输出', '输入', '处理', '转换', '变换', '映射', '对应', '匹配', '筛选', '过滤', '排序', '分组', '聚合', '统计', '计算', '运算', '操作', '函数', '方法', '算法', '流程', '步骤', '阶段', '过程', '环节', '部分', '组件', '模块', '单元', '元素', '对象', '实例', '类型', '种类', '类别', '分类', '划分', '区分', '识别', '标识', '标记', '标签', '属性', '特征', '特点', '特性', '性质', '状态', '情况', '情形', '场景', '环境', '条件', '前提', '假设', '假设条件', '约束', '限制', '边界', '范围', '领域', '范围', '程度', '水平', '级别', '层次', '维度', '角度', '方面', '视角', '观点', '看法', '意见', '建议', '提议', '方案', '计划', '规划', '设计', '架构', '结构', '框架', '模式', '范式', '模型', '理论', '原理', '机制', '规律', '规则', '法则', '定理', '公式', '方程', '关系', '函数', '映射', '变换', '操作', '运算', '计算', '推导', '证明', '验证', '检验', '测试', '实验', '实践', '应用', '案例', '例子', '实例', '示范', '演示', '展示', '说明', '解释', '阐述', '论述', '分析', '探讨', '研究', '讨论', '交流', '分享', '传播', '推广', '普及', '教育', '培训', '教学', '学习', '培训', '训练', '练习', '实践', '操作', '技能', '能力', '知识', '学问', '智慧', '理解', '认识', '掌握', '精通', '熟练', '精通', '掌握', '学会', '了解', '熟悉', '认识', '知道', '了解', '明白', '清楚', '理解', '掌握', '精通', '熟练', '运用', '应用', '使用', '操作', '执行', '实施', '落实', '完成', '实现', '达成', '达到', '获得', '取得', '得到', '获取', '赢得', '争取', '追求', '目标', '目的', '意图', '动机', '原因', '理由', '依据', '根据', '证据', '证明', '支持', '反驳', '反对', '同意', '赞成', '认可', '承认', '接受', '拒绝', '否定', '质疑', '怀疑', '相信', '信任', '信心', '自信', '勇气', '决心', '毅力', '坚持', '努力', '奋斗', '拼搏', '挑战', '克服', '战胜', '成功', '胜利', '成就', '成绩', '成果', '贡献', '价值', '意义', '重要性', '必要性', '紧迫性', '重要性', '关键性', '核心', '重点', '难点', '热点', '焦点', '趋势', '潮流', '方向', '目标', '愿景', '使命', '责任', '义务', '职责', '任务', '工作', '职业', '事业', '发展', '进步', '成长', '提升', '提高', '增强', '加强', '巩固', '稳定', '维护', '保障', '保护', '安全', '可靠', '稳定', '高效', '便捷', '灵活', '智能', '自动化', '智能化', '数字化', '信息化', '网络化', '全球化', '国际化', '现代化', '创新', '创意', '创造', '发明', '发现', '探索', '开拓', '发展', '进步', '改进', '优化', '完善', '升级', '更新', '改造', '改革', '变革', '转型', '转变', '转换', '切换', '迁移', '移动', '转移', '传输', '传送', '通信', '交流', '沟通', '协作', '合作', '协同', '协调', '配合', '支持', '帮助', '协助', '服务', '提供', '供应', '满足', '需求', '要求', '期望', '希望', '愿望', '梦想', '目标', '理想', '追求', '奋斗', '努力', '拼搏', '坚持', '信念', '信仰', '价值观', '原则', '准则', '标准', '规范', '道德', '伦理', '法律', '法规', '政策', '制度', '体制', '机制', '流程', '程序', '步骤', '方法', '方式', '手段', '工具', '技术', '技能', '能力', '知识', '智慧', '信息', '数据', '资料', '文档', '报告', '论文', '文章', '书籍', '著作', '文献', '参考', '引用', '来源', '出处', '链接', '网址', '地址', '路径', '位置', '地点', '场所', '环境', '场景', '背景', '情况', '情形', '状态', '状况', '形势', '趋势', '走向', '发展', '变化', '演变', '进化', '改革', '创新', '突破', '进展', '成果', '成就', '贡献', '荣誉', '奖励', '表彰', '认可', '肯定', '赞扬', '表扬', '鼓励', '激励', '鞭策', '督促', '监督', '检查', '评估', '评价', '审核', '审批', '批准', '通过', '拒绝', '驳回', '否决', '同意', '赞成', '支持', '反对', '质疑', '争议', '讨论', '辩论', '协商', '谈判', '沟通', '交流', '对话', '会谈', '会议', '研讨会', '论坛', '讲座', '报告', '演讲', '发言', '陈述', '表达', '说明', '解释', '阐述', '论述', '分析', '研究', '探讨', '发现', '结论', '建议', '方案', '计划', '规划', '设计', '策略', '方法', '途径', '方式', '手段', '工具', '技术', '资源', '材料', '设备', '设施', '仪器', '装置', '系统', '软件', '硬件', '网络', '通信', '数据', '信息', '知识', '智慧', '能力', '技能', '经验', '教训', '启示', '借鉴', '参考', '指导', '引导', '带领', '领导', '管理', '组织', '协调', '指挥', '控制', '监督', '检查', '评估', '考核', '评价', '奖惩', '激励', '约束', '规范', '制度', '规则', '流程', '程序', '标准', '要求', '目标', '任务', '职责', '权限', '责任', '义务', '权利', '利益', '价值', '意义', '重要性', '必要性', '紧迫性', '关键性', '核心', '重点', '难点', '热点', '焦点', '趋势', '方向', '愿景', '使命', '战略', '战术', '计划', '执行', '实施', '落实', '完成', '达成', '实现', '获得', '取得', '得到', '赢得', '争取', '追求', '奋斗', '努力', '拼搏', '坚持', '信念', '信心', '勇气', '决心', '毅力', '意志', '精神', '态度', '观念', '思维', '思想', '意识', '认知', '理解', '认识', '知识', '学问', '智慧', '能力', '技能', '技术', '方法', '经验', '教训', '启示', '借鉴', '参考'}
        
        # 过滤非知识点词汇
        filtered_keywords = []
        for kw in found_keywords:
            kw_lower = kw.lower()
            # 过滤编程语言名称
            if kw_lower in programming_languages:
                continue
            # 过滤通用词汇
            if kw_lower in general_words:
                continue
            # 过滤单字符或双字符的无意义词汇
            if len(kw) <= 2 and not kw.isupper():
                continue
            filtered_keywords.append(kw)
        
        # 5. 去重并排序
        unique_keywords = []
        seen = set()
        for keyword in filtered_keywords:
            if keyword not in seen:
                seen.add(keyword)
                unique_keywords.append(keyword)
        
        # 6. 按重要性排序
        def keyword_importance(keyword):
            # 领域专业术语优先级最高
            if keyword in domain_keywords:
                return 5
            # SQL关键字
            elif keyword.isupper() and len(keyword) > 2:
                return 4
            # 英文专业术语（长度>=3）
            elif keyword.isalpha() and keyword.islower() and len(keyword) >= 3:
                return 3
            # 映射表中的术语
            elif keyword in nlp_utils.cn_en_mapping or keyword in nlp_utils.cn_en_mapping.values():
                return 2
            # 其他关键词
            else:
                return 1
        
        unique_keywords.sort(key=lambda x: (keyword_importance(x), len(x)), reverse=True)
        
        # 返回前10个关键词，只保留知识点相关的关键词
        return unique_keywords[:10]
    
    def _evaluate_document_quality(self, doc, metadata: Dict) -> float:
        """评估文档质量
        
        算法原理：
        1. 文档长度评估：适中长度(100-1000字符)得分最高
        2. 文档结构评估：有标点符号表示结构较好
        3. 元数据完整性：包含chapter和page的文档质量更高
        4. 内容质量：包含定义、概念、原理等关键词的文档更有价值
        
        评分标准：
        - 长度评估：0.1-0.3分
        - 结构评估：0.2分
        - 元数据完整性：0.2分
        - 内容质量：0.3分
        
        Args:
            doc: 文档内容（字符串或字典）
            metadata: 文档元数据
            
        Returns:
            文档质量分数（0-1）
        """
        doc_str = doc
        if isinstance(doc, dict):
            doc_str = doc.get('content', '')
            if metadata is None:
                metadata = doc.get('metadata', {})
        elif not isinstance(doc, str):
            return 0.0
        
        score = 0.0
        
        # 文档长度评估
        doc_length = len(doc_str)
        if 100 <= doc_length <= 1000:
            score += 0.3  # 适中长度的文档质量较高
        elif doc_length > 1000:
            score += 0.2  # 较长文档
        elif doc_length > 50:
            score += 0.1  # 较短文档
        
        # 文档结构评估
        if any(pattern in doc_str for pattern in ['\n', '。', '；', '，']):
            score += 0.2  # 有标点符号，结构较好
        
        # 元数据完整性评估
        if metadata and all(key in metadata for key in ['chapter', 'page']):
            score += 0.2  # 元数据完整
        
        # 内容质量评估
        if any(keyword in doc_str.lower() for keyword in ['定义', '概念', '原理', '方法', '步骤', '例子']):
            score += 0.3  # 包含有价值的内容
        
        return min(1.0, score)
    
    def _calculate_content_relevance(self, content: str, query: str) -> float:
        """计算内容相关性分数（优化版：只使用关键词匹配，避免重复生成向量）
        
        基于关键词匹配计算内容与查询的相关性
        注意：语义相似度已经在FAISS搜索中计算过了，这里不再重复计算
        
        Args:
            content: 文档内容（字符串或字典）
            query: 查询文本
            
        Returns:
            float: 内容相关性分数（0-1）
        """
        content_str = content
        if isinstance(content, dict):
            content_str = content.get('content', '')
        elif not isinstance(content, str):
            return 0.0
        
        if not isinstance(query, str):
            return 0.0
        
        # 只使用关键词匹配，避免重复生成向量
        content_keywords = self._extract_keywords(content_str)
        query_keywords = self._extract_keywords(query)
        
        keyword_relevance = 0.0
        if query_keywords:
            matched_keywords = set(content_keywords) & set(query_keywords)
            keyword_relevance = len(matched_keywords) / len(query_keywords)
        
        # 使用sigmoid函数归一化
        import math
        normalized_relevance = 1 / (1 + math.exp(-10 * (keyword_relevance - 0.5)))
        
        return min(1.0, max(0.0, normalized_relevance))
    
    def _classify_query_type(self, query: str) -> str:
        """分类查询类型 - 改进版：增强查询理解，提高权重调整的准确性
        
        算法原理：
        1. 概念类问题：询问定义、概念、含义等
           关键词：什么是、是什么、定义、概念、含义、解释等
        2. 对比类问题：比较两个或多个概念的差异
           关键词：区别、不同、对比、比较、差异、vs等
        3. 应用类问题：询问如何使用或应用场景
           关键词：如何使用、怎么用、应用场景、使用场景等
        4. 示例类问题：请求举例说明
           关键词：举例、例子、比如、例如、示范等
        5. 解释类问题：询问原因、原理、机制
           关键词：为什么、如何、怎样、原因、原理、机制等
        6. 其他类型：无法明确分类的问题
        
        分类优先级：concept > comparison > application > example > explanation > other
        
        Args:
            query: 查询文本
            
        Returns:
            查询类型：concept, comparison, explanation, application, example, other
        """
        return nlp_utils._classify_query_type(query)
    
    def _is_irrelevant_content(self, doc, query: str) -> bool:
        """判断是否为无关内容
        
        Args:
            doc: 文档内容（字符串或字典）
            query: 查询文本
            
        Returns:
            是否为无关内容
        """
        doc_str = doc
        if isinstance(doc, dict):
            doc_str = doc.get('content', '')
        elif not isinstance(doc, str):
            return True
        
        if not isinstance(query, str):
            return True
        
        doc_lower = doc_str.lower()
        query_lower = query.lower()
        
        # 1. 无关关键词检查
        irrelevant_keywords = ['考试', '重点', '复习', '作业', '答案', '成绩', '分数', '考试内容', '考试范围', 'quiz', 'exam', 'test', 'homework']
        contains_irrelevant = any(keyword in doc_lower for keyword in irrelevant_keywords)
        query_about_irrelevant = any(keyword in query_lower for keyword in irrelevant_keywords)
        
        if contains_irrelevant and not query_about_irrelevant:
            return True
        
        # 2. 内容相关性检查（使用新的内容相关性评估方法）
        content_relevance = self._calculate_content_relevance(doc_str, query)
        if content_relevance < 0.2:
            # 但如果文档很短，可能是摘要，保留
            if len(doc_str) < 100:
                return False
            return True
        
        return False
    
    def compute_semantic_similarity(self, text1: str, text2: str) -> float:
        """计算两个文本之间的语义相似度
        
        Args:
            text1: 文本1
            text2: 文本2
            
        Returns:
            语义相似度分数 (0-1)
        """
        try:
            embeddings = self.embedding_function([text1, text2])
            if len(embeddings) >= 2:
                return self._cosine_similarity(embeddings[0], embeddings[1])
        except Exception as e:
            logger.error(f"计算语义相似度失败: {e}")
        
        return 0.0
    
    def compute_knowledge_point_coverage(self, 
                                     knowledge_point: Dict[str, Any],
                                     documents: List[Dict[str, Any]]) -> Dict[str, float]:
        """计算知识点在检索结果中的覆盖度
        
        Args:
            knowledge_point: 知识点信息，包含 name, content, category 等
            documents: 检索到的文档列表
            
        Returns:
            覆盖度分数字典
        """
        if not documents:
            return {
                'overall_coverage': 0.0,
                'concept_coverage': 0.0,
                'definition_coverage': 0.0,
                'example_coverage': 0.0,
                'application_coverage': 0.0
            }
        
        kp_content = knowledge_point.get('content', '')
        kp_name = knowledge_point.get('name', '')
        kp_category = knowledge_point.get('category', '')
        
        # 提取知识点关键词
        kp_keywords = self._extract_keywords(kp_content + ' ' + kp_name)
        
        # 计算概念覆盖度
        concept_coverage = 0.0
        if kp_name:
            concept_matches = 0
            for doc in documents:
                doc_content = doc.get('content', '')
                if kp_name.lower() in doc_content.lower():
                    concept_matches += 1
            concept_coverage = concept_matches / len(documents)
        
        # 计算定义覆盖度
        definition_coverage = 0.0
        definition_keywords = ['定义', 'definition', '是', 'is', 'means', '指']
        has_definition = False
        for doc in documents:
            doc_content = doc.get('content', '').lower()
            if any(kw in doc_content for kw in definition_keywords):
                has_definition = True
                break
        definition_coverage = 1.0 if has_definition else 0.0
        
        # 计算示例覆盖度
        example_coverage = 0.0
        example_keywords = ['例如', 'example', '比如', 'for example', '举例', 'instance']
        has_example = False
        for doc in documents:
            doc_content = doc.get('content', '').lower()
            if any(kw in doc_content for kw in example_keywords):
                has_example = True
                break
        example_coverage = 1.0 if has_example else 0.0
        
        # 计算应用覆盖度
        application_coverage = 0.0
        application_keywords = ['应用', 'application', '使用', 'use', '如何', 'how to', '场景', 'scenario']
        has_application = False
        for doc in documents:
            doc_content = doc.get('content', '').lower()
            if any(kw in doc_content for kw in application_keywords):
                has_application = True
                break
        application_coverage = 1.0 if has_application else 0.0
        
        # 计算关键词覆盖度
        keyword_coverage = 0.0
        if kp_keywords:
            covered_keywords = set()
            for doc in documents:
                doc_content = doc.get('content', '').lower()
                for keyword in kp_keywords:
                    if keyword.lower() in doc_content:
                        covered_keywords.add(keyword.lower())
            keyword_coverage = len(covered_keywords) / len(kp_keywords)
        
        # 综合覆盖度
        overall_coverage = (
            0.3 * concept_coverage +
            0.3 * definition_coverage +
            0.2 * example_coverage +
            0.1 * application_coverage +
            0.1 * keyword_coverage
        )
        
        return {
            'overall_coverage': overall_coverage,
            'concept_coverage': concept_coverage,
            'definition_coverage': definition_coverage,
            'example_coverage': example_coverage,
            'application_coverage': application_coverage,
            'keyword_coverage': keyword_coverage
        }
    

    
    def rerank_with_lightweight(self,
                                query: str,
                                documents: List[Dict[str, Any]],
                                top_k: int = None) -> List[Dict[str, Any]]:
        """使用轻量级重排序器对检索结果进行重排序
        
        优化策略：
        1. 使用本地轻量级重排序器，不依赖外部模型
        2. 基于关键词匹配、文本相似度、元数据相关性和多样性进行重排序
        3. 支持批量处理，提高效率
        4. 限制处理的文档数量，减少计算开销
        
        Args:
            query: 查询文本
            documents: 检索到的文档列表
            top_k: 返回的文档数量
            
        Returns:
            重排序后的文档列表
        """
        if not documents:
            return []
        
        try:
            # 优化：增加处理的文档数量，给重排序器更多候选文档
            # 这样可以避免在排序阶段就把潜在相关的文档过滤掉
            max_docs = min(len(documents), 15)  # 最多处理15个文档
            if len(documents) > max_docs:
                # 使用相似度作为主要排序依据，保留更多候选文档
                documents = sorted(
                    documents,
                    key=lambda x: x.get('similarity', x.get('combined_score', 0)),
                    reverse=True
                )[:max_docs]
            
            # 使用轻量级重排序器进行重排序
            reranked_docs = self.lightweight_reranker.rerank(
                query=query,
                results=documents,
                top_k=top_k or len(documents)
            )
            
            # 标记已重排序
            for doc in reranked_docs:
                doc['reranked'] = True
            
            return reranked_docs
            
        except Exception as e:
            logger.warning(f"轻量级重排序失败: {e}")
            return documents
    
    def _extract_translated_keywords(self, query: str) -> List[str]:
        """提取查询中的关键词并生成英文翻译版本
        
        Args:
            query: 查询文本
            
        Returns:
            翻译后的英文关键词列表
        """
        translations = {
            # 数据库范式相关
            '第三范式': '3NF',
            '三范式': '3NF',
            '第二范式': '2NF',
            '二范式': '2NF',
            '第一范式': '1NF',
            '一范式': '1NF',
            'BCNF': 'BCNF',
            '第四范式': '4NF',
            '四范式': '4NF',
            '第五范式': '5NF',
            '五范式': '5NF',
            '范式': 'normal form',
            '规范化': 'normalization',
            # SQL相关
            '查询': 'query',
            '索引': 'index',
            '事务': 'transaction',
            '锁': 'lock',
            '视图': 'view',
            '触发器': 'trigger',
            '存储过程': 'stored procedure',
            '函数': 'function',
            '表': 'table',
            '关系': 'relation',
            '属性': 'attribute',
            '主键': 'primary key',
            '外键': 'foreign key',
            '约束': 'constraint',
            # 数据库类型
            '关系数据库': 'relational database',
            'NoSQL': 'NoSQL',
            'MySQL': 'MySQL',
            'SQLite': 'SQLite',
            'PostgreSQL': 'PostgreSQL',
            'Oracle': 'Oracle',
            # 操作相关
            '插入': 'insert',
            '删除': 'delete',
            '更新': 'update',
            '选择': 'select',
            '连接': 'join',
            '联合': 'union',
        }
        
        keywords = []
        for chinese, english in translations.items():
            if chinese in query:
                keywords.append(english)
        
        return keywords

    def advanced_search_with_reranking(self,
                                      query: str,
                                      top_k: int = 5,
                                      similarity_threshold: float = 0.02,  # 降低到0.02以匹配实际数据分布
                                      use_reranking: bool = True,
                                      knowledge_point: Dict[str, Any] = None) -> Dict[str, Any]:
        """高级检索：包含语义相似度、知识点覆盖度评估和重排序
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            similarity_threshold: 相似度阈值
            use_reranking: 是否使用轻量级重排序
            knowledge_point: 知识点信息（用于覆盖度评估）
            
        Returns:
            检索结果字典
        """
        # 优化1: 限制初始检索结果数量，减少计算开销
        initial_top_k = min(top_k * 3, 15)  # 最多检索15个结果
        
        # 第一步：多查询融合检索
        # 提取中文关键词的英文翻译，同时进行中文和英文查询
        translated_keywords = self._extract_translated_keywords(query)
        
        # 使用原始查询进行检索
        initial_results = self.similarity_search(
            query=query,
            top_k=initial_top_k,
            similarity_threshold=similarity_threshold
        )
        
        # 如果有翻译后的关键词，使用英文关键词进行补充检索
        if translated_keywords:
            for keyword in translated_keywords:
                keyword_results = self.similarity_search(
                    query=keyword,
                    top_k=initial_top_k,
                    similarity_threshold=similarity_threshold
                )
                # 合并结果（去重）
                existing_ids = {r['id'] for r in initial_results}
                for result in keyword_results:
                    if result['id'] not in existing_ids:
                        initial_results.append(result)
                        existing_ids.add(result['id'])
        
        # 对合并后的结果按综合分数排序
        initial_results.sort(key=lambda x: x.get('combined_score', 0), reverse=True)
        # 限制数量
        initial_results = initial_results[:min(len(initial_results), 20)]
        
        # 优化2: 跳过语义相似度计算，直接使用similarity_search的结果
        # for result in initial_results:
        #     result['semantic_similarity'] = self.compute_semantic_similarity(
        #         query,
        #         result.get('content', '')
        #     )
        
        # 第三步：知识点覆盖度评估（如果提供了知识点）
        coverage_scores = None
        if knowledge_point:
            coverage_scores = self.compute_knowledge_point_coverage(
                knowledge_point,
                initial_results
            )
        
        # 第四步：轻量级重排序
        if use_reranking and initial_results:
            # 优化3: 限制重排序的文档数量
            rerank_top_k = min(len(initial_results), 10)  # 最多重排序10个文档
            reranked_results = self.rerank_with_lightweight(
                query,
                initial_results[:rerank_top_k],  # 只对前10个结果进行重排序
                top_k
            )
            # 将rerank_score赋值给final_score，确保后续代码使用正确的分数
            for result in reranked_results:
                if 'rerank_score' in result:
                    result['final_score'] = result['rerank_score']
                else:
                    # 如果没有rerank_score，使用综合分数作为fallback
                    result['final_score'] = (
                        0.7 * result.get('combined_score', 0) +
                        0.3 * result.get('similarity', 0)
                    )
        else:
            # 如果不使用重排序，根据综合分数排序
            for result in initial_results:
                result['final_score'] = (
                    0.7 * result.get('combined_score', 0) +
                    0.3 * result.get('similarity', 0)
                )
            
            reranked_results = sorted(
                initial_results,
                key=lambda x: x.get('final_score', 0),
                reverse=True
            )[:top_k]
        
        # 第五步：提取sources信息并转换numpy类型
        sources = []
        for result in reranked_results:
            metadata = result.get('metadata', {})
            score = result.get('rerank_score', result.get('final_score', 0))
            # 转换numpy类型为Python原生类型
            if hasattr(score, 'item'):
                score = score.item()
            elif isinstance(score, np.floating):
                score = float(score)
            
            source = {
                'source': metadata.get('source', 'N/A'),
                'courseware': metadata.get('source', 'N/A'),
                'page': metadata.get('page', 'N/A'),
                'chapter': metadata.get('chapter', 'N/A'),
                'keywords': metadata.get('keywords', []),
                'score': score
            }
            sources.append(source)
        
        # 转换结果中的numpy类型
        def convert_numpy_types(obj):
            if isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif hasattr(obj, 'item'):
                return obj.item()
            elif isinstance(obj, dict):
                return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj
        
        # 转换结果中的numpy类型
        reranked_results = convert_numpy_types(reranked_results)
        coverage_scores = convert_numpy_types(coverage_scores)
        
        return {
            'query': query,
            'results': reranked_results,
            'sources': sources,
            'coverage_scores': coverage_scores,
            'initial_count': len(initial_results),
            'reranked': use_reranking,
            'semantic_similarity_enabled': True
        }
