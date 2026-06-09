import os
import chromadb
from typing import List, Dict, Optional, Any
from .vector_store import VectorStore
from config.config import settings


class ChromaVectorStore(VectorStore):
    """基于ChromaDB的向量存储实现"""
    
    def __init__(self, db_path: str = None, collection_name: str = None, embedding_model: str = 'BAAI/bge-large-zh'):
        self.db_path = db_path or settings.VECTOR_DB_PATH
        self.collection_name = collection_name or settings.VECTOR_COLLECTION_NAME
        self.embedding_model = embedding_model
        
        # 支持内存存储
        if self.db_path == ":memory":
            self.client = chromadb.Client()
        else:
            self.client = chromadb.PersistentClient(path=self.db_path)
        
        # 使用指定的嵌入模型创建/获取集合
        self._setup_collection()
    
    def _setup_collection(self):
        """设置集合，配置自定义嵌入模型"""
        try:
            # 尝试获取现有集合
            self.collection = self.client.get_collection(name=self.collection_name)
            print(f"[DEBUG] 获取已存在的集合: {self.collection_name}")
        except ValueError:
            # 如果集合不存在，创建新集合并设置嵌入模型
            print(f"[DEBUG] 创建新集合: {self.collection_name}，使用模型: {self.embedding_model}")
            self.collection = self.client.create_collection(
                name=self.collection_name,
                embedding_function=self._get_embedding_function(),
                # 禁用HNSW索引，使用brute-force搜索避免索引加载问题
                metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            # 处理其他异常，包括NotFoundError
            if "does not exist" in str(e).lower():
                print(f"[DEBUG] 集合 {self.collection_name} 不存在，创建新集合，使用模型: {self.embedding_model}")
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    embedding_function=self._get_embedding_function(),
                    # 禁用HNSW索引，使用brute-force搜索避免索引加载问题
                    metadata={"hnsw:space": "cosine"}
                )
            else:
                # 其他错误，尝试列出可用集合
                try:
                    collections = self.client.list_collections()
                    print(f"[DEBUG] 可用集合列表: {[col.name for col in collections]}")
                    if collections:
                        # 如果有其他集合，使用第一个
                        self.collection = collections[0]
                        print(f"[DEBUG] 使用已存在的集合: {self.collection.name}")
                    else:
                        # 创建新集合
                        print(f"[DEBUG] 创建新集合: {self.collection_name}，使用模型: {self.embedding_model}")
                        self.collection = self.client.create_collection(
                            name=self.collection_name,
                            embedding_function=self._get_embedding_function(),
                            # 禁用HNSW索引，使用brute-force搜索避免索引加载问题
                            metadata={"hnsw:space": "cosine"}
                        )
                except Exception as list_e:
                    print(f"[ERROR] 获取集合列表失败: {list_e}")
                    raise
    
    def _get_embedding_function(self):
        """获取自定义嵌入函数，优先使用本地缓存"""
        try:
            from chromadb.utils import embedding_functions
            
            # 获取本地模型缓存路径
            cache_dir = self._get_model_cache_dir()
            
            # 使用SentenceTransformerEmbeddingFunction，指定缓存目录
            return embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=self.embedding_model,
                cache_folder=cache_dir
            )
        except Exception as e:
            print(f"[WARNING] 无法加载自定义嵌入模型 {self.embedding_model}: {e}")
            print("[WARNING] 将使用ChromaDB默认嵌入模型")
            return None
    
    def _get_model_cache_dir(self):
        """获取本地模型缓存目录"""
        # 优先使用环境变量
        env_cache = os.environ.get("SENTENCE_TRANSFORMERS_HOME")
        if env_cache and os.path.exists(env_cache):
            print(f"[DEBUG] 使用环境变量指定的模型缓存目录: {env_cache}")
            return env_cache
        
        # 尝试上级目录的model_cache
        parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(self.db_path)))
        model_cache_path = os.path.join(parent_dir, "model_cache")
        if os.path.exists(model_cache_path):
            print(f"[DEBUG] 使用上级目录的模型缓存: {model_cache_path}")
            return model_cache_path
        
        # 尝试项目根目录的model_cache
        project_root = os.path.dirname(os.path.dirname(self.db_path))
        project_cache = os.path.join(project_root, "model_cache")
        if os.path.exists(project_cache):
            print(f"[DEBUG] 使用项目根目录的模型缓存: {project_cache}")
            return project_cache
        
        return None
    
    def add_document(self, document: str, metadata: Optional[Dict[str, Any]] = None, doc_id: Optional[str] = None) -> str:
        """添加文档到向量存储"""
        if doc_id is None:
            doc_id = f"doc_{len(self.collection.get()['ids'])}"
        
        self.collection.add(
            documents=[document],
            metadatas=[metadata or {}],
            ids=[doc_id]
        )
        return doc_id
    
    def add_documents(self, documents: List[str], metadatas: Optional[List[Dict[str, Any]]] = None, ids: Optional[List[str]] = None) -> List[str]:
        """批量添加文档到向量存储"""
        if ids is None:
            current_count = len(self.collection.get()['ids'])
            ids = [f"doc_{current_count + i}" for i in range(len(documents))]
        
        if metadatas is None:
            metadatas = [{} for _ in documents]
        
        # 处理空的列表类型metadata字段（ChromaDB不允许空列表）
        cleaned_metadatas = []
        for metadata in metadatas:
            cleaned = {}
            for key, value in (metadata or {}).items():
                # 如果是列表且为空，跳过该字段
                if isinstance(value, list) and len(value) == 0:
                    continue
                # 如果是列表但包含空字符串，过滤掉
                if isinstance(value, list):
                    value = [v for v in value if v and str(v).strip()]
                    if len(value) == 0:
                        continue
                cleaned[key] = value
            cleaned_metadatas.append(cleaned)
        
        self.collection.add(
            documents=documents,
            metadatas=cleaned_metadatas,
            ids=ids
        )
        return ids
    
    def search(self, query: str, top_k: int = 5, similarity_threshold: Optional[float] = None) -> List[Dict[str, Any]]:
        """搜索相关文档"""
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            include=['documents', 'metadatas', 'distances']
        )
        
        search_results = []
        for i in range(len(results['ids'][0])):
            doc_id = results['ids'][0][i]
            document = results['documents'][0][i]
            metadata = results['metadatas'][0][i]
            distance = results['distances'][0][i]
            
            # 计算相似度分数（0-1）
            similarity = 1.0 / (1.0 + distance)
            
            if similarity_threshold is None or similarity >= similarity_threshold:
                search_results.append({
                    'id': doc_id,
                    'content': document,
                    'metadata': metadata,
                    'distance': distance,
                    'similarity': similarity
                })
        
        return search_results
    
    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """根据ID获取文档"""
        results = self.collection.get(ids=[doc_id], include=['documents', 'metadatas'])
        if results['ids']:
            return {
                'id': doc_id,
                'content': results['documents'][0],
                'metadata': results['metadatas'][0]
            }
        return None
    
    def delete_document(self, doc_id: str) -> bool:
        """删除文档"""
        try:
            self.collection.delete(ids=[doc_id])
            return True
        except Exception:
            return False
    
    def update_metadata(self, doc_id: str, metadata: Dict[str, Any]) -> bool:
        """更新文档元数据
        
        Args:
            doc_id: 文档ID
            metadata: 要更新的元数据
            
        Returns:
            是否更新成功
        """
        try:
            self.collection.update(
                ids=[doc_id],
                metadatas=[metadata]
            )
            return True
        except Exception:
            return False
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """获取集合统计信息"""
        collection_info = self.collection.get()
        return {
            'document_count': len(collection_info['ids']),
            'collection_name': self.collection_name,
            'db_path': self.db_path
        }
    
    def get_all_documents(self) -> List[Dict[str, Any]]:
        """获取所有文档
        
        Returns:
            文档列表
        """
        results = self.collection.get(include=['documents', 'metadatas'])
        documents = []
        for i, doc_id in enumerate(results['ids']):
            documents.append({
                'id': doc_id,
                'content': results['documents'][i],
                'metadata': results['metadatas'][i]
            })
        return documents
