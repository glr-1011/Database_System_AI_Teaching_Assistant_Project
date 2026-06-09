from typing import List, Dict, Optional, Any
import os
import numpy as np
from .memory_vector_store import MemoryVectorStore, SemanticEmbeddingFunction
from infrastructure.database.vector.vector_store import VectorStore as VectorStoreBase


class VectorStore(VectorStoreBase):
    """向量存储类（基于MemoryVectorStore的适配器）
    
    负责管理向量数据库，提供：
    - 向量存储和检索
    - 批量插入和更新
    - 相似度搜索
    
    继承自VectorStoreBase抽象基类，确保接口一致性
    """
    
    # 统一使用BAAI/bge-large-zh模型，与数据库保持一致
    DEFAULT_EMBEDDING_MODEL = "BAAI/bge-large-zh"
    
    def __init__(self, db_path: str = "./chroma_db", 
                 collection_name: str = "database_course",
                 embedding_model: str = None,
                 use_default_embedding: bool = False):
        # 如果未指定模型，使用默认模型
        if embedding_model is None:
            embedding_model = self.DEFAULT_EMBEDDING_MODEL
        self.db_path = db_path
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        
        os.makedirs(db_path, exist_ok=True)
        
        self.memory_store = MemoryVectorStore(
            db_path=db_path,
            collection_name=collection_name,
            embedding_model=embedding_model
        )
        
        # 尝试多个可能的模型缓存路径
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
        
        self.embedding_function = SemanticEmbeddingFunction(
            model_name=embedding_model if not use_default_embedding else None,
            cache_dir=cache_dir
        )
    
    def add_documents(self, documents: List[str], 
                     metadatas: Optional[List[Dict]] = None,
                     ids: Optional[List[str]] = None) -> bool:
        """添加文档到向量存储
        
        Args:
            documents: 文档内容列表
            metadatas: 元数据列表
            ids: 文档ID列表
        
        Returns:
            是否成功
        """
        try:
            if metadatas is None:
                metadatas = [{} for _ in documents]
            
            if ids is None:
                ids = [f"doc_{i}" for i in range(len(documents))]
            
            if len(documents) != len(metadatas) or len(documents) != len(ids):
                raise ValueError("documents、metadatas和ids的长度必须一致")
            
            # 添加到MemoryVectorStore
            result = self.memory_store.add_documents(documents, metadatas, ids)
            return result
        except Exception as e:
            print(f"添加文档时出错: {e}")
            return False
    
    def add_documents_with_embeddings(self, documents: List[str],
                                      embeddings: List[List[float]],
                                      metadatas: Optional[List[Dict]] = None,
                                      ids: Optional[List[str]] = None) -> bool:
        """使用预生成的嵌入向量添加文档
        
        Args:
            documents: 文档内容列表
            embeddings: 嵌入向量列表
            metadatas: 元数据列表
            ids: 文档ID列表
        
        Returns:
            是否成功
        """
        try:
            if metadatas is None:
                metadatas = [{} for _ in documents]
            
            if ids is None:
                ids = [f"doc_{i}" for i in range(len(documents))]
            
            if len(documents) != len(embeddings) or len(documents) != len(metadatas):
                raise ValueError("documents、embeddings、metadatas和ids的长度必须一致")
            
            self.memory_store.add_documents(documents, metadatas, ids, embeddings)
            return True
        except Exception as e:
            print(f"添加文档时出错: {e}")
            return False
    
    def similarity_search(self, query: str, 
                         top_k: int = 5,
                         where: Optional[Dict] = None,
                         where_document: Optional[Dict] = None,
                         similarity_threshold: Optional[float] = None) -> List[Dict]:
        """相似度搜索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            where: 元数据过滤条件
            where_document: 文档内容过滤条件
            similarity_threshold: 相似度阈值（0-1），低于此值的结果将被过滤
        
        Returns:
            搜索结果列表
        """
        try:
            # 使用MemoryVectorStore进行搜索
            results = self.memory_store.similarity_search(
                query=query,
                top_k=top_k,
                where=where,
                similarity_threshold=similarity_threshold
            )
            
            return results
        except Exception as e:
            print(f"搜索时出错: {e}")
            return []
    
    def similarity_search_with_scores(self, query: str,
                                      top_k: int = 5) -> List[Dict]:
        """带分数的相似度搜索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
        
        Returns:
            搜索结果列表，包含相似度分数
        """
        return self.similarity_search(query, top_k)
    
    def get_document_by_id(self, doc_id: str) -> Optional[Dict]:
        """根据ID获取文档
        
        Args:
            doc_id: 文档ID
        
        Returns:
            文档内容
        """
        try:
            doc = self.memory_store.get_document_by_id(doc_id)
            return doc
        except Exception as e:
            print(f"获取文档时出错: {e}")
            return None
    
    def update_document(self, doc_id: str, 
                       document: Optional[str] = None,
                       metadata: Optional[Dict] = None) -> bool:
        """更新文档
        
        Args:
            doc_id: 文档ID
            document: 新文档内容
            metadata: 新元数据
        
        Returns:
            是否成功
        """
        try:
            if document is None and metadata is None:
                return False
            
            # 获取现有文档
            existing_doc = self.memory_store.get_document_by_id(doc_id)
            if existing_doc is None:
                print(f"文档 {doc_id} 不存在")
                return False
            
            # 更新内容
            if document is not None:
                existing_doc['content'] = document
                # 重新生成嵌入
                existing_doc['embedding'] = self.embedding_function([document])[0]
            
            # 更新元数据
            if metadata is not None:
                existing_doc['metadata'].update(metadata)
            
            # 保存更新
            self.memory_store.update_document(doc_id, existing_doc)
            return True
        except Exception as e:
            print(f"更新文档时出错: {e}")
            return False
    
    def delete_document(self, doc_id: str) -> bool:
        """删除文档
        
        Args:
            doc_id: 文档ID
        
        Returns:
            是否成功
        """
        try:
            # 查找文档索引
            if doc_id in self.memory_store.ids:
                index = self.memory_store.ids.index(doc_id)
                # 删除文档
                self.memory_store.documents.pop(index)
                self.memory_store.metadatas.pop(index)
                self.memory_store.ids.pop(index)
                self.memory_store.embeddings.pop(index)
                # 保存更改
                self.memory_store._save()
                # 重建FAISS索引
                if hasattr(self.memory_store, '_rebuild_faiss_index'):
                    self.memory_store._rebuild_faiss_index()
                return True
            return False
        except Exception as e:
            print(f"删除文档时出错: {e}")
            return False
    
    def delete_documents_by_metadata(self, where: Dict) -> int:
        """根据元数据条件删除文档
        
        Args:
            where: 元数据过滤条件
        
        Returns:
            删除的文档数量
        """
        try:
            # 获取所有文档
            all_docs = self.memory_store.get_all_documents()
            
            # 筛选符合条件的文档
            doc_ids_to_delete = []
            for doc_id, doc in all_docs.items():
                match = True
                for key, value in where.items():
                    if doc['metadata'].get(key) != value:
                        match = False
                        break
                if match:
                    doc_ids_to_delete.append(doc_id)
            
            # 删除文档
            for doc_id in doc_ids_to_delete:
                self.memory_store.delete_document(doc_id)
            
            return len(doc_ids_to_delete)
        except Exception as e:
            print(f"删除文档时出错: {e}")
            return 0
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """获取集合统计信息
        
        Returns:
            统计信息字典
        """
        try:
            stats = self.memory_store.get_collection_stats()
            return stats
        except Exception as e:
            print(f"获取统计信息时出错: {e}")
            return {}
    
    def get_all_documents(self, limit: int = None) -> List[Dict]:
        """获取所有文档
        
        Args:
            limit: 限制数量，None表示不限制
            
        Returns:
            文档列表
        """
        try:
            documents = []
            for i, (doc, metadata, doc_id) in enumerate(zip(
                self.memory_store.documents,
                self.memory_store.metadatas,
                self.memory_store.ids
            )):
                if limit is not None and i >= limit:
                    break
                documents.append({
                    'id': doc_id,
                    'content': doc,
                    'metadata': metadata
                })
            return documents
        except Exception as e:
            print(f"获取所有文档时出错: {e}")
            return []
    
    def clear_collection(self) -> bool:
        """清空集合
        
        Returns:
            是否成功
        """
        try:
            result = self.memory_store.clear_collection()
            return result
        except Exception as e:
            print(f"清空集合时出错: {e}")
            return False
    
    def batch_search(self, queries: List[str], 
                    top_k: int = 5) -> List[List[Dict]]:
        """批量搜索
        
        Args:
            queries: 查询文本列表
            top_k: 每个查询返回结果数量
        
        Returns:
            搜索结果列表的列表
        """
        try:
            results = []
            for query in queries:
                query_results = self.similarity_search(query, top_k)
                results.append(query_results)
            return results
        except Exception as e:
            print(f"批量搜索时出错: {e}")
            return [[] for _ in queries]
    
    def hybrid_search(self, query: str,
                     top_k: int = 5,
                     category_filter: Optional[str] = None,
                     chapter_filter: Optional[int] = None) -> List[Dict]:
        """混合搜索（向量搜索+元数据过滤）
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            category_filter: 类别过滤
            chapter_filter: 章节过滤
        
        Returns:
            搜索结果列表
        """
        where = {}
        
        if category_filter:
            where['category'] = category_filter
        
        if chapter_filter:
            where['chapter'] = chapter_filter
        
        return self.similarity_search(query, top_k, where=where)
    
    def add_document(self, document: str, metadata: Optional[Dict] = None, doc_id: Optional[str] = None) -> str:
        """添加单个文档到向量存储（抽象方法实现）"""
        if doc_id is None:
            doc_id = f"doc_{hash(document) % 1000000}"
        if metadata is None:
            metadata = {}
        self.add_documents([document], [metadata], [doc_id])
        return doc_id
    
    def search(self, query: str, top_k: int = 5, similarity_threshold: Optional[float] = None) -> List[Dict]:
        """搜索相关文档（抽象方法实现）"""
        return self.similarity_search(query, top_k, similarity_threshold=similarity_threshold)
    
    def get_document(self, doc_id: str) -> Optional[Dict]:
        """根据ID获取文档（抽象方法实现）"""
        return self.get_document_by_id(doc_id)
