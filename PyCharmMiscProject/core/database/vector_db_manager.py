from typing import List, Dict, Optional, Any
from .memory_vector_store import MemoryVectorStore
from .vector_store import VectorStore


class VectorDBManager:
    """向量数据库管理器
    
    提供向量数据库的高级管理功能：
    - 文档管理（添加、更新、删除）
    - 批量操作
    - 统计信息
    - 数据导入/导出
    """
    
    def __init__(self, db_path: str = "./chroma_db",
                 collection_name: str = "database_course",
                 embedding_model: str = "BAAI/bge-m3",
                 use_default_embedding: bool = False,
                 use_memory_store: bool = False):
        self.db_path = db_path
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        
        if use_memory_store:
            # 使用内存向量存储（不依赖ChromaDB的HNSW索引）
            self.vector_store = MemoryVectorStore(
                db_path=db_path,
                collection_name=collection_name,
                embedding_model=embedding_model
            )
        else:
            # 使用VectorStore（基于ChromaDB，支持持久化和高质量嵌入模型）
            self.vector_store = VectorStore(
                db_path=db_path,
                collection_name=collection_name,
                embedding_model=embedding_model,
                use_default_embedding=use_default_embedding
            )
    
    def add_documents(self, documents: List[str],
                      metadatas: Optional[List[Dict]] = None,
                      ids: Optional[List[str]] = None) -> bool:
        """添加多个文档"""
        return self.vector_store.add_documents(documents, metadatas, ids)
    
    def add_single_document(self, document: str,
                          metadata: Optional[Dict] = None,
                          doc_id: Optional[str] = None) -> bool:
        """添加单个文档"""
        return self.vector_store.add_documents(
            documents=[document],
            metadatas=[metadata or {}],
            ids=[doc_id or f"doc_{self._get_next_id()}"]
        )
    
    def add_document(self, filename: str, file_path: str, 
                    chunks: List, metadata: Dict) -> str:
        """添加文档（支持import_courseware.py调用方式）
        
        Args:
            filename: 文件名
            file_path: 文件路径
            chunks: 文本块列表（可以是字符串列表或包含content和metadata的字典列表）
            metadata: 元数据
        
        Returns:
            文档ID
        """
        documents = []
        metadatas = []
        
        for i, chunk in enumerate(chunks):
            if isinstance(chunk, dict):
                documents.append(chunk['content'])
                chunk_metadata = metadata.copy()
                chunk_metadata.update(chunk.get('metadata', {}))
                chunk_metadata['chunk_index'] = i
                chunk_metadata['total_chunks'] = len(chunks)
                metadatas.append(chunk_metadata)
            else:
                documents.append(chunk)
                chunk_metadata = metadata.copy()
                chunk_metadata['chunk_index'] = i
                chunk_metadata['total_chunks'] = len(chunks)
                metadatas.append(chunk_metadata)
        
        ids = [f"{filename}_chunk_{i}" for i in range(len(documents))]
        
        success = self.vector_store.add_documents(documents, metadatas, ids)
        
        if success:
            return filename
        else:
            raise Exception("添加文档失败")
    
    def _get_next_id(self) -> int:
        """获取下一个可用的ID"""
        try:
            existing_ids = self.vector_store.collection.get()['ids']
            if existing_ids:
                max_id = max(int(id.split('_')[1]) for id in existing_ids if id.startswith('doc_'))
                return max_id + 1
        except:
            pass
        return 0
    
    def get_document(self, doc_id: str) -> Optional[Dict]:
        """根据ID获取文档"""
        return self.vector_store.get_document_by_id(doc_id)
    
    def update_document(self, doc_id: str,
                       document: Optional[str] = None,
                       metadata: Optional[Dict] = None) -> bool:
        """更新文档"""
        return self.vector_store.update_document(doc_id, document, metadata)
    
    def delete_document(self, doc_id: str) -> bool:
        """删除文档"""
        return self.vector_store.delete_document(doc_id)
    
    def search(self, query: str, top_k: int = 5, course_name: Optional[str] = None, chapter: Optional[int] = None, 
               similarity_threshold: Optional[float] = None, category: Optional[str] = None) -> List[Dict]:
        """搜索文档
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            course_name: 课程名称过滤
            chapter: 章节过滤
            similarity_threshold: 相似度阈值（0-1）
            category: 类别过滤
            
        Returns:
            搜索结果列表
        """
        # 构建过滤条件
        where = {}
        if course_name:
            where['course'] = course_name
        if chapter is not None:
            where['chapter'] = chapter
        if category:
            where['category'] = category
        
        # 执行相似度搜索
        if hasattr(self.vector_store, 'hybrid_search'):
            # 使用使用混合搜索（如果可用）
            results = self.vector_store.hybrid_search(
                query=query,
                top_k=top_k
            )
        else:
            # 使用标准相似度搜索
            # 检查similarity_search方法是否支持where参数
            import inspect
            sig = inspect.signature(self.vector_store.similarity_search)
            params = sig.parameters
            
            search_kwargs = {
                'query': query,
                'top_k': top_k,
                'similarity_threshold': similarity_threshold
            }
            
            # 只有当方法支持where参数且where不为空时才传递
            if 'where' in params and where:
                search_kwargs['where'] = where
            
            results = self.vector_store.similarity_search(**search_kwargs)
        
        filtered_results = []
        for result in results:
            metadata = result.get('metadata', {})
            
            # 计算相似度分数（如果未提供）
            if 'similarity_score' not in result:
                if 'similarity' in result:
                    result['similarity_score'] = result['similarity']
                elif 'distance' in result:
                    result['similarity_score'] = 1.0 - result['distance']
                else:
                    result['similarity_score'] = 0
            
            # 应用相似度阈值过滤
            if similarity_threshold is not None:
                if result['similarity_score'] < similarity_threshold:
                    continue
            
            # 增强结果信息
            result['filename'] = metadata.get('source', '未知')
            result['chapter'] = metadata.get('chapter', 0)
            result['page'] = metadata.get('page', 0)
            result['category'] = metadata.get('category', '未知')
            result['course'] = metadata.get('course', '未知')
            
            filtered_results.append(result)
        
        # 按相似度分数排序
        filtered_results.sort(key=lambda x: x['similarity_score'], reverse=True)
        
        return filtered_results[:top_k]
    
    def get_all_documents(self, limit: int = None) -> List[Dict]:
        """获取所有文档"""
        try:
            # 优先检查是否有 get_all_documents 方法
            if hasattr(self.vector_store, 'get_all_documents'):
                return self.vector_store.get_all_documents(limit)
            
            if hasattr(self.vector_store, 'collection') and hasattr(self.vector_store.collection, 'get'):
                # 对于支持collection.get的存储
                results = self.vector_store.collection.get(limit=limit)
                
                documents = []
                for i, doc_id in enumerate(results['ids']):
                    documents.append({
                        'id': doc_id,
                        'content': results['documents'][i] if results['documents'] else '',
                        'metadata': results['metadatas'][i] if results['metadatas'] else {}
                    })
                
                return documents
            else:
                # 对于不支持直接get的存储，返回空列表
                print("当前存储不支持获取所有文档")
                return []
        except Exception as e:
            print(f"获取所有文档时出错: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        collection_stats = self.vector_store.get_collection_stats()
        
        return {
            'total_documents': collection_stats.get('document_count', 0),
            'total_chunks': collection_stats.get('document_count', 0),
            'total_courses': 1,
            'collection_name': collection_stats.get('collection_name', ''),
            'db_path': collection_stats.get('db_path', ''),
            'embedding_model': self.embedding_model
        }
    
    def clear_all(self) -> bool:
        """清空所有文档"""
        return self.vector_store.clear_collection()
