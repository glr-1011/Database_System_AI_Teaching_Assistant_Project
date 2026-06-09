from typing import List, Dict, Optional, Any
import numpy as np
from core.database.memory_vector_store import SemanticEmbeddingFunction
from infrastructure.database.vector.chroma_vector_store import ChromaVectorStore


class ChromaVectorStoreAdapter:
    """ChromaVectorStore的适配器，提供与MemoryVectorStore兼容的接口"""
    
    def __init__(self, db_path: str, collection_name: str, embedding_model: str = 'BAAI/bge-large-zh'):
        self.chroma_store = ChromaVectorStore(db_path=db_path, collection_name=collection_name)
        self.embedding_model = embedding_model
        
        # 初始化嵌入函数（用于兼容MemoryVectorStore接口）
        self.embedding_function = SemanticEmbeddingFunction(model_name=embedding_model)
        
        # 缓存文档列表（用于兼容documents属性）
        self._documents_cache = None
    
    @property
    def documents(self) -> List[str]:
        """返回所有文档内容列表（兼容MemoryVectorStore接口）"""
        if self._documents_cache is None:
            self._refresh_cache()
        return self._documents_cache
    
    @property
    def metadatas(self) -> List[Dict]:
        """返回所有文档元数据列表（兼容MemoryVectorStore接口）"""
        if not hasattr(self, '_metadatas_cache') or self._metadatas_cache is None:
            self._refresh_cache()
        return getattr(self, '_metadatas_cache', [])
    
    @property
    def ids(self) -> List[str]:
        """返回所有文档ID列表（兼容MemoryVectorStore接口）"""
        if not hasattr(self, '_ids_cache') or self._ids_cache is None:
            self._refresh_cache()
        return getattr(self, '_ids_cache', [])
    
    def _refresh_cache(self):
        """刷新文档缓存"""
        try:
            all_docs = self.chroma_store.get_all_documents()
            self._documents_cache = [doc['content'] for doc in all_docs]
            self._metadatas_cache = [doc['metadata'] for doc in all_docs]
            self._ids_cache = [doc['id'] for doc in all_docs]
        except Exception as e:
            print(f"[WARNING] 刷新文档缓存失败: {e}")
            self._documents_cache = []
            self._metadatas_cache = []
            self._ids_cache = []
    
    def add_documents(self, documents: List[str], 
                     metadatas: Optional[List[Dict]] = None,
                     ids: Optional[List[str]] = None) -> bool:
        """添加文档到向量存储（兼容MemoryVectorStore接口）"""
        try:
            self.chroma_store.add_documents(documents, metadatas, ids)
            self._refresh_cache()
            return True
        except Exception as e:
            print(f"[ERROR] 添加文档失败: {e}")
            return False
    
    def search(self, query: str, top_k: int = 5, 
               similarity_threshold: Optional[float] = None,
               where: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """搜索相关文档（兼容MemoryVectorStore接口）
        
        返回格式与MemoryVectorStore.search()一致：
        - content: 文档内容
        - metadata: 文档元数据
        - id: 文档ID
        - distance: 距离
        - similarity: 相似度
        - metadata_relevance: 元数据相关性（默认0.5）
        - keyword_match_score: 关键词匹配分数（默认0.5）
        - content_relevance: 内容相关性（默认0.5）
        - document_quality: 文档质量（默认0.5）
        - combined_score: 综合分数（默认使用similarity）
        """
        return self.similarity_search(query, top_k, similarity_threshold, where)
    
    def similarity_search(self, query: str, top_k: int = 5, 
                         similarity_threshold: Optional[float] = None,
                         where: Optional[Dict] = None,
                         timeout: Optional[float] = None) -> List[Dict[str, Any]]:
        """相似度搜索（兼容MemoryVectorStore接口）
        
        返回格式与MemoryVectorStore.similarity_search()一致：
        - content: 文档内容
        - metadata: 文档元数据
        - id: 文档ID
        - distance: 距离
        - similarity: 相似度
        - metadata_relevance: 元数据相关性
        - keyword_match_score: 关键词匹配分数
        - content_relevance: 内容相关性
        - document_quality: 文档质量
        - combined_score: 综合分数
        """
        # 先执行ChromaDB搜索
        results = self.chroma_store.search(query, top_k, similarity_threshold)
        
        # 过滤（如果有where条件）
        if where:
            results = [r for r in results if all(r['metadata'].get(k) == v for k, v in where.items())]
        
        # 添加MemoryVectorStore兼容的字段
        compatible_results = []
        for result in results:
            # 计算额外的分数（简化版本，保持与MemoryVectorStore兼容）
            metadata_relevance = self._calculate_metadata_relevance(result['metadata'], query, result['content'])
            keyword_match_score = self._calculate_keyword_match(result['content'], query, result['metadata'])
            content_relevance = self._calculate_content_relevance(result['content'], query)
            document_quality = self._evaluate_document_quality(result['content'], result['metadata'])
            
            # 计算综合分数（参考MemoryVectorStore的权重）
            combined_score = 0.30 * result['similarity'] + 0.30 * metadata_relevance + \
                           0.15 * keyword_match_score + 0.20 * content_relevance + 0.05 * document_quality
            combined_score = max(0.0, min(1.0, combined_score))
            
            compatible_results.append({
                'content': result['content'],
                'metadata': result['metadata'],
                'id': result['id'],
                'distance': result['distance'],
                'similarity': result['similarity'],
                'metadata_relevance': metadata_relevance,
                'keyword_match_score': keyword_match_score,
                'content_relevance': content_relevance,
                'document_quality': document_quality,
                'combined_score': combined_score
            })
        
        # 按combined_score排序
        compatible_results.sort(key=lambda x: x['combined_score'], reverse=True)
        
        return compatible_results[:top_k]
    
    def _calculate_metadata_relevance(self, metadata: Dict, query: str, doc: str) -> float:
        """计算元数据相关性"""
        if not metadata:
            return 0.3  # 默认值
        
        # 检查keywords字段
        keywords = metadata.get('keywords', [])
        if not isinstance(keywords, list):
            keywords = []
        
        query_lower = query.lower()
        keyword_match = 0
        for kw in keywords:
            if str(kw).lower() in query_lower:
                keyword_match += 1
        
        if keywords:
            return min(1.0, 0.3 + 0.7 * (keyword_match / len(keywords)))
        return 0.3
    
    def _calculate_keyword_match(self, doc: str, query: str, metadata: Dict) -> float:
        """计算关键词匹配分数"""
        query_lower = query.lower()
        doc_lower = doc.lower()
        
        # 简单的关键词匹配
        query_words = [w for w in query_lower.split() if len(w) > 1]
        if not query_words:
            return 0.5
        
        match_count = sum(1 for w in query_words if w in doc_lower)
        return min(1.0, match_count / len(query_words))
    
    def _calculate_content_relevance(self, doc: str, query: str) -> float:
        """计算内容相关性"""
        query_lower = query.lower()
        doc_lower = doc.lower()
        
        # 检查查询词是否在文档中出现
        query_words = [w for w in query_lower.split() if len(w) > 1]
        if not query_words:
            return 0.5
        
        match_count = sum(1 for w in query_words if w in doc_lower)
        return min(1.0, 0.3 + 0.7 * (match_count / len(query_words)))
    
    def _evaluate_document_quality(self, doc: str, metadata: Dict) -> float:
        """评估文档质量"""
        # 文档长度评分
        doc_length = len(doc)
        if doc_length < 50:
            length_score = 0.3
        elif doc_length > 5000:
            length_score = 0.7
        else:
            length_score = 0.3 + 0.7 * (doc_length / 5000)
        
        # 元数据完整性评分
        meta_score = 0.5
        if metadata and isinstance(metadata, dict):
            has_source = 'source' in metadata and metadata['source']
            has_chapter = 'chapter' in metadata and metadata['chapter'] is not None
            has_page = 'page' in metadata and metadata['page'] and metadata['page'] != '未知'
            
            if has_source:
                meta_score += 0.2
            if has_chapter:
                meta_score += 0.15
            if has_page and has_page != '未知':
                meta_score += 0.15
        
        return min(1.0, (length_score + meta_score) / 2)
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息（兼容MemoryVectorStore接口）"""
        stats = self.chroma_store.get_collection_stats()
        return {
            'total_documents': stats.get('document_count', 0),
            'collection_name': stats.get('collection_name', ''),
            'db_path': stats.get('db_path', '')
        }
