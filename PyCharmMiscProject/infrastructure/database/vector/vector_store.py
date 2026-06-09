from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any


class VectorStore(ABC):
    """向量存储抽象基类"""
    
    @abstractmethod
    def add_document(self, document: str, metadata: Optional[Dict[str, Any]] = None, doc_id: Optional[str] = None) -> str:
        """添加文档到向量存储"""
        pass
    
    @abstractmethod
    def add_documents(self, documents: List[str], metadatas: Optional[List[Dict[str, Any]]] = None, ids: Optional[List[str]] = None) -> List[str]:
        """批量添加文档到向量存储"""
        pass
    
    @abstractmethod
    def search(self, query: str, top_k: int = 5, similarity_threshold: Optional[float] = None) -> List[Dict[str, Any]]:
        """搜索相关文档"""
        pass
    
    @abstractmethod
    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """根据ID获取文档"""
        pass
    
    @abstractmethod
    def delete_document(self, doc_id: str) -> bool:
        """删除文档"""
        pass
    
    @abstractmethod
    def get_collection_stats(self) -> Dict[str, Any]:
        """获取集合统计信息"""
        pass
