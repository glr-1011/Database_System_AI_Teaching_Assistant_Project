"""
统一检索器模块

本模块整合了所有检索器的功能，提供统一的检索接口。

整合的检索器：
1. AdvancedRAGRetriever - 主要的RAG检索器（advanced_retrieval/advanced_rag_retriever.py）
   - 查询扩展
   - 多路检索
   - 结果融合和排序
   - 知识图谱增强

使用方式：
    from core.retrieval.unified_retriever import UnifiedRetriever
    
    retriever = UnifiedRetriever(vector_store, knowledge_graph)
    results = retriever.retrieve(query, top_k=5)
"""

from typing import Dict, Any, Optional, List
import logging

logger = logging.getLogger(__name__)


class UnifiedRetriever:
    """统一检索器
    
    整合了多种检索策略，提供统一的检索接口。
    主要使用AdvancedRAGRetriever。
    """
    
    def __init__(self, vector_store, knowledge_graph=None):
        """初始化统一检索器
        
        Args:
            vector_store: 向量存储实例
            knowledge_graph: 知识图谱实例（可选）
        """
        self.vector_store = vector_store
        self.knowledge_graph = knowledge_graph
        
        from advanced_retrieval.advanced_rag_retriever import AdvancedRAGRetriever
        self.primary_retriever = AdvancedRAGRetriever(
            vector_store=vector_store,
            knowledge_graph=knowledge_graph
        )
    
    def retrieve(self, 
                query: str,
                top_k: int = 5,
                use_query_expansion: bool = True,
                use_knowledge_graph: bool = True,
                similarity_threshold: Optional[float] = None,
                use_reranking: bool = True,
                knowledge_point: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """执行检索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            use_query_expansion: 是否使用查询扩展
            use_knowledge_graph: 是否使用知识图谱
            similarity_threshold: 相似度阈值
            use_reranking: 是否使用重排序
            knowledge_point: 知识点信息
            
        Returns:
            检索结果字典
        """
        return self.primary_retriever.retrieve(
            query=query,
            top_k=top_k,
            use_query_expansion=use_query_expansion,
            use_knowledge_graph=use_knowledge_graph,
            similarity_threshold=similarity_threshold,
            use_reranking=use_reranking,
            knowledge_point=knowledge_point
        )
    
    def get_available_strategies(self) -> List[str]:
        """获取可用的检索策略列表
        
        Returns:
            可用的检索策略列表
        """
        return ["primary"]


def get_unified_retriever(vector_store, knowledge_graph=None, use_multistep=False, use_hybrid=False):
    """获取统一检索器实例
    
    Args:
        vector_store: 向量存储实例
        knowledge_graph: 知识图谱实例（可选）
        use_multistep: 是否使用多步骤检索策略（保留参数但当前实现忽略）
        use_hybrid: 是否使用混合检索策略（保留参数但当前实现忽略）
        
    Returns:
        统一检索器实例
    """
    # 注意：当前实现使用AdvancedRAGRetriever，它已经内置了多步骤检索
    # use_multistep和use_hybrid参数保留用于向后兼容
    return UnifiedRetriever(
        vector_store=vector_store,
        knowledge_graph=knowledge_graph
    )
