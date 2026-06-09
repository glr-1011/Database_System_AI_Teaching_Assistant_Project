"""
统一RAG管道模块

本模块整合了所有RAG管道的功能，提供统一的接口。

整合的管道：
1. RAGPipeline - 基础RAG管道（core/rag/rag_pipeline.py）
   - 检索相关文档
   - 构建上下文
   - 调用大模型生成回答
   - 对话历史管理

2. OptimizedRAGPipeline - 优化的RAG管道（core/rag/optimized_rag_pipeline.py）
   - Cross-Encoder重排序
   - 流式处理支持
   - Redis缓存机制
   - MMR多样性重排序
   - 知识图谱增强

3. OptimizedRAGRetriever - 优化的RAG检索器（core/rag/optimized_rag_service.py）
   - 智能缓存
   - 查询优化
   - 结果过滤

4. DatabaseTutor - 数据库课程AI助教（core/rag/database_tutor.py）
   - 课程答疑
   - SQL调优
   - 实验推荐
   - 知识库管理

使用方式：
    from core.rag.unified_rag_pipeline import UnifiedRAGPipeline
    
    pipeline = UnifiedRAGPipeline(vector_store, retriever, llm_client)
    result = pipeline.answer_question("什么是数据库索引？")
"""

import os
import sys
from typing import List, Dict, Optional, Any, Tuple, AsyncGenerator
from enum import Enum

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

import logging
logger = logging.getLogger(__name__)


class PipelineMode(Enum):
    """管道模式枚举"""
    BASIC = "basic"
    OPTIMIZED = "optimized"
    TUTOR = "tutor"


class UnifiedRAGPipeline:
    """统一RAG管道
    
    整合了多种RAG管道策略，提供统一的接口。
    主要使用OptimizedRAGPipeline，同时支持其他策略。
    
    Attributes:
        vector_store: 向量存储实例
        retriever: 检索器实例
        llm_client: LLM客户端实例
        mode: 管道模式
    """
    
    def __init__(self, 
                 vector_store=None,
                 retriever=None,
                 llm_client=None,
                 mode: PipelineMode = PipelineMode.OPTIMIZED,
                 use_cache: bool = True,
                 **kwargs):
        """初始化统一RAG管道
        
        Args:
            vector_store: 向量存储实例
            retriever: 检索器实例
            llm_client: LLM客户端实例
            mode: 管道模式（basic, optimized, tutor）
            use_cache: 是否使用缓存
            **kwargs: 其他参数
        """
        self.vector_store = vector_store
        self.retriever = retriever
        self.llm_client = llm_client
        self.mode = mode
        self.use_cache = use_cache
        self.kwargs = kwargs
        
        self._init_pipelines()
    
    def _init_pipelines(self):
        """初始化管道实例"""
        self.basic_pipeline = None
        self.optimized_pipeline = None
        self.tutor_pipeline = None
        
        try:
            from core.rag.rag_pipeline import RAGPipeline
            if self.retriever:
                self.basic_pipeline = RAGPipeline(
                    retriever=self.retriever,
                    **self.kwargs
                )
                logger.info("基础RAG管道初始化成功")
        except Exception as e:
            logger.warning(f"基础RAG管道初始化失败: {e}")
        
        try:
            from core.rag.optimized_rag_pipeline import OptimizedRAGPipeline
            if self.vector_store and self.retriever and self.llm_client:
                self.optimized_pipeline = OptimizedRAGPipeline(
                    vector_store=self.vector_store,
                    retriever=self.retriever,
                    llm_client=self.llm_client,
                    use_cache=self.use_cache,
                    **self.kwargs
                )
                logger.info("优化RAG管道初始化成功")
        except Exception as e:
            logger.warning(f"优化RAG管道初始化失败: {e}")
        
        try:
            from core.rag.database_tutor import DatabaseTutor
            if self.vector_store:
                self.tutor_pipeline = DatabaseTutor(
                    db_path=self.kwargs.get('db_path', './chroma_db'),
                    collection_name=self.kwargs.get('collection_name', 'database_course'),
                    embedding_model=self.kwargs.get('embedding_model', 'BAAI/bge-m3'),
                    **self.kwargs
                )
                logger.info("数据库导师管道初始化成功")
        except Exception as e:
            logger.warning(f"数据库导师管道初始化失败: {e}")
    
    def answer_question(self, 
                       question: str,
                       top_k: int = 5,
                       retrieval_strategy: str = "hybrid",
                       session_id: Optional[str] = None,
                       **kwargs) -> Dict[str, Any]:
        """回答问题
        
        Args:
            question: 问题文本
            top_k: 检索文档数量
            retrieval_strategy: 检索策略
            session_id: 会话ID
            **kwargs: 其他参数
            
        Returns:
            回答结果字典
        """
        if self.mode == PipelineMode.OPTIMIZED and self.optimized_pipeline:
            return self._optimized_answer(question, top_k, retrieval_strategy, **kwargs)
        elif self.mode == PipelineMode.TUTOR and self.tutor_pipeline:
            return self._tutor_answer(question, top_k, retrieval_strategy, session_id, **kwargs)
        elif self.mode == PipelineMode.BASIC and self.basic_pipeline:
            return self._basic_answer(question, top_k, retrieval_strategy, **kwargs)
        else:
            return self._fallback_answer(question, **kwargs)
    
    def _optimized_answer(self, 
                         question: str,
                         top_k: int,
                         retrieval_strategy: str,
                         **kwargs) -> Dict[str, Any]:
        """使用优化管道回答"""
        try:
            if hasattr(self.optimized_pipeline, 'answer_question'):
                result = self.optimized_pipeline.answer_question(
                    question=question,
                    top_k=top_k,
                    retrieval_strategy=retrieval_strategy,
                    **kwargs
                )
                return result
        except Exception as e:
            logger.error(f"优化管道回答失败: {e}")
        
        return self._basic_answer(question, top_k, retrieval_strategy, **kwargs)
    
    def _tutor_answer(self,
                     question: str,
                     top_k: int,
                     retrieval_strategy: str,
                     session_id: Optional[str],
                     **kwargs) -> Dict[str, Any]:
        """使用导师管道回答"""
        try:
            if hasattr(self.tutor_pipeline, 'answer_question'):
                result = self.tutor_pipeline.answer_question(
                    question=question,
                    session_id=session_id,
                    top_k=top_k,
                    retrieval_strategy=retrieval_strategy
                )
                return result
        except Exception as e:
            logger.error(f"导师管道回答失败: {e}")
        
        return self._basic_answer(question, top_k, retrieval_strategy, **kwargs)
    
    def _basic_answer(self,
                     question: str,
                     top_k: int,
                     retrieval_strategy: str,
                     **kwargs) -> Dict[str, Any]:
        """使用基础管道回答"""
        try:
            if self.basic_pipeline and hasattr(self.basic_pipeline, 'answer_question'):
                response, relevant_docs = self.basic_pipeline.answer_question(
                    question=question,
                    top_k=top_k,
                    retrieval_strategy=retrieval_strategy
                )
                
                return {
                    'question': question,
                    'answer': response,
                    'sources': [
                        {
                            'source': doc.get('metadata', {}).get('source', '未知'),
                            'category': doc.get('metadata', {}).get('category', '未知'),
                            'relevance': 1.0 - doc.get('distance', 1.0)
                        }
                        for doc in relevant_docs
                    ],
                    'pipeline_mode': 'basic'
                }
        except Exception as e:
            logger.error(f"基础管道回答失败: {e}")
        
        return self._fallback_answer(question, **kwargs)
    
    def _fallback_answer(self, question: str, **kwargs) -> Dict[str, Any]:
        """降级回答"""
        return {
            'question': question,
            'answer': '抱歉，系统暂时无法回答您的问题。请稍后重试。',
            'sources': [],
            'pipeline_mode': 'fallback',
            'error': '所有管道都不可用'
        }
    
    async def answer_question_stream(self,
                                     question: str,
                                     top_k: int = 5,
                                     retrieval_strategy: str = "hybrid",
                                     **kwargs) -> AsyncGenerator[Dict[str, Any], None]:
        """流式回答问题
        
        Args:
            question: 问题文本
            top_k: 检索文档数量
            retrieval_strategy: 检索策略
            **kwargs: 其他参数
            
        Yields:
            流式回答结果
        """
        if self.optimized_pipeline and hasattr(self.optimized_pipeline, 'answer_question_stream'):
            try:
                async for chunk in self.optimized_pipeline.answer_question_stream(
                    question=question,
                    top_k=top_k,
                    retrieval_strategy=retrieval_strategy,
                    **kwargs
                ):
                    yield chunk
                return
            except Exception as e:
                logger.error(f"流式回答失败: {e}")
        
        result = self.answer_question(
            question=question,
            top_k=top_k,
            retrieval_strategy=retrieval_strategy,
            **kwargs
        )
        
        yield {
            'type': 'answer',
            'data': result.get('answer', ''),
            'sources': result.get('sources', []),
            'done': True
        }
    
    def optimize_sql(self, sql: str, **kwargs) -> Dict[str, Any]:
        """优化SQL语句
        
        Args:
            sql: SQL语句
            **kwargs: 其他参数
            
        Returns:
            优化结果
        """
        if self.tutor_pipeline and hasattr(self.tutor_pipeline, 'optimize_sql'):
            try:
                return self.tutor_pipeline.optimize_sql(sql, **kwargs)
            except Exception as e:
                logger.error(f"SQL优化失败: {e}")
        
        return {
            'original_sql': sql,
            'optimized_sql': sql,
            'suggestions': ['SQL优化功能暂时不可用'],
            'error': '优化管道不可用'
        }
    
    def recommend_experiments(self, 
                             topic: str,
                             difficulty: str = "medium",
                             **kwargs) -> Dict[str, Any]:
        """推荐实验
        
        Args:
            topic: 主题
            difficulty: 难度
            **kwargs: 其他参数
            
        Returns:
            推荐结果
        """
        if self.tutor_pipeline and hasattr(self.tutor_pipeline, 'recommend_experiment'):
            try:
                return self.tutor_pipeline.recommend_experiment(topic, difficulty, **kwargs)
            except Exception as e:
                logger.error(f"实验推荐失败: {e}")
        
        return {
            'topic': topic,
            'difficulty': difficulty,
            'experiments': [],
            'error': '推荐管道不可用'
        }
    
    def get_available_modes(self) -> List[str]:
        """获取可用的管道模式
        
        Returns:
            可用模式列表
        """
        modes = []
        
        if self.basic_pipeline:
            modes.append("basic")
        
        if self.optimized_pipeline:
            modes.append("optimized")
        
        if self.tutor_pipeline:
            modes.append("tutor")
        
        return modes
    
    def set_mode(self, mode: str):
        """设置管道模式
        
        Args:
            mode: 模式名称（basic, optimized, tutor）
        """
        if mode == "basic":
            self.mode = PipelineMode.BASIC
        elif mode == "optimized":
            self.mode = PipelineMode.OPTIMIZED
        elif mode == "tutor":
            self.mode = PipelineMode.TUTOR
        else:
            logger.warning(f"未知的管道模式: {mode}")


def get_unified_rag_pipeline(vector_store=None,
                            retriever=None,
                            llm_client=None,
                            mode: str = "optimized",
                            **kwargs) -> UnifiedRAGPipeline:
    """获取统一RAG管道实例
    
    Args:
        vector_store: 向量存储实例
        retriever: 检索器实例
        llm_client: LLM客户端实例
        mode: 管道模式（basic, optimized, tutor）
        **kwargs: 其他参数
        
    Returns:
        统一RAG管道实例
    """
    pipeline_mode = PipelineMode.OPTIMIZED
    if mode == "basic":
        pipeline_mode = PipelineMode.BASIC
    elif mode == "tutor":
        pipeline_mode = PipelineMode.TUTOR
    
    return UnifiedRAGPipeline(
        vector_store=vector_store,
        retriever=retriever,
        llm_client=llm_client,
        mode=pipeline_mode,
        **kwargs
    )
