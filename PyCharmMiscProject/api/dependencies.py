"""
依赖注入配置模块

本模块配置FastAPI的依赖注入，包括：
1. 向量存储 - MemoryVectorStore适配
2. LLM客户端 - 支持Tencent和OpenAI
3. RAG检索器 - 高级RAG检索
4. RAG服务 - 完整的RAG流程
5. 优化RAG管道 - 集成所有优化策略的RAG管道
6. 各种Repository和Service

使用示例：
    from api.dependencies import get_vector_store, get_rag_service, get_optimized_rag_pipeline
    
    @router.post("/question")
    def answer_question(
        vector_store: VectorStore = Depends(get_vector_store),
        rag_service: RAGService = Depends(get_rag_service)
    ):
        # 使用依赖
        pass
"""
from typing import Any, Optional
from fastapi import Depends
import logging

from infrastructure.database.mysql.mysql_manager import MySQLManager
from infrastructure.llm.tencent.tencent_client import TencentClient
from infrastructure.llm.openai.openai_client import OpenAIClient

from advanced_retrieval.advanced_rag_retriever import AdvancedRAGRetriever
from advanced_retrieval.knowledge_graph_assistant import KnowledgeGraphAssistant

from domain.services.rag_service import RAGService
from domain.repositories.question_repository import QuestionRepository
from domain.repositories.student_repository import StudentRepository
from domain.repositories.question_item_repository import QuestionItemRepository
from domain.repositories.sql_practice_history_repository import SQLPracticeHistoryRepository
from domain.repositories.favorite_repository import FavoriteRepository
from domain.repositories.question_practice_history_repository import QuestionPracticeHistoryRepository

from application.services.question_service import QuestionService
from application.services.statistics_service import StatisticsService
from application.services.question_item_service import QuestionItemService

from config.config import settings

import sys
import os

logger = logging.getLogger(__name__)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.database.vector_store import VectorStore
from core.database.dual_vector_db_manager import DualVectorDBManager
from core.rag.optimized_rag_pipeline import OptimizedRAGPipeline


def get_mysql_manager():
    return MySQLManager()

_vector_store = None

def get_vector_store():
    global _vector_store
    if _vector_store is None:
        print("[DEBUG] 开始初始化向量存储...")
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        db_path = os.path.join(project_root, "chroma_db")
        print(f"[DEBUG] 数据库路径: {db_path}")
        
        # 检查ChromaDB是否可用
        from core.database.dual_vector_db_manager import HAS_CHROMA_ADAPTER
        use_chroma = HAS_CHROMA_ADAPTER
        
        # 使用内存存储模式（从pkl文件加载，避免ChromaDB索引问题）
        use_memory_store_override = True
        
        try:
            _vector_store = DualVectorDBManager(
                db_path=db_path,
                use_memory_store=use_memory_store_override  # 强制使用内存存储
            )
            
            if use_chroma:
                logger.info(f"向量存储初始化完成，使用chroma_db，主数据库: BAAI/bge-m3，备份数据库: BAAI/bge-large-zh")
                print(f"[DEBUG] 向量存储初始化成功，使用ChromaDB")
            else:
                logger.info(f"向量存储初始化完成，使用内存存储，主数据库: BAAI/bge-m3，备份数据库: BAAI/bge-large-zh")
                print(f"[DEBUG] 向量存储初始化成功，使用内存存储（ChromaDB不可用）")
            
            # 打印统计信息
            stats = _vector_store.get_stats()
            print(f"[DEBUG] 主数据库文档数: {stats['main_database']['total_documents']}")
            print(f"[DEBUG] 备份数据库文档数: {stats['backup_database']['total_documents']}")
        except Exception as e:
            logger.error(f"向量存储初始化失败: {e}")
            print(f"[ERROR] 向量存储初始化失败: {e}")
            raise
    return _vector_store

_knowledge_graph = None

def get_knowledge_graph():
    """获取知识图谱实例（单例模式）"""
    global _knowledge_graph
    if _knowledge_graph is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        kg_path = os.path.join(project_root, "chroma_db", "knowledge_graph.json")
        if os.path.exists(kg_path):
            try:
                _knowledge_graph = KnowledgeGraphAssistant(kg_path=kg_path)
                logger.info("知识图谱加载成功")
            except Exception as e:
                logger.warning(f"知识图谱加载失败: {e}，将不使用知识图谱功能")
                _knowledge_graph = None
        else:
            logger.info("知识图谱文件不存在，将不使用知识图谱功能")
            _knowledge_graph = None
    return _knowledge_graph

_llm_client = None

def get_llm_client():
    """获取LLM客户端实例（单例模式）
    
    优先使用配置的LLM提供商，失败时回退到本地模型。
    使用单例模式确保客户端只初始化一次，提高性能。
    
    Returns:
        LLM客户端实例
    """
    global _llm_client
    if _llm_client is None:
        if settings.LLM_PROVIDER == "tencent":
            try:
                client = TencentClient()
                # 检查客户端是否成功初始化
                if hasattr(client, 'client') and client.client is not None:
                    logger.info("成功初始化腾讯混元客户端")
                    _llm_client = client
                else:
                    logger.warning("腾讯混元客户端未完全初始化，尝试回退到本地模型")
            except Exception as e:
                logger.warning(f"腾讯混元客户端初始化失败: {e}，尝试回退到本地模型")
        
        elif settings.LLM_PROVIDER == "openai":
            try:
                client = OpenAIClient()
                if hasattr(client, 'client') and client.client is not None:
                    logger.info("成功初始化OpenAI客户端")
                    _llm_client = client
                else:
                    logger.warning("OpenAI客户端未完全初始化，尝试回退到本地模型")
            except Exception as e:
                logger.warning(f"OpenAI客户端初始化失败: {e}，尝试回退到本地模型")
        
        elif settings.LLM_PROVIDER == "local":
            try:
                from infrastructure.llm.local_llm_client import LocalLLMClient
                logger.info("使用本地轻量级LLM客户端")
                config = {
                    "model_name": settings.LOCAL_LLM_MODEL_NAME,
                    "model_path": settings.LOCAL_LLM_MODEL_PATH,
                    "device": settings.LOCAL_LLM_DEVICE,
                    "quantization": settings.LOCAL_LLM_QUANTIZATION
                }
                _llm_client = LocalLLMClient(config)
                logger.info("成功初始化本地轻量级LLM客户端")
            except Exception as e:
                logger.error(f"本地轻量级LLM客户端初始化失败: {e}")
                raise ValueError(f"无法初始化本地LLM客户端: {e}")
        
        # 如果还没有初始化成功，回退到本地模型
        if _llm_client is None:
            try:
                from infrastructure.llm.local.local_model_client import LocalModelClient
                logger.info("使用本地模型客户端")
                _llm_client = LocalModelClient()
            except Exception as e:
                logger.error(f"本地模型客户端初始化失败: {e}")
                raise ValueError(f"无法初始化任何LLM客户端: {e}")
    
    return _llm_client

_retriever = None

def get_retriever(vector_store: VectorStore = Depends(get_vector_store), knowledge_graph: KnowledgeGraphAssistant = Depends(get_knowledge_graph)):
    """获取高级RAG检索器实例（单例模式）
    
    这是平台使用的主要检索模块，实现了完整的检索流程：
    - 查询扩展（支持中英文翻译、同义词、相关概念等）
    - 多路检索（向量检索+关键词检索+知识图谱检索）
    - 结果融合和排序（使用加权融合和MMR算法）
    - 数据过滤（应用相似度阈值）
    - 返回sources（包含课件、页码、关键词等详细信息）
    
    使用单例模式确保检索器只初始化一次，提高性能。
    """
    global _retriever
    if _retriever is None:
        _retriever = AdvancedRAGRetriever(vector_store=vector_store, knowledge_graph=knowledge_graph)
    return _retriever

_rag_service = None

def get_rag_service(retriever: AdvancedRAGRetriever = Depends(get_retriever), llm_client: Any = Depends(get_llm_client)):
    """获取RAG服务实例（单例模式）
    
    使用AdvancedRAGRetriever进行文档检索
    
    使用单例模式确保服务只初始化一次，提高性能。
    """
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService(retriever, llm_client)
    return _rag_service

_question_repository = None

def get_question_repository():
    global _question_repository
    if _question_repository is None:
        # 优先使用SQLite，避免MySQL密码问题
        try:
            from infrastructure.repositories.sqlite_question_repository import SQLiteQuestionRepository
            _question_repository = SQLiteQuestionRepository()
            logger.info("使用SQLite问题仓库")
        except Exception as e:
            logger.warning(f"SQLite问题仓库初始化失败: {e}")
            # 尝试MySQL作为备选
            mysql_manager = get_mysql_manager()
            if mysql_manager.enabled:
                try:
                    from infrastructure.repositories.mysql_question_repository import MySQLQuestionRepository
                    _question_repository = MySQLQuestionRepository(mysql_manager)
                    logger.info("使用MySQL问题仓库")
                except Exception as e:
                    logger.warning(f"MySQL问题仓库初始化失败: {e}")
                    # 回退到内存实现
                    from domain.repositories.memory_question_repository import MemoryQuestionRepository
                    _question_repository = MemoryQuestionRepository()
                    logger.info("使用内存问题仓库（所有持久化存储不可用）")
            else:
                # 回退到内存实现
                from domain.repositories.memory_question_repository import MemoryQuestionRepository
                _question_repository = MemoryQuestionRepository()
                logger.info("使用内存问题仓库（所有持久化存储不可用）")
    return _question_repository

_student_repository = None

def get_student_repository():
    global _student_repository
    if _student_repository is None:
        mysql_manager = get_mysql_manager()
        if mysql_manager.enabled:
            try:
                from infrastructure.repositories.mysql_student_repository import MySQLStudentRepository
                _student_repository = MySQLStudentRepository(mysql_manager)
                logger.info("使用MySQL学生仓库")
            except Exception as e:
                logger.warning(f"MySQL学生仓库初始化失败: {e}，降级到SQLite")
                from infrastructure.repositories.sqlite_student_repository import SQLiteStudentRepository
                _student_repository = SQLiteStudentRepository()
                logger.info("使用SQLite学生仓库（MySQL不可用）")
        else:
            from infrastructure.repositories.sqlite_student_repository import SQLiteStudentRepository
            _student_repository = SQLiteStudentRepository()
            logger.info("使用SQLite学生仓库（MySQL未启用）")
    return _student_repository

_sql_practice_history_repository = None


def get_sql_practice_history_repository():
    global _sql_practice_history_repository
    if _sql_practice_history_repository is None:
        mysql_manager = get_mysql_manager()
        if mysql_manager.enabled:
            try:
                from infrastructure.repositories.mysql_sql_practice_history_repository import MySQLSQLPracticeHistoryRepository
                _sql_practice_history_repository = MySQLSQLPracticeHistoryRepository(mysql_manager)
                logger.info("使用MySQL SQL练习历史仓库")
            except Exception as e:
                logger.warning(f"MySQL SQL练习历史仓库初始化失败: {e}")
                _sql_practice_history_repository = None
        else:
            logger.info("MySQL未启用，SQL练习历史功能不可用")
            _sql_practice_history_repository = None
    return _sql_practice_history_repository


_favorite_repository = None


def get_favorite_repository():
    global _favorite_repository
    if _favorite_repository is None:
        mysql_manager = get_mysql_manager()
        if mysql_manager.enabled:
            try:
                from infrastructure.repositories.mysql_favorite_repository import MySQLFavoriteRepository
                _favorite_repository = MySQLFavoriteRepository(mysql_manager)
                logger.info("使用MySQL收藏仓库")
            except Exception as e:
                logger.warning(f"MySQL收藏仓库初始化失败: {e}")
                _favorite_repository = None
        else:
            logger.info("MySQL未启用，收藏功能不可用")
            _favorite_repository = None
    return _favorite_repository


_question_practice_history_repository = None


def get_question_practice_history_repository():
    global _question_practice_history_repository
    if _question_practice_history_repository is None:
        mysql_manager = get_mysql_manager()
        if mysql_manager.enabled:
            try:
                from infrastructure.repositories.mysql_question_practice_history_repository import MySQLQuestionPracticeHistoryRepository
                _question_practice_history_repository = MySQLQuestionPracticeHistoryRepository(mysql_manager)
                logger.info("使用MySQL题目练习历史仓库")
            except Exception as e:
                logger.warning(f"MySQL题目练习历史仓库初始化失败: {e}")
                _question_practice_history_repository = None
        else:
            logger.info("MySQL未启用，题目练习历史将不会持久化")
            _question_practice_history_repository = None
    return _question_practice_history_repository


def get_question_service(
    question_repository: QuestionRepository = Depends(get_question_repository),
    rag_service: RAGService = Depends(get_rag_service),
    sql_practice_history_repository: SQLPracticeHistoryRepository = Depends(get_sql_practice_history_repository),
    question_practice_history_repository: QuestionPracticeHistoryRepository = Depends(get_question_practice_history_repository)
):
    return QuestionService(question_repository, rag_service, sql_practice_history_repository, question_practice_history_repository)

def get_statistics_service(
    mysql_manager: MySQLManager = Depends(get_mysql_manager),
    vector_store: VectorStore = Depends(get_vector_store)
):
    return StatisticsService(mysql_manager, vector_store)


_question_item_repository = None


def get_question_item_repository():
    global _question_item_repository
    if _question_item_repository is None:
        from domain.repositories.memory_question_item_repository import MemoryQuestionItemRepository
        _question_item_repository = MemoryQuestionItemRepository()
    return _question_item_repository


def get_question_item_service(
    question_item_repository: QuestionItemRepository = Depends(get_question_item_repository)
):
    return QuestionItemService(question_item_repository)


_sql_practice_history_repository = None


def get_sql_practice_history_repository():
    global _sql_practice_history_repository
    if _sql_practice_history_repository is None:
        mysql_manager = get_mysql_manager()
        if mysql_manager.enabled:
            try:
                from infrastructure.repositories.mysql_sql_practice_history_repository import MySQLSQLPracticeHistoryRepository
                _sql_practice_history_repository = MySQLSQLPracticeHistoryRepository(mysql_manager)
                logger.info("使用MySQL SQL练习历史仓库")
            except Exception as e:
                logger.warning(f"MySQL SQL练习历史仓库初始化失败: {e}")
                _sql_practice_history_repository = None
        else:
            logger.info("MySQL未启用，SQL练习历史将不会持久化")
            _sql_practice_history_repository = None
    return _sql_practice_history_repository





_optimized_rag_pipeline: Optional[OptimizedRAGPipeline] = None

def get_optimized_rag_pipeline(
    vector_store: VectorStore = Depends(get_vector_store),
    retriever: AdvancedRAGRetriever = Depends(get_retriever),
    llm_client: Any = Depends(get_llm_client)
) -> OptimizedRAGPipeline:
    """
    获取优化的RAG管道实例（单例模式）
    
    优化的RAG管道集成了以下功能：
    1. 智能查询扩展 - 限制扩展数量，提高质量
    2. 知识图谱增强 - 使用知识图谱提高检索相关性
    3. 高效检索 - 使用FAISS加速
    4. Cross-Encoder重排序 - 只对top-10结果重排序
    5. MMR多样性重排序 - 提高结果多样性
    6. Redis缓存 - 提高查询性能
    7. 流式处理 - 支持实时响应
    
    Args:
        vector_store: 向量存储适配器
        retriever: RAG检索器
        llm_client: LLM客户端
        
    Returns:
        优化的RAG管道实例
    """
    global _optimized_rag_pipeline
    
    if _optimized_rag_pipeline is None:
        logger.info("初始化优化的RAG管道...")
        _optimized_rag_pipeline = OptimizedRAGPipeline(
            vector_store=vector_store,
            retriever=retriever,
            llm_client=llm_client,
            use_cache=True,
            use_kg=True
        )
        logger.info("✅ 优化的RAG管道初始化完成")
    
    return _optimized_rag_pipeline
