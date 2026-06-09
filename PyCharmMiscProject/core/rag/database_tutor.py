from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime
from ..document.knowledge_base import KnowledgeBase
from ..document.document_processor import DocumentProcessor
from ..database.vector_store import VectorStore
from ..retrieval.unified_retriever import UnifiedRetriever
from .optimized_rag_pipeline import OptimizedRAGPipeline
from ..utils.unified_sql_optimizer import UnifiedSQLOptimizer
from ..utils.experiment_recommender import ExperimentRecommender
from infrastructure.llm.local.local_model_client import LocalModelClient


class DatabaseTutor:
    """数据库课程AI助教主类
    
    整合所有功能模块，提供统一的接口：
    - 课程答疑
    - SQL调优
    - 实验推荐
    - 知识库管理
    """
    
    def __init__(self, 
                 db_path: str = "./chroma_db",
                 collection_name: str = "database_course",
                 embedding_model: str = "BAAI/bge-m3",
                 prompt_template: Optional[str] = None,
                 use_default_embedding: bool = False):
        self.db_path = db_path
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        
        self.knowledge_base = KnowledgeBase(db_path, collection_name)
        self.document_processor = DocumentProcessor()
        self.vector_store = VectorStore(db_path, collection_name, embedding_model, use_default_embedding)
        self.retriever = UnifiedRetriever(vector_store=self.vector_store, knowledge_graph=None)
        # 使用本地模型客户端
        print("[INFO] 开始初始化本地模型客户端")
        self.llm_client = LocalModelClient()
        print("[INFO] 本地模型客户端初始化完成")
        print(f"[INFO] 本地模型客户端类型: {type(self.llm_client)}")
        print(f"[INFO] 本地模型客户端是否有chat方法: {hasattr(self.llm_client, 'chat')}")
        print(f"[INFO] 本地模型客户端是否有generate方法: {hasattr(self.llm_client, 'generate')}")
        self.rag_pipeline = OptimizedRAGPipeline(
            vector_store=self.vector_store,
            retriever=self.retriever,
            llm_client=self.llm_client,
            use_cache=False,
            use_kg=False
        )
        print("[OK] 优化的RAG管道初始化成功")
        self.sql_optimizer = UnifiedSQLOptimizer()
        self.experiment_recommender = ExperimentRecommender()
        
        self.session_history = {}
        self.system_stats = {
            'total_questions': 0,
            'total_sql_optimizations': 0,
            'total_experiment_recommendations': 0,
            'start_time': datetime.now().isoformat()
        }
    
    def answer_question(self, question: str, 
                       session_id: Optional[str] = None,
                       top_k: int = 5,
                       retrieval_strategy: str = "hybrid") -> Dict[str, Any]:
        """回答学生问题
        
        Args:
            question: 学生问题
            session_id: 会话ID（用于多轮对话）
            top_k: 检索文档数量
            retrieval_strategy: 检索策略
        
        Returns:
            回答结果
        """
        if session_id:
            self._restore_session(session_id)
        
        # 调用优化的RAG管道（使用同步方法）
        result = self.rag_pipeline.answer_question_sync(
            query=question
        )
        
        self.system_stats['total_questions'] += 1
        
        if session_id:
            self._save_session(session_id)
        
        # 构建返回结果
        return {
            'question': question,
            'answer': result.get('answer', '无法生成回答'),
            'sources': [
                {
                    'source': doc.get('metadata', {}).get('source', '未知'),
                    'category': doc.get('metadata', {}).get('category', '未知'),
                    'relevance': doc.get('score', 0.0)
                }
                for doc in result.get('sources', [])
            ],
            'quality_metrics': {},
            'timestamp': datetime.now().isoformat()
        }
    
    def optimize_sql(self, sql: str, 
                     session_id: Optional[str] = None) -> Dict[str, Any]:
        """优化SQL语句
        
        Args:
            sql: SQL语句
            session_id: 会话ID
        
        Returns:
            优化结果
        """
        validation = self.sql_optimizer.validate_syntax(sql)
        
        if not validation['is_valid']:
            return {
                'sql': sql,
                'is_valid': False,
                'errors': validation['errors'],
                'warnings': validation['warnings']
            }
        
        analysis = self.sql_optimizer.analyze_sql(sql)
        optimization_plan = self.sql_optimizer.generate_optimization_plan(sql)
        execution_plan = self.sql_optimizer.explain_query(sql)
        optimized_sql = self.sql_optimizer.optimize_sql(sql)
        
        self.system_stats['total_sql_optimizations'] += 1
        
        return {
            'original_sql': sql,
            'is_valid': True,
            'analysis': analysis,
            'optimization_plan': optimization_plan,
            'execution_plan': execution_plan,
            'optimized_sql': optimized_sql,
            'warnings': validation['warnings'],
            'timestamp': datetime.now().isoformat()
        }
    
    def recommend_experiments(self, student_id: str,
                              top_n: int = 3) -> Dict[str, Any]:
        """推荐实验
        
        Args:
            student_id: 学生ID
            top_n: 推荐数量
        
        Returns:
            推荐结果
        """
        recommendations = self.experiment_recommender.recommend_experiments(
            student_id, top_n
        )
        
        self.system_stats['total_experiment_recommendations'] += 1
        
        return {
            'student_id': student_id,
            'recommendations': recommendations,
            'timestamp': datetime.now().isoformat()
        }
    
    def get_student_progress(self, student_id: str) -> Dict[str, Any]:
        """获取学生进度
        
        Args:
            student_id: 学生ID
        
        Returns:
            学生进度信息
        """
        progress = self.experiment_recommender.get_student_progress(student_id)
        knowledge_gaps = self.experiment_recommender.analyze_knowledge_gaps(student_id)
        
        return {
            'student_id': student_id,
            'progress': progress,
            'knowledge_gaps': knowledge_gaps,
            'timestamp': datetime.now().isoformat()
        }
    
    def update_student_progress(self, student_id: str,
                                experiment_id: str,
                                performance: Dict[str, Any]) -> Dict[str, Any]:
        """更新学生进度
        
        Args:
            student_id: 学生ID
            experiment_id: 实验ID
            performance: 实验表现
        
        Returns:
            更新结果
        """
        self.experiment_recommender.update_student_progress(
            student_id, experiment_id, performance
        )
        
        return {
            'student_id': student_id,
            'experiment_id': experiment_id,
            'status': 'updated',
            'timestamp': datetime.now().isoformat()
        }
    
    def build_knowledge_base(self, 
                            data_directory: str,
                            file_extensions: Optional[List[str]] = None) -> Dict[str, Any]:
        """构建知识库
        
        Args:
            data: 数据目录
            file_extensions: 文件扩展名列表
        
        Returns:
            构建结果
        """
        chunks = self.document_processor.process_directory(
            data_directory, file_extensions
        )
        
        enhanced_chunks = self.document_processor.enhance_technical_terms(chunks)
        
        documents = [chunk['content'] for chunk in enhanced_chunks]
        metadatas = [chunk['metadata'] for chunk in enhanced_chunks]
        ids = [f"doc_{i}" for i in range(len(documents))]
        
        success = self.vector_store.add_documents(documents, metadatas, ids)
        
        for chunk, doc_id in zip(enhanced_chunks, ids):
            metadata = chunk['metadata']
            category = metadata.get('category', 'document')
            
            self.knowledge_base.add_knowledge_node(
                doc_id,
                chunk['content'],
                metadata,
                category
            )
        
        return {
            'total_chunks': len(chunks),
            'total_documents': len(documents),
            'status': 'success' if success else 'failed',
            'timestamp': datetime.now().isoformat()
        }
    
    def search_knowledge(self, query: str, 
                        top_k: int = 5) -> Dict[str, Any]:
        """搜索知识库
        
        Args:
            query: 搜索查询
            top_k: 返回结果数量
        
        Returns:
            搜索结果
        """
        results = self.knowledge_base.search_knowledge(query, top_k)
        
        return {
            'query': query,
            'results': results,
            'total_results': len(results),
            'timestamp': datetime.now().isoformat()
        }
    
    def get_knowledge_statistics(self) -> Dict[str, Any]:
        """获取知识库统计信息"""
        kb_stats = self.knowledge_base.get_knowledge_statistics()
        vs_stats = self.vector_store.get_collection_stats()
        exp_stats = self.experiment_recommender.get_experiment_statistics()
        
        return {
            'knowledge_base': kb_stats,
            'vector_store': vs_stats,
            'experiments': exp_stats,
            'timestamp': datetime.now().isoformat()
        }
    
    def get_system_statistics(self) -> Dict[str, Any]:
        """获取系统统计信息"""
        return {
            'system_stats': self.system_stats,
            'knowledge_stats': self.get_knowledge_statistics(),
            'timestamp': datetime.now().isoformat()
        }
    
    def get_learning_path(self, student_id: str) -> Dict[str, Any]:
        """获取学习路径
        
        Args:
            student_id: 学生ID
        
        Returns:
            学习路径
        """
        learning_path = self.experiment_recommender.get_learning_path(student_id)
        
        return {
            'student_id': student_id,
            'learning_path': learning_path,
            'timestamp': datetime.now().isoformat()
        }
    
    def _restore_session(self, session_id: str):
        """恢复会话"""
        if session_id in self.session_history:
            history = self.session_history[session_id]
            self.rag_pipeline.conversation_history = history['conversation_history']
    
    def _save_session(self, session_id: str):
        """保存会话"""
        self.session_history[session_id] = {
            'conversation_history': self.rag_pipeline.conversation_history.copy(),
            'last_updated': datetime.now().isoformat()
        }
    
    def clear_session(self, session_id: str):
        """清空会话"""
        if session_id in self.session_history:
            del self.session_history[session_id]
    
    def get_high_frequency_errors(self, top_n: int = 10) -> Dict[str, Any]:
        """获取高频错误
        
        Args:
            top_n: 返回数量
        
        Returns:
            高频错误列表
        """
        errors = self.knowledge_base.get_high_frequency_errors(top_n)
        
        return {
            'high_frequency_errors': errors,
            'total_errors': len(errors),
            'timestamp': datetime.now().isoformat()
        }
    
    def get_experiments_by_category(self, category: str) -> Dict[str, Any]:
        """按类别获取实验
        
        Args:
            category: 实验类别
        
        Returns:
            实验列表
        """
        experiments = self.experiment_recommender.get_experiments_by_category(category)
        
        return {
            'category': category,
            'experiments': experiments,
            'total': len(experiments),
            'timestamp': datetime.now().isoformat()
        }
    
    def get_experiments_by_difficulty(self, difficulty: str) -> Dict[str, Any]:
        """按难度获取实验
        
        Args:
            difficulty: 难度级别
        
        Returns:
            实验列表
        """
        experiments = self.experiment_recommender.get_experiments_by_difficulty(difficulty)
        
        return {
            'difficulty': difficulty,
            'experiments': experiments,
            'total': len(experiments),
            'timestamp': datetime.now().isoformat()
        }
    
    def batch_answer_questions(self, 
                                questions: List[str],
                                top_k: int = 5,
                                retrieval_strategy: str = "hybrid") -> List[Dict[str, Any]]:
        """批量回答问题
        
        Args:
            questions: 问题列表
            top_k: 检索文档数量
            retrieval_strategy: 检索策略
        
        Returns:
            回答结果列表
        """
        results = []
        
        for question in questions:
            result = self.answer_question(question, None, top_k, retrieval_strategy)
            results.append(result)
        
        return results
    
    def add_custom_experiment(self, experiment: Dict[str, Any]) -> Dict[str, Any]:
        """添加自定义实验
        
        Args:
            experiment: 实验信息
        
        Returns:
            添加结果
        """
        success = self.experiment_recommender.add_custom_experiment(experiment)
        
        return {
            'experiment_id': experiment.get('id'),
            'status': 'success' if success else 'failed',
            'timestamp': datetime.now().isoformat()
        }
    
    def export_session_history(self, session_id: str) -> Optional[Dict[str, Any]]:
        """导出会话历史
        
        Args:
            session_id: 会话ID
        
        Returns:
            会话历史
        """
        if session_id in self.session_history:
            return self.session_history[session_id].copy()
        return None
    
    def get_conversation_history(self, session_id: str) -> List[Dict[str, Any]]:
        """获取对话历史（兼容API接口）
        
        Args:
            session_id: 会话ID
        
        Returns:
            对话历史列表
        """
        if session_id in self.session_history:
            history_data = self.session_history[session_id]
            conversation_history = history_data.get('conversation_history', [])
            
            result = []
            for question, answer in conversation_history:
                result.append({
                    'question': question,
                    'answer': answer
                })
            return result
        return []
    
    def get_all_sessions(self) -> List[str]:
        """获取所有会话ID"""
        return list(self.session_history.keys())
