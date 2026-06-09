from typing import Dict, Any, List, Generator, Optional
import logging
import numpy as np
from advanced_retrieval.advanced_rag_retriever import AdvancedRAGRetriever
from infrastructure.llm.llm_client import LLMClient
from infrastructure.streaming import StreamingResponseGenerator, StreamEventType
from infrastructure.cache.rag_cache import rag_cached, rag_cache
from config.config import settings
from domain.exceptions.base_exceptions import (
    BusinessLogicException,
    ExternalServiceException,
    DataAccessException,
    ValidationException
)
from core.retrieval.lightweight_reranker import get_lightweight_reranker


logger = logging.getLogger(__name__)


class RAGService:
    """RAG服务
    
    使用AdvancedRAGRetriever进行文档检索，这是平台使用的主要检索模块。
    集成了智能缓存机制，提高响应速度。
    """
    
    def __init__(self, retriever: AdvancedRAGRetriever, llm_client: LLMClient):
        """初始化RAG服务
        
        Args:
            retriever: 高级RAG检索器实例（平台主要检索模块）
            llm_client: LLM客户端
        """
        self.retriever = retriever
        self.llm_client = llm_client
        self.cache_enabled = True
        self._query_expander = None  # 延迟初始化，避免循环导入
    
    @property
    def query_expander(self):
        """延迟获取SmartQueryExpander实例"""
        if self._query_expander is None:
            from core.rag.optimized_rag_pipeline import SmartQueryExpander
            self._query_expander = SmartQueryExpander(max_expansions=3)
        return self._query_expander
    
    @rag_cached
    def answer_question(self, question: str, student_id: str = "anonymous", context: str = "", 
                       pre_retrieved_results: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """回答问题
        
        Args:
            question: 学生问题
            student_id: 学生ID
            context: 会话上下文
            pre_retrieved_results: 预先检索的结果（可选），用于避免重复检索
        
        Returns:
            包含回答、上下文、检索结果的字典
        
        Raises:
            ValidationException: 参数验证失败
            ExternalServiceException: 检索或LLM服务调用失败
            BusinessLogicException: 业务逻辑错误
        """
        try:
            # 参数验证
            if not question or not question.strip():
                raise ValidationException("问题内容不能为空")
            
            logger.info(f"开始回答问题 - 学生ID: {student_id}, 问题: {question[:50]}...")
            
            retrieval_result = None
            search_results = []
            
            # 1. 使用AdvancedRAGRetriever检索相关文档（如果没有预先检索的结果）
            if pre_retrieved_results is not None and len(pre_retrieved_results) > 0:
                # 使用预先检索的结果，避免重复检索
                logger.info(f"使用预先检索的结果，共 {len(pre_retrieved_results)} 条")
                search_results = pre_retrieved_results
                retrieval_result = {
                    'results': search_results,
                    'sources': [],
                    'expanded_queries': [],
                    'execution_time': 0
                }
            else:
                try:
                    # 优化：根据问题长度和复杂度动态调整查询扩展
                    use_query_expansion = len(question) < 50  # 短问题使用查询扩展，长问题不使用
                    
                    # 检查知识图谱是否可用
                    use_knowledge_graph = hasattr(self.retriever, 'knowledge_graph') and self.retriever.knowledge_graph is not None
                    
                    retrieval_result = self.retriever.retrieve(
                        query=question,
                        top_k=settings.TOP_K,
                        use_query_expansion=use_query_expansion,
                        use_knowledge_graph=use_knowledge_graph,
                        similarity_threshold=settings.SIMILARITY_THRESHOLD  # 使用配置文件中的阈值
                    )
                    
                    if not retrieval_result:
                        logger.warning(f"检索结果为空 - 问题: {question[:50]}...")
                        retrieval_result = {'results': [], 'sources': [], 'expanded_queries': [], 'execution_time': 0}
                    
                    logger.info(f"检索完成 - 找到 {len(retrieval_result.get('results', []))} 个相关文档")
                    
                except Exception as e:
                    logger.error(f"文档检索失败: {str(e)}", exc_info=True)
                    raise ExternalServiceException(f"文档检索失败: {str(e)}")
                
                # 从检索结果中提取results列表
                search_results = retrieval_result.get('results', [])
            
            # 2. 构建上下文
            try:
                context = self._build_context(search_results, context)
                logger.info(f"上下文构建完成 - 长度: {len(context)}")
            except Exception as e:
                logger.error(f"上下文构建失败: {str(e)}", exc_info=True)
                context = "无相关课程资料"
            
            # 3. 构建提示词
            try:
                prompt = self._build_prompt(question, context)
            except Exception as e:
                logger.error(f"提示词构建失败: {str(e)}", exc_info=True)
                raise BusinessLogicException(f"提示词构建失败: {str(e)}")
            
            # 4. 调用LLM生成回答（使用流式调用提高响应速度）
            try:
                # 使用流式调用，实时获取回答内容
                full_answer = ""
                for chunk in self.llm_client.chat_stream(prompt):
                    full_answer += chunk
                
                answer = full_answer
                
                if not answer or not answer.strip():
                    logger.warning("LLM返回空回答")
                    answer = "抱歉，无法生成回答，请稍后重试。"
                
                logger.info(f"LLM回答生成完成 - 长度: {len(answer)}")
                
            except Exception as e:
                logger.error(f"LLM调用失败: {str(e)}", exc_info=True)
                raise ExternalServiceException(f"生成回答失败: {str(e)}")
            
            # 5. 构建响应
            return {
                "answer": answer,
                "context": context,
                "search_results": search_results,
                "question": question,
                "student_id": student_id,
                "sources": retrieval_result.get('sources', []),
                "expanded_queries": retrieval_result.get('expanded_queries', []),
                "execution_time": retrieval_result.get('execution_time', 0)
            }
            
        except (ValidationException, ExternalServiceException, BusinessLogicException):
            raise
        except Exception as e:
            logger.error(f"回答问题时发生未知错误: {str(e)}", exc_info=True)
            raise BusinessLogicException(f"回答问题失败: {str(e)}")
    
    def _build_context(self, search_results: List[Dict[str, Any]], session_context: str = "") -> str:
        """构建上下文
        
        Args:
            search_results: 检索结果列表
            session_context: 会话上下文
            
        Returns:
            构建的上下文文本
        """
        context_parts = []
        total_length = 0
        
        # 添加会话上下文（如果有）
        if session_context:
            context_parts.append("## 会话历史\n")
            context_parts.append(session_context)
            context_parts.append("\n")
            total_length += len(session_context)
        
        # 添加检索结果
        context_parts.append("## 课程资料\n")
        for result in search_results:
            metadata = result.get('metadata', {})
            content = result.get('content', '')
            
            source = metadata.get('source', '未知')
            chapter = metadata.get('chapter', '未知')
            page = metadata.get('page', '未知')
            
            context_part = f"来源：{source}（第{chapter}章，第{page}页）\n内容：{content}\n"
            
            if total_length + len(context_part) <= settings.MAX_CONTEXT_LENGTH:
                context_parts.append(context_part)
                total_length += len(context_part)
            else:
                break
        
        return '\n'.join(context_parts) if context_parts else "无相关课程资料"
    
    def _build_prompt(self, question: str, context: str) -> str:
        """构建提示词"""
        prompt = f"""你是一个专业的数据库课程助教，请基于以下课程资料回答问题。

## 课程资料：
{context}

## 学生问题：
{question}

## 回答要求：
1. 严格基于课程资料中的信息回答，确保准确性
2. 分析问题类型，根据不同类型提供相应的回答结构：
   - 概念类问题：先给出定义，再解释核心要点，最后举例说明
   - 对比类问题：分别说明各个概念，然后详细对比它们的异同
   - 应用类问题：提供具体的使用方法和步骤，包括示例
   - 示例类问题：提供完整的代码示例和解释
   - 解释类问题：详细解释原理和机制
3. 如果资料中没有相关信息，请如实告知，并提供可能的参考方向
4. 回答要结构清晰，层次分明，使用适当的标题和列表
5. 如果涉及SQL语法，提供完整的可运行示例，并添加注释说明
6. 用中文回答，技术术语保留英文原文
7. 回答要具有教学性，帮助学生理解核心概念
8. 引用课程资料中的具体内容时，注明来源信息

请开始回答："""
        return prompt
    
    def get_service_info(self) -> Dict[str, Any]:
        """获取服务信息"""
        return {
            "retriever_type": "AdvancedRAGRetriever",
            "retriever_features": [
                "查询扩展（中英文翻译、同义词、相关概念）",
                "多路检索（向量检索+关键词检索+知识图谱检索）",
                "结果融合和排序（加权融合和MMR算法）",
                "数据过滤（相似度阈值）",
                "结构化sources（课件、页码、关键词）"
            ],
            "llm_info": self.llm_client.get_model_info(),
            "config": {
                "top_k": settings.TOP_K,
                "similarity_threshold": settings.SIMILARITY_THRESHOLD,
                "max_context_length": settings.MAX_CONTEXT_LENGTH
            }
        }
    
    def answer_question_stream(self, 
                            question: str, 
                            student_id: str = "anonymous",
                            streaming_generator: StreamingResponseGenerator = None) -> Generator[Dict[str, Any], None, None]:
        """流式回答问题
        
        逐步生成回答内容，支持实时传输到前端
        
        时间复杂度: O(T) - T为LLM生成回答的时间
        空间复杂度: O(C) - C为上下文长度
        
        Args:
            question: 学生问题
            student_id: 学生ID
            streaming_generator: 流式响应生成器（可选）
            
        Yields:
            流式事件字典
        """
        # 创建流式生成器（如果未提供）
        if streaming_generator is None:
            streaming_generator = StreamingResponseGenerator(
                question=question,
                student_id=student_id,
                session_id="default"
            )
        
        # 生成开始事件
        yield streaming_generator.generate_start_event().to_dict()
        
        try:
            import time
            start_time = time.time()
            
            # 检查网络连接
            def check_network_connection():
                try:
                    import socket
                    socket.create_connection(('www.baidu.com', 80), timeout=5)
                    return True
                except:
                    return False
            
            # 网络连接检查
            if not check_network_connection():
                yield streaming_generator.generate_error_event("网络连接失败，请检查网络设置").to_dict()
                return
            
            # 1. 使用AdvancedRAGRetriever检索相关文档（带超时处理）
            retrieval_start = time.time()
            try:
                # 优化：根据问题长度和复杂度动态调整查询扩展
                use_query_expansion = len(question) < 50  # 短问题使用查询扩展，长问题不使用
                
                # 检查知识图谱是否可用
                use_knowledge_graph = hasattr(self.retriever, 'knowledge_graph') and self.retriever.knowledge_graph is not None
                
                retrieval_result = self.retriever.retrieve(
                    query=question,
                    top_k=settings.TOP_K,
                    use_query_expansion=use_query_expansion,
                    use_knowledge_graph=use_knowledge_graph,
                    similarity_threshold=settings.SIMILARITY_THRESHOLD
                )
                
                retrieval_time = time.time() - retrieval_start
                logger.info(f"检索耗时: {retrieval_time:.2f}秒")
                
                # 从检索结果中提取results列表
                search_results = retrieval_result.get('results', [])
                
                # 2. 生成来源事件
                sources = retrieval_result.get('sources', [])
                if sources:
                    yield streaming_generator.generate_sources_event(sources).to_dict()
                
            except Exception as e:
                logger.error(f"文档检索失败: {str(e)}")
                yield streaming_generator.generate_error_event(f"文档检索失败: {str(e)}").to_dict()
                return
            
            # 3. 构建上下文
            context = self._build_context(search_results)
            
            # 4. 构建提示词
            prompt = self._build_prompt(question, context)
            
            # 5. 流式调用LLM生成回答（带超时处理）
            llm_start = time.time()
            try:
                full_answer = ""
                chunk_count = 0
                
                for chunk in self.llm_client.chat_stream(prompt):
                    full_answer += chunk
                    chunk_count += 1
                    
                    # 生成内容事件
                    yield streaming_generator.generate_content_event(chunk).to_dict()
                    
                    # 检查总耗时，避免超时
                    elapsed_time = time.time() - start_time
                    if elapsed_time > 150:  # 150秒超时
                        yield streaming_generator.generate_error_event("回答生成超时，请简化问题").to_dict()
                        return
                
                llm_time = time.time() - llm_start
                logger.info(f"LLM生成耗时: {llm_time:.2f}秒, 生成 {chunk_count} 个片段")
                
                # 生成最后一段内容事件
                yield streaming_generator.generate_content_event("", is_final=True).to_dict()
                
                # 6. 生成质量指标事件
                quality_metrics = self._calculate_quality_metrics(
                    question, full_answer, search_results
                )
                yield streaming_generator.generate_metrics_event(quality_metrics).to_dict()
                
                total_time = time.time() - start_time
                logger.info(f"总耗时: {total_time:.2f}秒")
                
                # 7. 生成结束事件
                yield streaming_generator.generate_end_event().to_dict()
                
            except Exception as e:
                logger.error(f"LLM调用失败: {str(e)}")
                yield streaming_generator.generate_error_event(f"生成回答失败: {str(e)}").to_dict()
                return
            
        except Exception as e:
            logger.error(f"流式回答失败: {str(e)}")
            # 生成错误事件
            yield streaming_generator.generate_error_event(str(e)).to_dict()
    
    def _calculate_quality_metrics(self, 
                                  question: str, 
                                  answer: str, 
                                  search_results: List[Dict[str, Any]]) -> Dict[str, float]:
        """计算质量指标
        
        Args:
            question: 问题
            answer: 回答
            search_results: 检索结果
            
        Returns:
            质量指标字典
        """
        metrics = {}
        
        # 回答长度
        metrics['answer_length'] = len(answer)
        
        # 平均相关性
        if search_results:
            relevance_scores = [result.get('score', result.get('similarity', 0.0)) for result in search_results]
            metrics['avg_relevance'] = sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0.0
        else:
            metrics['avg_relevance'] = 0.0
        
        # 关键词覆盖率
        keywords_in_answer = 0
        for result in search_results:
            content = result.get('content', '')
            for word in content.split():
                if len(word) > 2 and word in answer:
                    keywords_in_answer += 1
        
        metrics['keyword_coverage'] = keywords_in_answer / max(1, len(search_results))
        
        return metrics

    def retrieve_similar_documents(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """检索相似文档 - 仅检索，不生成回答
        
        采用与OptimizedRAGPipeline相同的检索策略：
        1. 使用SmartQueryExpander进行查询扩展
        2. 中英文双语检索
        3. 轻量级重排序（与OptimizedRAGPipeline一致）
        4. MMR多样性重排序（与OptimizedRAGPipeline一致）
        5. 结果去重和排序
        
        Args:
            query: 查询文本
            top_k: 返回的最大结果数
            
        Returns:
            检索结果列表（包含完整的metadata信息）
        """
        try:
            if not query or not query.strip():
                logger.info("查询为空，返回空结果")
                return []
            
            logger.info(f"开始检索相似文档 - 查询: {query[:50]}...")
            print(f"RAGService - 使用的相似度阈值: {settings.SIMILARITY_THRESHOLD}")
            logger.info(f"使用的相似度阈值: {settings.SIMILARITY_THRESHOLD}")
            
            # 检查知识图谱是否可用
            use_knowledge_graph = hasattr(self.retriever, 'knowledge_graph') and self.retriever.knowledge_graph is not None
            
            # 使用SmartQueryExpander进行查询扩展（与OptimizedRAGPipeline一致）
            expanded_queries = self.query_expander.expand(query)
            logger.info(f"查询扩展结果: {expanded_queries}")
            
            # 翻译查询到英文（与OptimizedRAGPipeline一致）
            english_query = self.query_expander.translate_to_english(query)
            logger.info(f"英文翻译: {english_query}")
            
            # 收集所有检索结果
            all_results = []
            
            # 直接使用vector_store进行检索，避免AdvancedRAGRetriever的内部重排序干扰
            # 获取vector_store
            vector_store = None
            if hasattr(self.retriever, 'vector_store'):
                vector_store = self.retriever.vector_store
            elif hasattr(self.retriever, '_vector_store'):
                vector_store = self.retriever._vector_store
            
            if vector_store is not None:
                # 步骤1: 使用原始查询检索
                try:
                    print(f"RAGService - 使用原始查询检索: {expanded_queries[0]}")
                    # 检查vector_store有什么方法
                    if hasattr(vector_store, 'similarity_search'):
                        basic_results = vector_store.similarity_search(
                            query=expanded_queries[0],
                            top_k=top_k * 3,
                            similarity_threshold=settings.SIMILARITY_THRESHOLD
                        )
                    elif hasattr(vector_store, 'search'):
                        basic_results = vector_store.search(
                            query=expanded_queries[0],
                            top_k=top_k * 3,
                            similarity_threshold=settings.SIMILARITY_THRESHOLD
                        )
                    else:
                        raise AttributeError("vector_store不支持similarity_search或search方法")
                    all_results.extend(basic_results)
                    print(f"RAGService - 原始查询检索到 {len(basic_results)} 个结果")
                except Exception as e:
                    logger.error(f"原始查询检索失败: {str(e)}", exc_info=True)
                
                # 步骤2: 使用英文查询检索（与OptimizedRAGPipeline一致的双语检索）
                if english_query != query:
                    try:
                        print(f"RAGService - 使用英文查询检索: {english_query}")
                        if hasattr(vector_store, 'similarity_search'):
                            english_results = vector_store.similarity_search(
                                query=english_query,
                                top_k=top_k * 3,
                                similarity_threshold=settings.SIMILARITY_THRESHOLD
                            )
                        elif hasattr(vector_store, 'search'):
                            english_results = vector_store.search(
                                query=english_query,
                                top_k=top_k * 3,
                                similarity_threshold=settings.SIMILARITY_THRESHOLD
                            )
                        else:
                            raise AttributeError("vector_store不支持similarity_search或search方法")
                        all_results.extend(english_results)
                        print(f"RAGService - 英文查询检索到 {len(english_results)} 个结果")
                    except Exception as e:
                        logger.error(f"英文查询检索失败: {str(e)}", exc_info=True)
            else:
                # 回退到使用retriever.retrieve
                try:
                    print(f"RAGService - 使用retriever检索: {expanded_queries[0]}")
                    retrieval_result = self.retriever.retrieve(
                        query=expanded_queries[0],
                        top_k=top_k * 3,
                        use_query_expansion=True,
                        use_knowledge_graph=use_knowledge_graph,
                        similarity_threshold=settings.SIMILARITY_THRESHOLD,
                        use_reranking=False,
                        enable_multistep=False
                    )
                    all_results.extend(retrieval_result.get('results', []))
                except Exception as e:
                    logger.error(f"检索失败: {str(e)}", exc_info=True)
            
            # 步骤3: 去重（与OptimizedRAGPipeline一致）
            seen_contents = set()
            unique_results = []
            for result in all_results:
                content = result.get('content', '')
                if content not in seen_contents:
                    seen_contents.add(content)
                    unique_results.append(result)
            
            logger.info(f"去重后结果数量: {len(unique_results)}")
            
            # 调试：打印去重后的前5个结果
            print("=== 去重后的结果 ===")
            for i, result in enumerate(unique_results[:5]):
                score = result.get('score', result.get('similarity', 0.0))
                content = result.get('content', '')[:60] + '...'
                source = result.get('source', result.get('metadata', {}).get('source', '未知'))
                print(f"{i+1}. 来源: {source}, 分数: {score:.4f}, 内容: {content}")
            
            # 步骤4: 轻量级重排序（与OptimizedRAGPipeline一致）
            # 使用优化配置：增强奖惩机制，提高检索准确性
            from core.retrieval.lightweight_reranker import RerankConfig
            # 使用与lightweight_reranker.py默认配置一致的优化配置（增强奖惩机制）
            rerank_config = RerankConfig(
                keyword_weight=0.35,          # 关键词匹配权重
                similarity_weight=0.25,       # 文本相似度权重
                semantic_weight=0.25,         # 语义相关性权重
                metadata_weight=0.12,         # 元数据权重
                diversity_weight=0.02,        # 多样性权重
                lambda_param=0.95,            # MMR相关性参数
                base_weight=0.12,             # 原始相似度权重（提高，让向量检索评分发挥更大作用）
                penalty_threshold=0.30,       # 惩罚阈值（降低，更容易触发惩罚）
                penalty_factor=0.85,          # 惩罚因子（加大惩罚力度）
                keyword_boost_factor=2.0,     # 关键词匹配的增强因子
                semantic_boost_factor=1.5,    # 语义相关性的增强因子
                metadata_boost_factor=1.3,    # 元数据相关性的增强因子
                fuzzy_match_threshold=0.6,    # 模糊匹配阈值
                partial_match_weight=0.6,     # 部分匹配的权重
                bonus_threshold=0.4,          # 奖励阈值（降低门槛）
                bonus_semantic_threshold=0.4, # 语义相关性奖励阈值（降低门槛）
                bonus_factor=1.20,            # 奖励因子（20%奖励）
                strict_penalty_threshold=0.20, # 严格惩罚阈值
                strict_penalty_factor=0.50,   # 严格惩罚因子
                high_bonus_threshold=0.7,     # 高分奖励阈值
                high_bonus_factor=1.30        # 高分奖励因子
            )
            lightweight_reranker = get_lightweight_reranker(rerank_config)
            unique_results = lightweight_reranker.rerank(query, unique_results, top_k=top_k * 2)
            logger.info(f"轻量级重排序后结果数量: {len(unique_results)}")
            
            # 调试：打印轻量级重排序后的结果
            print("=== 轻量级重排序后的结果 ===")
            for i, result in enumerate(unique_results[:5]):
                score = result.get('rerank_score', result.get('score', result.get('similarity', 0.0)))
                content = result.get('content', '')[:60] + '...'
                source = result.get('source', result.get('metadata', {}).get('source', '未知'))
                print(f"{i+1}. 来源: {source}, 分数: {score:.4f}, 内容: {content}")
            
            # 步骤5: MMR多样性重排序（与OptimizedRAGPipeline一致）
            # 使用更高的lambda参数，更注重相关性而非多样性
            from core.rag.optimized_rag_pipeline import MMRReranker
            mmr_reranker = MMRReranker(lambda_param=0.8)
            
            # 获取查询嵌入向量用于MMR计算
            if hasattr(self.retriever, 'vector_store') and self.retriever.vector_store is not None:
                query_embedding = self.retriever.vector_store.embedding_function([query])[0]
                unique_results = mmr_reranker.rerank(query_embedding, unique_results, top_k=top_k)
            elif hasattr(self.retriever, '_vector_store') and self.retriever._vector_store is not None:
                query_embedding = self.retriever._vector_store.embedding_function([query])[0]
                unique_results = mmr_reranker.rerank(query_embedding, unique_results, top_k=top_k)
            else:
                # 如果无法获取嵌入向量，按重排序分数排序
                unique_results.sort(key=lambda x: x.get('rerank_score', x.get('score', x.get('similarity', 0.0))), reverse=True)
                unique_results = unique_results[:top_k]
            
            logger.info(f"MMR重排序后结果数量: {len(unique_results)}")
            
            # 步骤6: 取top_k结果
            results = unique_results[:top_k]
            
            # 格式化结果 - 保留完整的metadata信息
            formatted_results = []
            for result in results:
                metadata = result.get('metadata', {})
                formatted_results.append({
                    'content': result.get('content', ''),
                    'source': metadata.get('source', '未知'),
                    'chapter': metadata.get('chapter'),
                    'page': metadata.get('page'),
                    'keywords': metadata.get('keywords', []),
                    'course': metadata.get('course'),
                    'language': metadata.get('language'),
                    'score': result.get('rerank_score', result.get('score', result.get('similarity', result.get('final_score', 0.0)))),
                    'metadata': metadata,  # 保留完整的metadata
                    'rerank_score': result.get('rerank_score')  # 记录重排序分数
                })
            
            logger.info(f"检索完成 - 找到 {len(formatted_results)} 个相关文档")
            return formatted_results
            
        except Exception as e:
            logger.error(f"检索相似文档失败: {str(e)}", exc_info=True)
            return []
