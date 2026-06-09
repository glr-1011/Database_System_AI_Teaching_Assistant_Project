import os
import sys
import time
import logging
from functools import lru_cache

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

logger = logging.getLogger(__name__)

from typing import List, Dict, Optional, Any, Tuple
import re
import numpy as np
from collections import Counter

# 导入NLP处理器
from core.nlp.nlp_processor import get_nlp_processor
from core.utils.nlp_utils import nlp_utils
from core.retrieval.lightweight_reranker import LightweightReranker, get_lightweight_reranker

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


class AdvancedRAGRetriever:
    """高级RAG检索器
    
    这是平台使用的主要检索模块，实现了完整的检索流程：
    1. 查询预处理 - 使用QueryPreprocessor进行关键词提取、同义词扩展、查询分类
    2. 查询扩展 - 支持中英文翻译、同义词、相关概念等多种扩展策略
    3. 多路检索 - 向量检索+关键词检索+知识图谱检索
    4. 结果融合和排序 - 使用加权融合和MMR算法
    5. 数据过滤 - 应用相似度阈值
    6. 返回sources - 包含课件、页码、关键词等详细信息
    
    特性：
    - 智能查询类型识别
    - 动态权重调整
    - 跨语言检索支持
    - 结果多样性控制
    - 性能优化和缓存
    - 集成QueryPreprocessor增强查询理解
    """
    
    def __init__(self, vector_store, knowledge_graph=None, use_nlp_processor: bool = True):
        """初始化高级RAG检索器
        
        Args:
            vector_store: 向量存储实例（支持MemoryVectorStore或ChromaDB）
            knowledge_graph: 知识图谱实例（可选，用于增强检索）
            use_nlp_processor: 是否使用NLP处理器（默认True）
        """
        self.vector_store = vector_store
        self.knowledge_graph = knowledge_graph
        
        # 初始化NLP处理器
        self.use_nlp_processor = use_nlp_processor
        self.nlp_processor = None
        if use_nlp_processor:
            try:
                self.nlp_processor = get_nlp_processor()
                print("   [OK] NLPProcessor已集成到AdvancedRAGRetriever")
            except Exception as e:
                print(f"   [WARNING] NLPProcessor初始化失败: {e}，使用内置方法")
                self.use_nlp_processor = False
        
        # 初始化轻量级重排序器
        try:
            self.lightweight_reranker = get_lightweight_reranker()
            print("   [OK] 轻量级重排序器已初始化")
        except Exception as e:
            print(f"   [WARNING] 轻量级重排序器初始化失败: {e}，使用内置排序")
            # 创建一个简单的重排序器作为回退
            class SimpleReranker:
                def rerank(self, query, results, top_k):
                    # 简单按分数排序
                    results.sort(key=lambda x: x.get('score', x.get('similarity', 0.0)), reverse=True)
                    return results[:top_k]
            self.lightweight_reranker = SimpleReranker()
        
        # 缓存配置
        self.cache_size = 1000
        self._init_caches()
    
    def _init_caches(self):
        """初始化缓存
        
        使用LRU缓存来提高查询扩展的性能
        """
        # 使用lru_cache装饰器缓存常用方法的结果
        # 注意：这里只是声明，实际装饰在方法定义处
    
    def retrieve(self, query: str, 
                top_k: int = 5,
                use_query_expansion: bool = False,  # 默认禁用查询扩展
                use_knowledge_graph: bool = True,
                similarity_threshold: Optional[float] = None,
                use_reranking: bool = True,
                knowledge_point: Optional[Dict[str, Any]] = None,
                enable_multistep: bool = False) -> Dict[str, Any]:  # 默认禁用多步骤检索
        """执行完整的检索流程（平台主要接口）
        
        这是平台使用的核心检索方法，包含以下步骤：
        1. 查询扩展 - 生成多个相关查询以提高召回率
        2. 多步骤检索 - 整合EnhancedRetriever的多步骤检索策略
           - 粗粒度检索：使用扩展查询进行初步检索
           - 细粒度检索：使用子查询进行精确检索
           - 关键词检索：使用关键词匹配
        3. 高级检索 - 使用向量存储的advanced_search_with_reranking方法
        4. 知识图谱辅助 - 可选的知识图谱检索
        5. 结果融合 - 合并不同检索路径的结果
        6. 提取sources - 生成结构化的来源信息
        
        优化改进：
        - 降低相似度阈值，提高召回率
        - 优化查询扩展策略，减少冗余
        - 增加候选结果数量，提高重排序效果
        - 使用FAISS加速向量检索
        - 离线模式优化：减少计算开销
        - 整合EnhancedRetriever的多步骤检索策略
        
        时间复杂度: O(Q*K + R*log(R)) - Q为查询扩展数量，K为每个查询的检索结果数，R为总结果数
        空间复杂度: O(R) - R为总结果数
        
        Args:
            query: 用户查询（支持中英文）
            top_k: 返回结果数量（默认5）
            use_query_expansion: 是否使用查询扩展（默认True）
            use_knowledge_graph: 是否使用知识图谱辅助（默认True）
            similarity_threshold: 相似度阈值（0-1），低于此值的结果将被过滤
            use_reranking: 是否使用轻量级重排序（默认True）
            knowledge_point: 知识点信息（用于覆盖度评估）
            enable_multistep: 是否启用多步骤检索（默认True）
            
        Returns:
            包含以下字段的字典：
            - query: 原始查询
            - expanded_queries: 扩展后的查询列表
            - results: 检索结果列表
            - sources: 结构化的来源信息
            - coverage_scores: 覆盖度分数（如果有）
            - reranked: 是否进行了重排序
            - semantic_similarity_enabled: 是否启用了语义相似度
            - kg_results_count: 知识图谱结果数量
            - execution_time: 执行时间（秒）
        """
        # 性能监控开始
        start_time = time.time()
        
        # 调试日志：记录原始查询
        logger.debug(f"原始查询: {query}")
        
        # 优化1: 调整相似度阈值，提高精度
        # 根据实际数据分布调整阈值，显著提高精度
        # 降低阈值到0.25，让更多结果进入候选池，后续会在排序选择中使用更严格的阈值
        print(f"传入的similarity_threshold: {similarity_threshold}")
        if similarity_threshold is None:
            similarity_threshold = 0.25
        # 不覆盖传入的阈值，使用调用者指定的阈值
        print(f"最终使用的相似度阈值: {similarity_threshold}")
        logger.debug(f"相似度阈值: {similarity_threshold}")
        
        # 步骤1: 查询扩展
        # 优化2: 限制扩展查询数量，避免过度扩展导致性能下降
        expanded_queries = self._query_expansion(query) if use_query_expansion else [query]
        
        # 调试日志：记录扩展查询
        logger.debug(f"扩展查询: {expanded_queries}")
        
        # 提取关键词并记录
        keywords = self._extract_keywords(query)
        logger.debug(f"提取的关键词: {keywords}")
        
        # 优化：进一步限制扩展查询数量，提高性能
        max_expanded_queries = 2  # 从3减少到2
        if len(expanded_queries) > max_expanded_queries:
            expanded_queries = expanded_queries[:max_expanded_queries]
        
        # 步骤2: 多步骤检索（整合EnhancedRetriever的策略）
        # 优化：默认禁用多步骤检索以提高性能，仅在需要时启用
        all_results = []
        if enable_multistep and use_query_expansion:
            # 减少多步骤检索的步骤数量
            all_results = self._multistep_retrieval(query, expanded_queries[:1], top_k, similarity_threshold)
            logger.debug(f"多步骤检索结果数量: {len(all_results)}")
        
        # 步骤3: 使用高级检索方法
        # 优化3: 减少候选结果数量，提高性能
        # 从top_k * 3减少到top_k * 2
        candidate_multiplier = 2
        
        # 优化4: 离线模式优化 - 当use_query_expansion为False时，增加候选结果数量
        # 确保有足够的候选文档进入重排序阶段，避免遗漏相关内容
        if not use_query_expansion:
            candidate_multiplier = 3  # 增加候选结果数量，确保不遗漏相关文档
            use_reranking = True  # 启用重排序以增强语义理解能力
        
        logger.debug(f"候选结果乘数: {candidate_multiplier}")
        
        try:
            advanced_result = self.vector_store.advanced_search_with_reranking(
                query=query,
                top_k=top_k * candidate_multiplier,
                similarity_threshold=similarity_threshold,
                use_reranking=use_reranking,
                knowledge_point=knowledge_point
            )
            logger.debug(f"高级检索结果数量: {len(advanced_result.get('results', []))}")
        except AttributeError:
            # 如果vector_store不支持advanced_search_with_reranking，使用基础检索
            logger.warning("vector_store不支持advanced_search_with_reranking，使用基础检索")
            # 检查vector_store是否有similarity_search方法，如果没有，则使用search方法
            if hasattr(self.vector_store, 'similarity_search'):
                print(f"执行基础检索，查询: {query}")
                print(f"top_k: {top_k * candidate_multiplier}")
                print(f"similarity_threshold: {similarity_threshold}")
                basic_results = self.vector_store.similarity_search(
                    query, 
                    top_k=top_k * candidate_multiplier,  # 同样增加候选数量
                    similarity_threshold=similarity_threshold
                )
                print(f"基础检索结果数量: {len(basic_results)}")
                print(f"基础检索结果: {basic_results}")
                logger.info(f"基础检索结果数量: {len(basic_results)}")
            elif hasattr(self.vector_store, 'search'):
                basic_results = self.vector_store.search(
                    query, 
                    top_k=top_k * candidate_multiplier,
                    similarity_threshold=similarity_threshold
                )
                logger.info(f"基础检索结果数量: {len(basic_results)}")
            else:
                raise AttributeError("vector_store不支持similarity_search或search方法")
            advanced_result = {
                'results': basic_results,
                'reranked': False,
                'semantic_similarity_enabled': True
            }
        
        # 步骤4: 融合多步骤检索结果
        if all_results:
            # 合并结果
            merged_results = advanced_result['results'] + all_results
            # 去重
            merged_results = self._deduplicate_results(merged_results)
            # 排序
            merged_results.sort(
                key=lambda x: x.get('score', x.get('similarity', 0.0)),
                reverse=True
            )
            advanced_result['results'] = merged_results[:top_k * candidate_multiplier]
            logger.debug(f"融合后结果数量: {len(advanced_result['results'])}")
        
        # 优化4: 多级重排序 - 使用多级重排序策略提高结果质量
        if advanced_result.get('results'):
            # 应用多级重排序
            advanced_result['results'] = self._multilevel_rerank(
                query=query,
                results=advanced_result['results'],
                top_k=top_k,
                similarity_threshold=similarity_threshold
            )
            logger.debug(f"重排序后结果数量: {len(advanced_result['results'])}")
            
            # 调试日志：记录前几个结果的相似度
            for i, result in enumerate(advanced_result['results'][:3]):
                score = result.get('final_score', result.get('score', result.get('similarity', 0.0)))
                content = result.get('content', '')[:50] + '...'
                logger.debug(f"结果 {i+1} - 相似度: {score:.4f}, 内容: {content}")
        
        # 步骤5: 知识图谱辅助检索（可选）
        kg_results = []
        if use_knowledge_graph and self.knowledge_graph:
            kg_results = self._knowledge_graph_retrieve(query, top_k)
            
            # 将知识图谱结果融合到最终结果中
            if kg_results:
                advanced_result['results'] = self._merge_kg_results(
                    advanced_result['results'],
                    kg_results,
                    top_k,
                    similarity_threshold=similarity_threshold
                )
        
        # 步骤6: 语义过滤 - 筛选无关内容
        if advanced_result.get('results'):
            advanced_result['results'] = self._filter_irrelevant_content(query, advanced_result['results'])
            logger.debug(f"语义过滤后结果数量: {len(advanced_result['results'])}")
            print(f"[INFO] 语义过滤完成，剩余 {len(advanced_result['results'])} 个结果")
        
        # 步骤7: 提取sources信息
        sources = self._extract_sources(advanced_result['results'])
        
        # 性能监控结束
        end_time = time.time()
        execution_time = end_time - start_time
        
        # 转换numpy类型为Python原生类型，确保JSON序列化
        def convert_numpy_types(obj):
            if hasattr(obj, 'item'):
                return obj.item()
            elif isinstance(obj, dict):
                return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj
        
        # 转换结果中的numpy类型
        results = convert_numpy_types(advanced_result['results'])
        coverage_scores = convert_numpy_types(advanced_result.get('coverage_scores'))
        sources = convert_numpy_types(sources)
        
        # 返回结果
        return {
            'query': query,
            'expanded_queries': expanded_queries,
            'results': results,
            'sources': sources,
            'coverage_scores': coverage_scores,
            'reranked': advanced_result.get('reranked', False),
            'semantic_similarity_enabled': advanced_result.get('semantic_similarity_enabled', False),
            'kg_results_count': len(kg_results),
            'execution_time': execution_time
        }
    
    def _multistep_retrieval(self, query: str, expanded_queries: List[str], 
                            top_k: int, similarity_threshold: float) -> List[Dict]:
        """多步骤检索策略（整合自EnhancedRetriever）
        
        优化策略：
        1. 减少检索步骤，合并相似步骤
        2. 减少每个步骤的结果数量
        3. 优化加权策略
        4. 提高检索效率
        
        时间复杂度: O(Q*K) - Q为查询数量，K为每个查询的检索结果数
        
        Args:
            query: 原始查询
            expanded_queries: 扩展后的查询列表
            top_k: 返回结果数量
            similarity_threshold: 相似度阈值
            
        Returns:
            检索结果列表
        """
        all_results = []
        
        # 步骤1: 粗粒度检索（使用扩展查询）- 保留此步骤
        coarse_top_k = top_k  # 进一步减少结果数量
        for exp_query in expanded_queries:
            coarse_results = self._vector_search(exp_query, coarse_top_k, similarity_threshold)
            for r in coarse_results:
                r['retrieval_step'] = 'coarse'
                all_results.append(r)
        
        # 步骤2: 关键词增强检索 - 合并细粒度检索和关键词检索
        keywords = self._extract_keywords(query)[:1]  # 只使用最重要的关键词
        if keywords:
            keyword_query = f"{query} {' '.join(keywords)}"
            keyword_results = self._vector_search(keyword_query, top_k, similarity_threshold)
            for r in keyword_results:
                r['retrieval_step'] = 'keyword_enhanced'
                # 关键词增强结果加权
                r['score'] = r.get('score', r.get('similarity', 0)) * 1.1
                all_results.append(r)
        
        # 去重
        unique_results = self._deduplicate_results(all_results)
        
        # 排序并返回
        unique_results.sort(
            key=lambda x: x.get('score', x.get('similarity', 0.0)),
            reverse=True
        )
        
        return unique_results[:top_k * 2]  # 进一步减少候选结果数量
    
    def _vector_search(self, query: str, top_k: int, similarity_threshold: float) -> List[Dict]:
        """向量搜索
        
        时间复杂度: O(K) - K为检索结果数
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            similarity_threshold: 相似度阈值
            
        Returns:
            检索结果列表
        """
        try:
            if hasattr(self.vector_store, 'similarity_search'):
                return self.vector_store.similarity_search(
                    query,
                    top_k=top_k,
                    similarity_threshold=similarity_threshold
                )
            elif hasattr(self.vector_store, 'search'):
                return self.vector_store.search(
                    query,
                    top_k=top_k,
                    similarity_threshold=similarity_threshold
                )
            else:
                return []
        except Exception as e:
            print(f"向量搜索失败: {e}")
            return []
    
    def _keyword_search(self, keywords: List[str], top_k: int, similarity_threshold: float) -> List[Dict]:
        """关键词搜索
        
        时间复杂度: O(K*M) - K为关键词数量，M为每个关键词的检索结果数
        
        Args:
            keywords: 关键词列表
            top_k: 返回结果数量
            similarity_threshold: 相似度阈值
            
        Returns:
            检索结果列表
        """
        results = []
        
        # 在向量存储中搜索（如果支持关键词搜索）
        if hasattr(self.vector_store, 'keyword_search'):
            try:
                for keyword in keywords[:5]:  # 最多5个关键词
                    keyword_results = self.vector_store.keyword_search(
                        keyword,
                        top_k=top_k
                    )
                    for r in keyword_results:
                        results.append(r)
            except Exception as e:
                print(f"关键词搜索失败: {e}")
        else:
            # 如果不支持关键词搜索，使用向量搜索模拟
            # 同时搜索原始内容和内容概括
            for keyword in keywords[:5]:  # 最多5个关键词
                # 搜索原始内容
                content_results = self._vector_search(keyword, top_k, similarity_threshold)
                for r in content_results:
                    r['search_type'] = 'content'
                    results.append(r)
                
                # 搜索内容概括（如果存在）
                summary_query = f"{keyword} 内容概括"
                summary_results = self._vector_search(summary_query, top_k, similarity_threshold)
                for r in summary_results:
                    r['search_type'] = 'summary'
                    # 为内容概括搜索结果增加权重
                    r['score'] = r.get('score', r.get('similarity', 0)) * 1.1
                    results.append(r)
        
        return results
    
    @lru_cache(maxsize=1000)
    def _query_expansion(self, query: str) -> List[str]:
        """查询扩展（使用LRU缓存优化性能）
        
        通过多种策略扩展查询，提高检索召回率：
        1. 使用NLPProcessor进行预处理（如果可用）
        2. 语义扩展 - 基于BAAI/bge-m3模型的语义相似度
        3. 基于意图的查询扩展 - 根据用户意图生成针对性扩展
        4. 跨语言扩展 - 中英文互译扩展
        5. 关键词扩展 - 使用核心关键词
        
        优化策略：
        - 限制扩展查询数量（最多3个），提高扩展质量
        - 优先选择与原始查询语义最相关的扩展
        - 严格过滤无关扩展
        - 根据查询类型和意图智能选择扩展策略
        - 使用LRU缓存缓存结果，减少重复计算
        - 增强基于意图的查询扩展
        - 优化跨语言扩展，确保中英文混合查询的准确性
        
        时间复杂度: O(N) - N为查询长度和关键词数量
        空间复杂度: O(K) - K为扩展查询数量
        
        Args:
            query: 原始查询
            
        Returns:
            扩展后的查询列表（包含原始查询）
        """
        
        expanded = [query]
        query_lower = query.lower()
        
        # 使用NLPProcessor进行预处理（如果可用）
        if self.use_nlp_processor and self.nlp_processor:
            try:
                # 使用NLP处理器提取关键词
                keywords = self.nlp_processor.extract_keywords(query)
                
                # 使用NLP处理器分类查询类型
                query_type = self.nlp_processor.classify_question_type(query)
                
                # 提取查询意图
                query_intent = self.nlp_processor.extract_intent(query) if hasattr(self.nlp_processor, 'extract_intent') else 'unknown'
                
            except Exception as e:
                # 如果NLP处理器失败，使用内置方法
                print(f"   [WARNING] NLPProcessor处理失败: {e}，使用内置方法")
                keywords = self._extract_keywords(query)
                query_type = self._classify_query_type(query)
                query_intent = 'unknown'
        else:
            # 使用内置方法
            keywords = self._extract_keywords(query)
            query_type = self._classify_query_type(query)
            query_intent = 'unknown'
        
        # 优化1: 精选核心关键词，提高扩展质量
        max_keywords = 3  # 减少关键词数量，提高质量
        core_keywords = keywords[:max_keywords]
        
        # 语义扩展（最高优先级）
        semantic_expansions = {
            # 中文关键词
            '数据库': ['数据库系统', 'DBMS', '关系型数据库'],
            'SQL': ['结构化查询语言', '数据库查询', 'SQL语句'],
            '事务': ['ACID特性', '并发控制', '事务处理'],
            '索引': ['查询优化', 'B树索引', '索引设计'],
            '范式': ['规范化', '数据库设计', '数据模型'],
            '主键': ['唯一标识', '表约束', '主键约束'],
            '外键': ['引用完整性', '表关联', '外键约束'],
            '并发': ['并发控制', '锁机制', '事务隔离级别'],
            '备份': ['数据备份', '恢复策略', '灾难恢复'],
            '优化': ['性能优化', '查询优化', '数据库调优'],
            'ACID': ['事务特性', '原子性一致性隔离性持久性'],
            'JOIN': ['表连接', '关联查询', 'SQL连接'],
            '视图': ['虚拟表', '视图创建', '视图查询'],
            '存储过程': ['过程', '存储函数', '数据库编程'],
            # 英文关键词
            'database': ['database system', 'DBMS', 'relational database'],
            'SQL': ['Structured Query Language', 'database query', 'SQL statement'],
            'transaction': ['ACID properties', 'concurrency control', 'transaction processing'],
            'index': ['query optimization', 'B-tree index', 'index design'],
            'normalization': ['normal form', 'database design', 'data model'],
            'primary key': ['unique identifier', 'table constraint', 'primary key constraint'],
            'foreign key': ['referential integrity', 'table association', 'foreign key constraint'],
            'concurrency': ['concurrency control', 'locking mechanism', 'transaction isolation level'],
            'backup': ['data backup', 'recovery strategy', 'disaster recovery'],
            'optimization': ['performance optimization', 'query optimization', 'database tuning'],
            'ACID': ['transaction properties', 'atomicity consistency isolation durability'],
            'JOIN': ['table join', 'relational query', 'SQL join'],
            'view': ['virtual table', 'view creation', 'view query'],
            'stored procedure': ['procedure', 'stored function', 'database programming']
        }
        
        # 基于意图的查询扩展（新增，高优先级）
        intent_based_expansions = {
            'definition': ['定义', '概念', '含义', '解释', '特点'],
            'comparison': ['区别', '对比', '比较', '差异', '不同'],
            'application': ['使用', '应用', '实现', '操作', '步骤'],
            'example': ['举例', '例子', '实例', '示例', '代码'],
            'explanation': ['原理', '机制', '原因', '步骤', '过程'],
            'troubleshooting': ['问题', '错误', '解决方案', '修复', '故障'],
            'optimization': ['优化', '性能', '效率', '改进', '提升'],
            'design': ['设计', '架构', '结构', '模式', '模型']
        }
        
        # 跨语言扩展映射
        cross_language_expansions = {
            '数据库': 'database',
            'SQL': 'SQL',
            '事务': 'transaction',
            '索引': 'index',
            '范式': 'normal form',
            '主键': 'primary key',
            '外键': 'foreign key',
            '并发': 'concurrency',
            '备份': 'backup',
            '优化': 'optimization',
            'ACID': 'ACID',
            'JOIN': 'JOIN',
            '视图': 'view',
            '存储过程': 'stored procedure',
            'database': '数据库',
            'transaction': '事务',
            'index': '索引',
            'primary key': '主键',
            'foreign key': '外键',
            'concurrency': '并发',
            'optimization': '优化',
            'query': '查询',
            'table': '表',
            'column': '列',
            'row': '行',
            'schema': '模式',
            'index': '索引',
            'constraint': '约束',
            'trigger': '触发器',
            'function': '函数'
        }
        
        # 1. 语义扩展（最高优先级）
        for keyword in core_keywords:
            if keyword in semantic_expansions:
                for expansion in semantic_expansions[keyword][:1]:  # 只取1个最相关的
                    if expansion not in query and expansion not in ' '.join(expanded):
                        expanded.append(f"{query} {expansion}")
                        if len(expanded) >= 4:  # 限制扩展数量
                            break
            if len(expanded) >= 4:
                break
        
        # 2. 基于意图的查询扩展（高优先级）
        if len(expanded) < 4 and query_intent in intent_based_expansions:
            for expansion in intent_based_expansions[query_intent][:1]:
                if expansion not in query and expansion not in ' '.join(expanded):
                    expanded.append(f"{query} {expansion}")
                    if len(expanded) >= 4:
                        break
        
        # 3. 跨语言扩展（中等优先级）
        if len(expanded) < 4:
            for keyword in core_keywords:
                if keyword in cross_language_expansions:
                    translated = cross_language_expansions[keyword]
                    if translated not in query and translated not in ' '.join(expanded):
                        expanded.append(f"{query} {translated}")
                        if len(expanded) >= 4:
                            break
        
        # 4. 关键词扩展（最低优先级）
        if len(expanded) < 4 and core_keywords:
            keyword_expansion = ' '.join(core_keywords)
            if keyword_expansion != query and keyword_expansion not in ' '.join(expanded):
                expanded.append(keyword_expansion)
        
        # 优化2: 使用BAAI/bge-m3模型计算语义相似度，选择最相关的扩展
        max_expanded = 3  # 减少扩展数量，提高质量
        if len(expanded) > max_expanded:
            # 优先保留原始查询
            priority_expanded = [expanded[0]]  # 原始查询
            
            # 计算所有扩展与原始查询的相似度
            expansion_scores = []
            for exp in expanded[1:]:
                similarity = self._calculate_semantic_similarity(query, exp)
                expansion_scores.append((exp, similarity))
            
            # 按相似度排序，选择最相关的扩展
            expansion_scores.sort(key=lambda x: x[1], reverse=True)
            
            # 选择相似度最高的扩展
            for exp, score in expansion_scores:
                if score > 0.7:  # 提高阈值，确保扩展质量
                    priority_expanded.append(exp)
                    if len(priority_expanded) >= max_expanded:
                        break
            
            # 如果没有足够的高相似度扩展，使用原始扩展
            if len(priority_expanded) < 2:
                priority_expanded.extend(expanded[1:max_expanded])
            
            expanded = priority_expanded[:max_expanded]
        
        return list(set(expanded))
    
    def _classify_query_type(self, query: str) -> str:
        """分类查询类型
        
        用于智能选择查询扩展策略和权重配置
        
        时间复杂度: O(N) - N为查询长度
        空间复杂度: O(1) - 常量空间
        
        Args:
            query: 查询文本
            
        Returns:
            查询类型：
            - concept: 概念类问题（什么是...）
            - comparison: 对比类问题（...区别...）
            - application: 应用类问题（如何使用...）
            - example: 示例类问题（举例...）
            - explanation: 解释类问题（为什么...）
            - other: 其他类型
        """
        return nlp_utils._classify_query_type(query)
    
    def _extract_keywords(self, text: str) -> List[str]:
        """提取关键词（支持中英文）
        
        提取策略：
        1. 从映射表中查找已知术语（优先级最高）
        2. 提取英文单词（过滤停用词）
        3. 提取中文词组（2-6字）
        4. 提取特殊术语（如SQL, ACID, DBMS等）
        
        时间复杂度: O(N) - N为文本长度
        空间复杂度: O(K) - K为关键词数量
        
        Args:
            text: 文本内容
            
        Returns:
            关键词列表（去重）
        """
        return nlp_utils._extract_keywords(text)
    
    def _get_related_concepts(self, term: str) -> List[str]:
        """获取相关概念
        
        用于查询扩展中的同义词扩展
        
        Args:
            term: 术语
            
        Returns:
            相关概念列表
        """
        # 简化的相关概念映射
        concept_relations = {
            '规范化': ['范式', '1NF', '2NF', '3NF', 'BCNF', '函数依赖'],
            '事务': ['ACID', '隔离级别', '锁', '并发控制', '死锁'],
            '索引': ['查询优化', 'B树', '哈希', '覆盖索引'],
            'SQL': ['SELECT', 'INSERT', 'UPDATE', 'DELETE', 'JOIN'],
            '数据库设计': ['ER模型', '关系模型', '范式', '规范化'],
            '并发控制': ['锁', '隔离级别', '死锁', '活锁'],
            '查询优化': ['索引', '执行计划', '成本估算'],
            'ACID': ['事务', '原子性', '一致性', '隔离性', '持久性'],
            '范式': ['规范化', '1NF', '2NF', '3NF', 'BCNF'],
            '锁': ['并发控制', '死锁', '活锁', '隔离级别'],
            '备份': ['恢复', '日志', 'WAL'],
            '恢复': ['备份', '日志', 'WAL'],
        }
        
        return concept_relations.get(term, [])
    
    def _extract_sources(self, results: List[Dict]) -> List[Dict]:
        """提取sources信息
        
        从检索结果中提取结构化的来源信息，包括：
        - 课件来源（文件名）
        - 章节
        - 页码
        - 关键词
        - 内容摘要
        - 相关度分数
        - 检索方法
        - 知识点（knowledge_point）
        
        时间复杂度: O(R) - R为结果数量
        空间复杂度: O(R) - R为结果数量
        
        Args:
            results: 检索结果列表
            
        Returns:
            结构化的sources列表
        """
        sources = []
        
        # 数据库领域知识点分类体系（用于从关键词推断知识点）
        knowledge_points_mapping = {
            '基础概念': ['数据库', 'database', 'dbms', '数据管理', '数据存储', '关系数据库', 'sql', '结构化查询语言'],
            '数据模型': ['关系', 'relation', '表', 'table', '实体', 'entity', '属性', 'attribute', '联系', 'relationship', 'e-r', 'er', '模式', 'schema', '实例', 'instance'],
            'SQL语言': ['select', 'insert', 'update', 'delete', 'create', 'drop', 'alter', 'join', 'inner', 'outer', 'left', 'right', 'group by', 'order by', 'where', 'having', 'distinct', 'union', 'intersect', 'except', 'from', 'as', 'on', 'and', 'or', 'not', 'in', 'like', 'between', 'query', '查询'],
            '事务管理': ['事务', 'transaction', 'acid', '原子性', 'atomicity', '一致性', 'consistency', '隔离性', 'isolation', '持久性', 'durability', '回滚', 'rollback', '提交', 'commit'],
            '完整性约束': ['主键', 'primary key', '外键', 'foreign key', '约束', 'constraint', '完整性', 'integrity', '唯一键', 'unique', '检查约束', 'check'],
            '索引': ['索引', 'index', 'b树', 'b-tree', 'b+树', '哈希', 'hash', '聚簇', 'cluster', '查询优化', '性能优化'],
            '视图': ['视图', 'view', '虚拟表', '物化视图'],
            '存储过程与触发器': ['存储过程', 'stored procedure', '触发器', 'trigger', '函数', 'function', '游标', 'cursor'],
            '并发控制': ['并发', 'concurrency', '锁', 'lock', '死锁', 'deadlock', '隔离级别', 'locking', '并发控制'],
            '恢复与备份': ['恢复', 'recovery', '备份', 'backup', '日志', 'log', '事务日志', '故障恢复'],
            '数据库设计': ['范式', 'normal form', '规范化', 'normalization', '1nf', '2nf', '3nf', 'bcnf', '函数依赖', 'functional dependency', '多值依赖', '数据冗余'],
            '查询优化': ['查询优化', 'query optimization', '执行计划', 'optimizer', '索引优化', '性能调优'],
            '安全性': ['权限', 'privilege', '授权', 'grant', '撤销', 'revoke', '用户', 'user', '角色', 'role', '安全', 'security'],
            '数据仓库': ['数据仓库', 'data warehouse', 'olap', '多维分析', '数据集市', 'data mart']
        }
        
        def infer_knowledge_point(keywords: List[str]) -> str:
            """从关键词推断知识点"""
            if not keywords:
                return '未知'
            
            keywords_lower = [kw.lower() for kw in keywords]
            
            # 遍历知识点分类，查找匹配
            for knowledge_point, terms in knowledge_points_mapping.items():
                for term in terms:
                    term_lower = term.lower()
                    for kw in keywords_lower:
                        if term_lower in kw or kw in term_lower:
                            return knowledge_point
            
            return '未知'
        
        for i, result in enumerate(results):
            metadata = result.get('metadata', {})
            
            # 获取嵌套的metadata（处理metadata嵌套的情况）
            nested_metadata = metadata.get('metadata', {})
            
            source = metadata.get('source', nested_metadata.get('source', '未知'))
            page = metadata.get('page', nested_metadata.get('page', '未知'))
            chapter = metadata.get('chapter', nested_metadata.get('chapter', None))
            
            # 获取关键词（支持多个位置）
            keywords = metadata.get('keywords', [])
            if not keywords:
                keywords = nested_metadata.get('keywords', [])
            if isinstance(keywords, str):
                keywords = [keywords]
            
            # 获取或推断知识点
            knowledge_point = metadata.get('knowledge_point', nested_metadata.get('knowledge_point', ''))
            if not knowledge_point:
                knowledge_point = infer_knowledge_point(keywords)
            
            # 计算相关性分数 - 使用多个可能的字段
            # 优先级: final_score > rerank_score > fused_score > combined_score > similarity > score
            # 优先使用final_score，因为它是经过多级重排序后的综合分数
            relevance_score = result.get('final_score',
                            result.get('rerank_score',
                            result.get('fused_score',
                            result.get('combined_score',
                            result.get('similarity',
                            result.get('score', 0.0))))))
            
            # 确保分数在0-1范围内
            if relevance_score > 1.0:
                relevance_score = relevance_score / 100.0  # 可能是百分比
            relevance_score = max(0.0, min(1.0, relevance_score))
            
            # 调试日志：记录分数计算
            print(f"[DEBUG] 计算相关性分数 - final_score: {result.get('final_score', 'N/A')}, rerank_score: {result.get('rerank_score', 'N/A')}, similarity: {result.get('similarity', 'N/A')}, 最终分数: {relevance_score:.4f}")
            
            # 使用索引作为source_key的一部分，确保每个source都唯一
            source_key = f"{source}_{chapter}_{page}_{i}"
            sources.append({
                'source': source,  # 文件名
                'courseware': source,  # 课件来源（与source相同）
                'chapter': chapter,  # 章节号
                'page': page,  # 页码
                'keywords': keywords,  # 关键词
                'knowledge_point': knowledge_point,  # 知识点
                'content': result.get('content', '')[:200] + '...',  # 内容摘要
                'relevance_score': relevance_score,  # 相关性分数（0-1）
                'methods': result.get('retrieval_methods', []),  # 检索方法
                'category': f"第{chapter}章" if chapter else '未知'  # 类别（用于前端展示）
            })
        
        return sources
    
    def _merge_kg_results(self, 
                           vector_results: List[Dict],
                           kg_results: List[Dict],
                           top_k: int, 
                           similarity_threshold: float = 0.6) -> List[Dict]:
        """融合向量检索结果和知识图谱结果
        
        时间复杂度: O((V+K) + (V+K)log(V+K)) - V为向量结果数量，K为知识图谱结果数量
        空间复杂度: O(V+K) - V为向量结果数量，K为知识图谱结果数量
        
        Args:
            vector_results: 向量检索结果
            kg_results: 知识图谱检索结果
            top_k: 返回结果数量
            similarity_threshold: 相似度阈值，低于此值的结果将被过滤
            
        Returns:
            融合后的结果列表
        """
        if not kg_results:
            return vector_results[:top_k]
        
        # 合并结果
        merged_results = vector_results.copy()
        
        # 添加知识图谱结果（避免重复）
        seen_ids = {result.get('id', '') for result in vector_results}
        
        for kg_result in kg_results:
            kg_id = kg_result.get('id', '')
            if kg_id and kg_id not in seen_ids:
                # 为知识图谱结果添加元数据
                kg_result['retrieval_method'] = 'knowledge_graph'
                kg_result['kg_score'] = kg_result.get('kg_score', 0)
                # 检查知识图谱结果的分数是否满足阈值
                if kg_result['kg_score'] >= similarity_threshold:
                    merged_results.append(kg_result)
                    seen_ids.add(kg_id)
        
        # 根据综合分数排序
        for result in merged_results:
            if 'fused_score' in result:
                result['final_score'] = result['fused_score']
            elif 'rerank_score' in result:
                result['final_score'] = result['rerank_score']
            elif 'kg_score' in result:
                result['final_score'] = result['kg_score']
            else:
                result['final_score'] = result.get('similarity', 0)
        
        # 排序并返回top_k
        merged_results.sort(key=lambda x: x.get('final_score', 0), reverse=True)
        
        return merged_results[:top_k]
    
    def _knowledge_graph_retrieve(self, query: str, top_k: int) -> List[Dict]:
        """知识图谱检索
        
        时间复杂度: O(K) - K为知识图谱检索结果数量
        空间复杂度: O(K) - K为知识图谱检索结果数量
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            
        Returns:
            知识图谱检索结果列表
        """
        if not self.knowledge_graph:
            return []
        
        try:
            # 调用知识图谱检索
            results = self.knowledge_graph.search(query, top_k)
            
            # 转换为统一格式
            formatted_results = []
            for result in results:
                formatted_results.append({
                    'id': result.get('id', ''),
                    'content': result.get('content', ''),
                    'metadata': result.get('metadata', {}),
                    'kg_score': result.get('score', 0.0)
                })
            
            return formatted_results
        except Exception as e:
            print(f"知识图谱检索失败: {e}")
            return []
    
    def _deduplicate_results(self, results: List[Dict]) -> List[Dict]:
        """去重结果
        
        时间复杂度: O(R) - R为结果数量
        空间复杂度: O(R) - R为结果数量
        
        Args:
            results: 结果列表
            
        Returns:
            去重后的结果列表
        """
        seen_ids = set()
        unique_results = []
        
        for result in results:
            doc_id = result.get('id', result.get('doc_id', ''))
            if doc_id and doc_id not in seen_ids:
                seen_ids.add(doc_id)
                unique_results.append(result)
        
        return unique_results
    
    def _apply_mmr(self, 
                   results: List[Dict], 
                   query: str, 
                   lambda_param: float = 0.6) -> List[Dict]:
        """应用最大边际相关性（MMR）算法
        
        MMR算法用于增加结果的多样性，避免返回过于相似的结果
        
        时间复杂度: O(R^2) - R为结果数量
        空间复杂度: O(R) - R为结果数量
        
        Args:
            results: 结果列表
            query: 查询文本
            lambda_param: 相关性-多样性权衡参数（0-1）
                        越高越重视相关性，越低越重视多样性
            
        Returns:
            MMR过滤后的结果列表
        """
        if not results:
            return []
        
        selected = []
        remaining = results.copy()
        
        # 选择第一个（最相关的）文档
        first_doc = remaining[0]
        selected.append(first_doc)
        remaining.remove(first_doc)
        
        while remaining and len(selected) < len(results):
            best_doc = None
            best_mmr_score = -1
            
            for doc in remaining:
                # 优先使用final_score，其次使用其他分数
                relevance = doc.get('final_score', doc.get('fused_score', doc.get('score', doc.get('similarity', 0))))
                
                # 计算与已选文档的最大相似度
                max_similarity = 0
                for sel_doc in selected:
                    similarity = self._calculate_semantic_similarity(
                        doc.get('content', ''),
                        sel_doc.get('content', '')
                    )
                    max_similarity = max(max_similarity, similarity)
                
                # MMR分数
                mmr_score = lambda_param * relevance - (1 - lambda_param) * max_similarity
                
                if mmr_score > best_mmr_score:
                    best_mmr_score = mmr_score
                    best_doc = doc
            
            if best_doc:
                best_doc['mmr_score'] = best_mmr_score
                selected.append(best_doc)
                remaining.remove(best_doc)
            else:
                break
        
        return selected
    
    def _calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        """计算语义相似度（增强版）
        
        使用多种方法计算语义相似度，提高准确性：
        1. 关键词重叠计算
        2. 语义相关度计算
        3. 文本长度相似度计算
        
        时间复杂度: O(N1 + N2) - N1和N2为文本长度
        空间复杂度: O(K1 + K2) - K1和K2为关键词数量
        
        Args:
            text1: 文本1
            text2: 文本2
            
        Returns:
            相似度分数（0-1）
        """
        return nlp_utils._calculate_semantic_similarity(text1, text2)
    
    def _multilevel_rerank(self, 
                          query: str, 
                          results: List[Dict], 
                          top_k: int = 5,
                          use_reranking: bool = True,
                          similarity_threshold: float = 0.5) -> List[Dict]:
        """简化版多级重排序
        
        优化策略：
        1. 减少重排序步骤，保留核心步骤
        2. 简化计算逻辑，提高效率
        3. 保持重排序的准确性
        4. 减少计算密集型操作
        
        时间复杂度: O(N) - N为结果数
        空间复杂度: O(N) - N为结果数
        
        Args:
            query: 查询文本
            results: 初始检索结果
            top_k: 返回结果数量
            use_reranking: 是否使用轻量级重排序
            similarity_threshold: 相似度阈值，低于此值的结果将被过滤
            
        Returns:
            重排序后的结果列表
        """
        if not results:
            return []
        
        # 保存原始结果，用于后续补充
        original_results = results.copy()
        
        # 提取查询关键词
        query_keywords = self._extract_keywords(query)
        
        # 提取查询类型
        query_type = self._classify_query_type(query)
        
        # 第1级：向量相似度粗排（已在前面的步骤完成）
        # 确保结果按分数排序
        results.sort(key=lambda x: x.get('score', x.get('similarity', 0.0)), reverse=True)
        
        # 第2级：轻量级重排序精排（可选）
        if use_reranking and len(results) > 1:
            results = self.lightweight_reranker.rerank(query, results, top_k=min(len(results), 15))  # 减少候选数量
        
        # 第3级：综合分数计算 - 合并多个因素
        for result in results:
            # 基础分数
            base_score = result.get('rerank_score', result.get('score', result.get('similarity', 0.0)))
            
            # 内容相似度（重要）
            content = result.get('content', '')
            content_similarity = 0.0
            if content:
                content_similarity = self._calculate_semantic_similarity(query, content)
            
            # 关键词匹配度（重要）
            keyword_match_ratio = 0.0
            if content and query_keywords:
                keyword_match_count = sum(1 for kw in query_keywords if kw.lower() in content.lower())
                keyword_match_ratio = keyword_match_count / len(query_keywords)
            
            # 内容概括相似度（次要）
            summary_similarity = 0.0
            summary = result.get('metadata', {}).get('content_summary', '')
            if summary:
                summary_similarity = self._calculate_semantic_similarity(query, summary)
            
            # 综合分数计算
            # 使用优化后的权重配置，提高区分度
            # 如果rerank_score存在，给予更高权重，因为它已经经过多重因素计算
            if 'rerank_score' in result:
                final_score = (result['rerank_score'] * 0.6 +  # 重排序分数（权重最高）
                              content_similarity * 0.2 +  # 内容相似度
                              keyword_match_ratio * 0.15 +  # 关键词匹配度
                              summary_similarity * 0.05)  # 内容概括相似度
            else:
                final_score = (base_score * 0.7 +  # 基础分数
                              content_similarity * 0.15 +  # 内容相似度
                              keyword_match_ratio * 0.1 +  # 关键词匹配度
                              summary_similarity * 0.05)  # 内容概括相似度
            
            # 不设置最低阈值，让完全不相关的内容获得真正的低分
            # 这样可以在后续的阈值过滤阶段被正确过滤掉
            final_score = max(0.0, min(1.0, final_score))
            result['final_score'] = final_score
            
            # 记录分数计算详情
            logger.debug(f"分数计算 - base_score: {base_score:.4f}, content_similarity: {content_similarity:.4f}, keyword_match_ratio: {keyword_match_ratio:.4f}, summary_similarity: {summary_similarity:.4f}, final_score: {final_score:.4f}")
        
        # 第4级：MMR多样性重排序（简化版）
        if len(results) > top_k:
            # 使用固定lambda参数，减少计算
            results = self._apply_mmr(results, query, lambda_param=0.7)
        
        # 第5级：最终排序
        results.sort(key=lambda x: x.get('final_score', x.get('score', 0.0)), reverse=True)
        
        # 第6级：阈值过滤
        if similarity_threshold is not None and similarity_threshold > 0:
            filtered_results = []
            for result in results:
                final_score = result.get('final_score', result.get('score', result.get('similarity', 0.0)))
                if final_score >= similarity_threshold:
                    filtered_results.append(result)
            results = filtered_results
        
        # 第7级：结果补充 - 确保返回足够数量的结果（仅补充有一定相关性的内容）
        if len(results) < top_k:
            # 从原始结果中选择分数较高的补充，但只补充超过阈值的内容
            supplement_results = []
            for result in original_results:
                if result not in results:
                    # 检查是否超过阈值
                    final_score = result.get('final_score', result.get('rerank_score', result.get('score', result.get('similarity', 0.0))))
                    # 提高补充阈值，只补充相关性较高的内容（不低于主阈值的80%）
                    if final_score >= similarity_threshold * 0.8:
                        supplement_results.append(result)
            
            # 按分数排序并补充
            supplement_results.sort(key=lambda x: x.get('final_score', x.get('score', x.get('similarity', 0.0))), reverse=True)
            # 只补充相关性足够高的内容
            valid_supplements = [r for r in supplement_results if r.get('final_score', r.get('score', r.get('similarity', 0.0))) >= similarity_threshold * 0.8]
            results.extend(valid_supplements[:top_k - len(results)])
            
            # 如果仍然不够，不强行补充低质量内容
            # 允许返回少于top_k的结果，保证质量优先
        
        return results[:top_k]
    
    def _calculate_composite_term_similarity(self, text1: str, text2: str) -> float:
        """计算复合术语匹配度
        
        Args:
            text1: 文本1
            text2: 文本2
            
        Returns:
            相似度分数（0-1）
        """
        from core.utils.nlp_utils import nlp_utils
        return nlp_utils._calculate_composite_term_similarity(text1, text2)
    
    def _calculate_cross_language_similarity(self, text1: str, text2: str) -> float:
        """计算跨语言匹配度
        
        Args:
            text1: 文本1
            text2: 文本2
            
        Returns:
            相似度分数（0-1）
        """
        from core.utils.nlp_utils import nlp_utils
        return nlp_utils._calculate_cross_language_similarity(text1, text2)
    
    def _get_dynamic_mmr_lambda(self, query_type: str) -> float:
        """根据查询类型动态调整MMR的lambda参数
        
        Args:
            query_type: 查询类型
            
        Returns:
            lambda参数值（0-1）
        """
        # 根据查询类型调整lambda参数
        lambda_map = {
            'concept': 0.7,  # 概念类问题，更注重相关性
            'comparison': 0.6,  # 比较类问题，平衡相关性和多样性
            'application': 0.65,  # 应用类问题，较注重相关性
            'sql': 0.75,  # SQL问题，非常注重相关性
            'explanation': 0.6,  # 解释类问题，平衡相关性和多样性
            'example': 0.55,  # 示例类问题，更注重多样性
            'default': 0.6  # 默认值
        }
        
        return lambda_map.get(query_type, lambda_map['default'])
    
    def _get_dynamic_threshold(self, query: str, query_type: str) -> float:
        """动态调整相似度阈值
        
        Args:
            query: 查询文本
            query_type: 查询类型
            
        Returns:
            调整后的阈值
        """
        # 基础阈值
        base_threshold = 0.5
        
        # 根据查询长度调整阈值
        query_length = len(query)
        if query_length < 10:
            # 短查询，提高阈值要求
            base_threshold += 0.1
        elif query_length > 50:
            # 长查询，降低阈值要求
            base_threshold -= 0.05
        
        # 根据查询类型调整阈值
        type_threshold_adjustment = {
            'concept': 0.05,  # 概念类问题，提高阈值
            'comparison': 0.0,  # 比较类问题，保持默认
            'application': 0.0,  # 应用类问题，保持默认
            'sql': 0.1,  # SQL问题，提高阈值
            'explanation': 0.0,  # 解释类问题，保持默认
            'example': -0.05  # 示例类问题，降低阈值
        }
        
        adjustment = type_threshold_adjustment.get(query_type, 0.0)
        return max(0.3, min(0.8, base_threshold + adjustment))
    
    def _ensure_result_diversity(self, results: List[Dict], top_k: int) -> List[Dict]:
        """确保结果多样性
        
        Args:
            results: 结果列表
            top_k: 返回结果数量
            
        Returns:
            多样性优化后的结果列表
        """
        if len(results) <= top_k:
            return results
        
        # 基于内容相似度的多样性优化
        selected = [results[0]]  # 首先选择分数最高的结果
        
        for result in results[1:]:
            if len(selected) >= top_k:
                break
            
            # 计算与已选结果的最小相似度
            min_similarity = float('inf')
            for selected_result in selected:
                similarity = self._calculate_semantic_similarity(
                    result.get('content', ''),
                    selected_result.get('content', '')
                )
                min_similarity = min(min_similarity, similarity)
            
            # 如果相似度足够低，选择该结果
            if min_similarity < 0.7:
                selected.append(result)
        
        # 如果还不够，补充剩余结果
        if len(selected) < top_k:
            for result in results:
                if result not in selected and len(selected) < top_k:
                    selected.append(result)
        
        return selected
    
    def _apply_enhanced_domain_rules(self, query: str, results: List[Dict], query_type: str = None) -> List[Dict]:
        """增强版领域规则加权
        
        根据查询类型和领域知识调整结果权重，提高排序质量
        
        Args:
            query: 查询文本
            results: 结果列表
            query_type: 查询类型（可选）
            
        Returns:
            加权后的结果列表
        """
        if query_type is None:
            query_type = self._classify_query_type(query)
        
        query_lower = query.lower()
        
        # 定义问题类型相关的关键词（增强版）
        type_keywords = {
            'concept': ['定义', '概念', '是什么', '含义', 'meaning', 'define', '解释', 'explain', '描述', 'describe'],
            'comparison': ['区别', '不同', '对比', '比较', 'difference', 'compare', '差异', 'distinction', 'vs', 'versus'],
            'application': ['使用', '应用', '如何', 'how to', 'apply', '操作', 'implement', '实现'],
            'sql': ['sql', '查询', 'select', 'insert', 'update', 'delete', 'from', 'where', 'join'],
            'explanation': ['为什么', 'why', '原因', '原理', '机制', 'process', '步骤', 'step'],
            'example': ['举例', 'example', '例子', 'instance', 'sample', '比如', '例如']
        }
        
        for result in results:
            content = result.get('content', '').lower()
            summary = result.get('metadata', {}).get('content_summary', '').lower()
            base_score = result.get('final_score', result.get('score', 0.0))
            bonus = 0.0
            
            # 根据查询类型加权
            if query_type in type_keywords:
                keywords = type_keywords[query_type]
                # 在内容中匹配
                content_match_count = sum(1 for kw in keywords if kw in content)
                # 在内容概括中匹配
                summary_match_count = sum(1 for kw in keywords if kw in summary)
                # 综合匹配 count
                match_count = content_match_count + summary_match_count
                bonus += min(match_count * 0.08, 0.2)  # 最多加0.2
            
            # 优先选择包含完整定义的内容
            if any(marker in content for marker in ['是指', '定义为', '是', '就是']) or \
               any(marker in summary for marker in ['是指', '定义为', '是', '就是']):
                bonus += 0.1
            
            # 优先选择长度适中的内容（100-800字）
            content_len = len(result.get('content', ''))
            if 100 <= content_len <= 800:
                bonus += 0.05
            elif content_len > 800:
                bonus += 0.03
            
            # 优先选择有内容概括的结果
            if summary:
                bonus += 0.05
            
            # 优先选择包含查询关键词的结果
            query_keywords = self._extract_keywords(query)
            keyword_match_count = sum(1 for kw in query_keywords if kw.lower() in content)
            bonus += min(keyword_match_count * 0.05, 0.15)
            
            # 确保分数在合理范围内
            result['final_score'] = min(base_score + bonus, 1.0)
        
        return results
    

    
    def _apply_domain_rules(self, query: str, results: List[Dict]) -> List[Dict]:
        """应用领域规则加权
        
        根据查询类型和领域知识调整结果权重
        
        Args:
            query: 查询文本
            results: 结果列表
            
        Returns:
            加权后的结果列表
        """
        query_type = self._classify_query_type(query)
        query_lower = query.lower()
        
        # 定义问题类型相关的关键词
        type_keywords = {
            'concept': ['定义', '概念', '是什么', '含义', 'meaning', 'define'],
            'comparison': ['区别', '不同', '对比', '比较', 'difference', 'compare'],
            'application': ['使用', '应用', '如何', 'how to', 'apply'],
            'sql': ['sql', '查询', 'select', 'insert', 'update', 'delete']
        }
        
        for result in results:
            content = result.get('content', '').lower()
            summary = result.get('metadata', {}).get('content_summary', '').lower()
            base_score = result.get('final_score', result.get('score', 0.0))
            bonus = 0.0
            
            # 根据查询类型加权
            if query_type in type_keywords:
                keywords = type_keywords[query_type]
                # 在内容中匹配
                content_match_count = sum(1 for kw in keywords if kw in content)
                # 在内容概括中匹配
                summary_match_count = sum(1 for kw in keywords if kw in summary)
                # 综合匹配 count
                match_count = content_match_count + summary_match_count
                bonus += min(match_count * 0.05, 0.15)  # 最多加0.15
            
            # 优先选择包含完整定义的内容
            if any(marker in content for marker in ['是指', '定义为', '是', '就是']) or \
               any(marker in summary for marker in ['是指', '定义为', '是', '就是']):
                bonus += 0.05
            
            # 优先选择长度适中的内容（100-500字）
            content_len = len(result.get('content', ''))
            if 100 <= content_len <= 500:
                bonus += 0.03
            
            # 优先选择有内容概括的结果
            if summary:
                bonus += 0.02
            
            result['final_score'] = min(base_score + bonus, 1.0)
        
        return results
    
    def _get_related_concepts(self, keyword: str) -> List[str]:
        """获取相关概念
        
        基于领域知识返回与关键词相关的概念
        
        Args:
            keyword: 关键词
            
        Returns:
            相关概念列表
        """
        # 领域知识映射
        concept_relations = {
            '数据库': ['数据库系统', 'DBMS', '数据模型', '关系数据库'],
            'SQL': ['结构化查询语言', '查询', '数据操作', 'DDL', 'DML'],
            '事务': ['ACID', '原子性', '一致性', '隔离性', '持久性', '并发控制'],
            '索引': ['B树', '哈希索引', '查询优化', '性能优化'],
            '范式': ['第一范式', '第二范式', '第三范式', '规范化', '数据冗余'],
            '主键': ['唯一标识', '外键', '约束', '数据完整性'],
            '外键': ['主键', '引用完整性', '表关联', '级联操作'],
            '并发': ['锁', '死锁', '隔离级别', 'MVCC']
        }
        
        return concept_relations.get(keyword, [])
    
    # 数据库课程相关关键词（用于语义筛选）
    _DATABASE_KEYWORDS = {
        'transaction', 'acid', 'index', 'sql', 'database', 'normalization', '范式',
        'relation', 'join', 'query', 'table', 'schema', 'lock', 'concurrency',
        'recovery', 'rollback', 'commit', 'primary', 'foreign', 'key', 'constraint',
        'view', 'trigger', 'stored', 'procedure', 'cursor', 'optimization', 
        'performance', 'cache', 'buffer', 'log', 'backup', 'nosql', 'mongodb', 
        'redis', 'mysql', 'postgresql', 'oracle', 'sqlserver'
    }
    
    # 问题类型关键词
    _QUESTION_TYPES = {
        '概念': ['定义', '什么是', '概念', '含义', '解释', '理解'],
        '比较': ['区别', '对比', '不同', '差异', '比较'],
        '应用': ['如何', '怎样', '应用', '使用', '实现', '创建'],
        '原理': ['原理', '机制', '如何实现', '底层', '本质'],
        '问题': ['问题', '故障', '错误', '解决', '处理']
    }
    
    def _filter_irrelevant_content(self, query: str, results: List[Dict]) -> List[Dict]:
        """使用相关性分析筛选无关内容
        
        Args:
            query: 用户查询
            results: 待筛选的结果
            
        Returns:
            筛选后的结果
        """
        if not results:
            return results
        
        filtered = []
        query_lower = query.lower()
        
        for result in results:
            content = result.get('content', '').lower()
            score = result.get('score', 0)
            
            # 应用相关性分析规则
            relevance_score = self._analyze_relevance(query_lower, content, result)
            
            # 根据相关性分数决定是否保留
            if relevance_score >= 0.3:
                result['relevance_score'] = relevance_score
                filtered.append(result)
            else:
                print(f"[INFO] 过滤低相关性内容 (分数: {relevance_score:.2f})")
        
        # 如果过滤后结果太少，放宽条件（但仍然保持最低质量要求）
        if len(filtered) < 2 and len(results) > 0:
            # 收集所有未被过滤的结果，按相关性排序
            candidates = []
            for result in results:
                if result not in filtered:
                    content = result.get('content', '').lower()
                    relevance_score = self._analyze_relevance(query_lower, content, result)
                    result['relevance_score'] = relevance_score
                    # 即使放宽条件，也要求至少有一定相关性（阈值的60%）
                    if relevance_score >= 0.18:  # 0.3 * 0.6
                        candidates.append((relevance_score, result))
            
            # 按相关性排序并取前几个
            candidates.sort(key=lambda x: x[0], reverse=True)
            for _, result in candidates[:min(2, len(candidates))]:
                if result not in filtered:
                    filtered.append(result)
        
        return filtered
    
    def _analyze_relevance(self, query: str, content: str, result: Dict) -> float:
        """分析内容与查询的相关性（语义层面）
        
        Args:
            query: 用户查询（小写）
            content: 内容文本（小写）
            result: 结果字典
            
        Returns:
            相关性分数（0-1）
        """
        score = 0.0
        weights = {
            'semantic': 0.35,      # 语义相似度
            'keyword': 0.25,       # 关键词匹配
            'domain': 0.20,        # 领域相关性
            'structure': 0.10,     # 结构化信息
            'existing': 0.10       # 已有分数
        }
        
        # 1. 语义相似度
        semantic_score = self._calculate_semantic_similarity(query, content)
        score += semantic_score * weights['semantic']
        logger.debug(f"[DEBUG] 语义相似度: {semantic_score:.4f}")
        
        # 2. 关键词匹配
        keyword_score = self._calculate_keyword_match(query, content)
        score += keyword_score * weights['keyword']
        logger.debug(f"[DEBUG] 关键词匹配: {keyword_score:.4f}")
        
        # 3. 领域相关性检查
        domain_score = self._check_domain_relevance(query, content)
        score += domain_score * weights['domain']
        logger.debug(f"[DEBUG] 领域相关性: {domain_score:.4f}")
        
        # 4. 结构化信息匹配
        structure_score = self._match_structured_info(query, result)
        score += structure_score * weights['structure']
        logger.debug(f"[DEBUG] 结构化匹配: {structure_score:.4f}")
        
        # 5. 已有分数
        existing_score = result.get('score', 0.5)
        score += existing_score * weights['existing']
        logger.debug(f"[DEBUG] 已有分数: {existing_score:.4f}")
        
        final_score = min(1.0, max(0.0, score))
        logger.debug(f"[DEBUG] 综合相关度: {final_score:.4f}")
        return final_score
    
    def _extract_concepts(self, text: str) -> set:
        """从文本中提取重要概念"""
        concepts = set()
        
        # 检查数据库相关关键词
        for keyword in self._DATABASE_KEYWORDS:
            if keyword in text:
                concepts.add(keyword)
        
        # 检查问题类型
        for q_type, keywords in self._QUESTION_TYPES.items():
            for kw in keywords:
                if kw in text:
                    concepts.add(q_type)
        
        return concepts
    
    def _calculate_keyword_match(self, query: str, content: str) -> float:
        """计算关键词匹配分数"""
        import jieba
        
        query_tokens = set(jieba.lcut(query))
        content_tokens = set(jieba.lcut(content))
        
        if not query_tokens:
            return 0.0
        
        # 精确匹配
        exact_overlap = query_tokens & content_tokens
        if exact_overlap:
            return len(exact_overlap) / len(query_tokens)
        
        # 模糊匹配（子字符串）
        match_count = 0
        for token in query_tokens:
            if any(token in content_token or content_token in token for content_token in content_tokens):
                match_count += 1
        
        return match_count / len(query_tokens)
    
    def _check_domain_relevance(self, query: str, content: str) -> float:
        """检查内容是否与数据库课程领域相关
        
        如果查询和内容都与数据库相关，则给予高分
        如果只有一方相关，则给予中等分数
        如果都不相关，则给予低分
        """
        query_has_db_keyword = any(kw in query for kw in self._DATABASE_KEYWORDS)
        content_has_db_keyword = any(kw in content for kw in self._DATABASE_KEYWORDS)
        
        if query_has_db_keyword and content_has_db_keyword:
            return 1.0
        elif query_has_db_keyword or content_has_db_keyword:
            return 0.5
        else:
            return 0.8  # 非数据库问题，允许更宽松的匹配
    
    def _match_structured_info(self, query: str, result: Dict) -> float:
        """匹配结构化信息（元数据）"""
        score = 0.0
        metadata = result.get('metadata', {})
        
        # 关键词匹配
        keywords = metadata.get('keywords', [])
        if keywords:
            query_lower = query.lower()
            if isinstance(keywords, str):
                keywords = [keywords]
            match_count = sum(1 for kw in keywords if kw.lower() in query_lower)
            score += min(0.5, match_count / len(keywords))
        
        # 章节匹配
        chapter = metadata.get('chapter')
        if chapter and str(chapter) in query:
            score += 0.3
        
        # 来源类型匹配
        source_type = result.get('type', '')
        if source_type and source_type.lower() in query:
            score += 0.2
        
        return min(1.0, score)
