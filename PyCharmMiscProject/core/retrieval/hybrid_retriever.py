import os
import sys
import io
import time
import numpy as np
import concurrent.futures
from typing import Dict, List, Any, Optional

# 设置UTF-8编码（修复终端乱码问题）
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
os.environ['PYTHONIOENCODING'] = 'utf-8'

from core.retrieval.enhanced_retriever import EnhancedRetriever
from core.database.structured_db import StructuredDBManager
from core.retrieval.sql_matcher import SQLMatcher
from core.retrieval.query_preprocessor import QueryPreprocessor
from core.retrieval.bm25_retriever import BM25Retriever
from core.retrieval.lightweight_reranker import get_lightweight_reranker, LightweightReranker
from core.retrieval.intent_aware_retrieval import get_intent_retrieval_enhancer, IntentAwareRetrievalEnhancer
from core.retrieval.cross_encoder_reranker import get_hybrid_cross_encoder_reranker, HybridCrossEncoderReranker, CrossEncoderConfig
from core.retrieval.deep_reranker import get_deep_reranker, DeepReranker
from config.config import settings

# 数据库课程相关关键词（用于语义筛选）
DATABASE_KEYWORDS = {
    'transaction', 'acid', 'index', 'sql', 'database', 'normalization', '范式',
    'relation', 'join', 'query', 'table', 'schema', 'lock', 'concurrency',
    'recovery', 'rollback', 'commit', 'primary', 'foreign', 'key', 'constraint',
    'view', 'trigger', 'stored', 'procedure', 'cursor', 'index', 'query',
    'optimization', 'performance', 'cache', 'buffer', 'log', 'backup',
    'nosql', 'mongodb', 'redis', 'mysql', 'postgresql', 'oracle', 'sqlserver'
}

# 问题类型关键词
QUESTION_TYPES = {
    '概念': ['定义', '什么是', '概念', '含义', '解释', '理解'],
    '比较': ['区别', '对比', '不同', '差异', '比较'],
    '应用': ['如何', '怎样', '应用', '使用', '实现', '创建'],
    '原理': ['原理', '机制', '如何实现', '底层', '本质'],
    '问题': ['问题', '故障', '错误', '解决', '处理']
}


class HybridRetriever:
    """混合检索器
    
    整合多种检索方式：
    1. 向量检索（ChromaDB）
    2. 结构化检索（MySQL）
    3. SQL匹配（LightGBM）
    4. 知识图谱检索
    5. BM25关键词检索
    
    增强功能：
    - 意图感知检索增强
    - Cross-Encoder混合重排序
    - 深度重排序（带性能评估）
    - 相关性分析和无关内容筛选
    """
    
    # 性能阈值配置
    DEEP_RERANKER_TIMEOUT = 15  # 深度重排序器超时时间（秒）
    
    def __init__(self, vector_store=None):
        """初始化混合检索器"""
        from core.database.vector_store import VectorStore
        if vector_store is None:
            vector_store = VectorStore()
        self.vector_retriever = EnhancedRetriever(vector_store=vector_store)
        
        # 直接使用SQLite结构化数据库
        try:
            self.structured_db = StructuredDBManager(use_sqlite=True)
            print("[INFO] 使用SQLite结构化数据库")
        except Exception as sqlite_error:
            print(f"[ERROR] SQLite结构化数据库初始化失败: {str(sqlite_error)}")
            print("[WARN] 将仅使用向量检索功能")
            self.structured_db = None
        
        self.sql_matcher = SQLMatcher()
        self.query_preprocessor = QueryPreprocessor()
        
        # 使用增强的知识图谱
        from core.knowledge.unified_knowledge_graph import get_unified_knowledge_graph
        self.knowledge_graph = get_unified_knowledge_graph()
        
        # 初始化 BM25 检索器
        self.bm25_retriever = BM25Retriever()
        
        # 初始化轻量级重排序器（包含奖惩机制）
        self.lightweight_reranker = get_lightweight_reranker()
        print("[INFO] 已加载 lightweight_reranker（包含奖惩机制和无关内容筛选）")
        
        # 初始化意图感知检索增强器
        self.intent_enhancer = get_intent_retrieval_enhancer()
        print("[INFO] 已加载 IntentAwareRetrievalEnhancer（意图感知检索增强）")
        
        # 初始化混合Cross-Encoder重排序器（继承轻量级重排序）
        self.cross_encoder_reranker = None
        try:
            cross_encoder_config = CrossEncoderConfig(
                model_name='cross-encoder/ms-marco-MiniLM-L-6-v2',
                batch_size=16,
                max_length=512,
                fallback_to_lightweight=True,
                top_k_candidates=15
            )
            self.cross_encoder_reranker = get_hybrid_cross_encoder_reranker(
                cross_encoder_config=cross_encoder_config
            )
            print("[INFO] 已加载 HybridCrossEncoderReranker（混合Cross-Encoder重排序）")
        except Exception as e:
            print(f"[WARN] HybridCrossEncoderReranker 加载失败: {str(e)}，将使用轻量级重排序器")
        
        # 初始化深度重排序器（延迟加载，首次使用时加载）
        self.deep_reranker: Optional[DeepReranker] = None
        self.deep_reranker_available = False
        self.deep_reranker_load_time = float('inf')
        
        # 当前使用的重排序器
        self.reranker = self.lightweight_reranker
        
        # 权重配置（根据可用的检索源动态调整）
        if self.structured_db is None:
            self.weights = {
                'vector': 0.5,      # 向量检索权重
                'bm25': 0.3,        # BM25 关键词匹配权重
                'structured': 0.0,  # 结构化检索权重
                'sql': 0.0,          # SQL匹配权重
                'knowledge_graph': 0.2  # 知识图谱权重
            }
            print("[WARN] 检索权重调整：向量(0.5) + BM25(0.3) + 知识图谱(0.2)")
        else:
            # 优化权重配置：提高向量检索权重，加强相关性
            self.weights = {
                'vector': 0.5,      # 向量检索权重（提高，更精准）
                'bm25': 0.25,       # BM25 关键词匹配权重
                'structured': 0.1,  # 结构化检索权重
                'sql': 0.05,         # SQL匹配权重
                'knowledge_graph': 0.1  # 知识图谱权重
            }
            print("[INFO] 检索权重配置：向量(0.5) + BM25(0.25) + 结构化(0.1) + SQL(0.05) + 知识图谱(0.1)")
        
        # 基于查询类型的动态权重配置（加强知识图谱融合）
        self.query_type_weights = {
            'sql_programming': {
                'vector': 0.35,      # 向量检索权重
                'bm25': 0.0,        # BM25 关键词匹配权重
                'structured': 0.2,   # 结构化检索权重（提高）
                'sql': 0.3,          # SQL匹配权重
                'knowledge_graph': 0.15  # 知识图谱权重（提高）
            },
            'concept': {
                'vector': 0.4,       # 向量检索权重
                'bm25': 0.0,        # BM25 关键词匹配权重
                'structured': 0.1,   # 结构化检索权重
                'sql': 0.0,          # SQL匹配权重
                'knowledge_graph': 0.5  # 大幅提高知识图谱权重（概念查询更依赖知识图谱）
            },
            'comparison': {
                'vector': 0.45,      # 向量检索权重
                'bm25': 0.0,        # BM25 关键词匹配权重
                'structured': 0.1,   # 结构化检索权重
                'sql': 0.0,          # SQL匹配权重
                'knowledge_graph': 0.45  # 大幅提高知识图谱权重（比较查询依赖知识图谱关系）
            },
            'explanation': {
                'vector': 0.4,       # 向量检索权重
                'bm25': 0.0,        # BM25 关键词匹配权重
                'structured': 0.1,   # 结构化检索权重
                'sql': 0.05,         # SQL匹配权重
                'knowledge_graph': 0.45  # 大幅提高知识图谱权重（解释查询依赖知识图谱）
            },
            'practice': {
                'vector': 0.35,      # 向量检索权重
                'bm25': 0.0,        # BM25 关键词匹配权重
                'structured': 0.4,   # 结构化检索权重（实践查询更依赖结构化数据）
                'sql': 0.15,         # SQL匹配权重
                'knowledge_graph': 0.1   # 知识图谱权重
            },
            'example': {
                'vector': 0.45,      # 向量检索权重
                'bm25': 0.0,        # BM25 关键词匹配权重
                'structured': 0.25,  # 结构化检索权重（示例查询需要结构化数据）
                'sql': 0.2,          # SQL匹配权重
                'knowledge_graph': 0.1   # 知识图谱权重
            },
            'application': {
                'vector': 0.45,      # 向量检索权重
                'bm25': 0.0,        # BM25 关键词匹配权重
                'structured': 0.25,  # 结构化检索权重
                'sql': 0.2,          # SQL匹配权重
                'knowledge_graph': 0.1   # 知识图谱权重
            }
        }
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> Dict[str, Any]:
        """执行混合检索
        
        Args:
            query: 用户查询
            top_k: 返回结果数量
            **kwargs: 其他参数（包含意图信息等）
            
        Returns:
            检索结果字典
        """
        start_time = time.time()
        
        # 预处理查询
        processed_query = self.query_preprocessor.preprocess(query)
        
        # 根据查询类型动态调整权重
        query_type = processed_query.query_type
        current_weights = self.query_type_weights.get(query_type, self.weights)
        
        # 获取意图信息（用于意图感知检索增强）
        intent_info = self._extract_intent_info(processed_query, kwargs)
        
        # 并行执行多种检索，提高速度
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            # 提交所有检索任务
            vector_future = executor.submit(self._vector_retrieval, processed_query)
            bm25_future = executor.submit(self._bm25_retrieval, processed_query)
            structured_future = executor.submit(self._structured_retrieval, processed_query)
            sql_future = executor.submit(self._sql_retrieval, processed_query)
            kg_future = executor.submit(self._knowledge_graph_retrieval, processed_query)
            
            # 获取所有检索结果
            vector_results = vector_future.result()
            bm25_results = bm25_future.result()
            structured_results = structured_future.result()
            sql_results = sql_future.result()
            kg_results = kg_future.result()
        
        # 融合结果
        fused_results = self._fuse_results(
            vector_results,
            bm25_results,
            structured_results,
            sql_results,
            kg_results,
            current_weights
        )
        
        # 排序并选择Top-K（传递扩展关键词用于关键词匹配评分）
        intermediate_results = self._sort_and_select(fused_results, top_k * 2, processed_query.expanded_keywords)
        
        # 步骤1: 使用意图感知检索增强器进行筛选和重排序
        if intermediate_results and self.intent_enhancer:
            enhanced_result = self.intent_enhancer.enhance_retrieval(intermediate_results, intent_info)
            intermediate_results = enhanced_result['results'][:top_k * 2]
            print(f"[INFO] 意图感知增强完成，过滤后剩余 {len(intermediate_results)} 个结果")
        
        # 步骤2: 使用轻量级重排序器进行初步筛选（包含奖惩机制）
        if intermediate_results:
            intermediate_results = self.lightweight_reranker.rerank(query, intermediate_results, top_k * 2)
            print(f"[INFO] 轻量级重排序完成，剩余 {len(intermediate_results)} 个结果")
        
        # 步骤3: 使用Cross-Encoder重排序器（如果可用）
        final_results = intermediate_results
        if intermediate_results and self.cross_encoder_reranker:
            try:
                cross_start = time.time()
                final_results = self.cross_encoder_reranker.rerank(query, intermediate_results, top_k)
                cross_time = time.time() - cross_start
                print(f"[INFO] Cross-Encoder重排序完成，耗时 {cross_time:.2f}秒")
            except Exception as e:
                print(f"[WARN] Cross-Encoder重排序失败: {str(e)}，使用轻量级重排序结果")
        
        # 步骤4: 使用深度重排序器进行最终排序（如果可用且性能允许）
        rerank_method = 'lightweight'
        if final_results:
            deep_result = self._try_deep_rerank(query, final_results, top_k)
            if deep_result is not None:
                final_results = deep_result
                rerank_method = 'deep'
            elif self.cross_encoder_reranker:
                rerank_method = 'cross_encoder'
        
        # 步骤5: 使用相关性分析筛选无关内容
        final_results = self._filter_irrelevant_content(query, final_results)
        
        # 构建返回结果
        execution_time = time.time() - start_time
        
        return {
            'query': query,
            'processed_query': {
                'cleaned_query': processed_query.cleaned_query,
                'query_type': processed_query.query_type,
                'keywords': processed_query.keywords,
                'expanded_keywords': processed_query.expanded_keywords,
                'language': processed_query.language
            },
            'results': final_results,
            'total_candidates': len(fused_results),
            'execution_time': execution_time,
            'retrieval_sources': {
                'vector': len(vector_results),
                'bm25': len(bm25_results),
                'structured': len(structured_results),
                'sql': len(sql_results),
                'knowledge_graph': len(kg_results)
            },
            'weights_used': current_weights,
            'intent_info': intent_info,
            'rerank_method': rerank_method,
            'enhancement_info': {
                'intent_enhanced': self.intent_enhancer is not None,
                'cross_encoder_used': self.cross_encoder_reranker is not None,
                'deep_reranker_used': rerank_method == 'deep'
            }
        }
    
    def _extract_intent_info(self, processed_query, kwargs) -> Dict[str, Any]:
        """从查询和参数中提取意图信息
        
        Args:
            processed_query: 处理后的查询
            kwargs: 额外参数
            
        Returns:
            意图信息字典
        """
        intent_info = {
            'primary_intent': processed_query.query_type,
            'secondary_intents': [],
            'domains': [],
            'complexity': 'medium'
        }
        
        # 从kwargs中获取额外的意图信息
        if 'intent_info' in kwargs:
            intent_info.update(kwargs['intent_info'])
        
        # 根据关键词推断领域
        domain_keywords = {
            'sql_basic': ['SELECT', 'FROM', 'WHERE', '查询', '基本', '基础'],
            'sql_query': ['JOIN', '子查询', 'GROUP BY', '连接', '聚合', '嵌套'],
            'transaction': ['事务', 'ACID', '并发', '锁', '隔离'],
            'normalization': ['范式', '规范化', '函数依赖', 'NF'],
            'index': ['索引', 'B树', '哈希', '性能'],
            'performance': ['性能', '优化', '执行计划', '调优'],
            'database_design': ['ER图', '实体', '关系', '设计']
        }
        
        query_lower = processed_query.cleaned_query.lower()
        for domain, keywords in domain_keywords.items():
            if any(keyword.lower() in query_lower for keyword in keywords):
                intent_info['domains'].append(domain)
        
        # 根据问题长度推断复杂度
        query_length = len(processed_query.cleaned_query)
        if query_length < 15:
            intent_info['complexity'] = 'simple'
        elif query_length > 50:
            intent_info['complexity'] = 'complex'
        
        return intent_info
    
    def _try_deep_rerank(self, query: str, results: List[Dict], top_k: int) -> Optional[List[Dict]]:
        """尝试使用深度重排序器，如果超时则返回None
        
        Args:
            query: 用户查询
            results: 待重排序的结果
            top_k: 返回结果数量
            
        Returns:
            重排序后的结果，如果超时或失败则返回None
        """
        # 如果深度重排序器不可用，尝试加载
        if not self.deep_reranker_available:
            self._load_deep_reranker()
        
        if not self.deep_reranker_available:
            return None
        
        # 记录开始时间
        start_time = time.time()
        
        try:
            # 执行深度重排序（带超时机制）
            final_results = self.deep_reranker.rerank(query, results, top_k)
            
            # 计算耗时
            elapsed = time.time() - start_time
            
            # 检查是否在超时时间内完成
            if elapsed < self.DEEP_RERANKER_TIMEOUT:
                print(f"[INFO] 深度重排序完成，耗时 {elapsed:.2f}秒 (< {self.DEEP_RERANKER_TIMEOUT}秒)")
                return final_results
            else:
                print(f"[WARN] 深度重排序超时 ({elapsed:.2f}秒 >= {self.DEEP_RERANKER_TIMEOUT}秒)，使用轻量级结果")
                return None
                
        except Exception as e:
            print(f"[WARN] 深度重排序失败: {str(e)}")
            return None
    
    def _load_deep_reranker(self):
        """加载深度重排序器（延迟加载）"""
        if self.deep_reranker_available:
            return
        
        print("[INFO] 正在加载深度重排序器...")
        load_start = time.time()
        
        try:
            self.deep_reranker = get_deep_reranker()
            self.deep_reranker_load_time = time.time() - load_start
            self.deep_reranker_available = True
            print(f"[INFO] 深度重排序器加载成功，耗时 {self.deep_reranker_load_time:.2f}秒")
        except Exception as e:
            print(f"[WARN] 深度重排序器加载失败: {str(e)}")
            self.deep_reranker_available = False
    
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
        
        # 如果过滤后结果太少，放宽条件
        if len(filtered) < 2 and len(results) > 0:
            for result in results:
                if result not in filtered:
                    content = result.get('content', '').lower()
                    relevance_score = self._analyze_relevance(query_lower, content, result)
                    result['relevance_score'] = relevance_score
                    filtered.append(result)
                    if len(filtered) >= 3:
                        break
        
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
        
        # 1. 语义相似度（使用简单但有效的方法）
        semantic_score = self._calculate_semantic_similarity(query, content)
        score += semantic_score * weights['semantic']
        print(f"[DEBUG] 语义相似度: {semantic_score:.4f}")
        
        # 2. 关键词匹配（改进版）
        keyword_score = self._calculate_keyword_match(query, content)
        score += keyword_score * weights['keyword']
        print(f"[DEBUG] 关键词匹配: {keyword_score:.4f}")
        
        # 3. 领域相关性检查（确保与数据库课程相关）
        domain_score = self._check_domain_relevance(query, content)
        score += domain_score * weights['domain']
        print(f"[DEBUG] 领域相关性: {domain_score:.4f}")
        
        # 4. 结构化信息匹配
        structure_score = self._match_structured_info(query, result)
        score += structure_score * weights['structure']
        print(f"[DEBUG] 结构化匹配: {structure_score:.4f}")
        
        # 5. 已有分数
        existing_score = result.get('score', 0.5)
        score += existing_score * weights['existing']
        print(f"[DEBUG] 已有分数: {existing_score:.4f}")
        
        final_score = min(1.0, max(0.0, score))
        print(f"[DEBUG] 综合相关度: {final_score:.4f}")
        return final_score
    
    def _calculate_semantic_similarity(self, query: str, content: str) -> float:
        """计算查询与内容的语义相似度
        
        使用词向量思想，计算共享概念的比例
        """
        import jieba
        
        # 使用结巴分词
        query_words = set(jieba.lcut(query))
        content_words = set(jieba.lcut(content))
        
        if not query_words:
            return 0.0
        
        # 计算词级别的重叠
        overlap = query_words & content_words
        if overlap:
            return len(overlap) / len(query_words)
        
        # 尝试基于重要概念的匹配
        query_concepts = self._extract_concepts(query)
        content_concepts = self._extract_concepts(content)
        
        if query_concepts:
            concept_overlap = query_concepts & content_concepts
            return len(concept_overlap) / len(query_concepts)
        
        return 0.0
    
    def _extract_concepts(self, text: str) -> set:
        """从文本中提取重要概念"""
        concepts = set()
        
        # 检查数据库相关关键词
        for keyword in DATABASE_KEYWORDS:
            if keyword in text:
                concepts.add(keyword)
        
        # 检查问题类型
        for q_type, keywords in QUESTION_TYPES.items():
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
        query_has_db_keyword = any(kw in query for kw in DATABASE_KEYWORDS)
        content_has_db_keyword = any(kw in content for kw in DATABASE_KEYWORDS)
        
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
    
    def _bm25_retrieval(self, processed_query: Any) -> List[Dict]:
        """执行 BM25 关键词匹配检索
        
        Args:
            processed_query: 处理后的查询
            
        Returns:
            BM25 检索结果
        """
        try:
            # 获取所有文档
            all_documents = self.vector_retriever.vector_store.get_all_documents()
            
            if not all_documents:
                return []
            
            # 索引文档
            self.bm25_retriever.index_documents(all_documents)
            
            # 构建查询
            queries = [processed_query.cleaned_query]
            
            # 添加扩展关键词查询
            if hasattr(processed_query, 'expanded_keywords') and processed_query.expanded_keywords:
                cn_keywords, en_keywords = self._separate_keywords_by_language(
                    processed_query.expanded_keywords
                )
                
                if cn_keywords:
                    cn_query = ' '.join(cn_keywords[:4])
                    queries.append(cn_query)
                
                if en_keywords:
                    en_query = ' '.join(en_keywords[:4])
                    queries.append(en_query)
            
            # 执行 BM25 检索
            all_results = []
            for query in queries[:3]:
                results = self.bm25_retriever.retrieve(query, top_k=10)
                all_results.extend(results)
            
            # 去重
            seen_content = set()
            unique_results = []
            for result in all_results:
                content_key = result['content'][:200].strip().lower()
                if content_key not in seen_content:
                    seen_content.add(content_key)
                    unique_results.append(result)
            
            # 按分数排序
            unique_results.sort(key=lambda x: x['score'], reverse=True)
            
            return unique_results[:15]  # 返回前15个结果
        except Exception as e:
            print(f"BM25 检索失败: {str(e)}")
            return []
    
    def _vector_retrieval(self, processed_query: Any) -> List[Dict]:
        """执行向量检索（使用扩展查询和中英文关键词分开检索）
        
        Args:
            processed_query: 处理后的查询
            
        Returns:
            向量检索结果
        """

        try:
            # 收集所有查询变体
            all_queries = []
            
            # 1. 原始查询
            all_queries.append(processed_query.cleaned_query)
            
            # 2. 分离中英文关键词并分别组合查询
            if hasattr(processed_query, 'expanded_keywords') and processed_query.expanded_keywords:
                cn_keywords, en_keywords = self._separate_keywords_by_language(
                    processed_query.expanded_keywords
                )
                
                # 中文关键词组合查询
                if cn_keywords:
                    cn_query = ' '.join(cn_keywords[:4])
                    if cn_query != processed_query.cleaned_query and cn_query not in all_queries:
                        all_queries.append(cn_query)
                
                # 英文关键词组合查询
                if en_keywords:
                    en_query = ' '.join(en_keywords[:4])
                    if en_query != processed_query.cleaned_query and en_query not in all_queries:
                        all_queries.append(en_query)
                
                # 3. 从知识图谱获取相关概念并添加查询
                related_concepts = self._get_related_concepts_from_kg(
                    processed_query.keywords
                )
                if related_concepts:
                    kg_query = ' '.join(related_concepts[:3])
                    if kg_query not in all_queries:
                        all_queries.append(kg_query)
            
            # 对每个查询进行检索并收集结果
            all_results = []
            for query in all_queries[:4]:  # 最多使用4个查询变体
                try:
                    vector_result = self.vector_retriever.retrieve(
                        query,
                        top_k=15
                    )
                    
                    for item in vector_result['results']:
                        # 降低阈值到0.4，让更多结果进入候选池
                        if item['score'] >= 0.4:
                            all_results.append({
                                'content': item['content'],
                                'metadata': item['metadata'],
                                'score': item['score'],
                                'source': 'vector',
                                'type': 'document',
                                'query_used': query
                            })
                except Exception as inner_e:
                    print(f"扩展查询检索失败 '{query}': {str(inner_e)}")
                    continue
            
            # 融合结果：去重并选择最高分数
            fused_results = self._fuse_vector_results(all_results)
            
            return fused_results
        except Exception as e:
            print(f"向量检索失败: {str(e)}")
            return []
    
    def _separate_keywords_by_language(self, keywords: List[str]) -> tuple:
        """将关键词按中英文分离
        
        Args:
            keywords: 关键词列表
            
        Returns:
            (中文关键词列表, 英文关键词列表)
        """
        cn_keywords = []
        en_keywords = []
        
        for keyword in keywords:
            # 检查是否包含中文字符
            has_chinese = any('\u4e00' <= c <= '\u9fff' for c in keyword)
            # 检查是否包含英文字符
            has_english = any(c.isascii() and c.isalpha() for c in keyword)
            
            if has_chinese:
                cn_keywords.append(keyword)
            elif has_english:
                en_keywords.append(keyword)
            else:
                # 其他字符（如数字）根据上下文决定
                cn_keywords.append(keyword)
        
        return cn_keywords, en_keywords
    
    def _get_related_concepts_from_kg(self, keywords: List[str]) -> List[str]:
        """从知识图谱获取相关概念
        
        Args:
            keywords: 关键词列表
            
        Returns:
            相关概念列表
        """
        related_concepts = []
        
        try:
            if self.knowledge_graph:
                for keyword in keywords[:2]:  # 只处理前2个关键词
                    # 使用知识图谱获取相关概念
                    concepts = self.knowledge_graph.get_related_concepts(keyword, depth=1)
                    if concepts:
                        related_concepts.extend(concepts[:3])
                    
                    # 获取实体别名
                    aliases = self.knowledge_graph.entity_aliases.get(keyword, [])
                    if aliases:
                        related_concepts.extend(aliases[:2])
        except Exception as e:
            print(f"知识图谱检索相关概念失败: {str(e)}")
        
        return list(set(related_concepts))  # 去重
    
    def _select_key_expanded_terms(self, keywords: List[str], expanded_keywords: List[str], max_terms: int = 3) -> List[str]:
        """选择最重要的扩展关键词
        
        Args:
            keywords: 原始关键词
            expanded_keywords: 扩展关键词列表
            max_terms: 最大选择数量
            
        Returns:
            选择的关键词列表
        """
        if not expanded_keywords:
            return []
        
        # 优先选择与原始关键词直接相关的扩展词
        key_terms = []
        
        # 1. 首先添加包含原始关键词的组合
        for keyword in keywords[:2]:  # 只考虑前2个最重要的关键词
            # 查找包含该关键词的扩展词
            for expanded in expanded_keywords:
                if keyword in expanded and expanded not in key_terms:
                    key_terms.append(expanded)
                    if len(key_terms) >= max_terms:
                        return key_terms
        
        # 2. 添加其他重要的扩展词（长度适中，避免过长）
        for expanded in expanded_keywords:
            if expanded not in key_terms and 5 <= len(expanded) <= 30:
                key_terms.append(expanded)
                if len(key_terms) >= max_terms:
                    break
        
        return key_terms
    
    def _fuse_vector_results(self, results: List[Dict]) -> List[Dict]:
        """融合向量检索结果（去重并选择最高分数）
        
        Args:
            results: 所有检索结果
            
        Returns:
            融合后的结果
        """
        if not results:
            return []
        
        # 按内容去重，保留最高分数
        content_dict = {}
        for result in results:
            content_key = result['content'][:200].strip().lower()
            
            if content_key in content_dict:
                # 保留更高分数的结果
                if result['score'] > content_dict[content_key]['score']:
                    content_dict[content_key] = result
            else:
                content_dict[content_key] = result
        
        # 转换为列表并排序
        fused_results = list(content_dict.values())
        fused_results.sort(key=lambda x: x['score'], reverse=True)
        
        return fused_results[:15]  # 返回前15个结果
    
    def _structured_retrieval(self, processed_query: Any) -> List[Dict]:
        """执行结构化检索
        
        Args:
            processed_query: 处理后的查询
            
        Returns:
            结构化检索结果
        """
        if self.structured_db is None:
            return []
        
        try:
            # 搜索练习题
            exercise_results = self.structured_db.search_exercises(
                processed_query.cleaned_query,
                limit=5  # 减少返回结果数量，提高速度
            )
            
            # 搜索SQL示例
            sql_results = self.structured_db.search_sql_examples(
                processed_query.cleaned_query,
                limit=5  # 减少返回结果数量，提高速度
            )
            
            results = []
            
            # 处理练习题结果
            for exercise in exercise_results:
                content = f"问题: {exercise['question_text']}\n"
                if exercise['answer']:
                    content += f"答案: {exercise['answer']}\n"
                content += f"类型: {exercise['exercise_type']}\n"
                content += f"难度: {exercise['difficulty']}"
                
                results.append({
                    'content': content,
                    'metadata': {
                        'id': exercise['id'],
                        'chapter': exercise['chapter'],
                        'type': exercise['exercise_type'],
                        'source_file': exercise['source_file']
                    },
                    'score': 0.8,  # 结构化检索默认分数
                    'source': 'structured',
                    'type': 'exercise'
                })
            
            # 处理SQL示例结果
            for example in sql_results:
                content = f"SQL示例: {example['sql_text']}\n"
                if example['description']:
                    content += f"描述: {example['description']}\n"
                content += f"类别: {example['category']}\n"
                if example['difficulty']:
                    content += f"难度: {example['difficulty']}"
                
                results.append({
                    'content': content,
                    'metadata': {
                        'id': example['id'],
                        'chapter': example['chapter'],
                        'category': example['category'],
                        'source_file': example['source_file']
                    },
                    'score': 0.7,  # 结构化检索默认分数
                    'source': 'structured',
                    'type': 'sql_example'
                })
            
            return results
        except Exception as e:
            print(f"结构化检索失败: {str(e)}")
            return []
    
    def _sql_retrieval(self, processed_query: Any) -> List[Dict]:
        """执行SQL匹配检索
        
        只对SQL编程相关的问题和SQL编写解析进行匹配，其他问题不匹配。
        
        Args:
            processed_query: 处理后的查询
            
        Returns:
            SQL匹配结果
        """
        if self.structured_db is None:
            return []
            
        try:
            # 检查是否是SQL编程相关问题
            # 定义SQL编程相关的关键词
            sql_programming_keywords = [
                'sql', 'select', 'insert', 'update', 'delete', 'create', 'alter', 'drop',
                'from', 'where', 'join', 'inner join', 'left join', 'right join', 'full join',
                'group by', 'order by', 'having', 'distinct', 'union', 'intersect', 'except',
                '子查询', '嵌套查询', '聚合函数', '视图', '索引', '存储过程', '触发器',
                '如何写', '怎么写', '编写', '语法', '语句'
            ]
            
            # 检查查询中是否包含SQL编程关键词
            query_lower = processed_query.cleaned_query.lower()
            has_sql_keyword = any(keyword.lower() in query_lower for keyword in sql_programming_keywords)
            
            # 检查是否是SQL编写相关问题
            sql_writing_patterns = [
                '如何', '怎么', '怎样', '编写', '写', '创建', '设计',
                '查询', '检索', '统计', '计算', '排序', '分组', '过滤'
            ]
            has_writing_pattern = any(pattern in query_lower for pattern in sql_writing_patterns)
            
            # 排除非SQL编程问题（如概念性问题）
            concept_patterns = [
                '什么是', '什么叫', '什么是', '定义', '概念', '原理', '特点', '优缺点',
                '为什么', '作用', '功能', '意义', '区别', '比较'
            ]
            is_concept_question = any(pattern in query_lower for pattern in concept_patterns)
            
            # 只有当查询包含SQL编程关键词且不是纯概念问题时才进行SQL匹配
            if not has_sql_keyword or (is_concept_question and not has_writing_pattern):
                return []
            
            # 获取SQL示例
            sql_examples = self.structured_db.get_sql_examples(limit=10)  # 减少返回结果数量，提高速度
            
            results = []
            for example in sql_examples:
                # 使用SQL匹配器计算相似度
                similarity = self.sql_matcher.match_sql(
                    processed_query.cleaned_query,
                    example['sql_text']
                )
                
                if similarity > 0.5:  # 提高相似度阈值，确保只有高相关性结果
                    content = f"SQL示例: {example['sql_text']}\n"
                    if example['description']:
                        content += f"描述: {example['description']}\n"
                    content += f"类别: {example['category']}\n"
                    if example['difficulty']:
                        content += f"难度: {example['difficulty']}"
                    
                    results.append({
                        'content': content,
                        'metadata': {
                            'id': example['id'],
                            'chapter': example['chapter'],
                            'category': example['category'],
                            'source_file': example['source_file']
                        },
                        'score': similarity,
                        'source': 'sql',
                        'type': 'sql_match'
                    })
            
            # 按相似度排序
            results.sort(key=lambda x: x['score'], reverse=True)
            return results[:10]  # 取前10个
            
        except Exception as e:
            print(f"SQL检索失败: {str(e)}")
            return []
    
    def _knowledge_graph_retrieval(self, processed_query: Any) -> List[Dict]:
        """执行知识图谱检索（加强与向量检索的融合）
        
        Args:
            processed_query: 处理后的查询
            
        Returns:
            知识图谱检索结果
        """
        try:
            # 1. 使用原始查询进行知识图谱检索
            kg_results = self.knowledge_graph.search(processed_query.cleaned_query, top_k=10)
            
            # 2. 使用扩展关键词进行补充检索
            expanded_results = []
            if hasattr(processed_query, 'expanded_keywords') and processed_query.expanded_keywords:
                # 选择最重要的2个扩展关键词进行补充检索
                key_terms = self._select_key_expanded_terms(
                    processed_query.keywords,
                    processed_query.expanded_keywords,
                    max_terms=2
                )
                for term in key_terms[:2]:
                    try:
                        term_results = self.knowledge_graph.search(term, top_k=5)
                        expanded_results.extend(term_results)
                    except Exception:
                        continue
            
            # 3. 融合结果
            all_kg_results = kg_results + expanded_results
            
            # 4. 去重并选择最高分数
            content_dict = {}
            for result in all_kg_results:
                content_key = result['content'][:150].strip().lower()
                score = result['score']
                
                if content_key in content_dict:
                    if score > content_dict[content_key]['score']:
                        content_dict[content_key] = result
                else:
                    content_dict[content_key] = result
            
            # 5. 构建最终结果
            results = []
            for content_key, result in content_dict.items():
                score = result['score']
                # 提高知识图谱检索的阈值，确保高质量
                if score >= 0.65:
                    # 增强元数据，添加语义信息
                    metadata = result.get('metadata', {})
                    metadata['source'] = 'knowledge_graph'
                    metadata['entity_type'] = metadata.get('type', 'concept')
                    
                    results.append({
                        'content': result['content'],
                        'metadata': metadata,
                        'score': score,
                        'source': 'knowledge_graph',
                        'type': 'entity'
                    })
            
            # 6. 按分数排序并返回前12个
            results.sort(key=lambda x: x['score'], reverse=True)
            return results[:12]
            
        except Exception as e:
            print(f"知识图谱检索失败: {str(e)}")
            return []
    
    def _fuse_results(self, vector_results: List[Dict],
                     bm25_results: List[Dict],
                     structured_results: List[Dict],
                     sql_results: List[Dict],
                     kg_results: List[Dict],
                     weights: Dict[str, float]) -> List[Dict]:
        """融合多种检索结果（基于绝对阈值的评分体系）
        
        Args:
            vector_results: 向量检索结果
            bm25_results: BM25 关键词匹配结果
            structured_results: 结构化检索结果
            sql_results: SQL匹配结果
            kg_results: 知识图谱检索结果
            weights: 当前使用的权重配置
            
        Returns:
            融合后的结果
        """
        # 使用基于绝对阈值的评分体系，而非相对归一化
        vector_results = self._apply_absolute_scoring(vector_results, 'vector')
        bm25_results = self._apply_absolute_scoring(bm25_results, 'bm25')
        structured_results = self._apply_absolute_scoring(structured_results, 'structured')
        sql_results = self._apply_absolute_scoring(sql_results, 'sql')
        kg_results = self._apply_absolute_scoring(kg_results, 'knowledge_graph')
        
        # 为不同来源的结果添加权重
        for result in vector_results:
            result['weighted_score'] = result['absolute_score'] * weights['vector']
        
        for result in bm25_results:
            result['weighted_score'] = result['absolute_score'] * weights['bm25']
        
        for result in structured_results:
            result['weighted_score'] = result['absolute_score'] * weights['structured']
        
        for result in sql_results:
            result['weighted_score'] = result['absolute_score'] * weights['sql']
        
        for result in kg_results:
            result['weighted_score'] = result['absolute_score'] * weights['knowledge_graph']
        
        # 合并所有结果
        all_results = vector_results + bm25_results + structured_results + sql_results + kg_results
        
        # 智能去重
        unique_results = self._smart_deduplicate(all_results)
        
        # 添加多样性分数
        unique_results = self._add_diversity_score(unique_results)
        
        return unique_results
    
    def _apply_absolute_scoring(self, results: List[Dict], source_type: str) -> List[Dict]:
        """应用基于绝对阈值的评分体系
        
        Args:
            results: 结果列表
            source_type: 来源类型（vector, structured, sql, knowledge_graph）
            
        Returns:
            应用绝对评分后的结果列表
        """
        if not results:
            return results
        
        # 根据来源类型设置不同的评分参数
        scoring_params = {
            'vector': {'base_threshold': 0.6, 'max_raw_score': 1.0, 'quality_weight': 0.3},
            'bm25': {'base_threshold': 0.5, 'max_raw_score': 10.0, 'quality_weight': 0.3},
            'structured': {'base_threshold': 0.5, 'max_raw_score': 0.8, 'quality_weight': 0.4},
            'sql': {'base_threshold': 0.5, 'max_raw_score': 1.0, 'quality_weight': 0.3},
            'knowledge_graph': {'base_threshold': 0.6, 'max_raw_score': 1.0, 'quality_weight': 0.3}
        }
        
        params = scoring_params.get(source_type, scoring_params['vector'])
        
        for result in results:
            raw_score = result.get('score', 0)
            
            # 特殊处理 BM25 分数（通常较大）
            if source_type == 'bm25':
                # BM25 分数通常是正的，范围可能较大
                if raw_score >= 1.0:
                    base_score = min(1.0, 0.5 + (raw_score / 20.0))
                else:
                    base_score = raw_score * 0.5
            else:
                # 计算基础分数（基于原始分数）
                if raw_score >= params['base_threshold']:
                    # 超过阈值的部分按比例计算
                    base_score = 0.5 + (raw_score - params['base_threshold']) / (params['max_raw_score'] - params['base_threshold']) * 0.5
                else:
                    # 低于阈值，分数降低
                    base_score = raw_score / params['base_threshold'] * 0.5
            
            # 计算质量分数
            quality_score = self._evaluate_result_quality(result, None) * params['quality_weight']
            
            # 综合分数 = 基础分数 * (1 - 质量权重) + 质量分数
            result['absolute_score'] = base_score * (1 - params['quality_weight']) + quality_score
            
            # 确保分数在[0, 1]范围内
            result['absolute_score'] = max(0.0, min(1.0, result['absolute_score']))
        
        return results
    
    def _smart_deduplicate(self, results: List[Dict]) -> List[Dict]:
        """智能去重结果
        
        Args:
            results: 结果列表
            
        Returns:
            去重后的结果
        """
        if not results:
            return results
        
        # 按加权分数排序，优先保留高分结果
        results.sort(key=lambda x: x.get('weighted_score', 0), reverse=True)
        
        seen_contents = set()
        unique_results = []
        
        for result in results:
            # 使用内容的前150个字符作为去重键
            content_key = result['content'][:150].strip().lower()
            
            # 如果内容相似度太高，则跳过
            is_duplicate = False
            for seen_key in seen_contents:
                similarity = self._calculate_similarity(content_key, seen_key)
                if similarity > 0.95:  # 降低相似度阈值，避免误删高质量结果
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                seen_contents.add(content_key)
                unique_results.append(result)
        
        return unique_results
    
    def _calculate_similarity(self, str1: str, str2: str) -> float:
        """计算两个字符串的相似度（简单的Jaccard相似度）
        
        Args:
            str1: 字符串1
            str2: 字符串2
            
        Returns:
            相似度（0-1）
        """
        set1 = set(str1.split())
        set2 = set(str2.split())
        
        if not set1 and not set2:
            return 1.0
        
        if not set1 or not set2:
            return 0.0
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        return intersection / union if union > 0 else 0.0
    
    def _evaluate_result_quality(self, result: Dict, expanded_keywords: List[str] = None) -> float:
        """评估结果质量（增强版，支持元数据内容概括语义评分）
        
        Args:
            result: 检索结果
            expanded_keywords: 扩展关键词列表
            
        Returns:
            质量评分（0-1）
        """
        score = 0.0
        
        # 内容长度（适中为佳）
        content_length = len(result['content'])
        if 100 <= content_length <= 1000:
            score += 0.25
        elif content_length > 1000:
            score += 0.2
        elif content_length >= 50:
            score += 0.1
        
        # 来源可靠性
        source = result.get('source', '')
        source_weights = {
            'vector': 0.2,
            'structured': 0.25,
            'sql': 0.3,
            'knowledge_graph': 0.25
        }
        if source in source_weights:
            score += source_weights[source]
        
        # 元数据完整性（增加权重）
        metadata = result.get('metadata', {})
        if metadata.get('source'):
            score += 0.1
        if metadata.get('chapter'):
            score += 0.05
        if metadata.get('page'):
            score += 0.05
        if metadata.get('keywords'):
            score += 0.1
        if metadata.get('summary'):
            score += 0.15  # 提高summary权重
        
        # 元数据内容概括语义评分
        semantic_score = self._calculate_semantic_score_from_metadata(metadata, result.get('content', ''))
        score += semantic_score * 0.2  # 语义评分权重20%
        
        # 内容类型
        content_type = result.get('type', '')
        type_weights = {
            'document': 0.1,
            'exercise': 0.15,
            'sql_example': 0.15,
            'sql_match': 0.2,
            'entity': 0.1
        }
        if content_type in type_weights:
            score += type_weights[content_type]
        
        return min(score, 1.0)
    
    def _calculate_semantic_score_from_metadata(self, metadata: Dict, content: str) -> float:
        """基于元数据内容概括计算语义评分
        
        Args:
            metadata: 元数据字典
            content: 内容文本
            
        Returns:
            语义评分（0-1）
        """
        semantic_score = 0.0
        
        # 1. 检查是否有内容概括（summary）
        summary = metadata.get('summary', '')
        if summary and len(summary) > 10:
            # 有内容概括，说明经过了语义处理
            semantic_score += 0.4
            
            # 检查概括质量
            if len(summary) >= 50:
                semantic_score += 0.2
            if len(summary) >= 100:
                semantic_score += 0.1
        
        # 2. 检查关键词质量
        keywords = metadata.get('keywords', [])
        if isinstance(keywords, list) and len(keywords) > 0:
            semantic_score += min(0.2, len(keywords) * 0.05)  # 最多0.2分
        elif isinstance(keywords, str) and len(keywords) > 0:
            keyword_list = [k.strip() for k in keywords.split(',') if k.strip()]
            semantic_score += min(0.2, len(keyword_list) * 0.05)
        
        # 3. 检查实体信息（知识图谱相关）
        if metadata.get('entity_type') or metadata.get('entity_name'):
            semantic_score += 0.1
        
        # 4. 检查语义标签
        semantic_tags = metadata.get('semantic_tags', [])
        if isinstance(semantic_tags, list) and len(semantic_tags) > 0:
            semantic_score += min(0.1, len(semantic_tags) * 0.02)
        
        return min(semantic_score, 1.0)
    
    def _get_relevance_grade(self, score: float) -> str:
        """根据相关性分数获取等级
        
        Args:
            score: 相关性分数
            
        Returns:
            相关性等级
        """
        if score >= 0.8:
            return 'excellent'
        elif score >= 0.7:
            return 'good'
        elif score >= 0.6:
            return 'fair'
        elif score >= 0.5:
            return 'poor'
        else:
            return 'irrelevant'
    
    def _add_diversity_score(self, results: List[Dict]) -> List[Dict]:
        """添加多样性分数，避免结果过于集中
        
        Args:
            results: 结果列表
            
        Returns:
            添加多样性分数后的结果列表
        """
        if not results:
            return results
        
        # 按加权分数排序
        results.sort(key=lambda x: x.get('weighted_score', 0), reverse=True)
        
        selected = []
        remaining = results.copy()
        
        while remaining and len(selected) < len(results):
            # 选择与已选结果差异最大的结果
            best_idx = 0
            best_diversity_score = 0.0
            
            for i, candidate in enumerate(remaining):
                # 计算与已选结果的平均差异度
                if not selected:
                    diversity_score = candidate.get('weighted_score', 0)
                else:
                    similarities = []
                    for selected_item in selected:
                        similarity = self._calculate_similarity(
                            candidate['content'][:100],
                            selected_item['content'][:100]
                        )
                        similarities.append(similarity)
                    
                    # 差异度 = 1 - 平均相似度
                    diversity_score = (1 - sum(similarities) / len(similarities)) * candidate.get('weighted_score', 0)
                
                if diversity_score > best_diversity_score:
                    best_diversity_score = diversity_score
                    best_idx = i
            
            # 选择最佳结果
            selected.append(remaining.pop(best_idx))
        
        return selected
    
    def _sort_and_select(self, results: List[Dict], top_k: int, 
                          expanded_keywords: List[str] = None) -> List[Dict]:
        """排序并选择Top-K结果（优化中英文关键词匹配）
        
        Args:
            results: 融合后的结果
            top_k: 返回结果数量
            expanded_keywords: 扩展关键词列表，用于关键词匹配评分
            
        Returns:
            排序后的Top-K结果
        """
        # 按加权分数排序
        results.sort(key=lambda x: x.get('weighted_score', x.get('score', 0)), reverse=True)
        
        # 降低阈值至0.4，让更多相关结果进入候选池（后续语义过滤会进一步筛选）
        threshold = 0.4
        filtered_results = []
        for result in results:
            score = result.get('weighted_score', result.get('score', 0))
            # 质量评估
            quality_score = self._evaluate_result_quality(result, expanded_keywords)
            # 关键词匹配评分
            keyword_score = self._calculate_keyword_match_score(result, expanded_keywords)
            # 综合分数 = 相关性60% + 质量25% + 关键词匹配15%
            combined_score = score * 0.6 + quality_score * 0.25 + keyword_score * 0.15
            
            if combined_score >= threshold:
                result['combined_score'] = combined_score
                result['quality_score'] = quality_score
                result['keyword_score'] = keyword_score
                filtered_results.append(result)
            if len(filtered_results) >= top_k * 2:  # 保留更多候选
                break
        
        # 如果过滤后结果不足，降低补充结果阈值至0.3
        if len(filtered_results) < top_k:
            min_threshold = 0.3
            for result in results:
                if result not in filtered_results:
                    score = result.get('weighted_score', result.get('score', 0))
                    quality_score = self._evaluate_result_quality(result, expanded_keywords)
                    keyword_score = self._calculate_keyword_match_score(result, expanded_keywords)
                    combined_score = score * 0.6 + quality_score * 0.25 + keyword_score * 0.15
                    
                    if combined_score >= min_threshold:
                        result['combined_score'] = combined_score
                        result['quality_score'] = quality_score
                        result['keyword_score'] = keyword_score
                        filtered_results.append(result)
                        if len(filtered_results) >= top_k:
                            break
        
        # 构建最终结果
        final_results = []
        for result in filtered_results:
            final_results.append({
                'content': result['content'],
                'metadata': result['metadata'],
                'score': result.get('combined_score', result.get('weighted_score', result.get('score', 0))),
                'source': result['source'],
                'type': result.get('type', 'unknown'),
                'quality_score': result.get('quality_score', 0),
                'keyword_score': result.get('keyword_score', 0),
                'relevance_grade': self._get_relevance_grade(result.get('combined_score', result.get('weighted_score', result.get('score', 0))))
            })
        
        return final_results
    
    def _calculate_keyword_match_score(self, result: Dict, expanded_keywords: List[str] = None) -> float:
        """计算关键词匹配评分
        
        Args:
            result: 检索结果
            expanded_keywords: 扩展关键词列表
            
        Returns:
            关键词匹配评分（0-1）
        """
        if not expanded_keywords:
            return 0.5
        
        content = result.get('content', '').lower()
        metadata = result.get('metadata', {})
        
        # 从元数据获取关键词
        meta_keywords = metadata.get('keywords', [])
        if isinstance(meta_keywords, str):
            meta_keywords = [k.strip() for k in meta_keywords.split(',') if k.strip()]
        
        match_count = 0
        total_keywords = len(expanded_keywords)
        
        for keyword in expanded_keywords:
            keyword_lower = keyword.lower()
            # 检查内容中是否包含关键词
            if keyword_lower in content:
                match_count += 1
            # 检查元数据关键词中是否包含
            elif meta_keywords:
                for mk in meta_keywords:
                    if keyword_lower in mk.lower() or mk.lower() in keyword_lower:
                        match_count += 1
                        break
        
        # 计算匹配率
        match_rate = match_count / total_keywords if total_keywords > 0 else 0
        
        # 将匹配率映射到0-1范围
        if match_rate >= 0.3:
            return 1.0
        elif match_rate >= 0.2:
            return 0.8
        elif match_rate >= 0.1:
            return 0.6
        elif match_rate > 0:
            return 0.4
        else:
            return 0.2


if __name__ == "__main__":
    # 测试代码
    retriever = HybridRetriever()
    
    # 测试SQL查询
    query = "如何查询员工信息"
    result = retriever.retrieve(query, top_k=5)
    
    print(f"查询: {query}")
    print(f"执行时间: {result['execution_time']:.4f}秒")
    print(f"总候选数: {result['total_candidates']}")
    print(f"检索来源: {result['retrieval_sources']}")
    print("\nTop 5 结果:")
    
    for i, item in enumerate(result['results'], 1):
        print(f"\n{i}. 分数: {item['score']:.4f}")
        print(f"   来源: {item['source']}")
        print(f"   类型: {item['type']}")
        print(f"   内容: {item['content'][:200]}...")
