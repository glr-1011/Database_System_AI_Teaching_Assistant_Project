"""
改进的混合检索器

集成所有改进模块：
1. 统一模型管理
2. 改进的归一化方法
3. 智能去重策略
4. 高级融合方法
5. 增强知识图谱
6. KG-向量协同
"""

import time
import logging
import numpy as np
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)
from core.retrieval.enhanced_retriever import EnhancedRetriever
from core.database.structured_db import StructuredDBManager
from core.retrieval.sql_matcher import SQLMatcher
from core.retrieval.query_preprocessor import QueryPreprocessor
from config.config import settings

# 导入改进模块
from core.retrieval.score_normalizer import (
    MultiSourceAdaptiveNormalizer, AdaptiveNormalizer,
    MultiSourceNormalizer, NormalizationMethod
)
from core.retrieval.smart_deduplicator import SmartDeduplicator, DedupConfig
from core.retrieval.advanced_fusion import AdvancedFusionEngine, FusionMethod
from core.knowledge.enhanced_knowledge_graph import EnhancedKnowledgeGraph
from core.database.exercise_sql_db import ExerciseSQLDBManager
# KG-向量协同模块已移除，暂时不使用
# from core.retrieval.kg_vector_collaboration import KGVectorCollaborator, CollaborationConfig


class ImprovedHybridRetriever:
    """改进的混合检索器
    
    集成所有改进模块，提供高质量的混合检索。
    """
    
    def __init__(self, vector_store=None, use_enhanced_kg: bool = True):
        """初始化改进的混合检索器
        
        Args:
            vector_store: 向量存储实例
            use_enhanced_kg: 是否使用增强知识图谱
        """
        from core.database.vector_store import VectorStore
        
        # 统一使用BAAI/bge-large-zh模型
        self.embedding_model_name = "BAAI/bge-large-zh"
        
        if vector_store is None:
            vector_store = VectorStore(embedding_model=self.embedding_model_name)
        self.vector_retriever = EnhancedRetriever(vector_store=vector_store)
        
        # 结构化数据库（练习题和SQL示例独立数据库）
        try:
            self.exercise_sql_db = ExerciseSQLDBManager()
            print("[INFO] 使用练习题和SQL示例独立数据库")
        except Exception as db_error:
            print(f"[ERROR] 练习题和SQL示例数据库初始化失败: {str(db_error)}")
            self.exercise_sql_db = None
        
        # 保留旧版结构化数据库作为备用
        try:
            self.structured_db = StructuredDBManager(use_sqlite=True)
            print("[INFO] 使用SQLite结构化数据库（备用）")
        except Exception as sqlite_error:
            print(f"[ERROR] SQLite结构化数据库初始化失败: {str(sqlite_error)}")
            self.structured_db = None
        
        self.sql_matcher = SQLMatcher()
        self.query_preprocessor = QueryPreprocessor()
        
        # 初始化增强知识图谱
        if use_enhanced_kg:
            try:
                # 尝试获取嵌入模型
                embedding_model = None
                if hasattr(vector_store, 'embedding_function'):
                    embedding_model = vector_store.embedding_function
                
                self.knowledge_graph = EnhancedKnowledgeGraph(
                    embedding_model=embedding_model
                )
                print("[INFO] 使用增强知识图谱")
            except Exception as e:
                print(f"[WARN] 增强知识图谱初始化失败: {e}")
                # 回退到旧版知识图谱
                from core.knowledge.unified_knowledge_graph import get_unified_knowledge_graph
                self.knowledge_graph = get_unified_knowledge_graph()
        else:
            from core.knowledge.unified_knowledge_graph import get_unified_knowledge_graph
            self.knowledge_graph = get_unified_knowledge_graph()
        
        # 初始化KG-向量协同器（已禁用）
        # try:
        #     self.kg_vector_collaborator = KGVectorCollaborator(
        #         knowledge_graph=self.knowledge_graph,
        #         vector_store=vector_store,
        #         config=CollaborationConfig(
        #             kg_weight=0.25,
        #             vector_weight=0.75,
        #             use_kg_expansion=True,
        #             use_kg_reranking=True
        #         )
        #     )
        #     print("✅ KG-向量协同器初始化完成")
        # except Exception as e:
        #     print(f"⚠️ KG-向量协同器初始化失败: {e}")
        #     self.kg_vector_collaborator = None
        self.kg_vector_collaborator = None
        
        # 初始化改进模块
        # 使用自适应归一化
        self.normalizer = MultiSourceAdaptiveNormalizer(
            sources=['vector', 'structured', 'sql', 'knowledge_graph']
        )
        print("[INFO] 使用自适应归一化")
        
        self.deduplicator = SmartDeduplicator(
            config=DedupConfig(
                exact_duplicate_threshold=0.98,  # 提高完全重复阈值
                high_similarity_threshold=0.90,  # 提高高度相似阈值
                moderate_similarity_threshold=0.75,  # 提高中度相似阈值
                use_semantic_similarity=False,  # 暂时不使用语义相似度，避免依赖
                min_diversity_ratio=0.6,  # 确保多样性
                preserve_top_k=3  # 始终保留前3个结果
            )
        )
        
        from core.retrieval.advanced_fusion import FusionConfig
        self.fusion_engine = AdvancedFusionEngine(
            config=FusionConfig(method=FusionMethod.WEIGHTED)  # 使用加权融合
        )
        
        # 动态权重配置 - 优化版
        self.weights = {
            'vector': 0.55,      # 稍微降低向量权重，为其他来源留出空间
            'structured': 0.1,   # 保持结构化检索权重
            'sql': 0.1,          # 保持SQL检索权重
            'knowledge_graph': 0.25  # 提高知识图谱权重，增强语义理解
        }
        
        # 基于查询类型的权重 - 优化版
        self.query_type_weights = {
            'sql_programming': {
                'vector': 0.35,   # 降低向量权重，为SQL留出更多空间
                'structured': 0.1,
                'sql': 0.45,      # 进一步提高SQL检索权重
                'knowledge_graph': 0.1
            },
            'conceptual': {
                'vector': 0.45,   # 稍微降低向量权重
                'structured': 0.05,
                'sql': 0.0,
                'knowledge_graph': 0.5  # 进一步提高知识图谱权重，增强概念理解
            },
            'explanation': {
                'vector': 0.55,   # 稍微降低向量权重
                'structured': 0.05,
                'sql': 0.05,
                'knowledge_graph': 0.35  # 提高知识图谱权重，增强解释能力
            },
            'practice': {
                'vector': 0.45,   # 稍微降低向量权重
                'structured': 0.3,  # 进一步提高结构化检索权重
                'sql': 0.15,
                'knowledge_graph': 0.1
            }
        }
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> Dict[str, Any]:
        """执行改进的混合检索
        
        Args:
            query: 用户查询
            top_k: 返回结果数量
            **kwargs: 其他参数
            
        Returns:
            检索结果字典
        """
        start_time = time.time()
        
        # 预处理查询
        processed_query = self.query_preprocessor.preprocess(query)
        
        # 根据查询类型动态调整权重
        query_type = processed_query.query_type
        current_weights = self.query_type_weights.get(query_type, self.weights)
        
        # 执行各种检索
        vector_results = self._vector_retrieval(processed_query)
        structured_results = self._structured_retrieval(processed_query)
        sql_results = self._sql_retrieval(processed_query)
        kg_results = self._knowledge_graph_retrieval(processed_query)
        
        # 使用改进的归一化方法
        source_scores = {
            'vector': [r['score'] for r in vector_results],
            'structured': [r['score'] for r in structured_results],
            'sql': [r['score'] for r in sql_results],
            'knowledge_graph': [r['score'] for r in kg_results]
        }
        
        normalized_scores = self.normalizer.normalize_all(source_scores)
        
        # 更新结果中的分数
        for source, results in [
            ('vector', vector_results),
            ('structured', structured_results),
            ('sql', sql_results),
            ('knowledge_graph', kg_results)
        ]:
            for i, result in enumerate(results):
                if i < len(normalized_scores.get(source, [])):
                    result['normalized_score'] = normalized_scores[source][i]
                    result['weighted_score'] = normalized_scores[source][i] * current_weights.get(source, 0.25)
        
        # 使用改进的融合方法
        source_results = {
            'vector': vector_results,
            'structured': structured_results,
            'sql': sql_results,
            'knowledge_graph': kg_results
        }
        
        # 检查是否只有一个检索源有结果
        non_empty_sources = [k for k, v in source_results.items() if v]
        
        if len(non_empty_sources) == 1:
            # 只有一个检索源有结果，直接使用该源的结果
            fused_results = source_results[non_empty_sources[0]]
            # 使用归一化分数
            for i, result in enumerate(fused_results):
                if i < len(normalized_scores.get(non_empty_sources[0], [])):
                    result['score'] = normalized_scores[non_empty_sources[0]][i]
        else:
            # 多个检索源有结果，执行融合
            fused_results = self.fusion_engine.fuse(source_results, normalized_scores)
        
        # 使用改进的去重策略
        fused_results = self.deduplicator.deduplicate(fused_results)
        
        # 选择Top-K
        final_results = self._select_top_k(fused_results, top_k)
        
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
                'structured': len(structured_results),
                'sql': len(sql_results),
                'knowledge_graph': len(kg_results)
            },
            'weights_used': current_weights,
            'fusion_method': 'WEIGHTED' if len([s for s in [vector_results, structured_results, sql_results, kg_results] if s]) > 1 else 'NONE',
            'normalization_method': 'adaptive'
        }
    
    def _vector_retrieval(self, processed_query: Any) -> List[Dict]:
        """执行向量检索"""
        try:
            vector_result = self.vector_retriever.retrieve(
                processed_query.cleaned_query,
                top_k=10
            )
            
            results = []
            for item in vector_result.get('results', []):
                results.append({
                    'content': item['content'],
                    'metadata': item['metadata'],
                    'score': item['score'],
                    'source': 'vector',
                    'type': 'document'
                })
            
            return results
        except Exception as e:
            print(f"向量检索失败: {str(e)}")
            return []
    
    def _structured_retrieval(self, processed_query: Any) -> List[Dict]:
        """执行结构化检索（使用独立数据库）"""
        results = []
        
        # 优先使用新的独立数据库
        if self.exercise_sql_db is not None:
            try:
                # 搜索练习题
                exercise_results = self.exercise_sql_db.search_exercises(
                    processed_query.cleaned_query,
                    limit=10
                )
                
                # 处理练习题结果
                for exercise in exercise_results:
                    content = f"问题: {exercise['question_text']}\n"
                    if exercise.get('answer'):
                        content += f"答案: {exercise['answer']}\n"
                    content += f"类型: {exercise.get('exercise_type', 'unknown')}\n"
                    content += f"难度: {exercise.get('difficulty', 'unknown')}"
                    
                    results.append({
                        'content': content,
                        'metadata': {
                            'id': exercise.get('id'),
                            'chapter': exercise.get('chapter'),
                            'type': exercise.get('exercise_type'),
                            'source_file': exercise.get('source_file')
                        },
                        'score': 0.8,
                        'source': 'structured',
                        'type': 'exercise'
                    })
                
                logger.info(f"从独立数据库检索到 {len(exercise_results)} 个练习题")
                
            except Exception as e:
                logger.warning(f"独立数据库检索失败: {e}")
        
        # 如果独立数据库没有结果，使用旧版数据库作为备用
        if not results and self.structured_db is not None:
            try:
                # 搜索练习题
                exercise_results = self.structured_db.search_exercises(
                    processed_query.cleaned_query,
                    limit=10
                )
                
                # 处理练习题结果
                for exercise in exercise_results:
                    content = f"问题: {exercise['question_text']}\n"
                    if exercise.get('answer'):
                        content += f"答案: {exercise['answer']}\n"
                    content += f"类型: {exercise.get('exercise_type', 'unknown')}\n"
                    content += f"难度: {exercise.get('difficulty', 'unknown')}"
                    
                    results.append({
                        'content': content,
                        'metadata': {
                            'id': exercise.get('id'),
                            'chapter': exercise.get('chapter'),
                            'type': exercise.get('exercise_type'),
                            'source_file': exercise.get('source_file')
                        },
                        'score': 0.8,
                        'source': 'structured',
                        'type': 'exercise'
                    })
                
            except Exception as e:
                logger.warning(f"旧版数据库检索失败: {e}")
        
        return results
    
    def _sql_retrieval(self, processed_query: Any) -> List[Dict]:
        """执行SQL匹配检索（使用独立数据库）"""
        results = []
        
        # 检查是否是SQL编程相关问题
        sql_programming_keywords = [
            'sql', 'select', 'insert', 'update', 'delete', 'create', 'alter', 'drop',
            'from', 'where', 'join', 'inner join', 'left join', 'right join',
            'group by', 'order by', 'having', 'distinct', 'union',
            '子查询', '嵌套查询', '聚合函数', '视图', '索引'
        ]
        
        query_lower = processed_query.cleaned_query.lower()
        has_sql_keyword = any(keyword.lower() in query_lower for keyword in sql_programming_keywords)
        
        # 排除非SQL编程问题
        concept_patterns = [
            '什么是', '什么叫', '定义', '概念', '原理', '特点', '优缺点',
            '为什么', '作用', '功能', '意义', '区别', '比较'
        ]
        is_concept_question = any(pattern in query_lower for pattern in concept_patterns)
        
        if not has_sql_keyword or is_concept_question:
            return []
        
        # 优先使用新的独立数据库
        if self.exercise_sql_db is not None:
            try:
                # 搜索SQL示例
                sql_examples = self.exercise_sql_db.search_sql_examples(
                    processed_query.cleaned_query,
                    limit=20
                )
                
                for example in sql_examples:
                    similarity = self.sql_matcher.match_sql(
                        processed_query.cleaned_query,
                        example.get('sql_text', '')
                    )
                    
                    if similarity > 0.3:
                        content = f"SQL示例: {example.get('sql_text', '')}\n"
                        if example.get('description'):
                            content += f"描述: {example['description']}\n"
                        content += f"类别: {example.get('category', 'unknown')}\n"
                        if example.get('difficulty'):
                            content += f"难度: {example['difficulty']}"
                        
                        results.append({
                            'content': content,
                            'metadata': {
                                'id': example.get('id'),
                                'chapter': example.get('chapter'),
                                'category': example.get('category'),
                                'source_file': example.get('source_file')
                            },
                            'score': similarity,
                            'source': 'sql',
                            'type': 'sql_match'
                        })
                
                logger.info(f"从独立数据库检索到 {len(sql_examples)} 个SQL示例")
                
            except Exception as e:
                logger.warning(f"独立数据库SQL检索失败: {e}")
        
        # 如果独立数据库没有结果，使用旧版数据库作为备用
        if not results and self.structured_db is not None:
            try:
                # 获取SQL示例
                sql_examples = self.structured_db.get_sql_examples(limit=20)
                
                for example in sql_examples:
                    similarity = self.sql_matcher.match_sql(
                        processed_query.cleaned_query,
                        example.get('sql_text', '')
                    )
                    
                    if similarity > 0.3:
                        content = f"SQL示例: {example.get('sql_text', '')}\n"
                        if example.get('description'):
                            content += f"描述: {example['description']}\n"
                        content += f"类别: {example.get('category', 'unknown')}\n"
                        if example.get('difficulty'):
                            content += f"难度: {example['difficulty']}"
                        
                        results.append({
                            'content': content,
                            'metadata': {
                                'id': example.get('id'),
                                'chapter': example.get('chapter'),
                                'category': example.get('category'),
                                'source_file': example.get('source_file')
                            },
                            'score': similarity,
                            'source': 'sql',
                            'type': 'sql_match'
                        })
                
            except Exception as e:
                logger.warning(f"旧版数据库SQL检索失败: {e}")
        
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:10]
    
    def _knowledge_graph_retrieval(self, processed_query: Any) -> List[Dict]:
        """执行知识图谱检索"""
        try:
            # 使用增强知识图谱的search方法
            if hasattr(self.knowledge_graph, 'search'):
                kg_results = self.knowledge_graph.search(
                    processed_query.cleaned_query, 
                    top_k=10
                )
            else:
                # 回退到旧版方法
                kg_results = []
            
            results = []
            for result in kg_results:
                results.append({
                    'content': result.get('content', ''),
                    'metadata': result.get('metadata', {}),
                    'score': result.get('score', 0.5),
                    'source': 'knowledge_graph',
                    'type': result.get('type', 'entity')
                })
            
            return results
            
        except Exception as e:
            print(f"知识图谱检索失败: {str(e)}")
            return []
    
    def _select_top_k(self, results: List[Dict], top_k: int) -> List[Dict]:
        """选择Top-K结果"""
        # 按分数排序（优先使用fusion_score，其次使用score）
        results.sort(key=lambda x: x.get('fusion_score', x.get('score', 0)), reverse=True)
        
        # 选择Top-K
        final_results = []
        for result in results[:top_k]:
            # 使用归一化分数或融合分数
            final_score = result.get('fusion_score', result.get('score', 0))
            # 如果有normalized_score，优先使用
            if 'normalized_score' in result:
                final_score = result['normalized_score']
            
            final_results.append({
                'content': result['content'],
                'metadata': result['metadata'],
                'score': final_score,
                'source': result.get('source', 'unknown'),
                'type': result.get('type', 'unknown'),
                'sources': result.get('sources', [result.get('source', 'unknown')])
            })
        
        return final_results


# 保持向后兼容
HybridRetriever = ImprovedHybridRetriever


if __name__ == "__main__":
    # 测试代码
    print("=" * 80)
    print("改进的混合检索器测试")
    print("=" * 80)
    
    try:
        retriever = ImprovedHybridRetriever()
        
        # 测试查询
        test_queries = [
            "什么是数据库事务",
            "SQL JOIN怎么用",
            "如何优化查询性能"
        ]
        
        for query in test_queries:
            print(f"\n查询: {query}")
            print("-" * 80)
            
            result = retriever.retrieve(query, top_k=3)
            
            print(f"查询类型: {result['processed_query']['query_type']}")
            print(f"执行时间: {result['execution_time']:.4f}秒")
            print(f"候选总数: {result['total_candidates']}")
            print(f"检索来源: {result['retrieval_sources']}")
            print("\nTop 3 结果:")
            
            for i, item in enumerate(result['results'], 1):
                print(f"\n{i}. 分数: {item['score']:.4f}")
                print(f"   来源: {', '.join(item.get('sources', [item['source']]))}")
                print(f"   类型: {item['type']}")
                print(f"   内容: {item['content'][:100]}...")
    
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("测试完成")
    print("=" * 80)
