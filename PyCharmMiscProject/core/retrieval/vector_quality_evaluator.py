from typing import List, Dict, Optional, Any
import re
import numpy as np
from core.database.memory_vector_store import MemoryVectorStore


class VectorQualityEvaluator:
    """向量检索质量评估器
    
    评估向量检索结果的质量，包括：
    1. 语义一致性检查
    2. 上下文分析
    3. 相关性评估
    4. 离线质量评估
    """
    
    def __init__(self, vector_store: MemoryVectorStore):
        """初始化评估器
        
        Args:
            vector_store: 向量存储实例
        """
        self.vector_store = vector_store
        self.domain_keywords = {
            '数据库', 'SQL', '事务', '索引', '范式', '规范化', '查询', '优化',
            '表', '视图', '触发器', '存储过程', '主键', '外键', '约束', '完整性',
            'ACID', '隔离级别', '死锁', '并发控制', '备份', '恢复', '性能', '存储'
        }
    
    def evaluate_retrieval_quality(self, 
                                 query: str, 
                                 retrieval_results: List[Dict],
                                 first_answer: Optional[str] = None) -> Dict[str, Any]:
        """评估检索结果质量
        
        Args:
            query: 查询问题
            retrieval_results: 检索结果列表
            first_answer: 第一次检索的答案（可选）
            
        Returns:
            评估结果字典
        """
        if not retrieval_results:
            return {
                'overall_quality': 0.0,
                'semantic_consistency': 0.0,
                'context_relevance': 0.0,
                'answer_relevance': 0.0 if first_answer else None,
                'keyword_coverage': 0.0,
                'temporal_consistency': 0.0,
                'detailed_analysis': []
            }
        
        # 1. 语义一致性评估
        semantic_scores = []
        for result in retrieval_results:
            semantic_score = self._evaluate_semantic_consistency(query, result['content'])
            semantic_scores.append(semantic_score)
        avg_semantic_score = np.mean(semantic_scores) if semantic_scores else 0.0
        
        # 2. 上下文相关性评估
        context_scores = []
        for result in retrieval_results:
            context_score = self._evaluate_context_relevance(query, result)
            context_scores.append(context_score)
        avg_context_score = np.mean(context_scores) if context_scores else 0.0
        
        # 3. 与第一次答案的相关性（如果提供）
        answer_relevance = None
        if first_answer:
            answer_relevance = self._evaluate_answer_relevance(first_answer, retrieval_results)
        
        # 4. 关键词覆盖度评估
        keyword_coverage = self._evaluate_keyword_coverage(query, retrieval_results)
        
        # 5. 时间一致性评估（上下文前后内容分析）
        temporal_consistency = self._evaluate_temporal_consistency(retrieval_results)
        
        # 6. 综合质量分数
        scores = [avg_semantic_score, avg_context_score, keyword_coverage, temporal_consistency]
        if answer_relevance is not None:
            scores.append(answer_relevance)
        overall_quality = np.mean(scores) if scores else 0.0
        
        # 详细分析
        detailed_analysis = []
        for i, (result, semantic_score, context_score) in enumerate(zip(
            retrieval_results, semantic_scores, context_scores
        )):
            analysis = {
                'rank': i + 1,
                'id': result.get('id', ''),
                'source': result['metadata'].get('source', '未知'),
                'chapter': result['metadata'].get('chapter', '未知'),
                'page': result['metadata'].get('page', '未知'),
                'semantic_score': semantic_score,
                'context_score': context_score,
                'distance': result.get('distance', 1.0),
                'similarity': result.get('similarity', 0.0),
                'content_snippet': result['content'][:100] + '...' if len(result['content']) > 100 else result['content'],
                'issues': self._identify_issues(query, result)
            }
            detailed_analysis.append(analysis)
        
        return {
            'overall_quality': overall_quality,
            'semantic_consistency': avg_semantic_score,
            'context_relevance': avg_context_score,
            'answer_relevance': answer_relevance,
            'keyword_coverage': keyword_coverage,
            'temporal_consistency': temporal_consistency,
            'detailed_analysis': detailed_analysis,
            'total_results': len(retrieval_results)
        }
    
    def _extract_keywords(self, text: str) -> List[str]:
        """关键词提取（支持中英文）
        
        Args:
            text: 文本
            
        Returns:
            关键词列表
        """
        stop_words = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这', '什么', '那', '个', '些', '他', '她', '它', '们', '这个', '那个', '这些', '那些', '可以', '能够', '应该', '因为', '所以', '但是', '如果', '或者', '而且', '还是', '已经', '可能', '比如', '通过', '进行', '使用', '需要', '一种', '一个', '两个', '如何', '怎样', '为什么', '哪里', '什么时候', '多少'}
        
        try:
            import jieba
            words = list(jieba.cut(text))
        except ImportError:
            words = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]+', text)
        
        keywords = [word.lower() for word in words 
                   if word.lower() not in stop_words 
                   and len(word) > 1 
                   and not word.isspace()]
        return keywords
    
    def _calculate_keyword_match_score(self, query_keywords: List[str], content_keywords: List[str]) -> float:
        """计算关键词匹配分数
        
        Args:
            query_keywords: 查询关键词
            content_keywords: 内容关键词
            
        Returns:
            匹配分数（0-1）
        """
        if not query_keywords:
            return 0.0
        common_keywords = set(query_keywords) & set(content_keywords)
        return len(common_keywords) / len(query_keywords)
    
    def _evaluate_semantic_consistency(self, query: str, content: str) -> float:
        """评估语义一致性
        
        Args:
            query: 查询问题
            content: 检索到的内容
            
        Returns:
            语义一致性分数（0-1）
        """
        # 使用向量相似度作为语义一致性的基础
        try:
            query_vector = self.vector_store.embedding_function([query])[0]
            content_vector = self.vector_store.embedding_function([content])[0]
            semantic_similarity = self._cosine_similarity(query_vector, content_vector)
        except Exception:
            semantic_similarity = 0.0
        
        # 增强：关键词匹配
        query_keywords = self._extract_keywords(query)
        content_keywords = self._extract_keywords(content)
        keyword_match_score = self._calculate_keyword_match_score(query_keywords, content_keywords)
        
        # 综合分数
        return 0.7 * semantic_similarity + 0.3 * keyword_match_score
    
    def _evaluate_context_relevance(self, query: str, result: Dict) -> float:
        """评估上下文相关性
        
        Args:
            query: 查询问题
            result: 检索结果
            
        Returns:
            上下文相关性分数（0-1）
        """
        metadata = result.get('metadata', {})
        content = result.get('content', '')
        
        # 1. 元数据相关性
        source_relevance = 0.0
        chapter = metadata.get('chapter', '未知')
        source = metadata.get('source', '未知')
        
        # 检查源文件和章节是否与查询相关
        if chapter != '未知':
            # 尝试从查询中提取章节信息
            query_chapter_match = re.search(r'第(\d+)章', query)
            if query_chapter_match:
                query_chapter = int(query_chapter_match.group(1))
                if chapter == query_chapter:
                    source_relevance = 1.0
                elif abs(chapter - query_chapter) <= 1:
                    source_relevance = 0.8
                elif abs(chapter - query_chapter) <= 2:
                    source_relevance = 0.6
        
        # 2. 内容相关性增强
        content_relevance = self._evaluate_semantic_consistency(query, content)
        
        # 3. 领域相关性
        domain_relevance = self._evaluate_domain_relevance(content)
        
        # 综合分数
        return 0.3 * source_relevance + 0.5 * content_relevance + 0.2 * domain_relevance
    
    def _evaluate_answer_relevance(self, first_answer: str, retrieval_results: List[Dict]) -> float:
        """评估与第一次答案的相关性
        
        Args:
            first_answer: 第一次检索的答案
            retrieval_results: 检索结果列表
            
        Returns:
            相关性分数（0-1）
        """
        if not first_answer:
            return 0.0
        
        relevance_scores = []
        for result in retrieval_results:
            # 计算答案与检索内容的相关性
            relevance = self._evaluate_semantic_consistency(first_answer, result['content'])
            relevance_scores.append(relevance)
        
        return np.mean(relevance_scores) if relevance_scores else 0.0
    
    def _evaluate_keyword_coverage(self, query: str, retrieval_results: List[Dict]) -> float:
        """评估关键词覆盖度
        
        Args:
            query: 查询问题
            retrieval_results: 检索结果列表
            
        Returns:
            关键词覆盖度分数（0-1）
        """
        query_keywords = self._extract_keywords(query)
        if not query_keywords:
            return 0.0
        
        # 提取检索结果中的关键词
        retrieved_keywords = set()
        for result in retrieval_results:
            content_keywords = self._extract_keywords(result['content'])
            retrieved_keywords.update(content_keywords)
        
        # 计算覆盖度
        covered_keywords = set(query_keywords) & retrieved_keywords
        coverage_score = len(covered_keywords) / len(query_keywords)
        
        # 增强：领域关键词权重
        domain_keywords_in_query = [kw for kw in query_keywords if kw in self.domain_keywords]
        if domain_keywords_in_query:
            covered_domain_keywords = [kw for kw in domain_keywords_in_query if kw in retrieved_keywords]
            domain_coverage = len(covered_domain_keywords) / len(domain_keywords_in_query)
            coverage_score = 0.7 * coverage_score + 0.3 * domain_coverage
        
        return coverage_score
    
    def _evaluate_temporal_consistency(self, retrieval_results: List[Dict]) -> float:
        """评估时间一致性（上下文前后内容分析）
        
        Args:
            retrieval_results: 检索结果列表
            
        Returns:
            时间一致性分数（0-1）
        """
        if len(retrieval_results) < 2:
            return 0.5  # 单个结果时给予中等分数
        
        # 按章节和页码排序
        sorted_results = sorted(
            retrieval_results,
            key=lambda x: (x['metadata'].get('chapter', 0), x['metadata'].get('page', 0))
        )
        
        # 分析相邻结果的一致性
        consistency_scores = []
        for i in range(len(sorted_results) - 1):
            current = sorted_results[i]
            next_result = sorted_results[i + 1]
            
            # 检查章节连续性
            try:
                current_chapter = int(current['metadata'].get('chapter', 0))
                next_chapter = int(next_result['metadata'].get('chapter', 0))
            except (ValueError, TypeError):
                current_chapter = 0
                next_chapter = 0
            
            # 检查内容连续性
            content_consistency = self._evaluate_semantic_consistency(
                current['content'], next_result['content']
            )
            
            # 章节连续加分
            chapter_consistency = 1.0 if abs(current_chapter - next_chapter) <= 1 else 0.5
            
            consistency_scores.append(0.6 * content_consistency + 0.4 * chapter_consistency)
        
        return np.mean(consistency_scores) if consistency_scores else 0.5
    
    def _evaluate_domain_relevance(self, content: str) -> float:
        """评估领域相关性
        
        Args:
            content: 检索到的内容
            
        Returns:
            领域相关性分数（0-1）
        """
        content_lower = content.lower()
        domain_matches = 0
        
        for keyword in self.domain_keywords:
            if keyword.lower() in content_lower:
                domain_matches += 1
        
        max_possible_matches = min(len(self.domain_keywords), 10)  # 最多考虑10个关键词
        return domain_matches / max_possible_matches if max_possible_matches > 0 else 0.0
    
    def _identify_issues(self, query: str, result: Dict) -> List[str]:
        """识别检索结果中的问题
        
        Args:
            query: 查询问题
            result: 检索结果
            
        Returns:
            问题列表
        """
        issues = []
        
        # 1. 检查语义一致性
        semantic_score = self._evaluate_semantic_consistency(query, result['content'])
        if semantic_score < 0.5:
            issues.append('语义一致性低')
        
        # 2. 检查关键词覆盖
        query_keywords = self._extract_keywords(query)
        content_keywords = self._extract_keywords(result['content'])
        common_keywords = set(query_keywords) & set(content_keywords)
        if not common_keywords and query_keywords:
            issues.append('关键词不匹配')
        
        # 3. 检查上下文相关性
        context_score = self._evaluate_context_relevance(query, result)
        if context_score < 0.4:
            issues.append('上下文相关性低')
        
        # 4. 检查内容长度
        content_length = len(result['content'])
        if content_length < 50:
            issues.append('内容过短')
        elif content_length > 1000:
            issues.append('内容过长')
        
        # 5. 检查时间戳或版本信息
        metadata = result.get('metadata', {})
        if 'timestamp' in metadata:
            # 可以添加时间相关的检查
            pass
        
        return issues
    
    def analyze_context_around_vector(self, vector_id: str, window_size: int = 2) -> List[Dict]:
        """分析向量前后的上下文内容
        
        Args:
            vector_id: 向量ID
            window_size: 前后窗口大小
            
        Returns:
            上下文分析结果
        """
        # 查找目标向量的索引
        try:
            vector_index = None
            for i, doc_id in enumerate(self.vector_store.ids):
                if doc_id == vector_id:
                    vector_index = i
                    break
            
            if vector_index is None:
                return []
            
            # 获取前后向量
            start_index = max(0, vector_index - window_size)
            end_index = min(len(self.vector_store.documents), vector_index + window_size + 1)
            
            context_analysis = []
            target_content = self.vector_store.documents[vector_index]
            
            for i in range(start_index, end_index):
                if i == vector_index:
                    role = 'target'
                elif i < vector_index:
                    role = 'previous'
                else:
                    role = 'next'
                
                # 计算与目标向量的语义相似度
                semantic_similarity = 0.0
                current_content = self.vector_store.documents[i]
                try:
                    target_vector = self.vector_store.embedding_function([target_content])[0]
                    current_vector = self.vector_store.embedding_function([current_content])[0]
                    semantic_similarity = self._cosine_similarity(target_vector, current_vector)
                except Exception:
                    pass
                
                # 分析内容关联度
                content_relevance = self._analyze_content_relevance(target_content, current_content)
                
                context_analysis.append({
                    'role': role,
                    'id': self.vector_store.ids[i],
                    'content': current_content,
                    'metadata': self.vector_store.metadatas[i],
                    'distance_from_target': abs(i - vector_index),
                    'semantic_similarity': semantic_similarity,
                    'content_relevance': content_relevance,
                    'relevance_score': 0.7 * semantic_similarity + 0.3 * content_relevance
                })
            
            return context_analysis
        except Exception as e:
            print(f"分析上下文时出错: {e}")
            return []
    
    def _analyze_content_relevance(self, target_content: str, current_content: str) -> float:
        """分析内容关联度
        
        Args:
            target_content: 目标内容
            current_content: 当前内容
            
        Returns:
            内容关联度分数（0-1）
        """
        # 提取关键词
        target_keywords = self._extract_keywords(target_content)
        current_keywords = self._extract_keywords(current_content)
        
        if not target_keywords:
            return 0.0
        
        # 计算关键词重叠度
        common_keywords = set(target_keywords) & set(current_keywords)
        keyword_overlap = len(common_keywords) / len(target_keywords)
        
        # 检查领域关键词
        domain_overlap = 0.0
        target_domain_keywords = [kw for kw in target_keywords if kw in self.domain_keywords]
        if target_domain_keywords:
            current_domain_keywords = [kw for kw in current_keywords if kw in self.domain_keywords]
            domain_common = set(target_domain_keywords) & set(current_domain_keywords)
            domain_overlap = len(domain_common) / len(target_domain_keywords)
        
        # 综合分数
        return 0.6 * keyword_overlap + 0.4 * domain_overlap
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """计算余弦相似度
        
        Args:
            vec1: 向量1
            vec2: 向量2
            
        Returns:
            余弦相似度（0-1）
        """
        try:
            vec1_np = np.array(vec1)
            vec2_np = np.array(vec2)
            
            dot_product = np.dot(vec1_np, vec2_np)
            norm1 = np.linalg.norm(vec1_np)
            norm2 = np.linalg.norm(vec2_np)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return float(dot_product / (norm1 * norm2))
        except Exception:
            return 0.0
    
    def suggest_improvements(self, evaluation_results: Dict[str, Any]) -> List[str]:
        """根据评估结果建议改进
        
        Args:
            evaluation_results: 评估结果
            
        Returns:
            改进建议列表
        """
        suggestions = []
        
        if evaluation_results['semantic_consistency'] < 0.6:
            suggestions.append('提高语义相似度阈值，过滤低相关性结果')
        
        if evaluation_results['context_relevance'] < 0.5:
            suggestions.append('优化元数据索引，确保章节和页码信息准确')
        
        if evaluation_results['keyword_coverage'] < 0.4:
            suggestions.append('增强关键词提取算法，提高领域关键词识别能力')
        
        if evaluation_results['temporal_consistency'] < 0.6:
            suggestions.append('按章节和页码对检索结果进行排序，提高上下文连贯性')
        
        if evaluation_results['overall_quality'] < 0.5:
            suggestions.append('考虑使用混合检索策略，结合向量和关键词检索')
            suggestions.append('增加检索结果数量，提高覆盖范围')
        
        return suggestions


class OfflineQualityEvaluator:
    """离线质量评估器
    
    不调用AI模型的离线评估方法
    """
    
    def __init__(self):
        """初始化离线评估器"""
        self.domain_keywords = {
            '数据库', 'SQL', '事务', '索引', '范式', '规范化', '查询', '优化',
            '表', '视图', '触发器', '存储过程', '主键', '外键', '约束', '完整性',
            'ACID', '隔离级别', '死锁', '并发控制', '备份', '恢复', '性能', '存储'
        }
    
    def evaluate_offline(self, query: str, retrieval_results: List[Dict]) -> Dict[str, Any]:
        """离线评估检索质量
        
        Args:
            query: 查询问题
            retrieval_results: 检索结果列表
            
        Returns:
            离线评估结果
        """
        if not retrieval_results:
            return {
                'offline_quality_score': 0.0,
                'keyword_match_score': 0.0,
                'pattern_match_score': 0.0,
                'metadata_relevance': 0.0,
                'length_quality': 0.0,
                'offline_suggestions': []
            }
        
        # 1. 关键词匹配评估
        keyword_match_score = self._offline_keyword_match(query, retrieval_results)
        
        # 2. 模式匹配评估
        pattern_match_score = self._offline_pattern_match(query, retrieval_results)
        
        # 3. 元数据相关性评估
        metadata_relevance = self._offline_metadata_relevance(query, retrieval_results)
        
        # 4. 长度质量评估
        length_quality = self._offline_length_quality(retrieval_results)
        
        # 综合分数
        offline_quality_score = 0.4 * keyword_match_score + 0.3 * pattern_match_score + 0.2 * metadata_relevance + 0.1 * length_quality
        
        # 生成离线建议
        suggestions = []
        if keyword_match_score < 0.5:
            suggestions.append('增加关键词匹配权重')
        if pattern_match_score < 0.4:
            suggestions.append('优化模式识别规则')
        if metadata_relevance < 0.3:
            suggestions.append('完善元数据索引')
        
        return {
            'offline_quality_score': offline_quality_score,
            'keyword_match_score': keyword_match_score,
            'pattern_match_score': pattern_match_score,
            'metadata_relevance': metadata_relevance,
            'length_quality': length_quality,
            'offline_suggestions': suggestions
        }
    
    def _offline_keyword_match(self, query: str, retrieval_results: List[Dict]) -> float:
        """离线关键词匹配评估"""
        # 简单的关键词提取和匹配
        query_lower = query.lower()
        match_scores = []
        
        for result in retrieval_results:
            content_lower = result['content'].lower()
            # 计算重叠词
            query_words = set(query_lower.split())
            content_words = set(content_lower.split())
            common_words = query_words & content_words
            
            # 计算匹配分数
            if query_words:
                match_score = len(common_words) / len(query_words)
            else:
                match_score = 0.0
            
            # 增强：领域关键词权重
            domain_words_in_query = [word for word in query_words if word in self.domain_keywords]
            if domain_words_in_query:
                domain_common_words = [word for word in domain_words_in_query if word in content_words]
                if domain_common_words:
                    domain_score = len(domain_common_words) / len(domain_words_in_query)
                    match_score = 0.7 * match_score + 0.3 * domain_score
            
            match_scores.append(match_score)
        
        return np.mean(match_scores) if match_scores else 0.0
    
    def _offline_pattern_match(self, query: str, retrieval_results: List[Dict]) -> float:
        """离线模式匹配评估"""
        # 简单的模式匹配
        patterns = [
            r'什么是(.+)',
            r'(.+)是什么',
            r'如何(.+)',
            r'怎样(.+)',
            r'为什么(.+)',
            r'(.+)的原理',
            r'(.+)的方法',
            r'(.+)的步骤'
        ]
        
        pattern_scores = []
        for result in retrieval_results:
            content = result['content']
            score = 0.0
            
            # 检查是否包含问题中的核心概念
            for pattern in patterns:
                match = re.search(pattern, query)
                if match:
                    concept = match.group(1)
                    if concept in content:
                        score = 1.0
                        break
            
            pattern_scores.append(score)
        
        return np.mean(pattern_scores) if pattern_scores else 0.0
    
    def _offline_metadata_relevance(self, query: str, retrieval_results: List[Dict]) -> float:
        """离线元数据相关性评估"""
        metadata_scores = []
        
        for result in retrieval_results:
            metadata = result.get('metadata', {})
            score = 0.0
            
            # 检查章节信息
            chapter = metadata.get('chapter', '未知')
            if chapter != '未知':
                # 简单的章节匹配检查
                if str(chapter) in query:
                    score += 0.5
            
            # 检查源文件信息
            source = metadata.get('source', '未知')
            if source != '未知':
                # 简单的源文件匹配检查
                source_keywords = source.lower().split()
                query_keywords = query.lower().split()
                for word in source_keywords:
                    if word in query_keywords:
                        score += 0.3
                        break
            
            metadata_scores.append(min(1.0, score))
        
        return np.mean(metadata_scores) if metadata_scores else 0.0
    
    def _offline_length_quality(self, retrieval_results: List[Dict]) -> float:
        """离线长度质量评估"""
        length_scores = []
        
        for result in retrieval_results:
            content_length = len(result['content'])
            # 理想长度范围：100-500字符
            if 100 <= content_length <= 500:
                score = 1.0
            elif 50 <= content_length < 100 or 500 < content_length <= 800:
                score = 0.7
            elif 20 <= content_length < 50 or 800 < content_length <= 1000:
                score = 0.4
            else:
                score = 0.1
            
            length_scores.append(score)
        
        return np.mean(length_scores) if length_scores else 0.0
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """计算余弦相似度"""
        try:
            vec1_np = np.array(vec1)
            vec2_np = np.array(vec2)
            
            dot_product = np.dot(vec1_np, vec2_np)
            norm1 = np.linalg.norm(vec1_np)
            norm2 = np.linalg.norm(vec2_np)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return float(dot_product / (norm1 * norm2))
        except Exception:
            return 0.0
