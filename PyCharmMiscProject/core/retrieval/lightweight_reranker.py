"""
轻量级重排序器

功能：
1. 基于关键词匹配的重排序
2. 基于文本相似度的重排序
3. 基于元数据相关性的重排序
4. MMR多样性重排序
5. 不依赖任何外部模型，完全本地计算
"""

import re
import math
import numpy as np
from typing import List, Dict, Any, Optional, Set
from collections import Counter
from dataclasses import dataclass


@dataclass
class RerankConfig:
    """重排序配置 - 优化版（增强奖惩机制）"""
    keyword_weight: float = 0.20     # 关键词匹配权重（降低，为语义相关度让路）
    similarity_weight: float = 0.15  # 文本相似度权重（降低）
    semantic_weight: float = 0.55    # 语义相关性权重（大幅提高到0.55，优先考虑语义匹配）
    metadata_weight: float = 0.07    # 元数据权重（降低）
    diversity_weight: float = 0.02   # 多样性权重（降低，优先相关性）
    lambda_param: float = 0.95       # MMR相关性参数(0-1)（更注重相关性）
    base_weight: float = 0.03        # 原始相似度权重（降低，让语义相关度发挥主要作用）
    penalty_threshold: float = 0.30  # 惩罚阈值 - 降低阈值，更容易触发惩罚（针对低质量文档）
    penalty_factor: float = 0.85     # 惩罚因子 - 加大惩罚力度，对低质量文档进行明显惩罚
    keyword_boost_factor: float = 2.0 # 关键词匹配的增强因子（提高）
    semantic_boost_factor: float = 1.5 # 语义相关性的增强因子（提高）
    metadata_boost_factor: float = 1.3 # 元数据相关性的增强因子（提高）
    fuzzy_match_threshold: float = 0.6 # 模糊匹配阈值（用于关键词部分匹配）
    partial_match_weight: float = 0.6  # 部分匹配的权重
    # Bonus配置
    bonus_threshold: float = 0.4     # 奖励阈值 - 降低门槛，更容易获得奖励
    bonus_semantic_threshold: float = 0.4 # 语义相关性奖励阈值 - 降低门槛
    bonus_factor: float = 1.20       # 奖励因子（20%奖励，加大奖励力度）
    # 新增配置：增强奖惩机制的敏感性
    strict_penalty_threshold: float = 0.20  # 严格惩罚阈值 - 低于此值的文档将被大幅惩罚
    strict_penalty_factor: float = 0.50     # 严格惩罚因子 - 大幅降低分数
    high_bonus_threshold: float = 0.7       # 高分奖励阈值 - 超过此值获得额外奖励
    high_bonus_factor: float = 1.30         # 高分奖励因子（30%额外奖励）

    def __post_init__(self):
        """验证权重配置"""
        total_weight = self.keyword_weight + self.similarity_weight + self.semantic_weight + self.metadata_weight + self.base_weight
        if abs(total_weight - 1.0) > 0.01:
            print(f"[WARNING] 权重总和为 {total_weight:.4f}，建议调整为1.0")


class LightweightReranker:
    """
    轻量级重排序器
    
    使用多种本地策略进行重排序，不依赖任何外部模型：
    1. 关键词匹配评分
    2. TF-IDF相似度评分
    3. 元数据相关性评分
    4. MMR多样性调整
    
    适合小规模检索结果的重排序，计算快速且稳定。
    """
    
    # 领域特定关键词集合（用于提高匹配权重）
    DOMAIN_SPECIFIC_KEYWORDS = {'视图', 'view', '索引', 'index', '事务', 'transaction', 
                               'sql', '查询', '范式', 'normalization', '并发', 'concurrency',
                               '锁', 'lock', 'acid', '主键', '外键', 'schema', '表结构',
                               '虚拟表', '视图定义', '索引结构', '查询优化', '表', '键', '库'}
    
    # 重要的单字关键词（不应该被过滤）
    IMPORTANT_SINGLE_CHARS = {'锁', '表', '键', '库', '图', '索引'}
    
    def __init__(self, config: Optional[RerankConfig] = None):
        """
        初始化轻量级重排序器
        
        Args:
            config: 重排序配置，如果为None则使用默认配置
        """
        self.config = config or RerankConfig()
    
    def rerank(self, query: str, results: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        对检索结果进行重排序
        
        Args:
            query: 查询文本
            results: 检索结果列表
            top_k: 返回的top-k结果数量
            
        Returns:
            重排序后的结果列表
        """
        if not results:
            return results
        
        # 提取查询关键词
        query_keywords = self._extract_keywords(query)
        print(f"查询关键词: {query_keywords}")
        
        # 为每个结果计算综合分数
        for idx, result in enumerate(results):
            content = result.get('content', '')
            metadata = result.get('metadata', {})
            base_score = result.get('score', result.get('similarity', 0))
            
            # 计算各项分数
            keyword_score = self._calculate_keyword_score(query, content, query_keywords)
            similarity_score = self._calculate_similarity_score(query, content)
            metadata_score = self._calculate_metadata_score(query, metadata)
            semantic_score = self._calculate_semantic_relevance(query, content)
            
            # 综合分数 - 优化版：使用更激进的评分策略，让其他评分维度能够有效影响最终结果
            # 策略：降低base_score影响，增加其他评分的作用
            # 使用非线性变换，优化评分区分度
            # 关键改进：移除保底分机制，让不相关内容的分数真正接近0
            # 同时增强高相关性内容的奖励，提高整体区分度
            
            # 关键词分数：移除保底分，完全不匹配时为0
            # 使用指数变换增强区分度：高分更高，低分更低
            boosted_keyword = min(pow(keyword_score, 0.7) * 1.1, 1.0) if keyword_score > 0 else 0.0
            
            # 相似度分数：移除保底分，使用非线性变换增强区分度
            # cos(x)变换让分数分布更合理，高分更高，低分更低
            if similarity_score > 0:
                boosted_similarity = min((1 - math.cos(similarity_score * math.pi)) / 2 * 1.2, 1.0)
            else:
                boosted_similarity = 0.0
            
            # 语义相关性分数：移除保底分，使用非线性变换
            boosted_semantic = min(pow(semantic_score, 0.6) * 1.15, 1.0) if semantic_score > 0.05 else 0.0
            
            # 元数据分数：移除保底分，完全不匹配时为0
            # 使用更陡峭的非线性变换，增强区分度
            boosted_metadata = min(pow(metadata_score, 0.5) * 1.2, 1.0) if metadata_score > 0 else 0.0
            
            # 综合分数计算 - 优化版：提高base_score权重，让向量检索的初始评分发挥更大作用
            # 各项分数经过非线性变换后已经有较好的区分度，权重设置更均衡
            final_score = (
                base_score * (self.config.base_weight + 0.15) +  # 提高base_score权重，让初始向量相似度更重要
                boosted_keyword * self.config.keyword_weight * 2 +  # 使用boosted分数
                boosted_similarity * self.config.similarity_weight * 2 +  # 使用boosted分数
                boosted_semantic * self.config.semantic_weight * 2 +  # 使用boosted分数
                boosted_metadata * self.config.metadata_weight * 2  # 使用boosted分数
            )
            
            # 归一化处理，确保分数在0-1范围内（更新为新的权重系数）
            total_weight = (
                self.config.base_weight + 0.15 +  # 更新base_score权重
                self.config.keyword_weight * 2 +
                self.config.similarity_weight * 2 +
                self.config.semantic_weight * 2 +
                self.config.metadata_weight * 2
            )
            if total_weight > 0:
                final_score = final_score / total_weight
            
            # ========== 增强惩罚机制 ==========
            # 关键改进：增加惩罚敏感度，更容易触发惩罚，有效过滤不相关内容
            penalty_applied = False
            
            # 1. 如果关键词和元数据都完全不匹配，显著降低分数
            if keyword_score == 0 and metadata_score == 0:
                penalty_applied = True
                final_score = final_score * 0.5  # 降低50%
            
            # 2. 如果领域特定关键词完全不匹配（查询中有领域关键词但内容中没有）
            has_domain_keyword = any(kw.lower() in self.DOMAIN_SPECIFIC_KEYWORDS for kw in query_keywords)
            if has_domain_keyword and keyword_score < 0.3:  # 阈值提高，更容易触发惩罚
                penalty_applied = True
                final_score = final_score * 0.7  # 降低30%
            
            # 3. 对高base_score但低相关性的文档进行惩罚
            if base_score > 0.7 and keyword_score < 0.3 and semantic_score < 0.3:  # 降低阈值，更容易触发
                penalty_applied = True
                final_score = final_score * 0.7  # 降低30%
            
            # 4. 如果内容与查询完全不相关（关键词和语义都很低），大幅惩罚
            if keyword_score < 0.15 and semantic_score < 0.2:  # 阈值放宽，更容易触发
                penalty_applied = True
                final_score = final_score * 0.4  # 降低60%
            
            # 5. 对高base_score但低关键词匹配的文档进行惩罚
            if base_score > 0.75 and keyword_score < 0.3:  # 降低阈值，更容易触发
                penalty_applied = True
                final_score = final_score * 0.7  # 降低30%
            
            # 6. 对低分文档进行惩罚（使用新的配置参数）
            if base_score < self.config.penalty_threshold:
                penalty_applied = True
                # 如果语义相关性也很低，使用严格惩罚
                if semantic_score < self.config.strict_penalty_threshold:
                    final_score *= self.config.strict_penalty_factor  # 大幅降低（50%）
                elif semantic_score < 0.3:
                    final_score *= self.config.penalty_factor * 0.8  # 适度惩罚
                else:
                    final_score *= self.config.penalty_factor
            
            # 7. 额外：如果元数据完全不匹配，适度惩罚
            if metadata_score == 0 and keyword_score < 0.2:
                penalty_applied = True
                final_score = final_score * 0.85
            
            # ========== 增强奖励机制 ==========
            # 让高相关性内容获得更高分数，提高区分度
            bonus_applied = False
            
            # 奖励条件1：base_score高且语义相关性高（降低门槛）
            if base_score >= self.config.bonus_threshold and semantic_score >= self.config.bonus_semantic_threshold:
                bonus_applied = True
                final_score = min(final_score * self.config.bonus_factor, 1.0)
            
            # 奖励条件2：高分奖励 - base_score特别高时获得额外奖励
            if base_score >= self.config.high_bonus_threshold:
                bonus_applied = True
                final_score = min(final_score * self.config.high_bonus_factor, 1.0)
            
            # 奖励条件3：关键词匹配度高
            if keyword_score >= 0.5:  # 降低门槛
                bonus_applied = True
                final_score = min(final_score * 1.15, 1.0)  # 额外15%奖励
            
            # 奖励条件4：关键词匹配度非常高
            if keyword_score >= 0.7:
                bonus_applied = True
                final_score = min(final_score * 1.20, 1.0)  # 额外20%奖励
            
            # 奖励条件5：关键词和语义都高（叠加奖励）
            if keyword_score >= 0.4 and semantic_score >= 0.4:  # 降低门槛
                bonus_applied = True
                final_score = min(final_score * 1.18, 1.0)  # 额外18%奖励
            
            # 奖励条件6：语义相关性特别高
            if semantic_score >= 0.7:
                bonus_applied = True
                final_score = min(final_score * 1.15, 1.0)  # 额外15%奖励
            
            # 奖励条件7：元数据匹配度高
            if metadata_score >= 0.6:
                bonus_applied = True
                final_score = min(final_score * 1.10, 1.0)  # 额外10%奖励
            
            # 确保分数在0-1范围内
            final_score = max(0.0, min(1.0, final_score))
            
            # 调试日志：检查各项分数是否正常
            if idx < 3:  # 只打印前3个结果的详细信息
                print(f"\n结果 {idx+1} 分数分析:")
                print(f"  base_score: {base_score:.4f} (权重: {self.config.base_weight})")
                print(f"  keyword_score: {keyword_score:.4f} (权重: {self.config.keyword_weight})")
                print(f"  similarity_score: {similarity_score:.4f} (权重: {self.config.similarity_weight})")
                print(f"  semantic_score: {semantic_score:.4f} (权重: {self.config.semantic_weight})")
                print(f"  metadata_score: {metadata_score:.4f} (权重: {self.config.metadata_weight})")
                print(f"  penalty_applied: {penalty_applied}, bonus_applied: {bonus_applied}")
                print(f"  final_score: {final_score:.4f}")
                
                # 检测异常情况
                if base_score == 0:
                    print("  Warning: base_score为0")
                if keyword_score == 0:
                    print("  Warning: keyword_score为0")
                if semantic_score == 0:
                    print("  Warning: semantic_score为0")
                if final_score < 0.1:
                    print("  Warning: final_score低于0.1")
            
            result['rerank_score'] = final_score
            result['keyword_score'] = keyword_score
            result['similarity_score'] = similarity_score
            result['metadata_score'] = metadata_score
            result['semantic_score'] = semantic_score
            result['penalty_applied'] = penalty_applied
        
        # MMR重排序（如果结果数量大于1）
        if len(results) > 1:
            results = self._mmr_rerank(results, query_keywords, top_k)
        else:
            # 按分数排序
            results.sort(key=lambda x: x.get('rerank_score', 0), reverse=True)
        
        return results[:top_k]
    
    def _extract_keywords(self, text: str) -> List[str]:
        """
        提取文本关键词（支持中英文混合）
        
        使用 NLPUtils 的复合术语识别功能，确保技术术语（如"第三范式"）不被拆分
        """
        from core.utils.nlp_utils import nlp_utils
        return nlp_utils.extract_keywords(text)
    
    def _calculate_keyword_score(self, query: str, content, keywords: List[str]) -> float:
        """
        计算关键词匹配分数（优化版）- 支持中英文混合匹配
        
        Args:
            query: 查询文本（用于判断语言方向）
            content: 文档内容（字符串或字典）
            keywords: 关键词列表
            
        Returns:
            关键词匹配分数 (0-1)
        """
        if not keywords:
            return 0.0
        
        # 统一content格式
        if isinstance(content, dict):
            content_str = content.get('content', '')
        elif isinstance(content, str):
            content_str = content
        else:
            content_str = str(content)
        
        content_lower = content_str.lower()
        match_count = 0
        partial_match_count = 0
        
        # 定义中英文关键词映射（数据库领域）
        keyword_translations = {
            # 事务相关
            '事务': ['transaction', 'transactions'],
            'acid': ['acid', 'atomicity', 'consistency', 'isolation', 'durability'],
            '原子性': ['atomicity'],
            '一致性': ['consistency'],
            '隔离性': ['isolation'],
            '持久性': ['durability'],
            '回滚': ['rollback', 'abort'],
            '提交': ['commit'],
            'transaction': ['事务'],
            'transactions': ['事务'],
            'atomicity': ['原子性', '原子'],
            'consistency': ['一致性', '一致'],
            'isolation': ['隔离性', '隔离'],
            'durability': ['持久性', '持久'],
            'rollback': ['回滚'],
            'commit': ['提交'],
            
            # SQL相关
            'sql': ['sql', 'query', 'select', 'insert', 'update', 'delete', '结构化查询语言'],
            '查询': ['query', 'select', 'search'],
            '连接': ['join', 'inner join', 'left join', 'right join', 'outer join'],
            'join': ['连接', '联结'],
            'select': ['选择', '查询'],
            'insert': ['插入'],
            'update': ['更新'],
            'delete': ['删除'],
            
            # 索引相关
            '索引': ['index', 'indexes', 'indexing'],
            'index': ['索引'],
            'indexes': ['索引'],
            
            # 视图相关
            '视图': ['view', 'views'],
            'view': ['视图'],
            'views': ['视图'],
            
            # 并发控制相关
            '并发': ['concurrency', 'concurrent', 'locking'],
            '锁': ['lock', 'locking', 'locked'],
            'locking': ['锁', '锁定'],
            'concurrency': ['并发'],
            'deadlock': ['死锁'],
            '死锁': ['deadlock'],
            
            # 范式相关
            '范式': ['normal form', 'normalization'],
            '三范式': ['3nf', 'third normal form'],
            '第三范式': ['3nf', 'third normal form'],
            'first normal form': ['第一范式', '1nf'],
            'second normal form': ['第二范式', '2nf'],
            'third normal form': ['第三范式', '3nf'],
            'normalization': ['规范化', '范式'],
            'normal form': ['范式'],
            '1nf': ['第一范式'],
            '2nf': ['第二范式'],
            '3nf': ['第三范式', '三范式'],
            
            # 性能优化相关
            '优化': ['optimization', 'optimize', 'performance'],
            '性能': ['performance', 'efficiency'],
            'optimization': ['优化'],
            
            # 数据库基础
            '数据库': ['database', 'dbms'],
            '表': ['table', 'relation'],
            '表结构': ['schema', 'table structure'],
            'schema': ['模式', '表结构'],
            'relation': ['关系', '表'],
            'attribute': ['属性', '字段'],
            '字段': ['attribute', 'column'],
            'column': ['列', '字段'],
            
            # 完整性约束
            '约束': ['constraint', 'constraints'],
            '主键': ['primary key', 'pk'],
            '外键': ['foreign key', 'fk'],
            'primary key': ['主键'],
            'foreign key': ['外键'],
            'constraint': ['约束'],
            
            # 新增：更多常用数据库术语
            '什么': ['what', 'define', 'explain'],
            '如何': ['how', 'how to', 'method'],
            '定义': ['define', 'definition'],
            '作用': ['function', 'role', 'purpose'],
            '区别': ['difference', 'compare'],
            '原理': ['principle', 'mechanism'],
            '方法': ['method', 'approach', 'way'],
            '步骤': ['step', 'procedure'],
            '特点': ['feature', 'characteristic'],
            '优点': ['advantage', 'benefit'],
            '缺点': ['disadvantage', 'drawback']
        }
        
        # 使用类级别的领域特定关键词集合
        for keyword in keywords:
            keyword_lower = keyword.lower()
            matched = False
            
            # 确定关键词权重：领域特定关键词权重更高
            weight = 1.5 if keyword_lower in self.DOMAIN_SPECIFIC_KEYWORDS else 1.0
            
            # 完全匹配
            if keyword_lower in content_lower:
                match_count += weight
                matched = True
            else:
                # 检查翻译匹配
                if keyword_lower in keyword_translations:
                    for translated_keyword in keyword_translations[keyword_lower]:
                        if translated_keyword.lower() in content_lower:
                            match_count += 0.8 * weight  # 翻译匹配权重稍低
                            matched = True
                            break
            
            if not matched:
                # 部分匹配（关键词的一部分在内容中）
                if len(keyword_lower) > 2:
                    for i in range(len(keyword_lower) - 1, 2, -1):
                        substring = keyword_lower[:i]
                        if substring in content_lower:
                            partial_match_count += 0.5 * weight
                            break
        
        # 综合分数：完全匹配 + 部分匹配
        total_score = (match_count + partial_match_count) / len(keywords)
        
        # 内容深度加分：如果内容包含多个数据库领域的专业关键词，给予额外加分
        content_lower = content_str.lower()
        
        # 事务相关关键词
        transaction_keywords = ['transaction', 'transactions', 'acid', 'atomicity', 'consistency', 'isolation', 'durability', 'rollback', 'commit']
        transaction_chinese_keywords = ['事务', '原子性', '一致性', '隔离性', '持久性', '回滚', '提交']
        
        # SQL相关关键词
        sql_keywords = ['sql', 'query', 'select', 'insert', 'update', 'delete', 'join', 'where', 'from']
        sql_chinese_keywords = ['查询', '连接', '选择', '插入', '更新', '删除', '条件']
        
        # 索引相关关键词
        index_keywords = ['index', 'indexes', 'indexing', 'primary key', 'foreign key']
        index_chinese_keywords = ['索引', '主键', '外键']
        
        # 并发控制关键词
        concurrency_keywords = ['concurrency', 'locking', 'deadlock', 'lock']
        concurrency_chinese_keywords = ['并发', '锁', '死锁']
        
        # 范式相关关键词
        normal_keywords = ['normal form', 'normalization', '3nf', '2nf', '1nf']
        normal_chinese_keywords = ['范式', '规范化', '三范式', '二范式', '一范式']
        
        # 计算内容中包含的专业关键词数量
        keyword_count = 0
        all_keywords = transaction_keywords + transaction_chinese_keywords + \
                       sql_keywords + sql_chinese_keywords + \
                       index_keywords + index_chinese_keywords + \
                       concurrency_keywords + concurrency_chinese_keywords + \
                       normal_keywords + normal_chinese_keywords
        
        for kw in all_keywords:
            if kw in content_lower:
                keyword_count += 1
        
        # 如果内容包含多个专业关键词，说明内容更深入，给予额外加分
        if keyword_count >= 3:
            depth_bonus = min(0.20, keyword_count * 0.04)
            total_score = min(total_score + depth_bonus, 1.0)
        
        return min(total_score, 1.0)
    
    def _calculate_similarity_score(self, query: str, content) -> float:
        """
        计算文本相似度分数（优化版 - 基于余弦相似度，支持中英文混合匹配）
        
        关键改进：
        1. 扩展中英文关键词映射表
        2. 添加备选方案：当关键词提取失败时，使用字符级匹配
        3. 改进空关键词处理逻辑
        
        Args:
            query: 查询文本
            content: 文档内容（字符串或字典）
            
        Returns:
            相似度分数 (0-1)
        """
        # 统一content格式
        if isinstance(content, dict):
            content_str = content.get('content', '')
        elif isinstance(content, str):
            content_str = content
        else:
            content_str = str(content)
        
        # 提取关键词
        query_words = self._extract_keywords(query)
        content_words = self._extract_keywords(content_str)
        
        # 如果关键词提取失败，尝试字符级匹配作为备选
        if not query_words or not content_words:
            return self._calculate_fallback_similarity(query, content_str)
        
        # 扩展中英文关键词映射（大幅扩展）
        keyword_translations = {
            # 事务相关
            '事务': ['transaction', 'transactions'],
            'acid': ['acid', 'atomicity', 'consistency', 'isolation', 'durability'],
            '原子性': ['atomicity'],
            '一致性': ['consistency'],
            '隔离性': ['isolation'],
            '持久性': ['durability'],
            '回滚': ['rollback', 'abort'],
            '提交': ['commit'],
            'transaction': ['事务'],
            'transactions': ['事务'],
            'atomicity': ['原子性', '原子'],
            'consistency': ['一致性', '一致'],
            'isolation': ['隔离性', '隔离'],
            'durability': ['持久性', '持久'],
            'rollback': ['回滚'],
            'commit': ['提交'],
            
            # SQL相关 - 扩展
            'sql': ['sql', 'query', 'select', 'insert', 'update', 'delete', '结构化查询语言', 'database query'],
            '查询': ['query', 'select', 'search', 'find', 'look up'],
            '连接': ['join', 'inner join', 'left join', 'right join', 'outer join', 'connect', 'link'],
            'join': ['连接', '联结', '关联'],
            'select': ['选择', '查询', '选取'],
            'insert': ['插入', '添加'],
            'update': ['更新', '修改'],
            'delete': ['删除', '移除'],
            'where': ['条件', '过滤'],
            'from': ['从', '来源'],
            'group': ['分组', '聚合'],
            'order': ['排序'],
            'limit': ['限制', '分页'],
            
            # 数据库基础 - 扩展
            'database': ['数据库', 'dbms', '数据管理系统'],
            '数据库': ['database', 'dbms', 'data management'],
            '表': ['table', 'relation', 'relation table'],
            '字段': ['column', 'field', 'attribute'],
            '行': ['row', 'record'],
            
            # 索引相关
            '索引': ['index', 'indexes', 'indexing'],
            'index': ['索引'],
            
            # 视图相关
            '视图': ['view', 'views'],
            'view': ['视图'],
            
            # 约束相关
            '主键': ['primary key', 'pk'],
            '外键': ['foreign key', 'fk'],
            '约束': ['constraint', 'constraints'],
            
            # 并发控制
            '并发': ['concurrency', 'concurrent'],
            '锁': ['lock', 'locking'],
            '死锁': ['deadlock'],
            
            # 范式相关
            '范式': ['normal form', 'normalization'],
            '规范化': ['normalization'],
            
            # 性能优化
            '优化': ['optimization', 'optimize'],
            '性能': ['performance'],
            
            # 通用疑问词
            '什么': ['what', 'define', 'explain', 'describe'],
            '如何': ['how', 'how to', 'method', 'approach'],
            '为什么': ['why', 'reason', 'cause'],
            '作用': ['function', 'role', 'purpose', 'use'],
            '区别': ['difference', 'compare', 'distinguish'],
            '原理': ['principle', 'mechanism', 'theory'],
            '方法': ['method', 'way', 'approach'],
            '步骤': ['step', 'procedure', 'process'],
            '特点': ['feature', 'characteristic', 'trait'],
            '优点': ['advantage', 'benefit', 'merit'],
            '缺点': ['disadvantage', 'drawback', 'demerit']
        }
        
        # 扩展查询关键词（添加翻译）
        expanded_query_words = query_words.copy()
        for word in query_words:
            if word.lower() in keyword_translations:
                expanded_query_words.extend(keyword_translations[word.lower()])
        
        # 扩展内容关键词（添加翻译）
        expanded_content_words = content_words.copy()
        for word in content_words:
            if word.lower() in keyword_translations:
                expanded_content_words.extend(keyword_translations[word.lower()])
        
        # 计算词频（使用扩展后的关键词）
        query_freq = Counter(expanded_query_words)
        content_freq = Counter(expanded_content_words)
        
        # 获取所有唯一词
        all_words = set(expanded_query_words) | set(expanded_content_words)
        
        # 构建向量
        query_vector = [query_freq.get(word, 0) for word in all_words]
        content_vector = [content_freq.get(word, 0) for word in all_words]
        
        # 计算余弦相似度
        dot_product = sum(q * c for q, c in zip(query_vector, content_vector))
        query_norm = math.sqrt(sum(q ** 2 for q in query_vector))
        content_norm = math.sqrt(sum(c ** 2 for c in content_vector))
        
        if query_norm == 0 or content_norm == 0:
            return self._calculate_fallback_similarity(query, content_str)
        
        cosine_similarity = dot_product / (query_norm * content_norm)
        
        # 如果余弦相似度太低，回退到Jaccard相似度（使用扩展后的关键词）
        if cosine_similarity < 0.1:
            query_set = set(expanded_query_words)
            content_set = set(expanded_content_words)
            intersection = query_set & content_set
            union = query_set | content_set
            jaccard_similarity = len(intersection) / len(union) if union else 0.0
            return jaccard_similarity
        
        return cosine_similarity
    
    def _calculate_fallback_similarity(self, query: str, content_str: str) -> float:
        """
        备选相似度计算方法：当关键词提取失败时使用字符级匹配
        
        Args:
            query: 查询文本
            content: 文档内容字符串
            
        Returns:
            相似度分数 (0-1)
        """
        if not query or not content_str:
            return 0.0
        
        query_lower = query.lower()
        content_lower = content_str.lower()
        
        # 字符级Jaccard相似度
        query_chars = set(query_lower)
        content_chars = set(content_lower)
        
        intersection = query_chars & content_chars
        union = query_chars | content_chars
        
        if not union:
            return 0.0
        
        char_jaccard = len(intersection) / len(union)
        
        # 检查是否有连续字符匹配
        max_match_length = 0
        for i in range(len(query_lower) - 1):
            for j in range(i + 2, min(i + 10, len(query_lower) + 1)):
                substring = query_lower[i:j]
                if substring in content_lower:
                    max_match_length = max(max_match_length, j - i)
        
        # 综合分数
        substring_bonus = min(max_match_length / 10, 0.3)
        
        return min(char_jaccard + substring_bonus, 1.0)
    
    def _calculate_metadata_score(self, query: str, metadata: Dict[str, Any]) -> float:
        """
        计算元数据相关性分数（优化版）
        
        优化特性：
        1. 支持中文分词匹配（使用NLPUtils，支持复合术语识别）
        2. 支持中英文混合匹配（如查询中文，元数据英文标签）
        3. 添加详细的调试日志
        4. 使用更宽松的匹配策略
        5. 改进中文关键词提取
        
        Args:
            query: 查询文本
            metadata: 文档元数据
            
        Returns:
            元数据相关性分数 (0-1)
        """
        if not metadata:
            print("  Warning: metadata为空")
            return 0.0
        
        score = 0.0
        score_details = []
        query_lower = query.lower()
        
        # 提取查询关键词（使用NLPUtils，支持复合术语识别如"第三范式"）
        from core.utils.nlp_utils import nlp_utils
        query_keywords = nlp_utils.extract_keywords(query)
        query_words = set([kw.lower() for kw in query_keywords])
        
        # 对于中文，添加单个字符的匹配（处理没有空格的情况）
        if self._contains_chinese(query):
            query_chars = set(query_lower)
        else:
            query_chars = set()
        
        # 检查标题匹配
        title = metadata.get('title', '')
        if title and isinstance(title, str):
            title_lower = title.lower()
            # 完全匹配
            if any(word in title_lower for word in query_words):
                score += 0.4
                score_details.append(f"标题匹配 (+0.4)")
            # 部分匹配（至少3个字符）
            elif any(word[:3] in title_lower for word in query_words if len(word) > 3):
                score += 0.2
                score_details.append(f"标题部分匹配 (+0.2)")
            # 中文单字符匹配
            elif any(char in title_lower for char in query_chars):
                score += 0.1
                score_details.append(f"标题字符匹配 (+0.1)")
        
        # 检查章节匹配
        chapter = metadata.get('chapter', '')
        if chapter:
            if isinstance(chapter, str):
                chapter_lower = chapter.lower()
                if any(word in chapter_lower for word in query_words):
                    score += 0.3
                    score_details.append(f"章节匹配 (+0.3)")
                elif any(word[:2] in chapter_lower for word in query_words if len(word) > 2):
                    score += 0.15
                    score_details.append(f"章节部分匹配 (+0.15)")
            elif isinstance(chapter, (int, float)):
                # 如果章节是数字，检查查询中是否包含该数字
                if str(chapter) in query:
                    score += 0.3
                    score_details.append(f"章节数字匹配 (+0.3)")
        
        # 检查知识点匹配（最重要的元数据之一）
        # 支持多种字段名：knowledge_point, keyword, keywords
        knowledge_point = metadata.get('knowledge_point', '')
        
        # 如果没有knowledge_point，尝试keyword字段（单数形式）
        if not knowledge_point:
            knowledge_point = metadata.get('keyword', '')
        
        # 如果keyword是列表，转换为字符串
        if isinstance(knowledge_point, list):
            knowledge_point = ' '.join(knowledge_point)
        
        if knowledge_point and isinstance(knowledge_point, str):
            kp_lower = knowledge_point.lower()
            kp_parts = set(kp_lower.replace('_', ' ').replace('-', ' ').split())
            
            # 双向匹配：查询关键词在知识点中，或知识点关键词在查询中
            query_in_kp = any(word in kp_lower for word in query_words)
            kp_in_query = any(kp_word in query_lower for kp_word in kp_parts)
            
            if query_in_kp or kp_in_query:
                score += 0.4  # 提高知识点匹配权重
                score_details.append(f"知识点匹配 (+0.4): {knowledge_point}")
            # 部分匹配
            elif any(word[:3] in kp_lower for word in query_words if len(word) > 3):
                score += 0.2
                score_details.append(f"知识点部分匹配 (+0.2)")
            # 检查缩写匹配（如ACID, SQL等）
            elif any(acronym in kp_lower for acronym in ['acid', 'sql', 'ddl', 'dml', 'bcnf', 'dbms', 'join'] if acronym in query_lower):
                score += 0.25
                score_details.append(f"知识点缩写匹配 (+0.25)")
        
        # 检查source匹配
        source = metadata.get('source', '')
        if source and isinstance(source, str):
            source_lower = source.lower()
            if any(word in source_lower for word in query_words):
                score += 0.1
                score_details.append(f"来源匹配 (+0.1)")
        
        # 检查keywords字段（优化版：增加中英文匹配和部分匹配）
        metadata_keywords = metadata.get('keywords', [])
        if metadata_keywords and isinstance(metadata_keywords, list):
            found_keyword = False
            for kw in metadata_keywords:
                if isinstance(kw, str):
                    kw_lower = kw.lower()
                    # 双向匹配：查询关键词在元数据关键词中，或元数据关键词在查询中
                    query_in_kw = any(word in kw_lower for word in query_words)
                    kw_in_query = kw_lower in query_lower
                    
                    if query_in_kw or kw_in_query:
                        score += 0.2
                        score_details.append(f"关键词匹配 (+0.2): {kw}")
                        found_keyword = True
                        break
                    # 部分匹配（至少3个字符）
                    elif len(kw_lower) > 2:
                        for word in query_words:
                            if len(word) > 2 and (kw_lower[:3] in word or word[:3] in kw_lower):
                                score += 0.1
                                score_details.append(f"关键词部分匹配 (+0.1): {kw}")
                                found_keyword = True
                                break
            
            # 如果没有找到匹配的关键词，但元数据中包含领域相关词汇，给予基础分
            if not found_keyword:
                # 检查是否包含任何数据库领域关键词
                domain_keywords = ['transaction', 'sql', 'index', 'view', 'acid', 'database', 'join', 'query', 'schema', 'constraint']
                for kw in metadata_keywords:
                    if isinstance(kw, str) and kw.lower() in domain_keywords:
                        score += 0.05
                        score_details.append(f"领域关键词匹配 (+0.05): {kw}")
                        break
                # print(f"  Warning: metadata_keywords中没有匹配的关键词: {metadata_keywords}")
        
        # 检查其他可能的元数据字段
        other_fields = ['section', 'topic', 'category', 'module']
        for field in other_fields:
            value = metadata.get(field, '')
            if value and isinstance(value, str):
                value_lower = value.lower()
                if any(word in value_lower for word in query_words):
                    score += 0.15
                    score_details.append(f"{field}匹配 (+0.15)")
        
        final_score = min(score, 1.0)
        
        # 调试日志：如果分数为0且元数据非空，打印详细信息
        if final_score == 0.0 and metadata:
            print(f"  Warning: metadata_score为0，元数据: {metadata}")
            print(f"  查询: {query}")
        
        return final_score
    
    def _contains_chinese(self, text: str) -> bool:
        """检查文本是否包含中文字符"""
        return any('\u4e00' <= char <= '\u9fff' for char in text)
    
    def _mmr_rerank(self, results: List[Dict[str, Any]], 
                   query_keywords: List[str], top_k: int) -> List[Dict[str, Any]]:
        """
        使用MMR算法进行多样性重排序
        
        Args:
            results: 检索结果列表
            query_keywords: 查询关键词
            top_k: 返回结果数量
            
        Returns:
            MMR重排序后的结果列表
        """
        selected = []
        candidates = results.copy()
        
        while len(selected) < top_k and candidates:
            if not selected:
                # 选择第一个：分数最高的
                best = max(candidates, key=lambda x: x.get('rerank_score', 0))
            else:
                # MMR选择：平衡相关性和多样性
                best_mmr_score = -float('inf')
                best = None
                
                for candidate in candidates:
                    # 相关性部分
                    relevance = candidate.get('rerank_score', 0)
                    
                    # 多样性部分（与已选结果的相似度）
                    max_sim = 0.0
                    for s in selected:
                        sim = self._calculate_content_similarity(
                            candidate.get('content', ''),
                            s.get('content', '')
                        )
                        max_sim = max(max_sim, sim)
                    
                    # MMR分数
                    mmr_score = (self.config.lambda_param * relevance - 
                               (1 - self.config.lambda_param) * max_sim)
                    
                    if mmr_score > best_mmr_score:
                        best_mmr_score = mmr_score
                        best = candidate
            
            if best:
                selected.append(best)
                candidates.remove(best)
        
        return selected
    
    def _calculate_content_similarity(self, content1: str, content2: str) -> float:
        """
        计算两个内容的相似度
        
        Args:
            content1: 内容1
            content2: 内容2
            
        Returns:
            相似度分数 (0-1)
        """
        # 使用简化的余弦相似度
        words1 = self._extract_keywords(content1)
        words2 = self._extract_keywords(content2)
        
        if not words1 or not words2:
            return self._calculate_fallback_similarity(content1, content2)
        
        # 计算词频
        freq1 = Counter(words1)
        freq2 = Counter(words2)
        
        # 计算点积
        all_words = set(words1) | set(words2)
        dot_product = sum(freq1[w] * freq2[w] for w in all_words)
        
        # 计算模
        norm1 = math.sqrt(sum(freq1[w] ** 2 for w in words1))
        norm2 = math.sqrt(sum(freq2[w] ** 2 for w in words2))
        
        if norm1 == 0 or norm2 == 0:
            return self._calculate_fallback_similarity(content1, content2)
        
        return dot_product / (norm1 * norm2)
    
    def _calculate_semantic_relevance(self, query: str, content) -> float:
        """
        计算语义相关性分数（增强版）
        
        优化策略：
        1. 增加领域知识支持（语义关系映射）
        2. 改进上下文相关性计算
        3. 增加语义扩展匹配（同义词、相关概念）
        4. 调整权重分配，提高语义理解能力
        5. 对于高度相关的内容给予更高分数
        6. 添加备选方案：当关键词提取失败时使用字符级匹配
        
        Args:
            query: 查询文本
            content: 文档内容（字符串或字典）
            
        Returns:
            语义相关性分数 (0-1)
        """
        # 统一content格式
        if isinstance(content, dict):
            content_str = content.get('content', '')
        elif isinstance(content, str):
            content_str = content
        else:
            content_str = str(content)
        
        # 提取关键词
        query_words = self._extract_keywords(query)
        content_words = self._extract_keywords(content_str)
        
        # 如果关键词提取失败，使用备选方案
        if not query_words or not content_words:
            return self._calculate_fallback_similarity(query, content_str)
        
        query_set = set(query_words)
        content_set = set(content_words)
        query_lower = query.lower()
        content_str_lower = content_str.lower()
        
        # 1. 精确关键词匹配度
        keyword_match = len(query_set & content_set) / len(query_set) if query_set else 0.0
        
        # 2. 语义相似度（基于词袋模型）
        vocab = set(query_words + content_words)
        query_vec = [1 if word in query_set else 0 for word in vocab]
        content_vec = [1 if word in content_set else 0 for word in vocab]
        
        dot_product = sum(q * c for q, c in zip(query_vec, content_vec))
        query_norm = math.sqrt(sum(q ** 2 for q in query_vec))
        content_norm = math.sqrt(sum(c ** 2 for c in content_vec))
        
        semantic_similarity = dot_product / (query_norm * content_norm) if query_norm * content_norm > 0 else 0.0
        
        # 3. 领域语义关系匹配（增强版）
        # 数据库领域的语义关系映射 - 扩展更多SQL关键字
        semantic_relations = {
            '数据库': ['数据库系统', 'dbms', '数据管理', '数据存储', '关系数据库', 'nosql', 'sql', 'database', 'data management'],
            'sql': ['结构化查询语言', '数据库查询', '数据操作', 'sql语句', 'sql语法', 'select', 'insert', 'update', 'delete', 'query', 'statement'],
            '事务': ['acid特性', '并发控制', '数据一致性', '事务处理', '隔离级别', '原子性', '一致性', '隔离性', '持久性', 'transaction', 'transactions'],
            '索引': ['查询优化', 'b树索引', '性能优化', '索引设计', '索引结构', 'index', 'indexing'],
            '范式': ['规范化', '数据库设计', '数据冗余', '1nf', '2nf', '3nf', 'bcnf', 'normalization', 'normal form'],
            '主键': ['唯一标识', '表约束', '数据完整性', '唯一键', '主键约束', 'primary key', 'pk'],
            '外键': ['引用完整性', '表关联', '关系约束', '外键约束', '数据一致性', 'foreign key', 'fk'],
            '并发': ['并发控制', '锁机制', '隔离级别', '死锁', '并发问题', 'concurrency', 'concurrent'],
            '备份': ['数据备份', '恢复策略', '灾难恢复', '数据安全', 'backup', 'recovery'],
            '优化': ['性能优化', '查询优化', '数据库调优', '系统优化', 'optimization', 'optimize'],
            'acid': ['事务特性', '原子性', '一致性', '隔离性', '持久性', 'transaction'],
            'join': ['表连接', '关联查询', 'sql连接', '多表查询', 'inner join', 'left join', 'right join', 'outer join'],
            '视图': ['虚拟表', '视图创建', '视图查询', '数据库视图', 'view', 'virtual table'],
            '存储过程': ['过程', '存储函数', '数据库编程', 'sql编程', 'stored procedure', 'procedure'],
            '查询': ['sql查询', '数据查询', '查询优化', '查询语句', 'select', 'query', 'search'],
            '数据': ['数据管理', '数据存储', '数据完整性', '数据冗余', 'data', 'information'],
            '表': ['数据表', '关系表', '表结构', '表连接', 'table', 'relation'],
            '约束': ['数据约束', '完整性约束', '主键约束', '外键约束', 'constraint', 'constraints'],
            '性能': ['性能优化', '查询性能', '数据库性能', '系统性能', 'performance', 'efficiency'],
            '设计': ['数据库设计', '表设计', '索引设计', '范式设计', 'design', 'designing'],
            'select': ['sql查询', '查询语句', '数据查询', 'select语句', '查询语法', 'sql'],
            'update': ['更新操作', '数据修改', 'update语句', 'sql更新', 'sql'],
            'insert': ['插入操作', '数据添加', 'insert语句', 'sql插入', 'sql'],
            'delete': ['删除操作', '数据删除', 'delete语句', 'sql删除', 'sql'],
            'from': ['表名', '数据源', 'sql语法', '查询'],
            'where': ['条件', '过滤', '查询条件', 'sql语法', 'condition'],
            'order': ['排序', '排序条件', 'order by', 'sql语法', 'sort'],
            'group': ['分组', '聚合', 'group by', 'sql语法', 'aggregate'],
            'having': ['分组过滤', '聚合条件', 'sql语法', 'filter'],
            'limit': ['限制', '分页', '结果限制', 'sql语法', 'pagination'],
            '语句': ['sql语句', '查询语句', '语法', '命令', 'statement', 'command'],
            # 新增：疑问词和通用术语
            '什么': ['定义', '概念', '是什么', '含义', '解释', 'define', 'definition', 'meaning'],
            '如何': ['方法', '步骤', '做法', '怎么', 'how', 'method', 'approach', 'procedure'],
            '为什么': ['原因', '理由', '原理', 'reason', 'why', 'cause', 'principle'],
            '作用': ['功能', '用途', '用途', 'role', 'function', 'purpose'],
            '区别': ['差异', '不同', '比较', 'difference', 'compare', 'distinguish'],
            '原理': ['机制', '理论', '工作原理', 'principle', 'mechanism', 'theory'],
            '方法': ['方式', '途径', '手段', 'method', 'way', 'approach'],
            '步骤': ['流程', '顺序', '操作步骤', 'step', 'process', 'procedure'],
            '特点': ['特性', '特征', '优势', 'feature', 'characteristic', 'trait'],
            '优点': ['好处', '优势', '益处', 'advantage', 'benefit', 'merit'],
            '缺点': ['不足', '弊端', '坏处', 'disadvantage', 'drawback', 'demerit']
        }
        
        # 计算语义关系匹配度（增强版）
        # 支持双向匹配：查询关键词的相关术语在内容中，或内容中的术语与查询相关
        semantic_relation_score = 0.0
        if semantic_relations and query_set:
            matched_related = 0
            total_related_possible = 0
            
            for keyword in query_set:
                keyword_lower = keyword.lower()
                if keyword_lower in semantic_relations:
                    total_related_possible += 1
                    # 检查该关键词的相关术语是否在内容中
                    found = False
                    for related_term in semantic_relations[keyword_lower]:
                        related_term_lower = related_term.lower()
                        if related_term_lower in content_str_lower or related_term_lower in content_set:
                            matched_related += 1
                            found = True
                            break
            
            if total_related_possible > 0:
                semantic_relation_score = matched_related / total_related_possible
        
        # 如果语义关系匹配度为0，但内容中包含查询关键词的变体形式，给予部分分数
        if semantic_relation_score == 0 and query_set:
            for keyword in query_set:
                keyword_lower = keyword.lower()
                # 检查关键词是否在内容中（直接匹配）
                if keyword_lower in content_str_lower:
                    semantic_relation_score = max(semantic_relation_score, 0.3)
                # 检查关键词的变体是否在内容中
                elif any(variant.lower() in content_str_lower for variant in [keyword.upper(), keyword.capitalize()]):
                    semantic_relation_score = max(semantic_relation_score, 0.2)
        
        # 4. 上下文相关性（改进版）
        # 检查查询中的核心术语是否在内容中（支持部分匹配）
        core_terms = [term for term in query_words if len(term) > 1]
        context_relevance = 0.0
        
        if core_terms:
            matched_core_terms = 0
            for term in core_terms:
                term_lower = term.lower()
                if term_lower in content_str_lower:
                    matched_core_terms += 1
                elif len(term_lower) > 3:
                    for i in range(len(term_lower), 2, -1):
                        substring = term_lower[:i]
                        if substring in content_str_lower:
                            matched_core_terms += 0.5
                            break
            
            context_relevance = matched_core_terms / len(core_terms)
        
        # 5. 短语级匹配
        phrase_match_score = 0.0
        if len(query) > 5:
            query_chars = list(query_lower)
            query_phrases = []
            for i in range(len(query_chars) - 1):
                phrase = ''.join(query_chars[i:i+2])
                if not phrase.isspace():
                    query_phrases.append(phrase)
            
            if query_phrases:
                matched_phrases = sum(1 for phrase in query_phrases if phrase in content_str_lower)
                phrase_match_score = matched_phrases / len(query_phrases)
        
        # 6. 主题匹配（新增）
        # 检查内容是否覆盖查询的核心主题
        topic_match_score = 0.0
        if keyword_match > 0.3:
            # 如果有一定的关键词匹配，检查是否覆盖核心主题
            core_keywords = [kw for kw in query_words if len(kw) > 2]
            if core_keywords:
                topic_matched = sum(1 for kw in core_keywords if kw.lower() in content_str_lower)
                topic_match_score = topic_matched / len(core_keywords)
        
        # 7. 综合语义相关性分数
        # 调整权重：提高语义关系和上下文相关性的权重
        base_score = (
            0.25 * keyword_match +          # 精确关键词匹配（提高权重）
            0.20 * semantic_similarity +    # 词袋模型相似度（提高权重）
            0.30 * semantic_relation_score + # 领域语义关系匹配（权重最高）
            0.15 * context_relevance +      # 上下文相关性
            0.05 * phrase_match_score +     # 短语级匹配
            0.05 * topic_match_score        # 主题匹配
        )
        
        # 8. 奖励机制：对于高度相关的内容给予额外奖励
        semantic_relevance = base_score
        
        # 如果关键词匹配度高，给予奖励
        if keyword_match >= 0.5:
            semantic_relevance = min(semantic_relevance * 1.15, 1.0)
        if keyword_match >= 0.7:
            semantic_relevance = min(semantic_relevance * 1.20, 1.0)
        
        # 如果语义关系匹配度高，给予额外奖励
        if semantic_relation_score >= 0.4:
            semantic_relevance = min(semantic_relevance * 1.15, 1.0)
        if semantic_relation_score >= 0.6:
            semantic_relevance = min(semantic_relevance * 1.25, 1.0)
        
        # 如果上下文相关性高，给予奖励
        if context_relevance >= 0.6:
            semantic_relevance = min(semantic_relevance * 1.10, 1.0)
        
        # 如果同时满足关键词和语义关系匹配，给予叠加奖励
        if keyword_match >= 0.4 and semantic_relation_score >= 0.4:
            semantic_relevance = min(semantic_relevance * 1.15, 1.0)
        
        # 9. 针对特定领域的额外奖励（数据库/SQL相关内容）
        has_database_terms = any(term in content_str_lower for term in ['数据库', 'sql', 'acid', '事务', '索引', '查询', 'select', 'update', 'insert', 'delete'])
        has_query_terms = any(term in query_lower for term in ['数据库', 'sql', 'acid', '事务', '索引', '查询', 'select', 'update', 'insert', 'delete'])
        
        if has_database_terms and has_query_terms:
            # 如果查询和内容都涉及数据库领域，给予额外奖励
            semantic_relevance = min(semantic_relevance * 1.10, 1.0)
        
        # 10. 确保分数在合理范围内
        semantic_relevance = min(max(semantic_relevance, 0.0), 1.0)
        
        return semantic_relevance


class HybridReranker:
    """
    混合重排序器
    
    结合多种重排序策略：
    1. 关键词匹配
    2. 文本相似度
    3. 元数据相关性
    4. 多样性调整
    
    适合需要综合考虑多个因素的场景。
    """
    
    def __init__(self, config: Optional[RerankConfig] = None):
        """
        初始化混合重排序器
        
        Args:
            config: 重排序配置
        """
        self.config = config or RerankConfig()
        self.lightweight_reranker = LightweightReranker(config)
    
    def rerank(self, query: str, results: List[Dict[str, Any]], 
              top_k: int = 5, use_diversity: bool = True) -> List[Dict[str, Any]]:
        """
        对检索结果进行混合重排序
        
        Args:
            query: 查询文本
            results: 检索结果列表
            top_k: 返回的top-k结果数量
            use_diversity: 是否使用多样性调整
            
        Returns:
            重排序后的结果列表
        """
        if not results:
            return results
        
        # 使用轻量级重排序器计算分数
        results = self.lightweight_reranker.rerank(query, results, len(results))
        
        # 如果不使用多样性，直接按分数排序返回
        if not use_diversity:
            results.sort(key=lambda x: x.get('rerank_score', 0), reverse=True)
            return results[:top_k]


# 全局重排序器实例（单例模式）
_global_reranker_instance = None


def get_lightweight_reranker(config: Optional[RerankConfig] = None) -> LightweightReranker:
    """
    获取轻量级重排序器实例（单例模式）
    
    Args:
        config: 重排序配置，如果为None则使用默认配置
        
    Returns:
        LightweightReranker实例
    """
    global _global_reranker_instance
    
    if config is not None:
        # 如果提供了配置，创建新实例
        return LightweightReranker(config)
    
    if _global_reranker_instance is None:
        _global_reranker_instance = LightweightReranker()
    
    return _global_reranker_instance
