"""
模糊实体匹配模块

提供多种模糊匹配算法，支持拼写错误、缩写、变体等复杂情况。

主要功能：
1. 编辑距离匹配
2. N-gram相似度
3. 拼音匹配（中文）
4. 缩写展开匹配
5. 词向量相似度
"""

import re
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, field
from collections import defaultdict
import logging
from difflib import SequenceMatcher
import heapq

try:
    from pypinyin import lazy_pinyin
    PINYIN_AVAILABLE = True
except ImportError:
    PINYIN_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass
class FuzzyMatchResult:
    """模糊匹配结果"""
    entity_id: str
    entity_name: str
    score: float
    match_method: str
    matched_text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class FuzzyEntityMatcher:
    """模糊实体匹配器
    
    提供多种模糊匹配策略：
    1. 编辑距离（Levenshtein距离）
    2. Jaccard相似度（基于N-gram）
    3. 最长公共子序列
    4. 拼音匹配（中文支持）
    5. 缩写匹配
    
    Attributes:
        entities: 实体字典
        ngram_size: N-gram大小
        use_pinyin: 是否使用拼音匹配
    """
    
    def __init__(
        self,
        ngram_size: int = 2,
        use_pinyin: bool = True,
        min_score_threshold: float = 0.5
    ):
        """初始化模糊匹配器
        
        Args:
            ngram_size: N-gram大小
            use_pinyin: 是否使用拼音匹配
            min_score_threshold: 最小匹配分数阈值
        """
        self.ngram_size = ngram_size
        self.use_pinyin = use_pinyin and PINYIN_AVAILABLE
        self.min_score_threshold = min_score_threshold
        
        # 实体数据
        self.entities: Dict[str, Dict] = {}
        self.entity_names: Dict[str, str] = {}  # normalized_name -> entity_id
        
        # N-gram索引
        self.ngram_index: Dict[str, Set[str]] = defaultdict(set)
        
        # 拼音索引
        self.pinyin_index: Dict[str, str] = {}
        
        # 缩写映射
        self.abbreviation_map: Dict[str, str] = {}
        
        logger.info(f"模糊匹配器初始化完成 (ngram={ngram_size}, pinyin={self.use_pinyin})")
    
    def build_index(self, entities: List[Dict[str, Any]]):
        """构建索引
        
        Args:
            entities: 实体列表
        """
        logger.info(f"构建模糊匹配索引: {len(entities)}个实体")
        
        for entity in entities:
            entity_id = entity.get('id') or entity.get('entity_id')
            entity_name = entity.get('name') or entity.get('entity_name')
            
            if not entity_id or not entity_name:
                continue
            
            self.entities[entity_id] = entity
            
            # 标准化名称
            normalized = self._normalize_text(entity_name)
            self.entity_names[normalized] = entity_id
            
            # 构建N-gram索引
            ngrams = self._get_ngrams(normalized)
            for ngram in ngrams:
                self.ngram_index[ngram].add(entity_id)
            
            # 构建拼音索引
            if self.use_pinyin:
                pinyin = self._get_pinyin(entity_name)
                self.pinyin_index[pinyin] = entity_id
            
            # 处理别名
            for alias in entity.get('aliases', []):
                alias_normalized = self._normalize_text(alias)
                self.entity_names[alias_normalized] = entity_id
                
                alias_ngrams = self._get_ngrams(alias_normalized)
                for ngram in alias_ngrams:
                    self.ngram_index[ngram].add(entity_id)
                
                if self.use_pinyin:
                    alias_pinyin = self._get_pinyin(alias)
                    self.pinyin_index[alias_pinyin] = entity_id
            
            # 处理缩写
            abbreviation = self._extract_abbreviation(entity_name)
            if abbreviation:
                self.abbreviation_map[abbreviation.lower()] = entity_id
        
        logger.info(f"索引构建完成: {len(self.entities)}个实体, {len(self.ngram_index)}个ngram")
    
    def match(
        self,
        query: str,
        top_k: int = 5,
        methods: Optional[List[str]] = None
    ) -> List[FuzzyMatchResult]:
        """执行模糊匹配
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            methods: 使用的匹配方法列表
            
        Returns:
            匹配结果列表
        """
        if methods is None:
            methods = ['exact', 'ngram', 'levenshtein', 'jaccard', 'pinyin', 'abbreviation']
        
        all_results = []
        
        # 1. 精确匹配
        if 'exact' in methods:
            exact_results = self._exact_match(query)
            all_results.extend(exact_results)
        
        # 2. N-gram匹配
        if 'ngram' in methods:
            ngram_results = self._ngram_match(query)
            all_results.extend(ngram_results)
        
        # 3. 编辑距离匹配
        if 'levenshtein' in methods:
            lev_results = self._levenshtein_match(query)
            all_results.extend(lev_results)
        
        # 4. Jaccard相似度
        if 'jaccard' in methods:
            jaccard_results = self._jaccard_match(query)
            all_results.extend(jaccard_results)
        
        # 5. 拼音匹配
        if 'pinyin' in methods and self.use_pinyin:
            pinyin_results = self._pinyin_match(query)
            all_results.extend(pinyin_results)
        
        # 6. 缩写匹配
        if 'abbreviation' in methods:
            abbr_results = self._abbreviation_match(query)
            all_results.extend(abbr_results)
        
        # 合并和排序结果
        merged_results = self._merge_results(all_results)
        
        return merged_results[:top_k]
    
    def _normalize_text(self, text: str) -> str:
        """标准化文本
        
        Args:
            text: 原始文本
            
        Returns:
            标准化后的文本
        """
        # 转小写
        text = text.lower()
        # 移除多余空格
        text = re.sub(r'\s+', ' ', text)
        # 移除特殊字符
        text = re.sub(r'[^\w\s]', '', text)
        return text.strip()
    
    def _get_ngrams(self, text: str, n: Optional[int] = None) -> Set[str]:
        """获取N-grams
        
        Args:
            text: 文本
            n: N-gram大小
            
        Returns:
            N-gram集合
        """
        n = n or self.ngram_size
        text = self._normalize_text(text)
        
        # 字符级N-gram
        char_ngrams = set()
        for i in range(len(text) - n + 1):
            char_ngrams.add(text[i:i+n])
        
        # 词级N-gram
        words = text.split()
        word_ngrams = set()
        for i in range(len(words) - n + 1):
            word_ngrams.add(' '.join(words[i:i+n]))
        
        return char_ngrams | word_ngrams
    
    def _get_pinyin(self, text: str) -> str:
        """获取拼音
        
        Args:
            text: 文本
            
        Returns:
            拼音字符串
        """
        if not PINYIN_AVAILABLE:
            return text
        
        try:
            pinyin_list = lazy_pinyin(text)
            return ''.join(pinyin_list)
        except:
            return text
    
    def _extract_abbreviation(self, text: str) -> Optional[str]:
        """提取缩写
        
        Args:
            text: 文本
            
        Returns:
            缩写字符串
        """
        words = text.split()
        if len(words) > 1:
            # 取每个单词首字母
            return ''.join(word[0] for word in words if word)
        
        # 驼峰命名提取
        if text and text[0].isupper():
            abbr = ''.join(c for c in text if c.isupper())
            if len(abbr) > 1:
                return abbr
        
        return None
    
    def _exact_match(self, query: str) -> List[FuzzyMatchResult]:
        """精确匹配
        
        Args:
            query: 查询文本
            
        Returns:
            匹配结果
        """
        normalized = self._normalize_text(query)
        
        if normalized in self.entity_names:
            entity_id = self.entity_names[normalized]
            entity = self.entities[entity_id]
            
            return [FuzzyMatchResult(
                entity_id=entity_id,
                entity_name=entity.get('name', query),
                score=1.0,
                match_method="exact",
                matched_text=query
            )]
        
        return []
    
    def _ngram_match(self, query: str) -> List[FuzzyMatchResult]:
        """N-gram匹配
        
        Args:
            query: 查询文本
            
        Returns:
            匹配结果
        """
        query_ngrams = self._get_ngrams(query)
        
        if not query_ngrams:
            return []
        
        # 统计候选
        candidate_scores = defaultdict(float)
        
        for ngram in query_ngrams:
            for entity_id in self.ngram_index.get(ngram, set()):
                candidate_scores[entity_id] += 1
        
        # 计算Jaccard相似度
        results = []
        for entity_id, common_ngrams in candidate_scores.items():
            entity = self.entities[entity_id]
            entity_name = entity.get('name', '')
            entity_ngrams = self._get_ngrams(entity_name)
            
            if entity_ngrams:
                jaccard = common_ngrams / len(entity_ngrams | query_ngrams)
                
                if jaccard >= self.min_score_threshold:
                    results.append(FuzzyMatchResult(
                        entity_id=entity_id,
                        entity_name=entity_name,
                        score=jaccard,
                        match_method="ngram",
                        matched_text=query
                    ))
        
        return results
    
    def _levenshtein_match(self, query: str) -> List[FuzzyMatchResult]:
        """编辑距离匹配
        
        Args:
            query: 查询文本
            
        Returns:
            匹配结果
        """
        normalized_query = self._normalize_text(query)
        results = []
        
        for normalized_name, entity_id in self.entity_names.items():
            # 使用SequenceMatcher计算相似度
            similarity = SequenceMatcher(None, normalized_query, normalized_name).ratio()
            
            if similarity >= self.min_score_threshold:
                entity = self.entities[entity_id]
                results.append(FuzzyMatchResult(
                    entity_id=entity_id,
                    entity_name=entity.get('name', ''),
                    score=similarity,
                    match_method="levenshtein",
                    matched_text=query
                ))
        
        return results
    
    def _jaccard_match(self, query: str) -> List[FuzzyMatchResult]:
        """Jaccard相似度匹配
        
        Args:
            query: 查询文本
            
        Returns:
            匹配结果
        """
        normalized_query = self._normalize_text(query)
        query_words = set(normalized_query.split())
        
        if not query_words:
            return []
        
        results = []
        
        for normalized_name, entity_id in self.entity_names.items():
            name_words = set(normalized_name.split())
            
            if name_words:
                intersection = query_words & name_words
                union = query_words | name_words
                jaccard = len(intersection) / len(union)
                
                if jaccard >= self.min_score_threshold:
                    entity = self.entities[entity_id]
                    results.append(FuzzyMatchResult(
                        entity_id=entity_id,
                        entity_name=entity.get('name', ''),
                        score=jaccard,
                        match_method="jaccard",
                        matched_text=query,
                        metadata={"common_words": list(intersection)}
                    ))
        
        return results
    
    def _pinyin_match(self, query: str) -> List[FuzzyMatchResult]:
        """拼音匹配
        
        Args:
            query: 查询文本
            
        Returns:
            匹配结果
        """
        if not PINYIN_AVAILABLE:
            return []
        
        query_pinyin = self._get_pinyin(query)
        results = []
        
        for pinyin, entity_id in self.pinyin_index.items():
            similarity = SequenceMatcher(None, query_pinyin, pinyin).ratio()
            
            if similarity >= self.min_score_threshold:
                entity = self.entities[entity_id]
                results.append(FuzzyMatchResult(
                    entity_id=entity_id,
                    entity_name=entity.get('name', ''),
                    score=similarity,
                    match_method="pinyin",
                    matched_text=query,
                    metadata={"query_pinyin": query_pinyin, "entity_pinyin": pinyin}
                ))
        
        return results
    
    def _abbreviation_match(self, query: str) -> List[FuzzyMatchResult]:
        """缩写匹配
        
        Args:
            query: 查询文本
            
        Returns:
            匹配结果
        """
        query_lower = query.lower().replace(' ', '')
        results = []
        
        for abbr, entity_id in self.abbreviation_map.items():
            # 完全匹配缩写
            if query_lower == abbr.lower():
                entity = self.entities[entity_id]
                results.append(FuzzyMatchResult(
                    entity_id=entity_id,
                    entity_name=entity.get('name', ''),
                    score=1.0,
                    match_method="abbreviation_exact",
                    matched_text=query
                ))
            # 部分匹配
            elif abbr.lower() in query_lower or query_lower in abbr.lower():
                similarity = len(query_lower) / max(len(query_lower), len(abbr))
                if similarity >= self.min_score_threshold:
                    entity = self.entities[entity_id]
                    results.append(FuzzyMatchResult(
                        entity_id=entity_id,
                        entity_name=entity.get('name', ''),
                        score=similarity,
                        match_method="abbreviation_partial",
                        matched_text=query
                    ))
        
        return results
    
    def _merge_results(
        self,
        results: List[FuzzyMatchResult]
    ) -> List[FuzzyMatchResult]:
        """合并匹配结果
        
        Args:
            results: 原始结果列表
            
        Returns:
            合并后的结果
        """
        # 按entity_id分组，取最高分数
        best_scores: Dict[str, FuzzyMatchResult] = {}
        
        for result in results:
            entity_id = result.entity_id
            
            if entity_id not in best_scores:
                best_scores[entity_id] = result
            elif result.score > best_scores[entity_id].score:
                best_scores[entity_id] = result
        
        # 排序
        sorted_results = sorted(
            best_scores.values(),
            key=lambda x: x.score,
            reverse=True
        )
        
        return sorted_results
    
    def add_entity(self, entity: Dict[str, Any]):
        """添加实体
        
        Args:
            entity: 实体信息
        """
        entity_id = entity.get('id') or entity.get('entity_id')
        entity_name = entity.get('name') or entity.get('entity_name')
        
        if not entity_id or not entity_name:
            return
        
        self.entities[entity_id] = entity
        
        # 更新索引
        normalized = self._normalize_text(entity_name)
        self.entity_names[normalized] = entity_id
        
        ngrams = self._get_ngrams(normalized)
        for ngram in ngrams:
            self.ngram_index[ngram].add(entity_id)
        
        if self.use_pinyin:
            pinyin = self._get_pinyin(entity_name)
            self.pinyin_index[pinyin] = entity_id
        
        # 处理别名
        for alias in entity.get('aliases', []):
            alias_normalized = self._normalize_text(alias)
            self.entity_names[alias_normalized] = entity_id
            
            alias_ngrams = self._get_ngrams(alias_normalized)
            for ngram in alias_ngrams:
                self.ngram_index[ngram].add(entity_id)
        
        logger.info(f"添加实体到模糊匹配器: {entity_name}")
    
    def batch_match(
        self,
        queries: List[str],
        top_k: int = 5
    ) -> List[List[FuzzyMatchResult]]:
        """批量匹配
        
        Args:
            queries: 查询列表
            top_k: 每个查询返回结果数
            
        Returns:
            匹配结果列表
        """
        return [self.match(q, top_k) for q in queries]