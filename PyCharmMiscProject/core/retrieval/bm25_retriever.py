"""
BM25 关键词匹配检索器

使用 BM25 算法进行关键词匹配检索，作为向量检索的补充。
"""

import math
import re
from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
import jieba

class BM25Retriever:
    """BM25 检索器
    
    使用 BM25 算法进行关键词匹配检索，支持中英文混合检索。
    """
    
    def __init__(self):
        """初始化 BM25 检索器"""
        self.bm25 = None
        self.corpus = []
        self.documents = []
        self.stop_words = self._get_stop_words()
    
    def index_documents(self, documents: List[Dict[str, Any]]):
        """索引文档
        
        Args:
            documents: 文档列表，每个文档包含 'content' 字段
        """
        self.documents = documents
        
        # 构建语料库
        corpus = []
        for doc in documents:
            content = doc.get('content', '')
            # 分词
            tokens = self._tokenize(content)
            if tokens:  # 只添加非空文档
                corpus.append(tokens)
            else:
                # 如果文档为空，添加一个占位符
                corpus.append(['placeholder'])
        
        self.corpus = corpus
        if corpus:
            self.bm25 = BM25Okapi(corpus)
    
    def retrieve(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """检索相关文档
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            
        Returns:
            检索结果列表，包含文档和评分
        """
        if not self.bm25:
            return []
        
        # 对查询进行分词
        query_tokens = self._tokenize(query)
        
        if not query_tokens:
            return []
        
        # 使用 BM25 进行评分
        scores = self.bm25.get_scores(query_tokens)
        
        # 排序并返回 top_k 结果
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        results = []
        for idx in top_indices:
            score = scores[idx]
            if score > 0:
                results.append({
                    'content': self.documents[idx].get('content', ''),
                    'metadata': self.documents[idx].get('metadata', {}),
                    'score': score,
                    'source': 'bm25',
                    'type': 'document'
                })
        
        return results
    
    def _tokenize(self, text: str) -> List[str]:
        """对文本进行分词（优化版）
        
        Args:
            text: 文本内容
            
        Returns:
            分词结果
        """
        if not text:
            return []
        
        tokens = []
        
        # 1. 中文分词 - 使用 jieba 进行精确分词
        # 添加自定义词典词汇
        jieba.add_word('数据库', 1000)
        jieba.add_word('索引', 1000)
        jieba.add_word('事务', 1000)
        jieba.add_word('查询优化', 1000)
        jieba.add_word('规范化', 1000)
        jieba.add_word('范式', 1000)
        jieba.add_word('ACID', 1000)
        jieba.add_word('SQL', 1000)
        jieba.add_word('B+树', 1000)
        jieba.add_word('GROUP BY', 1000)
        jieba.add_word('HAVING', 1000)
        jieba.add_word('隔离级别', 1000)
        
        # 对中文进行分词
        chinese_tokens = list(jieba.cut(text))
        for token in chinese_tokens:
            # 过滤停用词和单字
            if token not in self.stop_words and len(token) > 1:
                tokens.append(token)
        
        # 2. 英文单词提取 - 保留大小写变体
        # 提取驼峰命名
        camel_pattern = re.compile(r'[a-z]+[A-Z][a-zA-Z]*')
        camel_matches = camel_pattern.findall(text)
        for match in camel_matches:
            # 拆分驼峰命名
            words = re.findall(r'[A-Z][a-z]*|[a-z]+', match)
            tokens.extend([w.lower() for w in words if len(w) > 1])
        
        # 提取普通英文单词
        english_pattern = re.compile(r'[a-zA-Z]{2,}')
        english_matches = english_pattern.findall(text)
        for word in english_matches:
            word_lower = word.lower()
            if word_lower not in self.stop_words:
                tokens.append(word_lower)
        
        # 3. 提取专业术语（如 ACID, SQL, B+树等）
        technical_terms = [
            'ACID', 'SQL', 'B+树', 'B树', 'B+tree', 'B-tree', 'DBMS', 'DDL', 'DML', 'DCL',
            'OLAP', 'OLTP', 'NoSQL', 'MySQL', 'PostgreSQL', 'Oracle', 'MongoDB',
            'GROUP BY', 'ORDER BY', 'HAVING', 'INNER JOIN', 'LEFT JOIN', 'RIGHT JOIN'
        ]
        for term in technical_terms:
            if term.lower() in text.lower():
                tokens.append(term.lower().replace(' ', '_'))
        
        # 4. 提取数字和版本号
        number_pattern = re.compile(r'\d+\.?\d*')
        number_matches = number_pattern.findall(text)
        tokens.extend(number_matches)
        
        # 5. 去重但保留顺序
        seen = set()
        unique_tokens = []
        for token in tokens:
            if token not in seen:
                seen.add(token)
                unique_tokens.append(token)
        
        return unique_tokens
    
    def _get_stop_words(self) -> set:
        """获取停用词
        
        Returns:
            停用词集合
        """
        return {
            # 中文停用词
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一',
            '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有',
            '看', '好', '自己', '这', '那', '这些', '那些', '这个', '那个', '之', '与',
            '及', '或', '但', '而', '因为', '所以', '如果', '那么', '虽然', '但是',
            '可以', '需要', '应该', '能够', '进行', '通过', '对于', '关于', '作为',
            '以及', '并且', '或者', '还是', '要么', '假如', '假设', '即使', '尽管',
            '不管', '无论', '不仅', '而且', '不但', '反而', '然而', '于是', '因此',
            '因而', '从而', '可见', '可知', '由此看来', '综上所述', '总而言之',
            
            # 英文停用词
            'the', 'is', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'as', 'are', 'was', 'were', 'been', 'be', 'have',
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may',
            'might', 'can', 'this', 'that', 'these', 'those', 'it', 'its', 'they', 'them',
            'their', 'we', 'us', 'our', 'i', 'me', 'my', 'he', 'him', 'his', 'she', 'her',
            'what', 'which', 'who', 'when', 'where', 'why', 'how', 'all', 'each', 'every',
            'both', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
            'only', 'own', 'same', 'so', 'than', 'too', 'very', 'just', 'now', 'then',
        }
