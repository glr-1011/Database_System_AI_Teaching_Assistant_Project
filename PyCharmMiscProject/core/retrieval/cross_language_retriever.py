from typing import List, Dict, Optional, Any
import re
from core.database.memory_vector_store import MemoryVectorStore
from core.utils.smart_translator import SmartTranslator


class CrossLanguageRetriever:
    """跨语言检索器
    
    解决中文查询与英文文档之间的语言不匹配问题：
    1. 将中文查询翻译成英文
    2. 使用英文查询检索英文文档
    3. 同时保留中文查询的检索结果
    4. 合并和重新排序结果
    """
    
    def __init__(self, vector_store: MemoryVectorStore):
        self.vector_store = vector_store
        
        # 中英文术语映射（按长度排序，优先匹配更长的术语）
        self.cn_en_mapping = {
            # 长术语优先
            '数据库管理系统': 'database management system',
            '结构化查询语言': 'structured query language',
            '实体完整性': 'entity integrity',
            '参照完整性': 'referential integrity',
            '用户定义完整性': 'user-defined integrity',
            '唯一约束': 'unique constraint',
            '非空约束': 'not null constraint',
            '检查约束': 'check constraint',
            '第一范式': 'first normal form',
            '第二范式': 'second normal form',
            '第三范式': 'third normal form',
            'BC范式': 'Boyce-Codd normal form',
            '概念设计': 'conceptual design',
            '逻辑设计': 'logical design',
            '物理设计': 'physical design',
            '实体关系图': 'entity-relationship diagram',
            '并发控制': 'concurrency control',
            '可重复读': 'repeatable read',
            '读提交': 'read committed',
            '读未提交': 'read uncommitted',
            '快照隔离': 'snapshot isolation',
            '查询优化': 'query optimization',
            '性能优化': 'performance optimization',
            '索引优化': 'index optimization',
            '执行计划': 'execution plan',
            '成本估算': 'cost estimation',
            'B树索引': 'B-tree index',
            '哈希索引': 'hash index',
            '全文索引': 'full-text index',
            '聚簇索引': 'clustered index',
            '非聚簇索引': 'non-clustered index',
            '数据压缩': 'data compression',
            '数据加密': 'data encryption',
            '分布式数据库': 'distributed database',
            '并行数据库': 'parallel database',
            '数据仓库': 'data warehouse',
            '数据挖掘': 'data mining',
            
            # 中等长度术语
            '数据库系统': 'database system',
            '数据模型': 'data model',
            '关系模型': 'relational model',
            '存储过程': 'stored procedure',
            '主键': 'primary key',
            '外键': 'foreign key',
            '数据库设计': 'database design',
            '数据库事务': 'database transaction',
            '四个特性': 'four properties',
            '原子性': 'atomicity',
            '一致性': 'consistency',
            '隔离性': 'isolation',
            '持久性': 'durability',
            '查询语句': 'query statement',
            '规范化步骤': 'normalization steps',
            
            # 基础术语
            '数据库': 'database',
            'DBMS': 'DBMS',
            '实体': 'entity',
            '属性': 'attribute',
            '关系': 'relation',
            '元组': 'tuple',
            '字段': 'field',
            '记录': 'record',
            '表': 'table',
            '模式': 'schema',
            '实例': 'instance',
            'SQL': 'SQL',
            'DML': 'DML',
            'DDL': 'DDL',
            'DCL': 'DCL',
            '查询': 'query',
            '插入': 'insert',
            '更新': 'update',
            '删除': 'delete',
            '创建': 'create',
            '修改': 'alter',
            '视图': 'view',
            '索引': 'index',
            '触发器': 'trigger',
            '函数': 'function',
            'SELECT': 'SELECT',
            'INSERT': 'INSERT',
            'UPDATE': 'UPDATE',
            'DELETE': 'DELETE',
            'WHERE': 'WHERE',
            'JOIN': 'JOIN',
            'ON': 'ON',
            'FROM': 'FROM',
            'AS': 'AS',
            'GROUP BY': 'GROUP BY',
            'ORDER BY': 'ORDER BY',
            'LIMIT': 'LIMIT',
            'OFFSET': 'OFFSET',
            'HAVING': 'HAVING',
            'VALUES': 'VALUES',
            'SET': 'SET',
            '完整性': 'integrity',
            '约束': 'constraint',
            '范式': 'normalization',
            '1NF': '1NF',
            '2NF': '2NF',
            '3NF': '3NF',
            'BCNF': 'BCNF',
            'ER图': 'ER diagram',
            '事务': 'transaction',
            'ACID': 'ACID',
            '锁': 'lock',
            '死锁': 'deadlock',
            '活锁': 'livelock',
            '串行化': 'serializable',
            '存储': 'storage',
            '文件': 'file',
            '页': 'page',
            '块': 'block',
            '缓冲区': 'buffer',
            '缓存': 'cache',
            '日志': 'log',
            '恢复': 'recovery',
            '备份': 'backup',
            '复制': 'replication',
            '镜像': 'mirror',
            'RAID': 'RAID',
            'OLAP': 'OLAP',
            'OLTP': 'OLTP',
            '大数据': 'big data',
            'NoSQL': 'NoSQL',
        }
        
        # 按长度排序，优先匹配更长的术语
        self.sorted_cn_en_mapping = sorted(self.cn_en_mapping.items(), key=lambda x: len(x[0]), reverse=True)
        
        # 使用智能翻译器
        self.smart_translator = SmartTranslator()
    
    def _is_chinese(self, text: str) -> bool:
        """判断文本是否主要是中文"""
        if not text:
            return False
        
        chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
        total_chars = sum(1 for c in text if c.isalpha())
        
        if total_chars == 0:
            return False
        
        return chinese_chars / total_chars > 0.3
    
    def _translate_query(self, query: str) -> str:
        """翻译查询
        
        优先级：
        1. 使用智能翻译器（最准确，能识别问题模式）
        2. 使用术语映射（优先匹配更长的术语）
        3. 使用原文（回退）
        """
        # 1. 首先使用智能翻译器
        translated = self.smart_translator.translate(query)
        if translated != query:
            return translated
        
        # 2. 使用术语映射（优先匹配更长的术语）
        translated_query = query
        for cn_term, en_term in self.sorted_cn_en_mapping:
            if cn_term in translated_query:
                translated_query = translated_query.replace(cn_term, en_term)
        
        # 如果翻译后的查询与原文不同，说明找到了映射
        if translated_query != query:
            return translated_query
        
        # 3. 回退到原文
        return query
    
    def _translate_query_advanced(self, query: str) -> List[str]:
        """高级查询翻译
        
        返回多个翻译版本：
        1. 智能翻译器版本（最准确，能识别问题模式）
        2. 术语映射版本（优先匹配更长的术语）
        3. 原始版本
        """
        translations = []
        
        # 1. 智能翻译器版本
        smart_translations = self.smart_translator.translate_multiple(query)
        for translation in smart_translations:
            if translation != query:
                translations.append(translation)
        
        # 2. 术语映射版本（优先匹配更长的术语）
        mapped_query = query
        for cn_term, en_term in self.sorted_cn_en_mapping:
            if cn_term in mapped_query:
                mapped_query = mapped_query.replace(cn_term, en_term)
        
        if mapped_query != query:
            translations.append(mapped_query)
        
        # 3. 原始版本
        translations.append(query)
        
        # 去重
        translations = list(set(translations))
        
        return translations
    
    def retrieve(self, query: str, 
                top_k: int = 5,
                strategy: str = "hybrid",
                similarity_threshold: Optional[float] = None) -> List[Dict]:
        """跨语言检索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            strategy: 检索策略
            similarity_threshold: 相似度阈值
        
        Returns:
            检索结果列表
        """
        # 判断是否是中文查询
        is_chinese = self._is_chinese(query)
        
        if not is_chinese:
            # 如果不是中文查询，直接使用原始检索
            return self.vector_store.similarity_search(query, top_k=top_k)
        
        # 如果是中文查询，进行跨语言检索
        return self._cross_language_retrieve(query, top_k, strategy, similarity_threshold)
    
    def _cross_language_retrieve(self, query: str, 
                                top_k: int,
                                strategy: str,
                                similarity_threshold: Optional[float]) -> List[Dict]:
        """跨语言检索实现"""
        
        # 获取多个翻译版本
        translations = self._translate_query_advanced(query)
        
        # 对每个翻译版本进行检索
        all_results = {}
        
        for i, translated_query in enumerate(translations):
            # 检索更多结果以便合并
            results = self.vector_store.similarity_search(
                translated_query,
                top_k=top_k * 3
            )
            
            # 为结果添加翻译信息
            for result in results:
                doc_id = result.get('id', '')
                if doc_id not in all_results:
                    all_results[doc_id] = {
                        'result': result,
                        'translations': [],
                        'scores': []
                    }
                
                # 记录这个翻译版本的信息
                all_results[doc_id]['translations'].append({
                    'query': translated_query,
                    'index': i,
                    'is_original': translated_query == query
                })
                
                # 记录分数
                if 'distance' in result:
                    similarity = 1.0 / (1.0 + result['distance'])
                elif 'hybrid_score' in result:
                    similarity = result['hybrid_score']
                elif 'similarity_score' in result:
                    similarity = result['similarity_score']
                else:
                    similarity = 0
                
                all_results[doc_id]['scores'].append(similarity)
        
        # 计算每个文档的最终分数
        final_results = []
        for doc_id, info in all_results.items():
            result = info['result']
            scores = info['scores']
            
            # 使用最高分数作为最终分数
            final_score = max(scores)
            
            # 计算平均分数作为参考
            avg_score = sum(scores) / len(scores)
            
            # 如果有多个翻译版本匹配，提高分数
            if len(scores) > 1:
                final_score = final_score * 1.1
            
            # 更新结果分数
            result['cross_language_score'] = final_score
            result['avg_score'] = avg_score
            result['translation_count'] = len(scores)
            
            final_results.append((final_score, result))
        
        # 按分数排序
        final_results.sort(key=lambda x: x[0], reverse=True)
        
        # 应用相似度阈值
        if similarity_threshold is not None:
            filtered_results = []
            for score, result in final_results:
                if score >= similarity_threshold:
                    filtered_results.append(result)
            final_results = [(score, result) for score, result in filtered_results if score >= similarity_threshold]
        
        # 返回top_k个结果
        results = [result for score, result in final_results[:top_k]]
        
        return results
    
    def retrieve_with_explanation(self, query: str,
                                top_k: int = 5,
                                strategy: str = "hybrid") -> Dict[str, Any]:
        """带解释的跨语言检索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            strategy: 检索策略
        
        Returns:
            包含结果和解释信息的字典
        """
        is_chinese = self._is_chinese(query)
        
        if not is_chinese:
            # 英文查询，直接检索
            results = self.vector_store.similarity_search(query, top_k=top_k)
            return {
                'query': query,
                'is_chinese': False,
                'translation_used': None,
                'results': results
            }
        
        # 中文查询，进行跨语言检索
        translations = self._translate_query_advanced(query)
        
        return {
            'query': query,
            'is_chinese': True,
            'translations': translations,
            'translation_used': translations[0] if translations else query,
            'results': self.retrieve(query, top_k, strategy)
        }
