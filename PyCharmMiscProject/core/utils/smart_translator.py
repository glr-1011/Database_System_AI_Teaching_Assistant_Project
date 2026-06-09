from typing import List, Dict, Optional
import re


class SmartTranslator:
    """智能翻译器
    
    专门用于数据库领域的中文查询翻译，能够识别常见的问题模式
    
    优化特性：
    1. 支持单词边界检查，避免部分替换
    2. 添加后处理步骤，修复翻译结果中的格式问题
    3. 支持中英文混合查询的翻译
    """
    
    def __init__(self):
        # 常见问题模式的映射
        self.query_patterns = {
            r'数据库事务的(四个|四)特性': 'ACID properties',
            r'事务的(四个|四)特性': 'ACID properties',
            r'ACID(特性|属性)': 'ACID properties',
            r'原子性.*一致性.*隔离性.*持久性': 'ACID properties',
            r'关系模型的(基本)?概念': 'relational database model',
            r'什么是关系模型': 'relational database model',
            r'解释关系模型': 'explain relational database model',
            r'SQL查询语句的语法': 'SQL SELECT statement syntax',
            r'SQL(查询|SELECT)语句': 'SQL SELECT statement',
            r'SQL(插入|INSERT)语句': 'SQL INSERT statement',
            r'SQL(更新|UPDATE)语句': 'SQL UPDATE statement',
            r'SQL(删除|DELETE)语句': 'SQL DELETE statement',
            r'数据库规范化的(步骤|过程)': 'database normalization steps',
            r'什么是规范化': 'database normalization',
            r'数据库规范化': 'database normalization',
            r'(第一|第二|第三)范式': r'\1NF',
            r'1NF|2NF|3NF|BCNF': lambda m: m.group(0),
            r'索引的(作用|功能|定义)': 'index definition and purpose',
            r'什么是索引': 'index definition',
            r'索引(的作用|是什么)': 'index purpose',
            r'视图的(定义|作用)': 'view definition and purpose',
            r'什么是视图': 'view definition',
            r'视图(的作用|是什么)': 'view purpose',
            r'主键和外键的区别': 'difference between primary key and foreign key',
            r'主键和外键': 'primary key and foreign key',
            r'数据库的完整性约束': 'database integrity constraints',
            r'数据完整性': 'data integrity',
            r'完整性约束': 'integrity constraints',
            r'事务的隔离级别': 'transaction isolation levels',
            r'隔离级别': 'isolation levels',
            r'数据库的(备份|恢复)': 'database backup and recovery',
            r'备份和恢复': 'backup and recovery',
            r'死锁是如何产生的': 'how deadlock occurs',
            r'B树索引的原理': 'B-tree index principle',
            r'哈希索引和B树索引的区别': 'difference between hash index and B-tree index',
            r'如何优化SQL查询': 'how to optimize SQL query',
            r'执行计划是什么': 'what is execution plan',
        }
        
        # 术语映射（按长度排序，优先匹配长术语）
        self.term_mapping = {
            '数据库管理系统': 'database management system',
            '数据库系统': 'database system',
            '结构化查询语言': 'structured query language',
            '参照完整性': 'referential integrity',
            '用户定义完整性': 'user-defined integrity',
            '实体完整性': 'entity integrity',
            '并发控制': 'concurrency control',
            '函数依赖': 'functional dependency',
            '传递依赖': 'transitive dependency',
            '部分依赖': 'partial dependency',
            '查询优化': 'query optimization',
            '事务日志': 'transaction log',
            '隔离级别': 'isolation levels',
            '数据库': 'database',
            '数据模型': 'data model',
            '关系模型': 'relational model',
            'SQL': 'SQL',
            'DML': 'DML',
            'DDL': 'DDL',
            'DCL': 'DCL',
            'SELECT': 'SELECT',
            'INSERT': 'INSERT',
            'UPDATE': 'UPDATE',
            'DELETE': 'DELETE',
            'CREATE': 'CREATE',
            'ALTER': 'ALTER',
            'DROP': 'DROP',
            'WHERE': 'WHERE',
            'JOIN': 'JOIN',
            'FROM': 'FROM',
            'GROUP BY': 'GROUP BY',
            'ORDER BY': 'ORDER BY',
            'ACID': 'ACID',
            '1NF': '1NF',
            '2NF': '2NF',
            '3NF': '3NF',
            'BCNF': 'BCNF',
            'DBMS': 'DBMS',
            '数据': 'data',
            '信息': 'information',
            '实体': 'entity',
            '属性': 'attribute',
            '关系': 'relationship',
            '元组': 'tuple',
            '字段': 'field',
            '记录': 'record',
            '表': 'table',
            '模式': 'schema',
            '实例': 'instance',
            '查询': 'query',
            '语句': 'statement',
            '语法': 'syntax',
            '事务': 'transaction',
            '原子性': 'atomicity',
            '一致性': 'consistency',
            '隔离性': 'isolation',
            '持久性': 'durability',
            '锁': 'lock',
            '死锁': 'deadlock',
            '活锁': 'livelock',
            '规范化': 'normalization',
            '范式': 'normal form',
            '索引': 'index',
            'B树': 'B-tree',
            '哈希索引': 'hash index',
            '性能': 'performance',
            '优化': 'optimization',
            '执行计划': 'execution plan',
            '视图': 'view',
            '存储过程': 'stored procedure',
            '触发器': 'trigger',
            '游标': 'cursor',
            '主键': 'primary key',
            '外键': 'foreign key',
            '完整性': 'integrity',
            '约束': 'constraint',
            '备份': 'backup',
            '恢复': 'recovery',
            '日志': 'log',
            '区别': 'difference',
            '比较': 'compare',
            '什么是': 'what is',
            '解释': 'explain',
            '定义': 'definition',
            '作用': 'purpose',
            '功能': 'function',
            '特性': 'properties',
            '属性': 'attributes',
        }
        
        # 尝试导入翻译器
        self.translator = None
        try:
            from googletrans import Translator
            self.translator = Translator()
        except ImportError:
            pass
    
    def _post_process(self, translated: str) -> str:
        """后处理翻译结果，修复格式问题
        
        修复的问题：
        1. 英文单词和中文之间缺少空格（如"what is数据库?" -> "what is database?"）
        2. 英文单词之间缺少空格（如"whatisdatabase" -> "what is database"）
        3. 多余的标点符号
        4. 重复的空格
        """
        if not translated:
            return translated
        
        # 1. 修复英文单词和中文/数字之间缺少空格的问题
        # 匹配英文单词后跟中文/数字的情况
        translated = re.sub(r'([a-zA-Z]+)([\u4e00-\u9fa50-9])', r'\1 \2', translated)
        # 匹配中文/数字后跟英文单词的情况
        translated = re.sub(r'([\u4e00-\u9fa50-9])([a-zA-Z]+)', r'\1 \2', translated)
        
        # 2. 修复英文单词内部缺少空格的问题（如"whatisdatabase"）
        # 匹配大写字母开头的单词（如"isDatabase" -> "is Database"）
        translated = re.sub(r'([a-z])([A-Z])', r'\1 \2', translated)
        
        # 3. 修复特殊缩写前后的空格问题
        # 如"SQL查询" -> "SQL query" 而不是 "SQLquery"
        acronyms = ['SQL', 'DML', 'DDL', 'DCL', 'ACID', 'BCNF', 'DBMS']
        for acronym in acronyms:
            translated = re.sub(rf'({acronym})([a-zA-Z]+)', rf'\1 \2', translated)
            translated = re.sub(rf'([a-zA-Z]+)({acronym})', rf'\1 \2', translated)
        
        # 4. 移除多余的标点符号
        translated = re.sub(r'[\?\!。，、]+$', '?', translated)
        
        # 5. 移除连续的空格
        translated = re.sub(r' +', ' ', translated).strip()
        
        # 6. 修复常见的翻译错误
        fixes = {
            'what isdatabase': 'what is database',
            'how tooptimize': 'how to optimize',
            'execution plan是什么': 'what is execution plan',
            '慢query': 'slow query',
            '死lock': 'deadlock',
        }
        for wrong, correct in fixes.items():
            translated = translated.replace(wrong, correct)
        
        return translated
    
    def translate(self, query: str) -> str:
        """翻译查询
        
        优先级：
        1. 匹配问题模式（最准确）
        2. 使用术语映射（按长度排序，优先匹配长术语）
        3. 使用翻译器
        4. 回退到原文
        
        所有结果都会经过后处理步骤，修复格式问题
        """
        # 1. 首先尝试匹配问题模式
        for pattern, replacement in self.query_patterns.items():
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                # 如果replacement是函数，调用它
                if callable(replacement):
                    return self._post_process(replacement(match))
                # 否则直接使用replacement
                return self._post_process(replacement)
        
        # 2. 使用术语映射（按术语长度排序，优先匹配长术语）
        translated = query
        # 按术语长度降序排序，确保长术语优先匹配
        sorted_terms = sorted(self.term_mapping.items(), key=lambda x: -len(x[0]))
        for cn_term, en_term in sorted_terms:
            if cn_term in translated:
                # 使用正则表达式进行精确匹配，避免部分替换
                # 只在边界处替换（前后是空格、标点或字符串开头/结尾）
                pattern = re.escape(cn_term)
                translated = re.sub(r'(^|[\s\W])' + pattern + r'($|[\s\W])', r'\1' + en_term + r'\2', translated)
        
        if translated != query:
            return self._post_process(translated)
        
        # 3. 尝试使用翻译器
        if self.translator:
            try:
                result = self.translator.translate(query, src='zh-cn', dest='en')
                return self._post_process(result.text)
            except Exception as e:
                pass
        
        # 4. 回退到原文（经过后处理）
        return self._post_process(query)
    
    def translate_multiple(self, query: str) -> List[str]:
        """生成多个翻译版本
        
        返回：
        1. 模式匹配版本
        2. 术语映射版本
        3. 翻译器版本
        4. 原始版本
        
        所有结果都会经过后处理步骤
        """
        translations = []
        
        # 1. 模式匹配版本
        for pattern, replacement in self.query_patterns.items():
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                if callable(replacement):
                    translations.append(self._post_process(replacement(match)))
                else:
                    translations.append(self._post_process(replacement))
                break
        
        # 2. 术语映射版本（按长度排序）
        term_translated = query
        sorted_terms = sorted(self.term_mapping.items(), key=lambda x: -len(x[0]))
        for cn_term, en_term in sorted_terms:
            if cn_term in term_translated:
                pattern = re.escape(cn_term)
                term_translated = re.sub(r'(^|[\s\W])' + pattern + r'($|[\s\W])', r'\1' + en_term + r'\2', term_translated)
        
        term_translated = self._post_process(term_translated)
        if term_translated != query and term_translated not in translations:
            translations.append(term_translated)
        
        # 3. 翻译器版本
        if self.translator:
            try:
                result = self.translator.translate(query, src='zh-cn', dest='en')
                translated_text = self._post_process(result.text)
                if translated_text != query and translated_text not in translations:
                    translations.append(translated_text)
            except Exception as e:
                pass
        
        # 4. 原始版本（经过后处理）
        processed_query = self._post_process(query)
        if processed_query not in translations:
            translations.append(processed_query)
        
        return translations
