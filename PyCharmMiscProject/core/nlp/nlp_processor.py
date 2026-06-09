#!/usr/bin/env python3
"""
NLP处理器模块 - 集成spaCy和NLTK进行自然语言处理

主要功能：
1. 文本预处理 - 分词、词性标注、命名实体识别、停用词过滤
2. 关键词提取 - 基于TF-IDF、TextRank等算法提取关键词
3. 语义分析 - 句子相似度计算、语义理解
4. 问答处理 - 问题分类、答案提取
5. 题型识别 - 识别概念类、对比类、应用类、示例类、解释类问题
6. 查询预处理 - 为RAG检索准备查询

技术栈：
- spaCy: 高级NLP库，支持分词、词性标注、命名实体识别
- NLTK: 自然语言工具包，提供停用词、词干提取等功能
- jieba: 中文分词库（可选）

使用场景：
- RAG检索前的查询预处理
- 问题类型识别和分类
- 关键词提取和扩展
- 答案质量评估
"""

import os
import sys
import re
from typing import List, Dict, Optional, Any

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

import logging
logger = logging.getLogger(__name__)

spacy_available = False
nltk_available = False
jieba_available = False

try:
    import spacy
    spacy_available = True
    nlp = None
    try:
        # 尝试直接加载模型
        nlp = spacy.load("zh_core_web_sm")
        logger.info("成功直接加载zh_core_web_sm模型")
    except Exception as e:
        logger.warning(f"加载spaCy模型失败: {e}")
        # 尝试作为Python包导入
        try:
            import zh_core_web_sm
            nlp = zh_core_web_sm.load()
            logger.info("成功作为Python包导入zh_core_web_sm")
        except Exception as e2:
            logger.warning(f"作为Python包导入失败: {e2}")
            # 尝试从虚拟环境中加载模型
            try:
                import sys
                logger.info(f"sys.path: {sys.path}")
                
                # 检查所有可能的模型路径
                possible_paths = []
                
                # 1. 检查sys.path中的site-packages目录
                for path in sys.path:
                    if "site-packages" in path:
                        model_path = os.path.join(path, "zh_core_web_sm")
                        possible_paths.append(model_path)
                
                # 2. 检查项目根目录下的虚拟环境
                project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                venv_paths = [
                    os.path.join(project_root, "venv313", "Lib", "site-packages", "zh_core_web_sm"),
                    os.path.join(project_root, "venv", "Lib", "site-packages", "zh_core_web_sm")
                ]
                possible_paths.extend(venv_paths)
                
                # 3. 检查上级目录下的虚拟环境
                parent_root = os.path.dirname(project_root)
                parent_venv_paths = [
                    os.path.join(parent_root, "venv313", "Lib", "site-packages", "zh_core_web_sm"),
                    os.path.join(parent_root, "venv", "Lib", "site-packages", "zh_core_web_sm")
                ]
                possible_paths.extend(parent_venv_paths)
            
                logger.info(f"可能的模型路径: {possible_paths}")
                
                # 尝试加载模型
                for model_path in possible_paths:
                    logger.info(f"检查模型路径: {model_path}")
                    if os.path.exists(model_path):
                        logger.info(f"模型路径存在: {model_path}")
                        # 检查是否有子目录
                        try:
                            subdirs = [d for d in os.listdir(model_path) if os.path.isdir(os.path.join(model_path, d))]
                            logger.info(f"子目录: {subdirs}")
                            if subdirs:
                                # 尝试加载第一个子目录（通常是版本目录）
                                subdir_path = os.path.join(model_path, subdirs[0])
                                if os.path.exists(subdir_path):
                                    logger.info(f"尝试从虚拟环境加载模型: {subdir_path}")
                                    try:
                                        nlp = spacy.load(subdir_path)
                                        logger.info(f"成功加载子目录模型: {subdir_path}")
                                        break
                                    except Exception as e3:
                                        logger.warning(f"加载子目录模型失败: {e3}")
                        except Exception as e4:
                            logger.warning(f"检查子目录失败: {e4}")
                        # 尝试直接加载
                        logger.info(f"尝试从虚拟环境加载模型: {model_path}")
                        try:
                            nlp = spacy.load(model_path)
                            logger.info(f"成功直接加载模型: {model_path}")
                            break
                        except Exception as e5:
                            logger.warning(f"直接加载模型失败: {e5}")
                    else:
                        logger.warning(f"模型路径不存在: {model_path}")
                
                # 4. 尝试作为Python包导入
                if nlp is None:
                    logger.info("尝试作为Python包导入zh_core_web_sm")
                    try:
                        import zh_core_web_sm
                        nlp = zh_core_web_sm.load()
                        logger.info("成功作为Python包导入zh_core_web_sm")
                    except Exception as e6:
                        logger.warning(f"作为Python包导入失败: {e6}")
                
                if nlp is None:
                    raise Exception("未找到模型路径")
            except Exception as e2:
                logger.warning(f"从虚拟环境加载spaCy模型失败: {e2}")
                import traceback
                logger.warning(traceback.format_exc())
                logger.warning("使用基本NLP处理作为回退")
                nlp = None
except ImportError:
    logger.warning("spaCy未安装，将使用基本NLP处理")
    spacy_available = False
    nlp = None

try:
    import nltk
    # 设置NLTK数据路径
    nltk_data_path = os.path.join(project_root, 'model_cache')
    if os.path.exists(nltk_data_path):
        nltk.data.path.insert(0, nltk_data_path)
        logger.info(f"NLTK data path set to: {nltk_data_path}")
    nltk_available = True
    try:
        # 尝试加载NLTK资源，但即使失败也不影响服务启动
        try:
            from nltk.corpus import stopwords
            from nltk.tokenize import word_tokenize, sent_tokenize
            logger.info("NLTK resources loaded successfully")
        except Exception as e:
            logger.warning(f"NLTK资源加载失败: {e}")
            logger.info("将使用内置停用词列表，不影响基本功能")
    except Exception as e:
        logger.warning(f"NLTK初始化失败: {e}")
except ImportError:
    logger.warning("NLTK未安装，将使用基本NLP处理")
    nltk_available = False

try:
    import jieba
    jieba_available = True
    jieba.initialize()
except ImportError:
    logger.warning("Jieba未安装，将使用基本NLP处理")


class NLPProcessor:
    """NLP处理器"""
    
    def __init__(self):
        """初始化NLP处理器"""
        self.spacy_available = spacy_available
        self.nltk_available = nltk_available
        self.jieba_available = jieba_available
        self.stop_words = set()
        
        # 初始化停用词
        self._init_stop_words()
    
    def _init_stop_words(self):
        """初始化停用词"""
        # 中文停用词
        chinese_stopwords = {
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一',
            '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有',
            '看', '好', '自己', '这', '那', '如何', '怎么', '为什么', '哪', '哪些'
        }
        
        # 英文停用词
        english_stopwords = {
            'the', 'a', 'an', 'and', 'or', 'but', 'is', 'are', 'was', 'were',
            'in', 'on', 'at', 'to', 'for', 'with', 'by', 'from', 'as'
        }
        
        self.stop_words.update(chinese_stopwords)
        self.stop_words.update(english_stopwords)
        
        # 如果NLTK可用，添加更多停用词
        if self.nltk_available:
            try:
                from nltk.corpus import stopwords
                self.stop_words.update(set(stopwords.words('english')))
                # 尝试添加中文停用词
                try:
                    self.stop_words.update(set(stopwords.words('chinese')))
                except:
                    pass
            except Exception as e:
                logger.warning(f"加载NLTK停用词失败: {e}")
    
    def preprocess_text(self, text: str) -> Dict[str, Any]:
        """预处理文本
        
        Args:
            text: 输入文本
            
        Returns:
            预处理结果，包含：
            - tokens: 分词结果
            - pos_tags: 词性标注
            - entities: 命名实体
            - keywords: 关键词
            - clean_text: 清理后的文本
        """
        import re
        
        result = {
            'tokens': [],
            'pos_tags': [],
            'entities': [],
            'keywords': [],
            'clean_text': text
        }
        
        # 清理文本
        clean_text = re.sub(r'\s+', ' ', text)
        clean_text = re.sub(r'[\r\n]+', ' ', clean_text)
        result['clean_text'] = clean_text
        
        # 专业术语列表，确保这些术语不被分词
        technical_terms = {
            'SQL', 'SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER',
            'TRUNCATE', 'RENAME', 'COMMIT', 'ROLLBACK', 'SAVEPOINT',
            'GRANT', 'REVOKE', 'MERGE', 'UPSERT', 'REPLACE',
            'FROM', 'WHERE', 'GROUP BY', 'ORDER BY', 'HAVING', 'LIMIT', 'OFFSET',
            'JOIN', 'INNER JOIN', 'LEFT JOIN', 'RIGHT JOIN', 'FULL JOIN',
            'CROSS JOIN', 'SELF JOIN', 'NATURAL JOIN',
            'ON', 'USING', 'AS', 'DISTINCT', 'TOP', 'ALL', 'ANY', 'SOME',
            'LIKE', 'IN', 'BETWEEN', 'IS NULL', 'IS NOT NULL', 'EXISTS', 'NOT EXISTS',
            'UNION', 'UNION ALL', 'INTERSECT', 'EXCEPT', 'MINUS',
            'CASE', 'WHEN', 'THEN', 'ELSE', 'END', 'COALESCE', 'NULLIF',
            'COUNT', 'SUM', 'AVG', 'MAX', 'MIN', 'GROUP_CONCAT', 'STRING_AGG',
            'STDDEV', 'VARIANCE', 'MEDIAN', 'MODE', 'PERCENTILE',
            'INT', 'INTEGER', 'VARCHAR', 'CHAR', 'TEXT', 'DATE', 'TIME', 
            'DATETIME', 'TIMESTAMP', 'BOOLEAN', 'BOOL', 'FLOAT', 'DOUBLE', 
            'DECIMAL', 'NUMERIC', 'BLOB', 'CLOB', 'JSON', 'XML',
            'BIGINT', 'SMALLINT', 'TINYINT', 'ENUM', 'SET',
            'GEOMETRY', 'POINT', 'LINESTRING', 'POLYGON',
            'MySQL', 'PostgreSQL', 'Oracle', 'SQL Server', 'SQLite', 'MongoDB',
            'Redis', 'Elasticsearch', 'Cassandra', 'HBase', 'MariaDB',
            'TiDB', 'OceanBase', 'PolarDB', 'GaussDB',
            'JDBC', 'ODBC', 'ORM', 'ACID', 'ER图', '1NF', '2NF', '3NF', 'BCNF',
            'InnoDB', 'MyISAM', 'ROW_NUMBER', 'RANK', 'DENSE_RANK',
            'LAG', 'LEAD', 'PARTITION BY', 'OVER', 'CTE', 'WITH子句'
        }
        
        # 预处理：识别并保护专业术语
        protected_text = clean_text
        term_mappings = {}
        # 先处理长术语，再处理短术语
        for term in sorted(technical_terms, key=len, reverse=True):
            if term in protected_text:
                # 使用更简单的占位符格式，避免正则表达式问题
                placeholder = f"TERM{len(term_mappings)}"
                term_mappings[placeholder] = term
                protected_text = protected_text.replace(term, placeholder)
        
        # 使用spaCy进行处理
        if self.spacy_available and nlp is not None:
            doc = nlp(protected_text)
            
            # 分词
            tokens = []
            for token in doc:
                if not token.is_stop and not token.is_punct and token.text.strip():
                    # 恢复专业术语
                    if token.text in term_mappings:
                        tokens.append(term_mappings[token.text])
                    else:
                        tokens.append(token.text)
            result['tokens'] = tokens
            
            # 词性标注
            pos_tags = []
            for token in doc:
                text = term_mappings.get(token.text, token.text)
                pos_tags.append((text, token.pos_))
            result['pos_tags'] = pos_tags
            
            # 命名实体识别
            entities = []
            for ent in doc.ents:
                text = term_mappings.get(ent.text, ent.text)
                entities.append((text, ent.label_))
            result['entities'] = entities
            
            # 关键词提取
            keywords = []
            for token in doc:
                text = term_mappings.get(token.text, token.text)
                if (token.pos_ in ['NOUN', 'PROPN', 'VERB', 'ADJ'] and 
                    not token.is_stop and 
                    len(text) > 1):
                    keywords.append(text)
            result['keywords'] = list(set(keywords))[:10]
        
        # 如果spaCy不可用，使用Jieba或基本处理
        else:
            if self.jieba_available:
                # 自定义词典，确保专业术语不被分词
                for term in technical_terms:
                    jieba.add_word(term)
                
                # 使用Jieba进行分词
                tokens = list(jieba.cut(protected_text))
                # 恢复专业术语
                tokens = [term_mappings.get(token, token) for token in tokens]
                tokens = [token for token in tokens if token not in self.stop_words and len(token) > 1]
                result['tokens'] = tokens
                
                # 基本关键词提取
                result['keywords'] = list(set(tokens))[:10]
            else:
                # 基本分词：确保占位符被完整匹配
                # 首先分割文本，保留占位符
                import re
                # 匹配占位符或其他文本
                pattern = r'(__TERM_\d+__)|+|([\u4e00-\u9fa5]+)|([a-zA-Z]+)'
                matches = re.findall(pattern, protected_text)
                
                # 提取 tokens
                tokens = []
                for match in matches:
                    if match[0]:  # 占位符
                        tokens.append(match[0])
                    elif match[1]:  # 中文
                        tokens.append(match[1])
                    elif match[2]:  # 英文
                        tokens.append(match[2])
                
                # 恢复专业术语
                tokens = [term_mappings.get(token, token) for token in tokens]
                tokens = [token for token in tokens if token not in self.stop_words and len(token) > 1]
                result['tokens'] = tokens
                
                # 基本关键词提取
                result['keywords'] = list(set(tokens))[:10]
        
        return result
    
    def extract_keywords(self, text: str) -> List[str]:
        """提取关键词（增强版：针对长问题优化）
        
        改进策略：
        1. 基于词性标注和频率分析
        2. 考虑词的位置（首尾词权重更高）
        3. 考虑词的长度（长词权重更高）
        4. 考虑领域特定词汇（数据库领域）
        5. 使用TF-IDF思想计算词的重要性
        6. 针对长问题的特殊处理：
           - 分段处理长文本
           - 增加核心词识别
           - 增强语义理解
           - 优化关键词权重计算
        
        Args:
            text: 输入文本
            
        Returns:
            关键词列表（按重要性排序）
        """
        # 处理长问题：如果文本过长，进行分段处理
        if len(text) > 300:
            # 按句子分段
            sentences = re.split(r'[。.!?？！]', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            # 对每个句子提取关键词
            all_keywords = []
            for sentence in sentences:
                if sentence:
                    sentence_keywords = self._extract_keywords_from_sentence(sentence)
                    all_keywords.extend(sentence_keywords)
            
            # 合并并去重
            keyword_freq = {}
            for keyword in all_keywords:
                keyword_freq[keyword] = keyword_freq.get(keyword, 0) + 1
            
            # 按频率排序
            sorted_keywords = sorted(keyword_freq.items(), key=lambda x: x[1], reverse=True)
            return [keyword for keyword, freq in sorted_keywords[:10]]
        else:
            # 短文本直接处理
            return self._extract_keywords_from_sentence(text)
    
    def _extract_keywords_from_sentence(self, text: str) -> List[str]:
        """从单个句子中提取关键词
        
        Args:
            text: 输入文本
            
        Returns:
            关键词列表
        """
        # 确保文本是UTF-8编码
        if isinstance(text, bytes):
            text = text.decode('utf-8', errors='ignore')
        
        preprocessed = self.preprocess_text(text)
        tokens = preprocessed['tokens']
        
        # 数据库领域特定词汇（高权重）- 扩展版
        domain_keywords = {
            # 基础概念
            '数据库', '事务', '索引', '范式', '主键', '外键', '约束',
            'SQL', '查询', '插入', '更新', '删除', '创建', '修改',
            '表', '视图', '存储过程', '触发器', '函数', '游标',
            'ACID', '隔离级别', '锁', '并发', '一致性', '持久性',
            '原子性', 'B树', '哈希', '聚簇索引', '非聚簇索引',
            '关系模型', '实体', '属性', '关系', 'ER图', '规范化',
            '1NF', '2NF', '3NF', 'BCNF', '第四范式', '第五范式',
            
            # SQL语句类型（扩展）
            'SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER',
            'TRUNCATE', 'RENAME', 'COMMIT', 'ROLLBACK', 'SAVEPOINT',
            'GRANT', 'REVOKE', 'MERGE', 'UPSERT', 'REPLACE',
            
            # SQL子句和操作符（扩展）
            'FROM', 'WHERE', 'GROUP BY', 'ORDER BY', 'HAVING', 'LIMIT', 'OFFSET',
            'JOIN', 'INNER JOIN', 'LEFT JOIN', 'RIGHT JOIN', 'FULL JOIN',
            'CROSS JOIN', 'SELF JOIN', 'NATURAL JOIN',
            'ON', 'USING', 'AS', 'DISTINCT', 'TOP', 'ALL', 'ANY', 'SOME',
            'LIKE', 'IN', 'BETWEEN', 'IS NULL', 'IS NOT NULL', 'EXISTS', 'NOT EXISTS',
            'UNION', 'UNION ALL', 'INTERSECT', 'EXCEPT', 'MINUS',
            'CASE', 'WHEN', 'THEN', 'ELSE', 'END', 'COALESCE', 'NULLIF',
            
            # 聚合函数（扩展）
            'COUNT', 'SUM', 'AVG', 'MAX', 'MIN', 'GROUP_CONCAT', 'STRING_AGG',
            'STDDEV', 'VARIANCE', 'MEDIAN', 'MODE', 'PERCENTILE',
            
            # 数据类型（扩展）
            'INT', 'INTEGER', 'VARCHAR', 'CHAR', 'TEXT', 'DATE', 'TIME', 
            'DATETIME', 'TIMESTAMP', 'BOOLEAN', 'BOOL', 'FLOAT', 'DOUBLE', 
            'DECIMAL', 'NUMERIC', 'BLOB', 'CLOB', 'JSON', 'XML',
            'BIGINT', 'SMALLINT', 'TINYINT', 'ENUM', 'SET',
            'GEOMETRY', 'POINT', 'LINESTRING', 'POLYGON',
            
            # 高级概念（扩展）
            '连接', '内连接', '外连接', '左连接', '右连接', '子查询',
            '聚合', '分组', '排序', '分页', '事务日志', '备份', '恢复',
            '索引优化', '查询优化', '执行计划', '死锁', '活锁', '饥饿',
            '读写分离', '分库分表', '数据迁移', '数据同步',
            '嵌套查询', '相关子查询', '非相关子查询', '标量子查询',
            '表表达式', 'CTE', 'WITH子句', '递归查询', '层次查询',
            '窗口函数', '分析函数', 'ROW_NUMBER', 'RANK', 'DENSE_RANK',
            'LAG', 'LEAD', 'PARTITION BY', 'OVER',
            
            # 数据库系统（扩展）
            'MySQL', 'PostgreSQL', 'Oracle', 'SQL Server', 'SQLite', 'MongoDB',
            'Redis', 'Elasticsearch', 'Cassandra', 'HBase', 'MariaDB',
            'TiDB', 'OceanBase', 'PolarDB', 'GaussDB',
            
            # 工具和概念（扩展）
            'JDBC', 'ODBC', 'ORM', 'SQL注入', '参数化查询', '存储引擎',
            'InnoDB', 'MyISAM', 'Memory', '临时表', '视图', '同义词',
            '序列', '自增', 'UUID', '外键约束', '唯一约束', '非空约束',
            '默认值', '检查约束', '索引覆盖', '复合索引', '前缀索引',
            '全文索引', '空间索引', '位图索引', '倒排索引',
            '主从复制', '读写分离', '负载均衡', '高可用', '容灾',
            '分片', '分区', '水平分区', '垂直分区', '范围分区', '哈希分区',
            '列式存储', '行式存储', 'OLTP', 'OLAP', 'HTAP',
            '连接池', '缓存', '预编译', '批处理', '批量插入',
            
            # SQL性能优化（新增）
            '执行计划', 'EXPLAIN', '索引提示', '查询重写', '统计信息',
            '索引选择性', '基数', '过滤因子', '回表', '索引扫描', '全表扫描',
            '查询缓存', '结果缓存', '缓冲池', '脏页', '检查点',
            
            # 数据库安全（新增）
            '权限管理', '角色', '用户', '授权', '撤销', '审计',
            '加密', '脱敏', '数据备份', '增量备份', '差异备份',
            '日志', '二进制日志', '重做日志', '撤销日志',
            
            # 数据库设计（新增）
            'ER模型', '实体关系', '属性', '关系', '基数',
            '一对一', '一对多', '多对多', '继承', '泛化',
            '弱实体', '强实体', '依赖关系', '标识依赖',
            
            # SQL函数（新增）
            '字符串函数', '数字函数', '日期函数', '转换函数',
            'SUBSTRING', 'CONCAT', 'LENGTH', 'TRIM', 'UPPER', 'LOWER',
            'ABS', 'ROUND', 'FLOOR', 'CEILING', 'POWER', 'SQRT',
            'NOW', 'CURRENT_DATE', 'CURRENT_TIME', 'DATE_ADD', 'DATE_SUB',
            'CAST', 'CONVERT', 'TRY_CAST', 'TRY_CONVERT',
            
            # SQL高级特性（新增）
            '触发器', '存储过程', '函数', '游标', '事务',
            '保存点', '隔离级别', '读未提交', '读已提交', '可重复读', '串行化',
            '幻读', '脏读', '不可重复读', '乐观锁', '悲观锁',
            '行锁', '表锁', '页锁', '间隙锁', '临键锁',
            
            # 数据库运维（新增）
            '监控', '告警', '性能分析', '慢查询', '死锁检测',
            '容量规划', '扩容', '缩容', '迁移', '升级',
            '补丁', '维护', '优化', '调优', '故障排查'
        }
        
        # 核心词识别
        core_keywords = {
            '数据库', 'SQL', '事务', '索引', '范式', '查询', '表', 'ACID',
            'SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'ALTER',
            'JOIN', 'WHERE', 'FROM', 'GROUP BY', 'ORDER BY',
            'COUNT', 'SUM', 'AVG', 'MAX', 'MIN',
            '主键', '外键', '约束', '索引', '视图', '存储过程'
        }
        
        # 计算词频
        word_freq = {}
        for token in tokens:
            word_freq[token] = word_freq.get(token, 0) + 1
        
        # 计算词的重要性分数（增强版）
        word_scores = {}
        for i, token in enumerate(tokens):
            # 基础分数：词频
            score = word_freq[token]
            
            # 位置权重：首尾词权重更高（增强版）
            if i < len(tokens) * 0.1:  # 前10%
                score *= 2.5
            elif i < len(tokens) * 0.2:  # 前20%
                score *= 1.8
            elif i > len(tokens) * 0.9:  # 后10%
                score *= 2.2
            elif i > len(tokens) * 0.8:  # 后20%
                score *= 1.6
            
            # 长度权重：长词权重更高（增强版）
            if len(token) >= 7:
                score *= 1.8
            elif len(token) == 6:
                score *= 1.6
            elif len(token) == 5:
                score *= 1.5
            elif len(token) == 4:
                score *= 1.4
            elif len(token) == 3:
                score *= 1.3
            
            # 领域词汇权重（增强版）
            if token in domain_keywords:
                # 根据词汇类型调整权重
                if token in core_keywords:
                    score *= 3.5  # 核心词汇
                elif token in ['SQL', 'SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'ALTER', 'FROM', 'WHERE', 'JOIN']:
                    score *= 3.0  # SQL核心词汇
                elif token in ['ACID', '事务', '索引', '范式', '主键', '外键', '约束', '表', '视图']:
                    score *= 2.8  # 数据库核心概念
                elif token in ['数据库', '查询', '存储过程', '触发器', '函数', '游标']:
                    score *= 2.5  # 数据库重要概念
                elif token in ['COMMIT', 'ROLLBACK', 'GRANT', 'REVOKE', 'TRUNCATE', 'DROP']:
                    score *= 2.3  # SQL操作词汇
                elif token in ['GROUP BY', 'ORDER BY', 'HAVING', 'UNION', 'CASE', 'WHEN']:
                    score *= 2.2  # SQL子句
                elif token in ['COUNT', 'SUM', 'AVG', 'MAX', 'MIN', 'DISTINCT']:
                    score *= 2.1  # 聚合函数
                else:
                    score *= 1.9  # 其他领域词汇
            
            # 词性权重（增强版）
            if self.spacy_available and nlp is not None:
                try:
                    doc = nlp(token)
                    for token_obj in doc:
                        if token_obj.pos_ in ['NOUN', 'PROPN']:  # 名词和专有名词
                            score *= 1.5
                        elif token_obj.pos_ in ['VERB']:  # 动词
                            score *= 1.3
                        elif token_obj.pos_ in ['ADJ']:  # 形容词
                            score *= 1.2
                except:
                    pass
            
            # 稀有度权重：低频词权重更高
            total_words = sum(word_freq.values())
            if total_words > 0:
                rarity = 1.0 / (word_freq[token] / total_words)
                if rarity > 3.0:
                    score *= 1.5
                elif rarity > 2.0:
                    score *= 1.4
                elif rarity > 1.5:
                    score *= 1.3
            
            # 语义权重：根据词在句子中的重要性
            # 检查是否是句子的核心成分
            if i == 0 or i == len(tokens) - 1:
                score *= 1.2
            
            # 专业术语权重：包含特殊字符的专业术语
            if any(char in token for char in ['_', '-', '+', '*', '/', '(', ')', '[', ']', '{', '}', '.', ':', ';', '<', '>', '=', '!', '~', '^', '&', '|', '%', '$', '@']):
                score *= 1.8
            
            word_scores[token] = score
        
        # 按分数排序
        sorted_keywords = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)
        
        # 返回前10个关键词
        return [keyword for keyword, score in sorted_keywords[:10]]
    
    def classify_question_type(self, question: str) -> str:
        """分类问题类型（增强版）
        
        改进策略：
        1. 使用更全面的关键词列表
        2. 考虑问题的上下文和语义
        3. 使用正则表达式匹配更复杂的模式
        4. 考虑问题的长度和结构
        5. 使用多级分类策略
        6. 增加SQL类和troubleshooting类
        
        Args:
            question: 问题文本
            
        Returns:
            问题类型：
            - concept: 概念类问题
            - comparison: 对比类问题
            - application: 应用类问题
            - example: 示例类问题
            - explanation: 解释类问题
            - sql: SQL类问题
            - troubleshooting: 故障排除类问题
            - other: 其他类型
        """
        question_lower = question.lower()
        
        # 提取关键词
        keywords = self.extract_keywords(question)
        
        # 计算问题类型的分数
        type_scores = {
            'concept': 0,
            'comparison': 0,
            'application': 0,
            'example': 0,
            'explanation': 0,
            'sql': 0,  # 新增SQL类
            'troubleshooting': 0  # 新增故障排除类
        }
        
        # SQL类问题检测
        sql_keywords = ['sql', '查询', 'select', 'insert', 'update', 'delete', '创建', '表', '数据库', 'from', 'where', 'group', 'order', 'join']
        for keyword in sql_keywords:
            if keyword in question_lower:
                type_scores['sql'] += 1
        
        # 故障排除类问题检测
        troubleshooting_keywords = ['错误', '问题', '故障', '解决', '怎么办', '如何修复', '为什么失败', '报错', '异常', '修复']
        for keyword in troubleshooting_keywords:
            if keyword in question_lower:
                type_scores['troubleshooting'] += 1
        
        # 概念类问题（扩展关键词列表）
        concept_keywords = [
            '什么是', 'what is', '是什么', '定义', 'define', '概念',
            '含义', 'meaning', '解释', 'explain', '描述', 'describe',
            '介绍', 'introduce', '概述', 'overview', '总结', 'summary',
            '原理', 'principle', '机制', 'mechanism', '特点', 'feature',
            '特性', 'property', '作用', 'function', '功能', 'purpose'
        ]
        for keyword in concept_keywords:
            if keyword in question_lower:
                type_scores['concept'] += 1
        
        # 对比类问题（扩展关键词列表）
        comparison_keywords = [
            '区别', '不同', '对比', '比较', 'difference', 'compare',
            '差异', 'distinction', 'vs', 'versus', '和', '与',
            '以及', '区别是什么', '有什么不同', '区别在哪', '相同点',
            '相同', 'similar', '差异点', '区别点', '比较', '对比'
        ]
        for keyword in comparison_keywords:
            if keyword in question_lower:
                type_scores['comparison'] += 1
        
        # 检查是否包含多个实体（对比类问题的特征）
        entities = [kw for kw in keywords if kw in ['事务', '索引', '范式', '主键', '外键', '锁', '连接', '子查询']]
        if len(entities) >= 2:
            type_scores['comparison'] += 2
        
        # 应用类问题（扩展关键词列表）
        application_keywords = [
            '如何使用', '怎么用', 'how to use', '如何应用', '怎样使用',
            '应用场景', 'application', '使用场景', 'use case',
            '实际应用', 'practical', '实战', '案例', 'case',
            '操作', 'operate', '执行', 'execute', '实现', 'implement',
            '配置', 'configure', '部署', 'deploy', '设置', 'setup'
        ]
        for keyword in application_keywords:
            if keyword in question_lower:
                type_scores['application'] += 1
        
        # 示例类问题（扩展关键词列表）
        example_keywords = [
            '举例', 'example', '例子', 'instance', 'sample',
            '比如', 'for example', '例如', 'such as',
            '示范', 'demonstrate', '演示', 'show', '展示',
            '实例', 'instance', '具体', 'specific', '实际', 'actual'
        ]
        for keyword in example_keywords:
            if keyword in question_lower:
                type_scores['example'] += 1
        
        # 解释类问题（扩展关键词列表）
        explanation_keywords = [
            '为什么', 'why', '如何', '怎样', 'how', '解释', 'explain',
            '说明', 'illustrate', '原因', 'reason', '原理', 'principle',
            '机制', 'mechanism', '过程', 'process', '流程', 'flow',
            '步骤', 'step', '方法', 'method', '方式', 'way'
        ]
        for keyword in explanation_keywords:
            if keyword in question_lower:
                type_scores['explanation'] += 1
        
        # 根据问题特征调整分数
        # 问题长度
        if len(question) > 50:
            type_scores['explanation'] += 0.5
        elif len(question) < 15:
            type_scores['concept'] += 0.5
        
        # 问题结构
        if '?' in question or '？' in question:
            type_scores['explanation'] += 0.3
        
        if '如何' in question_lower or '怎样' in question_lower:
            type_scores['application'] += 0.5
        
        # 选择分数最高的类型
        max_score = max(type_scores.values())
        if max_score > 0:
            return max(type_scores, key=type_scores.get)
        
        # 默认返回other
        return 'other'
    
    def extract_answer_from_llm_response(self, question: str, response: str) -> str:
        """从LLM回答中提取答案
        
        Args:
            question: 原始问题
            response: LLM的回答
            
        Returns:
            提取的答案
        """
        # 清理回答
        response = re.sub(r'\s+', ' ', response)
        response = response.strip()
        
        # 提取核心内容
        # 1. 移除开头的引导语
        patterns_to_remove = [
            r'^.*?[：:]\s*',  # 移除开头的引导语，如"答案是："
            r'^.*?答案\s*[：:].*?[：:]\s*',  # 移除更复杂的引导语
            r'^.*?[答回答].*?[：:].*?[：:]\s*',  # 移除中文引导语
        ]
        
        for pattern in patterns_to_remove:
            response = re.sub(pattern, '', response, flags=re.DOTALL)
        
        # 2. 移除结尾的无关内容
        patterns_to_remove_end = [
            r'\s*\(.*?\)$',  # 移除结尾的括号内容
            r'\s*\[.*?\]$',  # 移除结尾的方括号内容
            r'\s*注：.*$',  # 移除结尾的注释
            r'\s*注意：.*$',  # 移除结尾的注意
        ]
        
        for pattern in patterns_to_remove_end:
            response = re.sub(pattern, '', response, flags=re.DOTALL)
        
        # 3. 提取关键信息
        # 对于选择题
        if any(keyword in question for keyword in ['哪一个', '哪一项', '哪个', '哪项', '选择题', '选项']):
            # 尝试提取选项答案
            option_patterns = [
                r'[A-Da-d]\s*[.、，,)]\s*([^。.]+)',  # 提取选项内容
                r'正确选项是\s*[：:]*\s*([A-Da-d])',  # 提取正确选项
                r'答案是\s*[：:]*\s*([A-Da-d])',  # 提取答案
            ]
            
            for pattern in option_patterns:
                matches = re.findall(pattern, response)
                if matches:
                    return matches[0].strip()
        
        # 对于填空题
        if any(keyword in question for keyword in ['填空', '填写', '填入']):
            # 尝试提取填空内容
            blank_patterns = [
                r'应填\s*[：:]*\s*([^。.]+)',  # 提取应填内容
                r'答案是\s*[：:]*\s*([^。.]+)',  # 提取答案
                r'正确答案\s*[：:]*\s*([^。.]+)',  # 提取正确答案
            ]
            
            for pattern in blank_patterns:
                matches = re.findall(pattern, response)
                if matches:
                    return matches[0].strip()
        
        # 对于简答题，返回核心内容
        # 限制长度，只返回最相关的部分
        sentences = re.split(r'[。.!?？！]', response)
        relevant_sentences = []
        
        # 提取与问题相关的句子
        question_keywords = self.extract_keywords(question)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # 检查句子是否包含问题关键词
            sentence_keywords = self.extract_keywords(sentence)
            if any(keyword in sentence_keywords for keyword in question_keywords):
                relevant_sentences.append(sentence)
        
        if relevant_sentences:
            return '。'.join(relevant_sentences[:3]) + '。'
        
        # 如果没有找到相关句子，返回前几句话
        return '。'.join(sentences[:3]) + '。' if sentences else response
    
    def process_sql_question(self, question: str) -> Dict[str, Any]:
        """处理SQL相关问题（增强版 - 集成离线SQL生成和评估模块）
        
        Args:
            question: SQL问题
            
        Returns:
            处理结果，包含：
            - sql_type: SQL类型（SELECT, INSERT, UPDATE, DELETE等）
            - tables: 涉及的表
            - columns: 涉及的列
            - conditions: 条件表达式
            - suggested_sql: 建议的SQL语句
            - evaluation: SQL评估结果
        """
        result = {
            'sql_type': 'SELECT',
            'tables': [],
            'columns': [],
            'conditions': [],
            'suggested_sql': '',
            'evaluation': None
        }
        
        # 提取关键词
        keywords = self.extract_keywords(question)
        question_lower = question.lower()
        
        # 识别SQL类型
        if 'select' in question_lower or '查询' in question_lower or '查找' in question_lower or '检索' in question_lower:
            result['sql_type'] = 'SELECT'
        elif 'insert' in question_lower or '插入' in question_lower or '添加' in question_lower or '新增' in question_lower:
            result['sql_type'] = 'INSERT'
        elif 'update' in question_lower or '更新' in question_lower or '修改' in question_lower or '更改' in question_lower:
            result['sql_type'] = 'UPDATE'
        elif 'delete' in question_lower or '删除' in question_lower or '移除' in question_lower:
            result['sql_type'] = 'DELETE'
        elif 'create' in question_lower or '创建' in question_lower or '新建' in question_lower:
            result['sql_type'] = 'CREATE'
        elif 'drop' in question_lower or '删除表' in question_lower:
            result['sql_type'] = 'DROP'
        elif 'alter' in question_lower or '修改表' in question_lower:
            result['sql_type'] = 'ALTER'
        
        # 提取表名（基于关键词匹配）
        table_mappings = {
            'student': ['学生', '学生表', '学生信息', 'student'],
            'course': ['课程', '课程表', '课程信息', 'course'],
            'score': ['成绩', '成绩表', '分数', 'score'],
            'teacher': ['老师', '教师', '教师表', 'teacher'],
            'department': ['部门', '系', '院系', 'department'],
            'class': ['班级', '班', 'class']
        }
        
        for table_name, patterns in table_mappings.items():
            for pattern in patterns:
                if pattern in question_lower:
                    if table_name not in result['tables']:
                        result['tables'].append(table_name)
                    break
        
        # 提取列名（基于关键词匹配）
        column_mappings = {
            'name': ['姓名', '名字', 'name'],
            'age': ['年龄', '岁数', 'age'],
            'id': ['ID', 'id', '编号', '序号'],
            'score': ['成绩', '分数', 'score'],
            'course_id': ['课程ID', '课程id', '课程编号', 'course_id'],
            'student_id': ['学生ID', '学生id', '学生编号', 'student_id'],
            'teacher_id': ['教师ID', '教师id', '教师编号', 'teacher_id'],
            'department_id': ['部门ID', '部门id', '部门编号', 'department_id'],
            'class_id': ['班级ID', '班级id', '班级编号', 'class_id'],
            'gender': ['性别', 'gender'],
            'address': ['地址', 'address'],
            'phone': ['电话', '手机', 'phone'],
            'email': ['邮箱', 'email']
        }
        
        for column_name, patterns in column_mappings.items():
            for pattern in patterns:
                if pattern in question_lower:
                    if column_name not in result['columns']:
                        result['columns'].append(column_name)
                    break
        
        # 提取条件（基于关键词匹配）
        condition_patterns = [
            (r'大于\s*(\d+)', '>'),
            (r'小于\s*(\d+)', '<'),
            (r'等于\s*(\d+)', '='),
            (r'不等于\s*(\d+)', '!='),
            (r'大于等于\s*(\d+)', '>='),
            (r'小于等于\s*(\d+)', '<='),
            (r'包含\s*["\']([^"\']+)["\']', 'LIKE'),
            (r'是\s*["\']([^"\']+)["\']', '='),
            (r'为\s*["\']([^"\']+)["\']', '=')
        ]
        
        for pattern, operator in condition_patterns:
            matches = re.findall(pattern, question)
            for match in matches:
                condition = f"{operator} {match}"
                if condition not in result['conditions']:
                    result['conditions'].append(condition)
        
        # 生成建议的SQL语句
        result['suggested_sql'] = self._generate_suggested_sql(result)
        
        # 集成SQL评估模块
        try:
            from core.utils.sql_evaluator import SQLEvaluator
            evaluator = SQLEvaluator()
            evaluation = evaluator._quick_evaluate(question, result['suggested_sql'])
            if evaluation:
                result['evaluation'] = evaluation
        except Exception as e:
            logger.warning(f"SQL评估失败: {str(e)}")
        
        return result
    
    def _generate_suggested_sql(self, processed_result: Dict[str, Any]) -> str:
        """生成建议的SQL语句
        
        Args:
            processed_result: 处理后的SQL问题结果
            
        Returns:
            建议的SQL语句
        """
        sql_type = processed_result['sql_type']
        tables = processed_result['tables']
        columns = processed_result['columns']
        conditions = processed_result['conditions']
        
        if not tables:
            return "-- 无法确定表名"
        
        table_name = tables[0]
        
        if sql_type == 'SELECT':
            # 生成SELECT语句
            if columns:
                columns_str = ', '.join(columns)
            else:
                columns_str = '*'
            
            sql = f"SELECT {columns_str} FROM {table_name}"
            
            if conditions:
                where_clause = ' AND '.join([f"({cond})" for cond in conditions])
                sql += f" WHERE {where_clause}"
            
            return sql
        
        elif sql_type == 'INSERT':
            # 生成INSERT语句
            if columns:
                columns_str = ', '.join(columns)
                values_str = ', '.join([f"'{col}'" for col in columns])
                sql = f"INSERT INTO {table_name} ({columns_str}) VALUES ({values_str})"
            else:
                sql = f"INSERT INTO {table_name} VALUES (...)"
            
            return sql
        
        elif sql_type == 'UPDATE':
            # 生成UPDATE语句
            if columns:
                set_clause = ', '.join([f"{col} = '{col}'" for col in columns])
                sql = f"UPDATE {table_name} SET {set_clause}"
                
                if conditions:
                    where_clause = ' AND '.join([f"({cond})" for cond in conditions])
                    sql += f" WHERE {where_clause}"
                
                return sql
            else:
                return "-- 无法确定要更新的列"
        
        elif sql_type == 'DELETE':
            # 生成DELETE语句
            sql = f"DELETE FROM {table_name}"
            
            if conditions:
                where_clause = ' AND '.join([f"({cond})" for cond in conditions])
                sql += f" WHERE {where_clause}"
            else:
                sql += " WHERE 1=0  -- 警告：请添加WHERE条件"
            
            return sql
        
        elif sql_type == 'CREATE':
            # 生成CREATE TABLE语句
            if columns:
                column_defs = ', '.join([f"{col} VARCHAR(255)" for col in columns])
                sql = f"CREATE TABLE {table_name} ({column_defs})"
            else:
                sql = f"CREATE TABLE {table_name} (id INT PRIMARY KEY, ...)"
            
            return sql
        
        else:
            return f"-- 不支持的SQL类型: {sql_type}"
    
    def generate_sql_prompt(self, question: str) -> str:
        """生成SQL生成提示
        
        Args:
            question: SQL问题
            
        Returns:
            SQL生成提示
        """
        processed = self.process_sql_question(question)
        
        prompt = f"请根据以下需求生成SQL语句：\n"
        prompt += f"需求：{question}\n"
        prompt += f"SQL类型：{processed['sql_type']}\n"
        
        if processed['tables']:
            prompt += f"涉及的表：{', '.join(processed['tables'])}\n"
        
        if processed['columns']:
            prompt += f"查询的列：{', '.join(processed['columns'])}\n"
        
        if processed['conditions']:
            prompt += f"条件：{', '.join(processed['conditions'])}\n"
        
        prompt += "\n请生成标准的SQL语句，确保语法正确，并提供必要的注释。"
        
        return prompt


# 创建全局NLP处理器实例
nlp_processor = NLPProcessor()


def get_nlp_processor() -> NLPProcessor:
    """获取NLP处理器实例
    
    Returns:
        NLP处理器实例
    """
    return nlp_processor


if __name__ == "__main__":
    # 测试NLP处理器
    processor = get_nlp_processor()
    
    # 测试文本预处理
    test_text = "数据库事务的ACID特性是什么？请详细解释每个特性。"
    print("测试文本：", test_text)
    print("预处理结果：", processor.preprocess_text(test_text))
    
    # 测试关键词提取
    print("关键词提取：", processor.extract_keywords(test_text))
    
    # 测试问题分类
    print("问题类型：", processor.classify_question_type(test_text))
    
    # 测试SQL问题处理
    sql_question = "查询所有成绩大于80分的学生姓名和年龄"
    print("SQL问题处理：", processor.process_sql_question(sql_question))
    print("SQL生成提示：", processor.generate_sql_prompt(sql_question))
    
    # 测试答案提取
    test_response = "数据库事务的ACID特性包括原子性、一致性、隔离性和持久性。原子性是指事务是一个不可分割的工作单位，要么全部执行，要么全部不执行。一致性是指事务执行前后，数据库从一个一致性状态转换到另一个一致性状态。隔离性是指多个事务并发执行时，一个事务的执行不应影响其他事务的执行。持久性是指事务一旦提交，其结果应该永久保存在数据库中。"
    print("答案提取：", processor.extract_answer_from_llm_response(test_text, test_response))
