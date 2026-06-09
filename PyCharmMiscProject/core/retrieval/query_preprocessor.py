"""
查询预处理模块

功能：
1. 查询清洗和标准化
2. 关键词提取和扩展
3. 同义词扩展
4. 查询分解和重组
5. 模糊匹配和纠错
6. 查询类型分类
7. 深度学习意图识别（多标签分类）
8. 意图感知的查询增强
"""

import re
import jieba
import jieba.posseg as pseg
from typing import List, Dict, Optional, Any, Tuple, Set
from dataclasses import dataclass, field
from functools import lru_cache

from core.utils.nlp_utils import nlp_utils
from core.utils.smart_translator import SmartTranslator


@dataclass
class ProcessedQuery:
    """处理后的查询结果"""
    original_query: str
    cleaned_query: str
    english_query: str  # 翻译后的英文查询
    query_type: str
    keywords: List[str]
    expanded_keywords: List[str]
    synonyms: Dict[str, List[str]]
    sub_queries: List[str]
    fuzzy_variants: List[str]
    language: str  # 'zh', 'en', 'mixed'
    
    primary_intent: str = ''
    intent_scores: Dict[str, float] = field(default_factory=dict)
    secondary_intents: List[str] = field(default_factory=list)
    multi_label_intents: List[str] = field(default_factory=list)
    domains: List[str] = field(default_factory=list)
    domain_scores: Dict[str, float] = field(default_factory=dict)
    complexity: str = 'simple'
    complexity_score: float = 0.0
    suggested_retrieval_strategy: str = 'general'
    confidence: float = 0.0
    retrieval_params: Dict[str, Any] = field(default_factory=dict)


class QueryPreprocessor:
    """查询预处理器
    
    将查询预处理从向量检索模块中分离出来，实现：
    - 更好的模块化和可测试性
    - 独立的缓存策略
    - 更灵活的扩展能力
    - 深度学习意图识别
    - 多标签意图分类
    """
    
    def __init__(self, enable_intent_recognition: bool = True, 
                 intent_model_type: str = 'rule_based'):
        """初始化查询预处理器
        
        Args:
            enable_intent_recognition: 是否启用深度学习意图识别
            intent_model_type: 意图识别模型类型 ('rule_based', 'bert', 'distilbert')
        """
        self.enable_intent_recognition = enable_intent_recognition
        self.intent_model_type = intent_model_type
        
        self._init_domain_dictionary()
        
        self._init_synonym_dictionary()
        
        self.stop_words = self._load_stop_words()
        
        self.query_patterns = self._init_query_patterns()
        
        self.fuzzy_config = {
            'max_edit_distance': 2,
            'min_similarity': 0.7,
            'enable_pinyin': True
        }
        
        self.ml_classifier = None
        self._load_ml_classifier()
        
        self.intent_classifier = None
        self.query_enhancer = None
        self._init_intent_classifier()
        
        # 初始化智能翻译器
        self.translator = SmartTranslator()
        print("[OK] 智能翻译器初始化完成")
    
    def _init_domain_dictionary(self):
        """初始化数据库领域术语词典"""
        self.domain_terms = {
            # 核心概念
            '数据库': ['database', 'db'],
            '数据库系统': ['database system', 'dbs'],
            '数据库管理系统': ['dbms', 'database management system'],
            '关系数据库': ['relational database', 'rdbms'],
            '数据模型': ['data model'],
            '关系模型': ['relational model'],
            '非关系数据库': ['nosql', 'non-relational database'],
            'NoSQL': ['nosql', '非关系数据库'],
            '分布式数据库': ['distributed database'],
            '云数据库': ['cloud database'],
            
            # SQL相关
            'SQL': ['structured query language', 'sql语言'],
            '查询': ['query', '检索', '查找'],
            '数据定义语言': ['ddl', 'data definition language'],
            '数据操纵语言': ['dml', 'data manipulation language'],
            '数据控制语言': ['dcl', 'data control language'],
            '事务控制语言': ['tcl', 'transaction control language'],
            '子查询': ['subquery', '嵌套查询'],
            '嵌套查询': ['subquery', '子查询'],
            '相关子查询': ['correlated subquery'],
            '标量子查询': ['scalar subquery'],
            '表子查询': ['table subquery'],
            
            # 表结构
            '表': ['table', '关系'],
            '字段': ['column', 'attribute', '列'],
            '记录': ['row', 'tuple', 'record', '行'],
            '主键': ['primary key', 'pk'],
            '外键': ['foreign key', 'fk'],
            '索引': ['index', '索引键'],
            '视图': ['view', '虚拟表'],
            '存储过程': ['stored procedure', 'proc'],
            '触发器': ['trigger'],
            '游标': ['cursor'],
            '函数': ['function', '函数'],
            
            # 约束
            '约束': ['constraint', '限制'],
            '实体完整性': ['entity integrity'],
            '参照完整性': ['referential integrity'],
            '用户定义完整性': ['user-defined integrity'],
            '唯一约束': ['unique constraint'],
            '非空约束': ['not null constraint'],
            '检查约束': ['check constraint'],
            
            # 事务
            '事务': ['transaction'],
            '原子性': ['atomicity'],
            '一致性': ['consistency'],
            '隔离性': ['isolation'],
            '持久性': ['durability'],
            'ACID': ['acid特性'],
            '并发控制': ['concurrency control'],
            '锁': ['lock', '锁定'],
            '死锁': ['deadlock'],
            '隔离级别': ['isolation level'],
            '读未提交': ['read uncommitted'],
            '读已提交': ['read committed'],
            '可重复读': ['repeatable read'],
            '串行化': ['serializable'],
            
            # 范式
            '范式': ['normal form', 'nf'],
            '第一范式': ['1nf', 'first normal form'],
            '第二范式': ['2nf', 'second normal form'],
            '第三范式': ['3nf', 'third normal form'],
            'BC范式': ['bcnf', 'boyce-codd normal form'],
            '第四范式': ['4nf', 'fourth normal form'],
            '第五范式': ['5nf', 'fifth normal form'],
            '规范化': ['normalization'],
            '函数依赖': ['functional dependency'],
            '多值依赖': ['multivalued dependency'],
            '连接依赖': ['join dependency'],
            
            # 查询操作
            '选择': ['select', '投影'],
            '投影': ['project'],
            '连接': ['join', '联结'],
            '内连接': ['inner join'],
            '左连接': ['left join', '左外连接'],
            '右连接': ['right join', '右外连接'],
            '全连接': ['full join', '全外连接'],
            '交叉连接': ['cross join', '笛卡尔积'],
            '自然连接': ['natural join'],
            '自连接': ['self join'],
            '并': ['union'],
            '交': ['intersect'],
            '差': ['except', 'minus'],
            
            # 聚合
            '聚合': ['aggregation'],
            '分组': ['group by'],
            '排序': ['order by'],
            '去重': ['distinct'],
            '计数': ['count'],
            '求和': ['sum'],
            '平均值': ['avg', 'average'],
            '最大值': ['max', 'maximum'],
            '最小值': ['min', 'minimum'],
            '分组过滤': ['having'],
            '窗口函数': ['window function', '分析函数'],
            '分析函数': ['window function', '窗口函数'],
            
            # 性能优化
            '优化': ['optimization'],
            '查询优化': ['query optimization'],
            '执行计划': ['execution plan'],
            '成本估算': ['cost estimation'],
            'B树': ['b-tree', 'b树索引'],
            'B+树': ['b+ tree', 'b+树'],
            '哈希索引': ['hash index'],
            '聚簇索引': ['clustered index'],
            '非聚簇索引': ['non-clustered index'],
            '覆盖索引': ['covering index'],
            '复合索引': ['composite index'],
            '全文索引': ['full-text index'],
            '索引优化': ['index optimization'],
            '慢查询': ['slow query'],
            '性能调优': ['performance tuning'],
            
            # 高级主题
            '备份': ['backup'],
            '恢复': ['recovery'],
            '日志': ['log', '日志文件'],
            '数据仓库': ['data warehouse'],
            '数据挖掘': ['data mining'],
            'OLAP': ['online analytical processing'],
            'OLTP': ['online transaction processing'],
            '数据清洗': ['data cleaning', '数据预处理'],
            '数据集成': ['data integration'],
            '数据仓库': ['data warehouse'],
            '数据集市': ['data mart'],
            'ETL': ['extract transform load', '数据抽取转换加载'],
            '数据湖': ['data lake'],
        }
        
        # 构建反向映射（英文到中文）
        self.en_to_cn_mapping = {}
        for cn_term, en_terms in self.domain_terms.items():
            for en_term in en_terms:
                if en_term not in self.en_to_cn_mapping:
                    self.en_to_cn_mapping[en_term] = []
                self.en_to_cn_mapping[en_term].append(cn_term)
    
    def _init_synonym_dictionary(self):
        """初始化同义词词典"""
        self.synonyms = {
            # 创建相关
            '创建': ['建立', '新建', '生成', '定义', '构建', '创建'],
            '建表': ['创建表', '建立表', '定义表', '创建数据表', '建立数据表'],
            '插入': ['添加', '写入', '导入', '增加', '插入数据', '添加记录'],
            '更新': ['修改', '更改', '变更', '编辑', '更新数据', '修改记录'],
            '删除': ['移除', '清除', '去掉', '销毁', '删除数据', '移除记录'],
            '查询': ['检索', '查找', '搜索', '获取', '读取', '查询数据', '检索信息'],
            
            # 结构相关
            '表': ['关系', '数据表', '表格', '数据库表', '关系表'],
            '字段': ['列', '属性', '栏', '字段名', '列名', '属性名'],
            '记录': ['行', '元组', '数据', '数据记录', '表记录', '数据库记录'],
            '数据库': ['db', 'database', '资料库', '数据库系统', '数据存储'],
            
            # 约束相关
            '主键': ['主关键字', '主码', 'primary key', '主键约束'],
            '外键': ['外关键字', '外码', 'foreign key', '外键约束'],
            '唯一': ['unique', '不重复', '单一', '唯一约束'],
            '非空': ['not null', '必填', '必须有值', '非空约束'],
            '检查约束': ['check constraint', '检查条件', '条件约束'],
            
            # 查询条件
            '条件': ['where', '过滤', '筛选', '条件筛选', '查询条件'],
            '分组': ['group by', '归类', '分类', '分组统计', '按组分组'],
            '排序': ['order by', '排列', '顺序', '排序规则', '排序方式'],
            '连接': ['join', '关联', '联结', '连接查询', '关联查询'],
            '内连接': ['inner join', '内关联', '等值连接'],
            '左连接': ['left join', '左外连接', '左关联'],
            '右连接': ['right join', '右外连接', '右关联'],
            '全连接': ['full join', '全外连接', '全关联'],
            
            # 聚合函数
            '计数': ['count', '统计', '计算数量', '数目统计'],
            '求和': ['sum', '总计', '合计', '总和计算'],
            '平均': ['avg', 'average', '均值', '平均值计算'],
            '最大': ['max', 'maximum', '最高', '最大值'],
            '最小': ['min', 'minimum', '最低', '最小值'],
            '分组过滤': ['having', '分组条件', '分组后过滤'],
            
            # 事务相关
            '提交': ['commit', '确认', '保存', '事务提交'],
            '回滚': ['rollback', '撤销', '还原', '事务回滚'],
            '事务': ['transaction', '交易', '事务处理', '事务操作'],
            'ACID': ['acid特性', '事务特性', '原子性一致性隔离性持久性'],
            '并发控制': ['concurrency control', '并发管理', '并发处理'],
            
            # 性能相关
            '优化': ['optimization', '调优', '改进', '性能优化', '查询优化'],
            '索引': ['index', '索引键', '检索键', '索引优化', '索引设计'],
            '性能': ['performance', '效率', '速度', '性能指标', '性能表现'],
            '执行计划': ['execution plan', '查询计划', '执行策略'],
            '慢查询': ['slow query', '慢SQL', '性能问题'],
            
            # 范式相关
            '范式': ['normal form', 'nf', '规范化', '范式设计'],
            '规范化': ['normalization', '标准化', '范式化'],
            '函数依赖': ['functional dependency', '函数依赖关系'],
            
            # 高级主题
            '存储过程': ['stored procedure', 'proc', '存储程序'],
            '触发器': ['trigger', '触发程序', '触发器'],
            '游标': ['cursor', '光标', '游标操作'],
            '备份': ['backup', '数据备份', '备份策略'],
            '恢复': ['recovery', '数据恢复', '恢复策略'],
            '日志': ['log', '日志文件', '事务日志'],
        }
    
    def _load_stop_words(self) -> Set[str]:
        """加载停用词"""
        stop_words = {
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
            'might', 'must', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he',
            'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them', 'my', 'your',
            'his', 'her', 'its', 'our', 'their', 'what', 'which', 'who', 'when', 'where',
            'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
            'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than',
            'too', 'very', 'just', 'now', 'then', 'here', 'there', 'up', 'down', 'out',
            'off', 'over', 'under', 'again', 'further', 'once', 'during', 'before',
            'after', 'above', 'below', 'between', 'through', 'into', 'within', 'without'
        }
        return stop_words
    
    def _init_query_patterns(self) -> Dict[str, List[str]]:
        """初始化查询类型模式"""
        return {
            'concept': [
                r'什么是(.+?)',
                r'(.+?)是什么',
                r'(.+?)的定义',
                r'解释(.+?)',
                r'简述(.+?)',
                r'what is (.+?)',
                r'define (.+?)',
                r'explain (.+?)',
            ],
            'comparison': [
                r'(.+?)和(.+?)的区别',
                r'(.+?)与(.+?)的区别',
                r'(.+?)和(.+?)有什么不同',
                r'difference between (.+?) and (.+?)',
                r'(.+?) vs (.+?)',
                r'compare (.+?) and (.+?)',
            ],
            'syntax': [
                r'如何(.+?)',
                r'怎么(.+?)',
                r'怎样(.+?)',
                r'how to (.+?)',
                r'how do (.+?)',
            ],
            'explanation': [
                r'为什么(.+?)',
                r'为何(.+?)',
                r'(.+?)的原因',
                r'why (.+?)',
                r'why do (.+?)',
            ],
            'example': [
                r'(.+?)的例子',
                r'(.+?)示例',
                r'举例(.+?)',
                r'example of (.+?)',
                r'give an example of (.+?)',
            ],
            'application': [
                r'如何使用(.+?)',
                r'(.+?)的用法',
                r'(.+?)的应用',
                r'how to use (.+?)',
                r'usage of (.+?)',
            ],
            'complex': [
                r'如何实现(.+?)',
                r'怎样实现(.+?)',
                r'how to implement (.+?)',
            ]
        }
    
    def _load_ml_classifier(self):
        """加载机器学习查询类型分类器"""
        import os
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            'models', 'query_type_classifier.pkl'
        )
        
        if os.path.exists(model_path):
            try:
                print("机器学习查询类型分类器模块不存在，将使用基于规则的分类器")
                self.ml_classifier = None
            except Exception as e:
                print(f"加载机器学习分类器失败: {e}")
                self.ml_classifier = None
        else:
            print("机器学习分类器模型文件不存在，将使用基于规则的分类器")
            self.ml_classifier = None
    
    def _init_intent_classifier(self):
        """初始化深度学习意图分类器"""
        if not self.enable_intent_recognition:
            return
        
        try:
            from core.retrieval.query_intent_classifier import (
                DeepLearningIntentClassifier,
                IntentAwareQueryEnhancer
            )
            
            self.intent_classifier = DeepLearningIntentClassifier(
                model_type=self.intent_model_type
            )
            self.query_enhancer = IntentAwareQueryEnhancer(self.intent_classifier)
            print(f"意图分类器初始化完成，模型类型: {self.intent_model_type}")
            
        except ImportError as e:
            print(f"无法导入意图分类模块: {e}，将禁用意图识别功能")
            self.enable_intent_recognition = False
        except Exception as e:
            print(f"意图分类器初始化失败: {e}，将禁用意图识别功能")
            self.enable_intent_recognition = False
    
    def preprocess(self, query: str) -> ProcessedQuery:
        """预处理查询
        
        Args:
            query: 原始查询
            
        Returns:
            处理后的查询对象
        """
        cleaned_query = self._clean_query(query)
        
        language = self._detect_language(cleaned_query)
        
        query_type = self._classify_query_type(cleaned_query)
        
        keywords = self._extract_keywords(cleaned_query)
        
        expanded_keywords = self._expand_keywords(keywords)
        
        synonyms = self._get_synonyms(keywords)
        
        sub_queries = self._decompose_query(cleaned_query, query_type)
        
        fuzzy_variants = self._generate_fuzzy_variants(cleaned_query)
        
        # 将中文查询翻译成英文（使用智能翻译器）
        english_query = cleaned_query
        if language == 'zh' or language == 'mixed':
            try:
                english_query = self.translator.translate(cleaned_query)
                print(f"翻译结果: '{cleaned_query}' -> '{english_query}'")
            except Exception as e:
                print(f"翻译失败: {e}")
        
        primary_intent = ''
        intent_scores = {}
        secondary_intents = []
        multi_label_intents = []
        domains = []
        domain_scores = {}
        complexity = 'simple'
        complexity_score = 0.0
        suggested_retrieval_strategy = 'general'
        confidence = 0.0
        retrieval_params = {}
        
        if self.enable_intent_recognition and self.intent_classifier:
            try:
                intent_result = self.intent_classifier.classify(query)
                
                primary_intent = intent_result.primary_intent
                intent_scores = intent_result.intent_scores
                secondary_intents = intent_result.secondary_intents
                multi_label_intents = intent_result.multi_label_intents
                domains = intent_result.domains
                domain_scores = intent_result.domain_scores
                complexity = intent_result.complexity
                complexity_score = intent_result.complexity_score
                suggested_retrieval_strategy = intent_result.suggested_retrieval_strategy
                confidence = intent_result.confidence
                
                if self.query_enhancer:
                    enhanced = self.query_enhancer.enhance_query(query)
                    retrieval_params = enhanced.get('retrieval_params', {})
                    
                    intent_expanded = enhanced.get('expanded_keywords', [])
                    expanded_keywords = list(set(expanded_keywords + intent_expanded))
                
            except Exception as e:
                print(f"意图识别失败: {e}，使用默认值")
        
        return ProcessedQuery(
            original_query=query,
            cleaned_query=cleaned_query,
            english_query=english_query,
            query_type=query_type,
            keywords=keywords,
            expanded_keywords=expanded_keywords,
            synonyms=synonyms,
            sub_queries=sub_queries,
            fuzzy_variants=fuzzy_variants,
            language=language,
            primary_intent=primary_intent,
            intent_scores=intent_scores,
            secondary_intents=secondary_intents,
            multi_label_intents=multi_label_intents,
            domains=domains,
            domain_scores=domain_scores,
            complexity=complexity,
            complexity_score=complexity_score,
            suggested_retrieval_strategy=suggested_retrieval_strategy,
            confidence=confidence,
            retrieval_params=retrieval_params
        )

    def process_query(self, query: str) -> ProcessedQuery:
        """处理查询（preprocess的别名，用于向后兼容）

        Args:
            query: 原始查询

        Returns:
            处理后的查询对象
        """
        return self.preprocess(query)

    def _clean_query(self, query: str) -> str:
        """清洗查询
        
        - 确保UTF-8编码
        - 去除多余空格
        - 统一标点符号
        - 去除特殊字符
        - 统一大小写（英文部分）
        """
        # 确保文本是UTF-8编码
        if isinstance(query, bytes):
            query = query.decode('utf-8', errors='ignore')
        
        # 去除首尾空格
        query = query.strip()
        
        # 统一标点符号
        query = query.replace('？', '?').replace('。', '.').replace('，', ',')
        query = query.replace('"', '"').replace('"', '"')
        query = query.replace(''', "'").replace(''', "'")
        
        # 去除多余空格
        query = re.sub(r'\s+', ' ', query)
        
        # 去除特殊字符，但保留中英文、数字、常用标点和专业术语符号
        query = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s\?\.,;:!\-_\(\)\[\]\{\}\*/\+<>=~^&|%$@#]', '', query)
        
        return query
    
    def _detect_language(self, query: str) -> str:
        """检测查询语言类型
        
        Returns:
            'zh' - 纯中文
            'en' - 纯英文
            'mixed' - 中英文混合
        """
        has_chinese = bool(re.search(r'[\u4e00-\u9fff]', query))
        has_english = bool(re.search(r'[a-zA-Z]', query))
        
        if has_chinese and has_english:
            return 'mixed'
        elif has_chinese:
            return 'zh'
        else:
            return 'en'
    
    def _classify_query_type(self, query: str) -> str:
        """分类查询类型（支持机器学习和基于规则的分类）"""
        # 首先尝试使用机器学习分类器
        if self.ml_classifier:
            try:
                return self.ml_classifier.predict(query)
            except Exception as e:
                print(f"机器学习分类器预测失败: {e}")
                # 失败时回退到基于规则的分类器
        
        # 基于规则的分类器 - 增强版
        query_lower = query.lower()
        
        # 优先检测对比类问题
        comparison_patterns = [
            r'.*和.*的区别',
            r'.*与.*的区别',
            r'.*和.*有什么不同',
            r'.*和.*的差异',
            r'.*与.*的差异',
            r'difference between.*and.*',
            r'.* vs .*',
            r'.*比较.*',
            r'.*对比.*'
        ]
        
        for pattern in comparison_patterns:
            if re.search(pattern, query_lower):
                return 'comparison'
        
        # 检测SQL类问题
        sql_keywords = ['sql', '查询', 'select', 'insert', 'update', 'delete', '创建', '表', '数据库', 'from', 'where', 'group', 'order', 'join']
        sql_count = sum(1 for keyword in sql_keywords if keyword in query_lower)
        if sql_count >= 2:
            return 'sql'
        
        # 检测概念类问题
        concept_patterns = [
            r'什么是.*',
            r'.*是什么',
            r'.*的定义',
            r'解释.*',
            r'简述.*',
            r'what is.*',
            r'define.*',
            r'explain.*'
        ]
        
        for pattern in concept_patterns:
            if re.search(pattern, query_lower):
                return 'concept'
        
        # 检测应用类问题
        application_patterns = [
            r'如何使用.*',
            r'怎么用.*',
            r'how to use.*',
            r'如何应用.*',
            r'怎样使用.*',
            r'.*的用法',
            r'.*的应用',
            r'usage of.*'
        ]
        
        for pattern in application_patterns:
            if re.search(pattern, query_lower):
                return 'application'
        
        # 检测示例类问题
        example_patterns = [
            r'.*的例子',
            r'.*示例',
            r'举例.*',
            r'example of.*',
            r'give an example of.*'
        ]
        
        for pattern in example_patterns:
            if re.search(pattern, query_lower):
                return 'example'
        
        # 检测解释类问题
        explanation_patterns = [
            r'为什么.*',
            r'为何.*',
            r'.*的原因',
            r'why.*',
            r'why do.*'
        ]
        
        for pattern in explanation_patterns:
            if re.search(pattern, query_lower):
                return 'explanation'
        
        # 检测复杂问题
        complex_patterns = [
            r'如何实现.*',
            r'怎样实现.*',
            r'how to implement.*'
        ]
        
        for pattern in complex_patterns:
            if re.search(pattern, query_lower):
                return 'complex'
        
        # 默认返回other
        return 'other'
    
    def _extract_keywords(self, query: str) -> List[str]:
        """提取关键词
        
        使用jieba分词和领域词典结合的方式提取关键词
        """
        return nlp_utils._extract_keywords(query)
    
    def _get_related_concepts(self, keyword: str) -> List[str]:
        """获取相关概念
        
        基于知识图谱和领域规则获取与关键词相关的概念
        """
        related_concepts = []
        
        # 领域特定的概念关联规则
        concept_relations = {
            # 数据库核心概念关联
            '数据库': ['数据模型', '数据库管理系统', '关系数据库', 'SQL'],
            'SQL': ['查询', '数据定义语言', '数据操纵语言', '数据控制语言'],
            '事务': ['ACID', '并发控制', '锁', '隔离级别'],
            '索引': ['B树', '哈希索引', '聚簇索引', '查询优化'],
            '范式': ['规范化', '函数依赖', '第一范式', '第二范式', '第三范式'],
            '主键': ['外键', '约束', '实体完整性', '参照完整性'],
            '连接': ['内连接', '左连接', '右连接', '全连接'],
            '聚合': ['分组', '排序', '计数', '求和', '平均值'],
            
            # SQL语句类型关联
            'SELECT': ['FROM', 'WHERE', 'GROUP BY', 'ORDER BY', 'JOIN'],
            'INSERT': ['VALUES', 'INTO', 'SELECT'],
            'UPDATE': ['SET', 'WHERE'],
            'DELETE': ['FROM', 'WHERE'],
            
            # 性能优化关联
            '优化': ['查询优化', '执行计划', '索引优化', '性能调优'],
            '索引优化': ['B树索引', '哈希索引', '复合索引', '前缀索引'],
            
            # 事务相关关联
            'ACID': ['原子性', '一致性', '隔离性', '持久性'],
            '并发控制': ['锁', '死锁', '隔离级别', '并发事务'],
            
            # 数据模型关联
            '关系模型': ['实体', '属性', '关系', 'ER图'],
            'ER图': ['实体', '属性', '关系', ' cardinality'],
        }
        
        # 添加相关概念
        if keyword in concept_relations:
            related_concepts.extend(concept_relations[keyword])
        
        # 反向关联
        for concept, related in concept_relations.items():
            if keyword in related and concept != keyword:
                related_concepts.append(concept)
        
        return related_concepts
    
    def _expand_keywords(self, keywords: List[str]) -> List[str]:
        """扩展关键词
        
        为每个关键词添加同义词、英文翻译和相关概念
        """
        expanded = set()
        
        for keyword in keywords:
            expanded.add(keyword)
            
            # 添加领域术语的同义词
            if keyword in self.domain_terms:
                for term in self.domain_terms[keyword]:
                    expanded.add(term)
            
            # 添加同义词词典中的同义词
            if keyword in self.synonyms:
                for synonym in self.synonyms[keyword]:
                    expanded.add(synonym)
            
            # 检查是否是英文术语
            keyword_lower = keyword.lower()
            if keyword_lower in self.en_to_cn_mapping:
                for cn_term in self.en_to_cn_mapping[keyword_lower]:
                    expanded.add(cn_term)
            
            # 添加相关概念
            related_concepts = self._get_related_concepts(keyword)
            for concept in related_concepts:
                expanded.add(concept)
                # 为相关概念添加同义词
                if concept in self.synonyms:
                    for syn in self.synonyms[concept]:
                        expanded.add(syn)
        
        return list(expanded)
    
    def _get_synonyms(self, keywords: List[str]) -> Dict[str, List[str]]:
        """获取关键词的同义词映射"""
        synonyms_map = {}
        
        for keyword in keywords:
            syns = set()
            
            # 从领域术语获取
            if keyword in self.domain_terms:
                syns.update(self.domain_terms[keyword])
            
            # 从同义词词典获取
            if keyword in self.synonyms:
                syns.update(self.synonyms[keyword])
            
            # 检查英文映射
            keyword_lower = keyword.lower()
            if keyword_lower in self.en_to_cn_mapping:
                syns.update(self.en_to_cn_mapping[keyword_lower])
            
            if syns:
                synonyms_map[keyword] = list(syns)
        
        return synonyms_map
    
    def _decompose_query(self, query: str, query_type: str) -> List[str]:
        """分解复杂查询为子查询（改进版：更智能的分解策略）
        
        改进策略：
        1. 基于语义分析进行分解
        2. 考虑查询的复杂度和结构
        3. 生成更有针对性的子查询
        4. 避免生成过多无关的子查询
        5. 保留原始查询的语义完整性
        """
        sub_queries = []
        
        if query_type == 'comparison':
            # 比较类查询：提取两个比较对象
            patterns = [
                r'(.+?)和(.+?)的区别',
                r'(.+?)与(.+?)的区别',
                r'(.+?)和(.+?)有什么不同',
                r'(.+?)和(.+?)的差异',
                r'(.+?)与(.+?)的差异',
                r'difference between (.+?) and (.+?)',
                r'(.+?) vs (.+?)',
                r'(.+?)比较(.+?)',
                r'(.+?)对比(.+?)',
            ]
            
            for pattern in patterns:
                match = re.search(pattern, query.lower())
                if match:
                    obj1, obj2 = match.groups()
                    obj1 = obj1.strip()
                    obj2 = obj2.strip()
                    
                    # 生成更有针对性的子查询
                    sub_queries.append(f"{obj1}的定义和特点")
                    sub_queries.append(f"{obj2}的定义和特点")
                    sub_queries.append(f"{obj1}和{obj2}的区别")
                    sub_queries.append(f"{obj1}的特性")
                    sub_queries.append(f"{obj2}的特性")
                    break
        
        elif query_type == 'complex':
            # 复杂查询：基于语义分析进行分解
            # 提取核心概念和关系
            keywords = self._extract_keywords(query)
            
            # 识别核心概念（通常是名词）
            core_concepts = []
            for keyword in keywords:
                # 简单判断：长度大于2且不包含动词特征的词
                if len(keyword) > 2 and keyword not in ['如何', '怎样', '怎么', '实现', '应用', '使用']:
                    core_concepts.append(keyword)
            
            # 为每个核心概念生成子查询
            for concept in core_concepts[:3]:  # 最多3个核心概念
                sub_queries.append(f"{concept}的概念和定义")
                sub_queries.append(f"{concept}的特点和特性")
                sub_queries.append(f"{concept}的应用场景")
                
                # 如果查询包含"如何"、"怎样"等词，添加实现相关的子查询
                if any(word in query for word in ['如何', '怎样', '怎么', '实现', '应用', '使用']):
                    sub_queries.append(f"如何实现{concept}")
                    sub_queries.append(f"{concept}的使用方法")
            
            # 如果查询包含多个概念，添加关系查询
            if len(core_concepts) >= 2:
                sub_queries.append(f"{core_concepts[0]}和{core_concepts[1]}的关系")
                sub_queries.append(f"{core_concepts[0]}与{core_concepts[1]}的区别")
        
        elif query_type == 'explanation':
            # 解释类查询：分解为多个相关问题
            keywords = self._extract_keywords(query)
            
            for keyword in keywords[:2]:  # 最多2个关键词
                sub_queries.append(f"{keyword}的定义")
                sub_queries.append(f"{keyword}的原理")
                sub_queries.append(f"{keyword}的特点")
                sub_queries.append(f"{keyword}的作用")
            
            # 如果查询包含"为什么"，添加原因相关的子查询
            if any(word in query for word in ['为什么', '为何', '原因', 'reason', 'why']):
                sub_queries.append(f"{keywords[0] if keywords else ''}产生的原因")
                sub_queries.append(f"{keywords[0] if keywords else ''}的背景")
        
        elif query_type == 'application':
            # 应用类查询：分解为使用相关的子查询
            keywords = self._extract_keywords(query)
            
            for keyword in keywords[:2]:  # 最多2个关键词
                sub_queries.append(f"{keyword}的使用方法")
                sub_queries.append(f"{keyword}的应用场景")
                sub_queries.append(f"{keyword}的操作步骤")
                sub_queries.append(f"{keyword}的实例")
            
            # 添加配置和部署相关的子查询
            if any(word in query for word in ['配置', '部署', '设置', 'configure', 'deploy', 'setup']):
                for keyword in keywords[:2]:
                    sub_queries.append(f"{keyword}的配置方法")
                    sub_queries.append(f"{keyword}的部署流程")
        
        elif query_type == 'example':
            # 示例类查询：分解为示例相关的子查询
            keywords = self._extract_keywords(query)
            
            for keyword in keywords[:2]:  # 最多2个关键词
                sub_queries.append(f"{keyword}的示例")
                sub_queries.append(f"{keyword}的例子")
                sub_queries.append(f"{keyword}的实例")
                sub_queries.append(f"{keyword}的具体应用")
        
        # 如果没有分解出子查询，返回原查询
        if not sub_queries:
            sub_queries = [query]
        else:
            # 去重
            sub_queries = list(set(sub_queries))
        
        return sub_queries
    
    def _generate_fuzzy_variants(self, query: str) -> List[str]:
        """生成模糊匹配变体"""
        variants = []
        
        # 拼音变体（如果启用）
        if self.fuzzy_config['enable_pinyin']:
            try:
                import pypinyin
                pinyin_query = ' '.join(pypinyin.lazy_pinyin(query))
                variants.append(pinyin_query)
            except ImportError:
                pass
        
        # 常见拼写错误变体
        common_misspellings = {
            'selet': 'select',
            'form': 'from',
            'wher': 'where',
            'grop': 'group',
            'odr': 'order',
            'databse': 'database',
            'tabl': 'table',
            'inde': 'index',
        }
        
        query_lower = query.lower()
        for misspelled, correct in common_misspellings.items():
            if misspelled in query_lower:
                variants.append(query_lower.replace(misspelled, correct))
        
        # 去除变体中的重复
        variants = list(set(variants))
        
        return variants
    
    def expand_query(self, query: str, max_expansions: int = 5) -> List[str]:
        """扩展查询（用于检索）- 优化版
        
        优化策略：
        1. 使用智能翻译器生成英文查询
        2. 限制扩展数量为5个，减少检索负担
        3. 优先使用翻译后的英文查询进行检索
        
        Args:
            query: 原始查询
            max_expansions: 最大扩展数量（默认5）
            
        Returns:
            扩展后的查询列表
        """
        processed = self.preprocess(query)
        
        expansions = [processed.cleaned_query]
        
        # 如果有翻译后的英文查询且与原查询不同，添加到扩展列表
        if processed.english_query and processed.english_query != processed.cleaned_query:
            expansions.append(processed.english_query)
            print(f"添加英文查询: {processed.english_query}")
        
        # 添加同义词扩展
        for keyword, syns in processed.synonyms.items():
            for syn in syns[:3]:  # 每个关键词最多3个同义词，增加扩展数量
                expanded = processed.cleaned_query.replace(keyword, syn)
                if expanded not in expansions:
                    expansions.append(expanded)
        
        # 添加相关概念扩展
        for keyword in processed.keywords:
            related_concepts = self._get_related_concepts(keyword)
            for concept in related_concepts[:2]:  # 每个关键词最多2个相关概念
                # 生成包含相关概念的扩展查询
                if concept not in processed.cleaned_query:
                    related_query = f"{processed.cleaned_query} {concept}"
                    if related_query not in expansions:
                        expansions.append(related_query)
        
        # 添加子查询
        for sub_query in processed.sub_queries[:3]:  # 最多3个子查询
            if sub_query not in expansions:
                expansions.append(sub_query)
        
        # 添加关键词组合查询
        if len(processed.keywords) >= 2:
            # 生成关键词组合查询
            for i in range(len(processed.keywords)):
                for j in range(i+1, len(processed.keywords)):
                    keyword1 = processed.keywords[i]
                    keyword2 = processed.keywords[j]
                    combined_query = f"{keyword1} {keyword2}"
                    if combined_query not in expansions:
                        expansions.append(combined_query)
                    # 限制组合查询数量
                    if len(expansions) >= max_expansions:
                        break
                if len(expansions) >= max_expansions:
                    break
        
        # 限制扩展数量
        return expansions[:max_expansions]


# 单例模式，全局预处理器实例
_query_preprocessor_instance = None


def get_query_preprocessor() -> QueryPreprocessor:
    """获取全局查询预处理器实例"""
    global _query_preprocessor_instance
    if _query_preprocessor_instance is None:
        _query_preprocessor_instance = QueryPreprocessor()
    return _query_preprocessor_instance
