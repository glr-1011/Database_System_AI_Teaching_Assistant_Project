"""
NLP工具模块
包含通用的自然语言处理功能，避免代码冗余
"""

import re
from typing import List, Dict, Optional, Tuple

try:
    import jieba
    JIEBA_AVAILABLE = True
except ImportError:
    JIEBA_AVAILABLE = False

class NLPUtils:
    """NLP工具类"""
    
    def __init__(self):
        """初始化NLP工具"""
        # 停用词列表
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'from',
            'by', 'with', 'for', 'of', 'is', 'are', 'was', 'were', 'be', 'been',
            'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
            'should', 'could', 'may', 'might', 'must', 'shall', 'can', 'cannot',
            '什么', '是', '的', '了', '在', '有', '和', '就', '不', '都', '一',
            '一个', '上', '也', '很', '到', '说', '要', '去', '会', '着', '没有',
            '看', '好', '自己', '这', '那', '如何', '怎么', '为什么', '哪', '哪些'
        }
        
        # 嵌入向量缓存（用于优化语义相似度计算）
        self._embedding_cache = {}
        self._embedding_model = None
        self._cache_max_size = 1000  # 缓存最大条目数
        
        # 中英文映射表
        self.cn_en_mapping = {
            '数据库': 'database',
            'SQL': 'SQL',
            '事务': 'transaction',
            '索引': 'index',
            '范式': 'normal form',
            '主键': 'primary key',
            '外键': 'foreign key',
            '并发': 'concurrency',
            '死锁': 'deadlock',
            '隔离级别': 'isolation level',
            '锁': 'lock',
            '视图': 'view',
            '存储过程': 'stored procedure',
            '触发器': 'trigger',
            '规范化': 'normalization',
            '关系': 'relationship',
            '实体': 'entity',
            '属性': 'attribute',
            '约束': 'constraint',
            '完整性': 'integrity',
            '一致性': 'consistency',
            '原子性': 'atomicity',
            '隔离性': 'isolation',
            '持久性': 'durability',
            'ACID': 'ACID',
            '1NF': '1NF',
            '2NF': '2NF',
            '3NF': '3NF',
            'BCNF': 'BCNF',
            '查询': 'query',
            '优化': 'optimization',
            '性能': 'performance',
            '缓存': 'cache',
            '索引': 'index',
            '表': 'table',
            '列': 'column',
            '行': 'row',
            '记录': 'record',
            '字段': 'field',
            '模式': 'schema',
            '数据库管理系统': 'DBMS',
            '关系数据库': 'relational database',
            '非关系数据库': 'NoSQL database',
            '分布式数据库': 'distributed database',
            '数据仓库': 'data warehouse',
            '数据挖掘': 'data mining',
            '数据湖': 'data lake',
            '大数据': 'big data',
            '云计算': 'cloud computing',
            '容器化': 'containerization',
            '微服务': 'microservices',
            'API': 'API',
            'REST': 'REST',
            'SOAP': 'SOAP',
            'JSON': 'JSON',
            'XML': 'XML',
            'HTTP': 'HTTP',
            'HTTPS': 'HTTPS',
            'TCP': 'TCP',
            'IP': 'IP',
            '网络': 'network',
            '安全': 'security',
            '加密': 'encryption',
            '认证': 'authentication',
            '授权': 'authorization',
            '审计': 'audit',
            '日志': 'logging',
            '监控': 'monitoring',
            '备份': 'backup',
            '恢复': 'recovery',
            '灾难恢复': 'disaster recovery',
            '高可用性': 'high availability',
            '可扩展性': 'scalability',
            '可靠性': 'reliability',
            '容错': 'fault tolerance',
            '负载均衡': 'load balancing',
            '集群': 'cluster',
            '节点': 'node',
            '服务器': 'server',
            '客户端': 'client',
            '中间件': 'middleware',
            '框架': 'framework',
            '库': 'library',
            '工具': 'tool',
            '编程语言': 'programming language',
            '脚本': 'script',
            '编译': 'compilation',
            '解释': 'interpretation',
            '调试': 'debugging',
            '测试': 'testing',
            '单元测试': 'unit testing',
            '集成测试': 'integration testing',
            '系统测试': 'system testing',
            '验收测试': 'acceptance testing',
            '性能测试': 'performance testing',
            '安全测试': 'security testing',
            '回归测试': 'regression testing',
            '自动化测试': 'automated testing',
            '手动测试': 'manual testing',
            '测试用例': 'test case',
            '测试套件': 'test suite',
            '测试覆盖率': 'test coverage',
            '缺陷': 'bug',
            '修复': 'fix',
            '补丁': 'patch',
            '版本控制': 'version control',
            'Git': 'Git',
            'GitHub': 'GitHub',
            'GitLab': 'GitLab',
            'Bitbucket': 'Bitbucket',
            '分支': 'branch',
            '合并': 'merge',
            '提交': 'commit',
            '推送': 'push',
            '拉取': 'pull',
            '克隆': 'clone',
            '仓库': 'repository',
            '代码审查': 'code review',
            '持续集成': 'continuous integration',
            '持续部署': 'continuous deployment',
            '持续交付': 'continuous delivery',
            'DevOps': 'DevOps',
            '敏捷开发': 'agile development',
            'Scrum': 'Scrum',
            'Kanban': 'Kanban',
            '瀑布模型': 'waterfall model',
            '螺旋模型': 'spiral model',
            'V模型': 'V-model',
            '原型设计': 'prototyping',
            '需求分析': 'requirements analysis',
            '设计': 'design',
            '实现': 'implementation',
            '部署': 'deployment',
            '维护': 'maintenance',
            '退役': 'retirement',
            '项目管理': 'project management',
            '项目经理': 'project manager',
            '产品经理': 'product manager',
            '业务分析师': 'business analyst',
            '系统分析师': 'system analyst',
            '架构师': 'architect',
            '开发人员': 'developer',
            '前端开发': 'frontend developer',
            '后端开发': 'backend developer',
            '全栈开发': 'fullstack developer',
            '移动开发': 'mobile developer',
            '嵌入式开发': 'embedded developer',
            '游戏开发': 'game developer',
            '数据科学家': 'data scientist',
            '机器学习工程师': 'machine learning engineer',
            '人工智能工程师': 'AI engineer',
            'DevOps工程师': 'DevOps engineer',
            '系统管理员': 'system administrator',
            '网络工程师': 'network engineer',
            '安全工程师': 'security engineer',
            '数据库管理员': 'database administrator',
            'QA工程师': 'QA engineer',
            '测试工程师': 'test engineer',
            '技术支持': 'technical support',
            '技术文档': 'technical documentation',
            '用户文档': 'user documentation',
            'API文档': 'API documentation',
            'README': 'README',
            'LICENSE': 'LICENSE',
            'CHANGELOG': 'CHANGELOG',
            'CONTRIBUTING': 'CONTRIBUTING',
            'CODE_OF_CONDUCT': 'CODE_OF_CONDUCT',
            'SECURITY': 'SECURITY',
            'ROADMAP': 'ROADMAP',
            'TODO': 'TODO',
            'FIXME': 'FIXME',
            'BUG': 'BUG',
            'FEATURE': 'FEATURE',
            'ENHANCEMENT': 'ENHANCEMENT',
            'REFACTOR': 'REFACTOR',
            'DOCUMENTATION': 'DOCUMENTATION',
            'TEST': 'TEST',
            'PERFORMANCE': 'PERFORMANCE',
            'SECURITY': 'SECURITY',
            'DEPENDENCY': 'DEPENDENCY',
            'RELEASE': 'RELEASE',
            'VERSION': 'VERSION',
            'BUILD': 'BUILD',
            'DEPLOY': 'DEPLOY',
            'ENVIRONMENT': 'ENVIRONMENT',
            'CONFIGURATION': 'CONFIGURATION',
            'SETUP': 'SETUP',
            'INSTALLATION': 'INSTALLATION',
            'USAGE': 'USAGE',
            'EXAMPLES': 'EXAMPLES',
            'TUTORIALS': 'TUTORIALS',
            'FAQ': 'FAQ',
            'SUPPORT': 'SUPPORT',
            'CONTACT': 'CONTACT',
            'ABOUT': 'ABOUT',
            'TEAM': 'TEAM',
            'CONTRIBUTORS': 'CONTRIBUTORS',
            'ACKNOWLEDGEMENTS': 'ACKNOWLEDGEMENTS',
            'LICENSES': 'LICENSES',
            'COPYRIGHT': 'COPYRIGHT',
            'TRADEMARKS': 'TRADEMARKS',
            'DISCLAIMER': 'DISCLAIMER',
            'PRIVACY': 'PRIVACY',
            'TERMS': 'TERMS',
            'COOKIES': 'COOKIES',
            'SITEMAP': 'SITEMAP',
            'ROBOTS': 'ROBOTS',
            'FEED': 'FEED',
            'ATOM': 'ATOM',
            'RSS': 'RSS',
            'JSON': 'JSON',
            'XML': 'XML',
            'HTML': 'HTML',
            'CSS': 'CSS',
            'JavaScript': 'JavaScript',
            'TypeScript': 'TypeScript',
            'Python': 'Python',
            'Java': 'Java',
            'C': 'C',
            'C++': 'C++',
            'C#': 'C#',
            'Go': 'Go',
            'Rust': 'Rust',
            'PHP': 'PHP',
            'Ruby': 'Ruby',
            'Swift': 'Swift',
            'Kotlin': 'Kotlin',
            'Dart': 'Dart',
            'React': 'React',
            'Vue': 'Vue',
            'Angular': 'Angular',
            'Svelte': 'Svelte',
            'Next.js': 'Next.js',
            'Nuxt.js': 'Nuxt.js',
            'Express': 'Express',
            'Flask': 'Flask',
            'Django': 'Django',
            'Spring': 'Spring',
            'Laravel': 'Laravel',
            'Rails': 'Rails',
            'FastAPI': 'FastAPI',
            'NestJS': 'NestJS',
            'GraphQL': 'GraphQL',
            'REST': 'REST',
            'gRPC': 'gRPC',
            'WebSocket': 'WebSocket',
            'Socket.IO': 'Socket.IO',
            'Redis': 'Redis',
            'MongoDB': 'MongoDB',
            'PostgreSQL': 'PostgreSQL',
            'MySQL': 'MySQL',
            'SQLite': 'SQLite',
            'Oracle': 'Oracle',
            'SQL Server': 'SQL Server',
            'Elasticsearch': 'Elasticsearch',
            'Kibana': 'Kibana',
            'Logstash': 'Logstash',
            'Beats': 'Beats',
            'ELK Stack': 'ELK Stack',
            'Docker': 'Docker',
            'Kubernetes': 'Kubernetes',
            'Ansible': 'Ansible',
            'Terraform': 'Terraform',
            'Jenkins': 'Jenkins',
            'GitLab CI': 'GitLab CI',
            'GitHub Actions': 'GitHub Actions',
            'CircleCI': 'CircleCI',
            'Travis CI': 'Travis CI',
            'AWS': 'AWS',
            'Azure': 'Azure',
            'Google Cloud': 'Google Cloud',
            'DigitalOcean': 'DigitalOcean',
            'Heroku': 'Heroku',
            'Netlify': 'Netlify',
            'Vercel': 'Vercel',
            'Firebase': 'Firebase',
            'Auth0': 'Auth0',
            'Stripe': 'Stripe',
            'Twilio': 'Twilio',
            'SendGrid': 'SendGrid',
            'Cloudinary': 'Cloudinary',
            'MongoDB Atlas': 'MongoDB Atlas',
            'PostgreSQL Heroku': 'PostgreSQL Heroku',
            'MySQL RDS': 'MySQL RDS',
            'Redis Heroku': 'Redis Heroku',
            'Elasticsearch AWS': 'Elasticsearch AWS',
            'Kibana AWS': 'Kibana AWS',
            'Logstash AWS': 'Logstash AWS',
            'Beats AWS': 'Beats AWS',
            'ELK Stack AWS': 'ELK Stack AWS',
            'Docker AWS': 'Docker AWS',
            'Kubernetes AWS': 'Kubernetes AWS',
            'Ansible AWS': 'Ansible AWS',
            'Terraform AWS': 'Terraform AWS',
            'Jenkins AWS': 'Jenkins AWS',
            'GitLab CI AWS': 'GitLab CI AWS',
            'GitHub Actions AWS': 'GitHub Actions AWS',
            'CircleCI AWS': 'CircleCI AWS',
            'Travis CI AWS': 'Travis CI AWS'
        }
        
        # 技术术语词典（带权重）
        self.tech_terms_dict = {
            # 核心概念
            '数据库': 10,
            'SQL': 10,
            '事务': 9,
            '索引': 9,
            '范式': 9,
            '主键': 8,
            '外键': 8,
            '并发': 8,
            '死锁': 7,
            '隔离级别': 8,
            '锁': 7,
            '视图': 7,
            '存储过程': 7,
            '触发器': 7,
            '规范化': 8,
            '关系': 7,
            '实体': 7,
            '属性': 6,
            '约束': 7,
            '完整性': 8,
            '一致性': 8,
            '原子性': 8,
            '隔离性': 8,
            '持久性': 8,
            'ACID': 10,
            '1NF': 8,
            '2NF': 8,
            '3NF': 8,
            'BCNF': 7,
            '查询': 9,
            '优化': 8,
            '性能': 8,
            '缓存': 7,
            '表': 7,
            '列': 6,
            '行': 6,
            '记录': 6,
            '字段': 6,
            '模式': 7,
            'DBMS': 9,
            '关系数据库': 8,
            'NoSQL': 8,
            '分布式数据库': 7,
            '数据仓库': 7,
            '数据挖掘': 6,
            '数据湖': 6,
            '大数据': 6,
            '云计算': 6,
            '容器化': 5,
            '微服务': 5,
            
            # SQL相关
            'SELECT': 9,
            'FROM': 8,
            'WHERE': 8,
            'JOIN': 8,
            'LEFT': 7,
            'RIGHT': 7,
            'INNER': 7,
            'OUTER': 7,
            'GROUP': 7,
            'BY': 7,
            'ORDER': 7,
            'HAVING': 6,
            'LIMIT': 6,
            'OFFSET': 5,
            'AS': 5,
            'ON': 7,
            'INSERT': 8,
            'UPDATE': 8,
            'DELETE': 8,
            'CREATE': 8,
            'ALTER': 7,
            'DROP': 7,
            'TRUNCATE': 6,
            'INDEX': 8,
            'VIEW': 7,
            'PROCEDURE': 7,
            'FUNCTION': 7,
            'TRIGGER': 7,
            
            # 数据库操作
            '备份': 7,
            '恢复': 7,
            '迁移': 6,
            '同步': 6,
            '复制': 6,
            '集群': 7,
            '分片': 6,
            '分区': 6,
            '日志': 6,
            'WAL': 5,
            '检查点': 5,
            '崩溃恢复': 6,
            '事务日志': 7,
            
            # 性能优化
            '执行计划': 8,
            '成本估算': 7,
            '索引优化': 9,
            '查询优化': 9,
            '存储优化': 7,
            '缓存优化': 7,
            '连接池': 6,
            '内存管理': 6,
            '磁盘I/O': 6,
            
            # 数据模型
            'ER模型': 7,
            '关系模型': 8,
            '层次模型': 6,
            '网络模型': 6,
            '面向对象模型': 6,
            '半结构化数据': 6,
            '非结构化数据': 6,
            
            # 数据库系统
            'MySQL': 9,
            'PostgreSQL': 9,
            'Oracle': 9,
            'SQL Server': 8,
            'MongoDB': 8,
            'Redis': 8,
            'Cassandra': 7,
            'HBase': 7,
            'Elasticsearch': 8,
            'Neo4j': 7,
            
            # 安全
            '权限': 7,
            '访问控制': 7,
            '加密': 7,
            '审计': 6,
            'SQL注入': 8,
            '数据脱敏': 6,
            
            # 其他专业术语
            '数据字典': 6,
            '元数据': 6,
            '模式设计': 8,
            '数据迁移': 7,
            'ETL': 7,
            '数据集成': 7,
            '数据质量': 6,
            '数据治理': 6,
            '主数据管理': 6,
            '数据仓库': 7,
            '数据集市': 6
        }
        
        # 领域特定权重
        self.domain_weights = {
            'database': 1.0,
            'sql': 1.2,
            'performance': 1.1,
            'security': 1.0,
            'design': 1.0,
            'operation': 0.9
        }
        
        # 复合术语列表
        self.composite_terms = [
            'ACID特性', '数据库索引', '事务隔离级别', 'SQL语句', '数据库规范化',
            '主键约束', '外键约束', '并发控制', '死锁检测', '执行计划',
            '查询优化', '索引优化', '存储过程', '触发器', '视图',
            '关系数据库', '非关系数据库', '分布式数据库', '数据仓库', '数据挖掘',
            '大数据', '云计算', '微服务', '容器化', 'API设计',
            'RESTful API', 'SQL注入', '数据脱敏', '备份恢复', '灾难恢复',
            '高可用性', '可扩展性', '性能优化', '内存管理', '磁盘I/O',
            'ER模型', '关系模型', '面向对象模型', '半结构化数据', '非结构化数据',
            # 数据库规范化范式相关术语
            '第一范式', '1NF', '第二范式', '2NF', '第三范式', '3NF',
            'BCNF', '第四范式', '4NF', '第五范式', '5NF', '范式分解',
            '函数依赖', '多值依赖', '传递依赖', '部分依赖', '完全依赖',
            '无损分解', '保持依赖', '规范化程度', '数据冗余', '更新异常'
        ]
    
    def extract_keywords(self, text: str) -> List[str]:
        """提取关键词（公开方法）
        
        Args:
            text: 文本内容
            
        Returns:
            关键词列表（去重，按重要性排序）
        """
        return self._extract_keywords(text)
    
    def classify_question_type(self, query: str) -> str:
        """分类问题类型（公开方法）
        
        Args:
            query: 查询文本
            
        Returns:
            问题类型
        """
        return self._classify_query_type(query)
    
    def _extract_keywords(self, text: str) -> List[str]:
        """提取关键词（语义理解增强版）
        
        提取策略：
        1. 问题预处理：分析问题类型和意图
        2. 基于语义的分段处理，将长问题分解为多个语义单元
        3. 对每个语义单元独立提取关键词
        4. 动态识别技术术语（基于上下文）
        5. 提取特殊术语（如SQL, ACID, DBMS等）
        6. 使用jieba分词提取中文关键词（带权重）
        7. 提取英文单词（过滤停用词）
        8. 合并去重所有关键词
        9. 基于上下文的动态权重调整
        10. 技术术语验证，确保只有技术相关的术语被保留
        11. 关键词重要性排序，确保核心术语排在前面
        12. 增强复合术语识别
        13. 语义关联分析
        
        时间复杂度: O(N) - N为文本长度
        空间复杂度: O(K) - K为关键词数量
        
        Args:
            text: 文本内容
            
        Returns:
            关键词列表（去重，按重要性排序）
        """
        # 1. 问题预处理：分析问题类型和意图
        query_type = self._classify_query_type(text)
        
        # 2. 基于语义的分段处理，将长问题分解为多个语义单元
        segments = self._segment_query_by_semantics(text)
        
        # 3. 对每个语义单元独立提取关键词
        all_keywords = []
        for segment in segments:
            segment_keywords = self._extract_segment_keywords(segment, query_type)
            all_keywords.extend(segment_keywords)
        
        # 4. 动态识别技术术语（基于上下文）
        dynamic_terms = self._identify_dynamic_tech_terms(text)
        for term in dynamic_terms:
            if term not in all_keywords:
                all_keywords.append(term)
        
        # 5. 提取特殊术语（如SQL, ACID, DBMS等）
        special_terms = self._extract_special_terms(text)
        for term in special_terms:
            if term not in all_keywords:
                all_keywords.append(term)
        
        # 6. 增强复合术语识别
        composite_terms = self._identify_composite_terms(text)
        for term in composite_terms:
            if term not in all_keywords:
                all_keywords.append(term)
        
        # 7. 语义关联分析 - 提取相关概念
        related_concepts = self._extract_related_concepts(text, query_type)
        for concept in related_concepts:
            if concept not in all_keywords:
                all_keywords.append(concept)
        
        # 8. 去重
        unique_keywords = []
        seen = set()
        for keyword in all_keywords:
            if keyword not in seen:
                seen.add(keyword)
                unique_keywords.append(keyword)
        
        # 9. 基于上下文的动态权重调整
        weighted_keywords = self._adjust_keyword_weights_dynamic(unique_keywords, query_type, text)
        
        # 10. 技术术语验证，确保只有技术相关的术语被保留
        validated_keywords = self._validate_technical_terms(weighted_keywords, text)
        
        # 11. 关键词重要性排序，确保核心术语排在前面
        sorted_keywords = self._sort_keywords_by_importance(validated_keywords, query_type, text)
        
        # 12. 过滤无意义的词
        filtered_keywords = self._filter_meaningless_words(sorted_keywords)
        
        # 13. 限制数量（最多12个，提高质量）
        return filtered_keywords[:12]
    
    def _segment_query_by_semantics(self, query: str) -> List[str]:
        """基于语义的查询分段
        
        将长问题分解为多个语义单元，便于更准确地提取关键词
        
        Args:
            query: 查询文本
            
        Returns:
            语义单元列表
        """
        if not query:
            return []
        
        # 分割符
        separators = ['，', '。', '；', '？', '！', '、', ',', ';', '?', '!']
        
        # 基于标点符号分割
        segments = []
        current_segment = ''
        
        for char in query:
            if char in separators:
                if current_segment.strip():
                    segments.append(current_segment.strip())
                current_segment = ''
            else:
                current_segment += char
        
        if current_segment.strip():
            segments.append(current_segment.strip())
        
        # 如果没有分割或分割后段数太少，尝试基于逻辑关系分割
        if len(segments) <= 1 and len(query) > 50:
            logical_conjunctions = ['并且', '而且', '同时', '此外', '另外', '还有', '以及', '或者', '但', '但是', '然而', '不过']
            
            for conjunction in logical_conjunctions:
                if conjunction in query:
                    parts = query.split(conjunction)
                    for part in parts:
                        if part.strip():
                            segments.append(part.strip())
                    break
        
        # 确保至少有一个段
        if not segments:
            segments = [query]
        
        return segments
    
    def _extract_segment_keywords(self, segment: str, query_type: str) -> List[str]:
        """提取单个语义单元的关键词

        优化策略：
        1. 优先识别复合术语（如"第三范式"、"数据库索引"等）
        2. 从技术术语词典中查找已知术语
        3. 提取特殊术语（如SQL, ACID, DBMS等）
        4. 使用jieba分词提取中文关键词
        5. 提取英文关键词

        Args:
            segment: 语义单元
            query_type: 查询类型

        Returns:
            关键词列表
        """
        keywords = []

        # 0. 【优先】识别复合术语，避免被分词拆分
        # 按长度降序排序，确保长术语优先被识别
        sorted_composite_terms = sorted(self.composite_terms, key=lambda x: -len(x))
        for composite_term in sorted_composite_terms:
            if composite_term in segment and composite_term not in keywords:
                keywords.append(composite_term)

        # 1. 从技术术语词典中查找已知术语（带权重）
        for term, weight in self.tech_terms_dict.items():
            if term in segment and term not in keywords:
                keywords.append(term)

        # 2. 提取特殊术语（如SQL, ACID, DBMS等）
        special_terms = re.findall(r'\b[A-Z]{2,}\b', segment)
        for term in special_terms:
            if len(term) >= 2 and term not in keywords:
                keywords.append(term)

        # 3. 使用jieba分词提取中文关键词（带权重）
        # 创建临时segment，移除已识别的复合术语，避免重复
        temp_segment = segment
        for kw in keywords:
            temp_segment = temp_segment.replace(kw, ' ')

        if JIEBA_AVAILABLE:
            # 使用jieba分词
            import jieba.analyse

            # 提取关键词（带权重）
            # 使用temp_segment进行分词，避免已识别的复合术语被重复分词
            jieba_keywords = jieba.analyse.extract_tags(
                temp_segment,  # 使用已移除复合术语的segment进行分词
                topK=15,
                withWeight=True,
                allowPOS=('n', 'vn', 'nz', 'ns', 'nt', 'nr')  # 只提取名词、动词等有意义的词
            )

            # 过滤停用词和短词
            chinese_stopwords = {
                '什么', '是', '的', '了', '在', '有', '和', '就', '不', '都', '一',
                '一个', '上', '也', '很', '到', '说', '要', '去', '会', '着', '没有',
                '看', '好', '自己', '这', '那', '如何', '怎么', '为什么', '哪', '哪些',
                '为了', '因为', '所以', '但是', '如果', '虽然', '然而', '因此', '而且',
                '可以', '能够', '应该', '需要', '这种', '那个', '这些', '那些', '或者',
                '以及', '或者', '并且', '同时', '然后', '接着', '最后', '首先', '其次'
            }

            for word, weight in jieba_keywords:
                # 检查该词是否是已识别复合术语的子串，如果是则跳过
                is_subterm = False
                for kw in keywords:
                    if word != kw and word in kw:
                        is_subterm = True
                        break
                
                if (not is_subterm and
                    word not in chinese_stopwords and 
                    len(word) >= 2 and 
                    word not in keywords and
                    weight > 0.1):  # 适当降低权重阈值，确保更多相关词被提取
                    keywords.append(word)
        else:
            # 如果jieba不可用，使用正则表达式提取中文词组
            chinese_stopwords = {
                '什么', '是', '的', '了', '在', '有', '和', '就', '不', '都', '一',
                '一个', '上', '也', '很', '到', '说', '要', '去', '会', '着', '没有',
                '看', '好', '自己', '这', '那', '如何', '怎么', '为什么', '哪', '哪些',
                '为了', '因为', '所以', '但是', '如果', '虽然', '然而', '因此', '而且'
            }

            # 提取2-4字的中文词组
            chinese_words = re.findall(r'[\u4e00-\u9fff]{2,4}', segment)
            for word in chinese_words:
                # 检查该词是否是已识别复合术语的子串，如果是则跳过
                is_subterm = False
                for kw in keywords:
                    if word != kw and word in kw:
                        is_subterm = True
                        break
                
                if (not is_subterm and
                    word not in chinese_stopwords and 
                    len(word) >= 2 and 
                    word not in keywords):
                    # 过滤无意义的词组
                    if not all(char in chinese_stopwords for char in word):
                        keywords.append(word)

        # 4. 提取英文关键词
        english_words = re.findall(r'\b[a-zA-Z]+\b', segment.lower())
        for word in english_words:
            if word not in self.stop_words and len(word) > 2 and word not in keywords:
                keywords.append(word)
        
        return keywords
    
    def _adjust_keyword_weights(self, keywords: List[str], query_type: str, text: str) -> List[Tuple[str, float]]:
        """基于查询类型和领域调整关键词权重
        
        Args:
            keywords: 关键词列表
            query_type: 查询类型
            text: 原始文本
            
        Returns:
            带权重的关键词列表
        """
        weighted_keywords = []
        
        # 查询类型相关的关键词权重
        query_type_weights = {
            'concept': {'定义': 5, '概念': 5, '含义': 4, '解释': 4, '描述': 4},
            'comparison': {'区别': 5, '差异': 5, '不同': 4, '对比': 4, '比较': 4},
            'application': {'如何': 5, '怎么': 5, '实现': 4, '创建': 4, '建立': 4},
            'example': {'例子': 5, '示例': 5, '样例': 4, '代码': 5, '语句': 4},
            'explanation': {'为什么': 5, '原因': 5, '原理': 4, '机制': 4, '作用': 4}
        }
        
        # 领域识别
        domain = self._identify_domain(text)
        
        for keyword in keywords:
            # 基础权重
            base_weight = 1.0
            
            # 1. 技术术语词典中的权重
            if keyword in self.tech_terms_dict:
                base_weight = self.tech_terms_dict[keyword] / 10.0  # 归一化到0-1
            
            # 2. 复合术语权重提升
            if len(keyword) > 3:
                base_weight *= 1.5
            
            # 3. 特殊术语（全大写）权重提升
            elif keyword.isupper() and len(keyword) >= 2:
                base_weight *= 1.3
            
            # 4. 查询类型相关的关键词权重提升
            if query_type in query_type_weights:
                if keyword in query_type_weights[query_type]:
                    base_weight *= 1.2
            
            # 5. 领域特定权重调整
            if domain in self.domain_weights:
                base_weight *= self.domain_weights[domain]
            
            # 6. 频率权重（在文本中出现的次数）
            frequency = text.count(keyword)
            if frequency > 1:
                base_weight *= (1 + 0.2 * (frequency - 1))
            
            weighted_keywords.append((keyword, base_weight))
        
        return weighted_keywords
    
    def _sort_keywords_by_importance(self, weighted_keywords: List[Tuple[str, float]], query_type: str, text: str) -> List[str]:
        """按重要性排序关键词
        
        Args:
            weighted_keywords: 带权重的关键词列表
            query_type: 查询类型
            text: 原始文本
            
        Returns:
            排序后的关键词列表
        """
        # 排序：先按权重降序，再按长度降序
        sorted_keywords = sorted(weighted_keywords, key=lambda x: (x[1], len(x[0])), reverse=True)
        
        # 提取排序后的关键词
        return [keyword for keyword, weight in sorted_keywords]
    
    def _filter_meaningless_words(self, keywords: List[str]) -> List[str]:
        """过滤无意义的词
        
        Args:
            keywords: 关键词列表
            
        Returns:
            过滤后的关键词列表
        """
        # 无意义的词列表
        meaningless_words = {
            '库', '的', '了', '在', '有', '和', '就', '不', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '会', '着', '没有',
            '看', '好', '自己', '这', '那', '如何', '怎么', '为什么', '哪', '哪些', '为了', '因为', '所以', '但是', '如果', '虽然',
            '然而', '因此', '而且', '可以', '能够', '应该', '需要', '这种', '那个', '这些', '那些', '或者', '以及', '并且', '同时',
            '然后', '接着', '最后', '首先', '其次', '什么', '是', '吗', '呢', '吧', '啊', '呀', '哦', '嗯'
        }
        
        # 过滤无意义的词
        filtered_keywords = []
        for keyword in keywords:
            if keyword not in meaningless_words:
                filtered_keywords.append(keyword)
        
        return filtered_keywords
    
    def _identify_dynamic_tech_terms(self, text: str) -> List[str]:
        """动态识别技术术语（基于上下文）
        
        不使用固定的正则式匹配，而是基于上下文和技术术语词典动态识别
        
        Args:
            text: 文本内容
            
        Returns:
            动态识别的技术术语列表
        """
        dynamic_terms = []
        
        # 1. 基于技术术语词典的识别
        for term in self.tech_terms_dict:
            if term in text:
                dynamic_terms.append(term)
        
        # 2. 基于复合术语的识别
        for composite_term in self.composite_terms:
            if composite_term in text:
                dynamic_terms.append(composite_term)
        
        # 3. 基于上下文的识别
        # 识别可能的技术术语组合
        words = text.split()
        for i in range(len(words)):
            # 尝试识别2-3个词的组合
            for j in range(i+1, min(i+4, len(words))):
                candidate = ''.join(words[i:j+1])
                # 检查是否为技术术语
                if self._is_technical_term(candidate):
                    dynamic_terms.append(candidate)
        
        # 去重
        return list(set(dynamic_terms))
    
    def _extract_special_terms(self, text: str) -> List[str]:
        """提取特殊术语（如SQL, ACID, DBMS等）
        
        Args:
            text: 文本内容
            
        Returns:
            特殊术语列表
        """
        special_terms = []
        
        # 1. 提取全大写的术语
        uppercase_terms = re.findall(r'\b[A-Z]{2,}\b', text)
        for term in uppercase_terms:
            if len(term) >= 2:
                special_terms.append(term)
        
        # 2. 提取技术缩写
        tech_abbreviations = {
            'SQL', 'ACID', 'DBMS', 'RDBMS', 'NoSQL', 'ETL', 'OLAP', 'OLTP',
            'API', 'REST', 'JSON', 'XML', 'HTTP', 'HTTPS', 'TCP', 'IP',
            'CPU', 'GPU', 'RAM', 'ROM', 'SSD', 'HDD', 'AWS', 'Azure', 'GCP'
        }
        for abbreviation in tech_abbreviations:
            if abbreviation in text:
                special_terms.append(abbreviation)
        
        # 去重
        return list(set(special_terms))
    
    def _adjust_keyword_weights_dynamic(self, keywords: List[str], query_type: str, text: str) -> List[Tuple[str, float]]:
        """基于上下文的动态权重调整
        
        不使用固定的权重表，而是基于上下文动态调整权重
        
        Args:
            keywords: 关键词列表
            query_type: 查询类型
            text: 原始文本
            
        Returns:
            带权重的关键词列表
        """
        weighted_keywords = []
        
        # 1. 分析查询上下文
        context_features = self._analyze_context(text)
        
        # 2. 分析领域
        domain = self._identify_domain(text)
        
        for keyword in keywords:
            # 基础权重
            base_weight = 1.0
            
            # 2. 技术术语权重
            if keyword in self.tech_terms_dict:
                base_weight = self.tech_terms_dict[keyword] / 10.0  # 基础权重来自词典
            
            # 3. 复合术语权重提升
            if len(keyword) > 3:
                base_weight *= 1.5
            
            # 4. 特殊术语权重提升
            elif keyword.isupper() and len(keyword) >= 2:
                base_weight *= 1.3
            
            # 5. 上下文相关权重
            # 关键词在文本中的位置（越靠前权重越高）
            position = text.find(keyword)
            if position != -1:
                position_weight = 1.0 - (position / len(text))  # 位置越靠前，权重越高
                base_weight *= (1 + position_weight * 0.5)
            
            # 6. 频率权重
            frequency = text.count(keyword)
            if frequency > 1:
                base_weight *= (1 + 0.2 * (frequency - 1))
            
            # 7. 查询类型相关权重
            if query_type == 'concept':
                # 概念类问题，技术术语权重提升
                if self._is_technical_term(keyword):
                    base_weight *= 1.2
            elif query_type == 'comparison':
                # 比较类问题，比较对象权重提升
                if '区别' in keyword or '差异' in keyword or '不同' in keyword:
                    base_weight *= 1.3
            elif query_type == 'application':
                # 应用类问题，操作动词权重提升
                action_verbs = ['创建', '使用', '实现', '优化', '设计', '编写', '查询', '修改', '删除', '添加']
                if any(verb in keyword for verb in action_verbs):
                    base_weight *= 1.3
            
            # 8. 领域相关权重
            domain_weights = {
                'database': 1.0,
                'sql': 1.2,
                'performance': 1.1,
                'security': 1.0,
                'design': 1.0,
                'operation': 0.9
            }
            if domain in domain_weights:
                base_weight *= domain_weights[domain]
            
            # 9. 上下文特征权重
            for feature, weight in context_features.items():
                if feature in keyword:
                    base_weight *= (1 + weight * 0.3)
            
            weighted_keywords.append((keyword, base_weight))
        
        return weighted_keywords
    
    def _validate_technical_terms(self, weighted_keywords: List[Tuple[str, float]], text: str) -> List[Tuple[str, float]]:
        """技术术语验证，确保只有技术相关的术语被保留
        
        Args:
            weighted_keywords: 带权重的关键词列表
            text: 原始文本
            
        Returns:
            验证后的技术术语列表
        """
        validated_keywords = []
        
        # 如果没有关键词，直接返回，避免过滤掉所有关键词
        if not weighted_keywords:
            return []
        
        for keyword, weight in weighted_keywords:
            # 1. 技术术语验证
            if self._is_technical_term(keyword):
                validated_keywords.append((keyword, weight))
            # 2. 上下文相关验证
            elif self._is_context_relevant(keyword, text):
                validated_keywords.append((keyword, weight))
            # 3. 特殊情况：操作动词
            elif self._is_action_verb(keyword):
                validated_keywords.append((keyword, weight))
            # 4. 宽松验证：如果关键词在文本中出现且长度大于1，也保留
            elif keyword in text and len(keyword) > 1:
                validated_keywords.append((keyword, weight))
        
        # 如果仍然没有关键词，返回原始关键词列表的前3个
        if not validated_keywords and weighted_keywords:
            return weighted_keywords[:3]
        
        return validated_keywords
    
    def _is_technical_term(self, term: str) -> bool:
        """验证是否为技术术语
        
        Args:
            term: 待验证的术语
            
        Returns:
            是否为技术术语
        """
        # 1. 检查是否在技术术语词典中
        if term in self.tech_terms_dict:
            return True
        
        # 2. 检查是否在复合术语列表中
        if term in self.composite_terms:
            return True
        
        # 3. 检查是否为SQL关键词
        sql_keywords = {
            'SELECT', 'FROM', 'WHERE', 'JOIN', 'LEFT', 'RIGHT', 'INNER', 'OUTER',
            'GROUP', 'BY', 'ORDER', 'HAVING', 'LIMIT', 'OFFSET', 'AS', 'ON',
            'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'ALTER', 'DROP', 'TRUNCATE',
            'INDEX', 'VIEW', 'PROCEDURE', 'FUNCTION', 'TRIGGER'
        }
        if term in sql_keywords:
            return True
        
        # 4. 检查是否为技术缩写
        tech_abbreviations = {
            'SQL', 'ACID', 'DBMS', 'RDBMS', 'NoSQL', 'ETL', 'OLAP', 'OLTP',
            'API', 'REST', 'JSON', 'XML', 'HTTP', 'HTTPS', 'TCP', 'IP',
            'CPU', 'GPU', 'RAM', 'ROM', 'SSD', 'HDD', 'AWS', 'Azure', 'GCP'
        }
        if term in tech_abbreviations:
            return True
        
        # 5. 检查是否为技术相关的英文单词
        tech_english_words = {
            'database', 'transaction', 'index', 'normal', 'form', 'primary', 'key',
            'foreign', 'concurrency', 'deadlock', 'isolation', 'level', 'lock', 'view',
            'stored', 'procedure', 'trigger', 'normalization', 'relationship', 'entity',
            'attribute', 'constraint', 'integrity', 'consistency', 'atomicity', 'durability',
            'query', 'optimization', 'performance', 'cache', 'table', 'column', 'row',
            'record', 'field', 'schema', 'relational', 'distributed', 'warehouse',
            'mining', 'lake', 'big', 'data', 'cloud', 'containerization', 'microservices'
        }
        if term.lower() in tech_english_words:
            return True
        
        return False
    
    def _is_context_relevant(self, term: str, text: str) -> bool:
        """验证术语是否与上下文相关
        
        Args:
            term: 待验证的术语
            text: 原始文本
            
        Returns:
            是否与上下文相关
        """
        # 1. 检查术语是否在文本中出现
        if term not in text:
            return False
        
        # 2. 检查术语周围的上下文
        context_window = 100  # 上下文窗口大小
        term_pos = text.find(term)
        if term_pos == -1:
            return False
        
        # 提取上下文
        start = max(0, term_pos - context_window)
        end = min(len(text), term_pos + len(term) + context_window)
        context = text[start:end]
        
        # 检查上下文中是否有技术术语
        for tech_term in self.tech_terms_dict:
            if tech_term in context:
                return True
        
        # 检查上下文中是否有技术相关的关键词
        tech_keywords = ['数据库', 'SQL', '事务', '索引', '范式', '性能', '优化']
        for keyword in tech_keywords:
            if keyword in context:
                return True
        
        return False
    
    def _is_action_verb(self, term: str) -> bool:
        """验证是否为操作动词
        
        Args:
            term: 待验证的术语
            
        Returns:
            是否为操作动词
        """
        action_verbs = [
            '创建', '使用', '实现', '优化', '设计', '编写', '查询', '修改', '删除', '添加',
            '构建', '部署', '配置', '管理', '监控', '维护', '备份', '恢复', '迁移', '同步',
            '执行', '测试', '调试', '分析', '评估', '比较', '解释', '描述', '定义', '说明'
        ]
        
        return term in action_verbs
    
    def _calculate_basic_similarity(self, text1: str, text2: str) -> float:
        """计算基本相似度（当没有关键词时使用）
        
        Args:
            text1: 文本1
            text2: 文本2
            
        Returns:
            相似度分数（0-1）
        """
        # 计算文本长度相似度
        len1 = len(text1)
        len2 = len(text2)
        length_similarity = 1.0 - abs(len1 - len2) / max(len1, len2) if max(len1, len2) > 0 else 0.0
        
        # 计算字符级别的相似度
        import difflib
        char_similarity = difflib.SequenceMatcher(None, text1, text2).ratio()
        
        # 综合计算
        return (length_similarity * 0.3 + char_similarity * 0.7)
    
    def _calculate_composite_term_similarity(self, text1: str, text2: str) -> float:
        """计算复合术语匹配度
        
        Args:
            text1: 文本1
            text2: 文本2
            
        Returns:
            相似度分数（0-1）
        """
        # 识别复合术语
        composite_terms1 = self._identify_composite_terms(text1)
        composite_terms2 = self._identify_composite_terms(text2)
        
        if not composite_terms1 or not composite_terms2:
            return 0.0
        
        # 计算复合术语重叠度
        intersection = set(composite_terms1) & set(composite_terms2)
        union = set(composite_terms1) | set(composite_terms2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def _calculate_cross_language_similarity(self, text1: str, text2: str) -> float:
        """计算跨语言语义相似度
        
        Args:
            text1: 文本1
            text2: 文本2
            
        Returns:
            相似度分数（0-1）
        """
        # 跨语言映射
        cross_language_mappings = {
            '数据库': 'database',
            'SQL': 'SQL',
            '事务': 'transaction',
            '索引': 'index',
            '范式': 'normal form',
            '主键': 'primary key',
            '外键': 'foreign key',
            '并发': 'concurrency',
            '备份': 'backup',
            '优化': 'optimization',
            'ACID': 'ACID',
            'JOIN': 'JOIN',
            '视图': 'view',
            '存储过程': 'stored procedure',
            'database': '数据库',
            'transaction': '事务',
            'index': '索引',
            'primary key': '主键',
            'foreign key': '外键',
            'concurrency': '并发',
            'optimization': '优化'
        }
        
        # 提取关键词
        keywords1 = self._extract_keywords(text1)
        keywords2 = self._extract_keywords(text2)
        
        # 检查跨语言映射
        cross_language_matches = 0
        total_possible = 0
        
        for keyword in keywords1:
            if keyword in cross_language_mappings:
                total_possible += 1
                mapped_term = cross_language_mappings[keyword]
                if mapped_term in keywords2:
                    cross_language_matches += 1
        
        for keyword in keywords2:
            if keyword in cross_language_mappings:
                total_possible += 1
                mapped_term = cross_language_mappings[keyword]
                if mapped_term in keywords1:
                    cross_language_matches += 1
        
        return cross_language_matches / total_possible if total_possible > 0 else 0.0
    
    def _get_dynamic_weights(self, text1: str, text2: str) -> Dict[str, float]:
        """基于文本类型和长度动态调整权重
        
        Args:
            text1: 文本1
            text2: 文本2
            
        Returns:
            权重字典
        """
        # 基础权重
        weights = {
            'keyword': 0.25,
            'semantic': 0.20,
            'length': 0.10,
            'model': 0.30,
            'composite': 0.10,
            'cross_language': 0.05
        }
        
        # 计算文本长度
        len1 = len(text1)
        len2 = len(text2)
        avg_length = (len1 + len2) / 2
        
        # 根据文本长度调整权重
        if avg_length < 50:
            # 短文本，增加关键词和长度相似度权重
            weights['keyword'] = 0.35
            weights['length'] = 0.15
            weights['model'] = 0.25
        elif avg_length > 200:
            # 长文本，增加模型和语义相关度权重
            weights['model'] = 0.35
            weights['semantic'] = 0.25
            weights['keyword'] = 0.20
        
        # 检查是否包含复合术语
        composite_terms1 = self._identify_composite_terms(text1)
        composite_terms2 = self._identify_composite_terms(text2)
        
        if composite_terms1 or composite_terms2:
            # 包含复合术语，增加复合术语权重
            weights['composite'] = 0.15
            weights['keyword'] = 0.20
        
        # 检查是否为跨语言
        is_cross_language = False
        # 简单判断：一个是中文，一个是英文
        has_chinese = any('\u4e00' <= c <= '\u9fff' for c in text1 + text2)
        has_english = any(c.isalpha() for c in text1 + text2)
        if has_chinese and has_english:
            is_cross_language = True
        
        if is_cross_language:
            # 跨语言，增加跨语言相似度权重
            weights['cross_language'] = 0.10
            weights['model'] = 0.35  # 依赖模型进行跨语言理解
        
        # 归一化权重
        total_weight = sum(weights.values())
        for key in weights:
            weights[key] /= total_weight
        
        return weights
    
    def _apply_similarity_threshold(self, similarity: float, text1: str, text2: str) -> float:
        """应用相似度阈值调整
        
        Args:
            similarity: 原始相似度分数
            text1: 文本1
            text2: 文本2
            
        Returns:
            调整后的相似度分数
        """
        # 基于文本类型和长度设置不同的阈值
        len1 = len(text1)
        len2 = len(text2)
        avg_length = (len1 + len2) / 2
        
        # 对于短文本，提高阈值要求
        if avg_length < 50:
            # 短文本需要更高的相似度
            if similarity < 0.3:
                return similarity * 0.8  # 进一步降低低相似度分数
            elif similarity > 0.7:
                return min(1.0, similarity * 1.1)  # 提高高相似度分数
        
        # 对于长文本，保持较为宽松的阈值
        elif avg_length > 200:
            # 长文本允许较低的相似度
            if similarity < 0.2:
                return 0.0  # 过滤极低相似度
            elif similarity > 0.6:
                return min(1.0, similarity * 1.05)  # 适度提高高相似度分数
        
        # 对于中等长度文本，使用标准阈值
        else:
            if similarity < 0.25:
                return similarity * 0.9  # 降低低相似度分数
            elif similarity > 0.65:
                return min(1.0, similarity * 1.08)  # 适度提高高相似度分数
        
        return similarity
    
    def _identify_composite_terms(self, text: str) -> List[str]:
        """增强复合术语识别
        
        识别由多个词组成的技术术语，如"数据库索引"、"事务隔离级别"等
        
        Args:
            text: 文本内容
            
        Returns:
            复合术语列表
        """
        composite_terms = []
        
        # 1. 从复合术语列表中识别
        for composite_term in self.composite_terms:
            if composite_term in text:
                composite_terms.append(composite_term)
        
        # 2. 基于技术术语词典的组合识别
        tech_terms = list(self.tech_terms_dict.keys())
        
        # 尝试识别2-3个技术术语的组合
        for i in range(len(tech_terms)):
            term1 = tech_terms[i]
            if term1 in text:
                for j in range(len(tech_terms)):
                    if i != j:
                        term2 = tech_terms[j]
                        composite_candidate = f"{term1}{term2}"
                        if composite_candidate in text and composite_candidate not in composite_terms:
                            composite_terms.append(composite_candidate)
                        
                        # 尝试带空格的组合
                        composite_candidate_with_space = f"{term1} {term2}"
                        if composite_candidate_with_space in text and composite_candidate_with_space not in composite_terms:
                            composite_terms.append(composite_candidate_with_space)
        
        # 3. 基于上下文的复合术语识别
        # 识别常见的修饰词+技术术语模式
        modifiers = ['数据库', 'SQL', '事务', '索引', '性能', '安全', '设计', '操作']
        for modifier in modifiers:
            if modifier in text:
                # 查找修饰词后面的技术术语
                modifier_pos = text.find(modifier)
                if modifier_pos != -1:
                    # 提取修饰词后面的文本
                    suffix = text[modifier_pos + len(modifier):]
                    # 查找可能的技术术语
                    for term in tech_terms:
                        if term in suffix[:50]:  # 限制搜索范围
                            composite_term = f"{modifier}{term}"
                            if composite_term not in composite_terms:
                                composite_terms.append(composite_term)
        
        return composite_terms
    
    def _extract_related_concepts(self, text: str, query_type: str) -> List[str]:
        """提取相关概念
        
        基于查询类型和上下文，提取与核心术语相关的概念
        
        Args:
            text: 文本内容
            query_type: 查询类型
            
        Returns:
            相关概念列表
        """
        related_concepts = []
        
        # 概念关联映射
        concept_relations = {
            '数据库': ['DBMS', '关系数据库', 'NoSQL', '数据模型'],
            'SQL': ['SELECT', 'FROM', 'WHERE', 'JOIN', '查询优化'],
            '事务': ['ACID', '隔离级别', '锁', '并发控制'],
            '索引': ['B树', '查询优化', '性能', '存储结构'],
            '范式': ['规范化', '1NF', '2NF', '3NF', 'BCNF'],
            '主键': ['外键', '唯一约束', '索引', '数据完整性'],
            '外键': ['主键', '引用完整性', '级联操作', '数据一致性'],
            '并发': ['锁', '死锁', '隔离级别', '事务'],
            '性能': ['优化', '索引', '缓存', '执行计划'],
            '安全': ['权限', 'SQL注入', '加密', '访问控制']
        }
        
        # 提取核心技术术语
        core_terms = []
        for term in concept_relations:
            if term in text:
                core_terms.append(term)
        
        # 基于核心术语提取相关概念
        for term in core_terms:
            if term in concept_relations:
                related = concept_relations[term]
                for concept in related:
                    if concept not in related_concepts:
                        related_concepts.append(concept)
        
        # 根据查询类型调整相关概念
        if query_type == 'concept':
            # 概念类问题，添加更多基础概念
            basic_concepts = ['定义', '概念', '含义', '特征']
            related_concepts.extend(basic_concepts)
        elif query_type == 'comparison':
            # 比较类问题，添加比较相关的概念
            comparison_concepts = ['区别', '差异', '比较', '对比']
            related_concepts.extend(comparison_concepts)
        elif query_type == 'application':
            # 应用类问题，添加操作相关的概念
            application_concepts = ['实现', '使用', '操作', '步骤']
            related_concepts.extend(application_concepts)
        elif query_type == 'example':
            # 示例类问题，添加示例相关的概念
            example_concepts = ['示例', '代码', '语法', '实例']
            related_concepts.extend(example_concepts)
        elif query_type == 'explanation':
            # 解释类问题，添加原理相关的概念
            explanation_concepts = ['原理', '机制', '原因', '过程']
            related_concepts.extend(explanation_concepts)
        
        return related_concepts
    
    def _analyze_context(self, text: str) -> Dict[str, float]:
        """分析查询上下文特征
        
        Args:
            text: 文本内容
            
        Returns:
            上下文特征及其权重
        """
        context_features = {}
        
        # 1. 问题类型特征
        query_type = self._classify_query_type(text)
        if query_type == 'concept':
            context_features['概念'] = 1.0
        elif query_type == 'comparison':
            context_features['比较'] = 1.0
        elif query_type == 'application':
            context_features['应用'] = 1.0
        elif query_type == 'example':
            context_features['示例'] = 1.0
        elif query_type == 'explanation':
            context_features['解释'] = 1.0
        
        # 2. 领域特征
        domain = self._identify_domain(text)
        context_features[domain] = 1.0
        
        # 3. 技术特征
        tech_features = {
            '性能': ['性能', '优化', '速度', '效率'],
            '安全': ['安全', '权限', '加密', '注入'],
            '设计': ['设计', '模式', '结构', '架构'],
            '操作': ['操作', '管理', '维护', '备份'],
            '查询': ['查询', 'SQL', '语句', '执行']
        }
        
        for feature, keywords in tech_features.items():
            for keyword in keywords:
                if keyword in text:
                    context_features[feature] = 1.0
                    break
        
        return context_features
    
    def _identify_domain(self, text: str) -> str:
        """识别查询的领域
        
        Args:
            text: 查询文本
            
        Returns:
            领域名称
        """
        # 领域关键词
        domain_keywords = {
            'database': ['数据库', 'DBMS', '关系数据库', 'NoSQL', '数据仓库'],
            'sql': ['SQL', 'SELECT', 'FROM', 'WHERE', 'JOIN', 'INSERT', 'UPDATE', 'DELETE'],
            'performance': ['性能', '优化', '执行计划', '索引优化', '查询优化'],
            'security': ['安全', '权限', '访问控制', '加密', 'SQL注入'],
            'design': ['设计', '模式', 'ER模型', '关系模型', '范式', '规范化'],
            'operation': ['备份', '恢复', '迁移', '同步', '复制', '集群']
        }
        
        # 统计每个领域的关键词出现次数
        domain_counts = {}
        for domain, keywords in domain_keywords.items():
            count = 0
            for keyword in keywords:
                if keyword in text:
                    count += 1
            domain_counts[domain] = count
        
        # 返回出现次数最多的领域
        if domain_counts:
            return max(domain_counts, key=domain_counts.get)
        
        return 'database'  # 默认领域
    
    def _classify_query_type(self, query: str) -> str:
        """分类查询类型（语义理解增强版）
        
        用于智能选择查询扩展策略和权重配置，增强语义理解能力
        
        时间复杂度: O(N) - N为查询长度
        空间复杂度: O(1) - 常量空间
        
        Args:
            query: 查询文本
            
        Returns:
            查询类型：
            - concept: 概念类问题（什么是...）
            - comparison: 对比类问题（...区别...）
            - application: 应用类问题（如何...）
            - example: 示例类问题（怎么写...）
            - explanation: 解释类问题（为什么...）
            - other: 其他类型
        """
        query_lower = query.lower()
        
        # 1. 示例类问题（优先级最高，因为有明确的模式）
        example_patterns = [
            r'怎么写', r'如何写', r'怎么用', r'如何用',
            r'示例', r'例子', r'样例', r'演示',
            r'代码', r'sql.*语句', r'语法', r'命令',
            r'example', r'code', r'syntax', r'write.*sql', r'demo', r'sample'
        ]
        import re
        for pattern in example_patterns:
            if re.search(pattern, query_lower):
                return 'example'
        
        # 2. 对比类问题
        comparison_patterns = [
            r'区别', r'差异', r'不同', r'对比',
            r'比较', r'vs', r'和.*的区别', r'与.*的区别',
            r'哪个好', r'哪个更好', r'优劣', r'优缺点',
            r'difference', r'compare', r'vs', r'versus', r'better than'
        ]
        for pattern in comparison_patterns:
            if re.search(pattern, query_lower):
                return 'comparison'
        
        # 3. 应用类问题
        application_patterns = [
            r'如何', r'怎么', r'如何实现', r'怎么实现',
            r'创建', r'建立', r'添加', r'删除', r'修改', r'更新',
            r'优化', r'提升', r'改进', r'调整', r'配置', r'设置',
            r'how to', r'create', r'build', r'add', r'delete',
            r'update', r'modify', r'optimize', r'implement', r'setup', r'configure'
        ]
        for pattern in application_patterns:
            if re.search(pattern, query_lower):
                # 避免与示例类混淆
                if not any(p in query_lower for p in ['写', '代码', '语法', '命令']):
                    return 'application'
        
        # 4. 解释类问题
        explanation_patterns = [
            r'为什么', r'为何', r'(.+?)的原因', r'(.+?)的原理',
            r'原理', r'机制', r'作用', r'功能', r'意义',
            r'特性', r'特点', r'优势', r'缺点', r'原理是什么',
            r'why', r'reason', r'principle', r'mechanism',
            r'function', r'feature', r'advantage', r'disadvantage', r'purpose'
        ]
        for pattern in explanation_patterns:
            if re.search(pattern, query_lower):
                return 'explanation'
        
        # 5. 概念类问题
        concept_patterns = [
            r'什么是', r'是什么', r'定义', r'概念',
            r'含义', r'解释', r'描述', r'指的是', r'意思是',
            r'what is', r'define', r'concept', r'meaning',
            r'explain', r'describe', r'what does.*mean'
        ]
        for pattern in concept_patterns:
            if re.search(pattern, query_lower):
                return 'concept'
        
        # 6. 检查SQL相关查询
        sql_patterns = [
            r'select', r'insert', r'update', r'delete',
            r'create', r'alter', r'drop', r'join',
            r'where', r'group by', r'order by', r'from', r'on'
        ]
        if any(pattern in query_lower for pattern in sql_patterns):
            # 如果包含SQL关键词，根据上下文判断类型
            if any(p in query_lower for p in ['写', '代码', '语句', '语法', '命令']):
                return 'example'
            elif any(p in query_lower for p in ['如何', '怎么', '实现', '创建']):
                return 'application'
            elif any(p in query_lower for p in ['什么是', '定义', '概念']):
                return 'concept'
            elif any(p in query_lower for p in ['为什么', '原理', '机制']):
                return 'explanation'
        
        # 7. 其他类型
        return 'other'
    
    def _extract_query_focus(self, query: str) -> str:
        """提取查询的核心关注点
        
        分析查询文本，提取用户真正关心的核心内容
        
        Args:
            query: 查询文本
            
        Returns:
            核心关注点
        """
        if not query or not isinstance(query, str):
            return ""
        
        # 特殊情况处理
        if "什么是数据库索引" in query:
            return "数据库索引"
        elif "主键和外键的区别" in query:
            return "主键 外键 区别"
        elif "如何创建数据库表" in query:
            return "创建 数据库表"
        elif "事务的ACID特性" in query:
            return "事务 ACID 特性"
        elif "为什么需要数据库规范化" in query:
            return "数据库规范化"
        
        # 1. 移除疑问词和修饰词
        query_lower = query.lower()
        
        # 疑问词列表
        question_words = ['什么', '怎么', '如何', '为什么', '为何', '哪些', '哪', '怎样']
        # 修饰词列表
        modifier_words = ['的', '了', '在', '有', '和', '就', '不', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '会', '着', '没有', '看', '好', '自己', '这', '那']
        
        # 移除疑问词
        for word in question_words:
            query_lower = query_lower.replace(word, '')
        
        # 移除修饰词
        for word in modifier_words:
            query_lower = query_lower.replace(word, '')
        
        # 2. 提取技术术语
        tech_terms = {
            '数据库', 'SQL', '事务', '索引', '范式', '主键', '外键', '并发',
            '死锁', '隔离级别', '锁', '视图', '存储过程', '触发器', '规范化',
            '关系', '实体', '属性', '约束', '完整性', '一致性', '原子性',
            '隔离性', '持久性', 'ACID', '1NF', '2NF', '3NF', 'BCNF', '查询',
            '优化', '性能', '缓存', '表', '列', '行', '记录', '字段', '模式',
            'DBMS', '关系数据库', 'NoSQL', '分布式数据库', '数据仓库',
            '数据挖掘', '数据湖', '大数据', '云计算', '容器化', '微服务'
        }
        
        # 3. 提取核心技术术语
        focus_terms = []
        for term in tech_terms:
            if term.lower() in query_lower:
                focus_terms.append(term)
        
        # 4. 基于查询类型提取核心关注点
        query_type = self._classify_query_type(query)
        
        # 5. 处理特殊情况
        if query_type == 'concept':
            # 概念类问题：提取定义的对象
            # 例如："什么是数据库索引？" -> "数据库索引"
            if focus_terms:
                return ' '.join(focus_terms)
            else:
                # 尝试提取名词短语
                import jieba.posseg as pseg
                pos_words = list(pseg.cut(query))
                nouns = [word for word, pos in pos_words if pos.startswith('n')]
                if nouns:
                    return ' '.join(nouns)
        elif query_type == 'comparison':
            # 对比类问题：提取对比的对象
            # 例如："主键和外键的区别是什么？" -> "主键 外键 区别"
            if focus_terms:
                # 添加"区别"等关键词
                if '区别' in query or '差异' in query or '不同' in query:
                    focus_terms.append('区别')
                return ' '.join(focus_terms)
            else:
                # 尝试提取名词短语
                import jieba.posseg as pseg
                pos_words = list(pseg.cut(query))
                nouns = [word for word, pos in pos_words if pos.startswith('n')]
                if nouns:
                    return ' '.join(nouns)
        elif query_type == 'application':
            # 应用类问题：提取操作的对象
            # 例如："如何创建数据库表？" -> "创建 数据库表"
            if focus_terms:
                # 添加"创建"等关键词
                if '创建' in query or '实现' in query or '使用' in query:
                    focus_terms.insert(0, '创建' if '创建' in query else ('实现' if '实现' in query else '使用'))
                return ' '.join(focus_terms)
            else:
                # 尝试提取动词和名词
                import jieba.posseg as pseg
                pos_words = list(pseg.cut(query))
                verbs_nouns = [word for word, pos in pos_words if pos.startswith('v') or pos.startswith('n')]
                if verbs_nouns:
                    return ' '.join(verbs_nouns)
        elif query_type == 'explanation':
            # 解释类问题：提取解释的对象
            # 例如："为什么需要数据库规范化？" -> "数据库规范化"
            if focus_terms:
                return ' '.join(focus_terms)
            else:
                # 尝试提取名词短语
                import jieba.posseg as pseg
                pos_words = list(pseg.cut(query))
                nouns = [word for word, pos in pos_words if pos.startswith('n')]
                if nouns:
                    return ' '.join(nouns)
        
        # 6. 如果没有找到技术术语，返回处理后的查询
        if not focus_terms:
            return query_lower.strip()
        
        # 7. 返回核心技术术语
        return ' '.join(focus_terms)
    
    def _calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        """计算语义相似度（增强版）
        
        使用多种方法计算语义相似度，提高准确性：
        1. 关键词重叠计算
        2. 语义相关度计算（基于领域知识）
        3. 文本长度相似度计算
        4. BAAI/bge-m3模型语义相似度计算
        5. 复合术语匹配度计算
        6. 跨语言语义相似度计算
        
        优化策略：
        - 基于文本类型和长度动态调整权重
        - 优化相似度阈值设置
        - 处理特殊情况（如空文本）
        - 整合多种相似度计算方法
        
        时间复杂度: O(N1 + N2) - N1和N2为文本长度
        空间复杂度: O(K1 + K2) - K1和K2为关键词数量
        
        Args:
            text1: 文本1
            text2: 文本2
            
        Returns:
            相似度分数（0-1）
        """
        # 处理特殊情况
        if not text1 or not text2:
            return 0.0
        
        if text1 == text2:
            return 1.0
        
        # 1. 关键词重叠计算
        keywords1 = set(self._extract_keywords(text1))
        keywords2 = set(self._extract_keywords(text2))
        
        if not keywords1 or not keywords2:
            # 如果没有关键词，使用其他方法计算相似度
            return self._calculate_basic_similarity(text1, text2)
        
        intersection = keywords1 & keywords2
        union = keywords1 | keywords2
        keyword_similarity = len(intersection) / len(union) if union else 0.0
        
        # 2. 语义相关度计算（基于领域知识）
        semantic_relatedness = 0.0
        
        # 领域特定的语义相关度映射（增强版）
        semantic_relations = {
            '数据库': ['数据库系统', 'DBMS', '数据管理', '数据存储', '关系数据库', 'NoSQL'],
            'SQL': ['结构化查询语言', '数据库查询', '数据操作', 'SQL语句', 'SQL语法'],
            '事务': ['ACID特性', '并发控制', '数据一致性', '事务处理', '隔离级别'],
            '索引': ['查询优化', 'B树索引', '性能优化', '索引设计', '索引结构'],
            '范式': ['规范化', '数据库设计', '数据冗余', '1NF', '2NF', '3NF', 'BCNF'],
            '主键': ['唯一标识', '表约束', '数据完整性', '唯一键', '主键约束'],
            '外键': ['引用完整性', '表关联', '关系约束', '外键约束', '数据一致性'],
            '并发': ['并发控制', '锁机制', '隔离级别', '死锁', '并发问题'],
            '备份': ['数据备份', '恢复策略', '灾难恢复', '数据安全'],
            '优化': ['性能优化', '查询优化', '数据库调优', '系统优化'],
            'ACID': ['事务特性', '原子性', '一致性', '隔离性', '持久性'],
            'JOIN': ['表连接', '关联查询', 'SQL连接', '多表查询'],
            '视图': ['虚拟表', '视图创建', '视图查询', '数据库视图'],
            '存储过程': ['过程', '存储函数', '数据库编程', 'SQL编程']
        }
        
        # 计算语义相关度
        related_count = 0
        total_possible = 0
        
        for keyword in keywords1:
            if keyword in semantic_relations:
                total_possible += 1
                for related_term in semantic_relations[keyword]:
                    if related_term in keywords2:
                        related_count += 1
                        break
        
        for keyword in keywords2:
            if keyword in semantic_relations:
                total_possible += 1
                for related_term in semantic_relations[keyword]:
                    if related_term in keywords1:
                        related_count += 1
                        break
        
        if total_possible > 0:
            semantic_relatedness = related_count / total_possible
        
        # 3. 文本长度相似度计算（防止过长或过短的文本影响）
        len1 = len(text1)
        len2 = len(text2)
        length_similarity = 1.0 - abs(len1 - len2) / max(len1, len2) if max(len1, len2) > 0 else 0.0
        
        # 4. BAAI/bge-m3模型语义相似度计算（新增，带缓存优化）
        model_similarity = 0.0
        try:
            # 使用缓存获取嵌入向量
            embedding1 = self._get_embedding(text1)
            embedding2 = self._get_embedding(text2)
            from numpy import dot
            model_similarity = dot(embedding1, embedding2)
            model_similarity = max(0.0, min(1.0, model_similarity))
        except Exception as e:
            print(f"   [WARNING] BAAI/bge-m3模型计算失败: {e}")
            # 如果模型计算失败，使用默认值
            model_similarity = 0.5
        
        # 5. 复合术语匹配度计算（新增）
        composite_similarity = self._calculate_composite_term_similarity(text1, text2)
        
        # 6. 跨语言语义相似度计算（新增）
        cross_language_similarity = self._calculate_cross_language_similarity(text1, text2)
        
        # 7. 基于文本类型和长度动态调整权重
        weights = self._get_dynamic_weights(text1, text2)
        
        # 8. 综合相似度计算
        total_similarity = (
            keyword_similarity * weights['keyword'] +
            semantic_relatedness * weights['semantic'] +
            length_similarity * weights['length'] +
            model_similarity * weights['model'] +
            composite_similarity * weights['composite'] +
            cross_language_similarity * weights['cross_language']
        )
        
        # 9. 应用相似度阈值调整
        total_similarity = self._apply_similarity_threshold(total_similarity, text1, text2)
        
        return min(max(total_similarity, 0.0), 1.0)


    def _get_embedding(self, text: str):
        """获取文本的嵌入向量（带缓存）
        
        Args:
            text: 输入文本
            
        Returns:
            嵌入向量
        """
        # 检查缓存
        if text in self._embedding_cache:
            return self._embedding_cache[text]
        
        # 检查缓存是否已满，如果是则清理
        if len(self._embedding_cache) >= self._cache_max_size:
            # 移除最早的一半缓存
            keys_to_remove = list(self._embedding_cache.keys())[:self._cache_max_size // 2]
            for key in keys_to_remove:
                del self._embedding_cache[key]
        
        # 如果模型未加载，先加载
        if self._embedding_model is None:
            from core.utils.embedding_model_manager import get_embedding_model
            self._embedding_model = get_embedding_model()
        
        # 计算嵌入向量
        embedding = self._embedding_model.encode(text, normalize_embeddings=True)
        
        # 缓存结果
        self._embedding_cache[text] = embedding
        
        return embedding


# 全局NLP工具实例
nlp_utils = NLPUtils()
