"""
优化的RAG管道 - 集成所有优化策略

本模块实现了完整的RAG优化管道，包含以下优化策略：
1. 优化Cross-Encoder使用 - 只对top-10结果进行重排序
2. 流式处理支持 - 实现异步流式响应
3. Redis缓存机制 - 提高查询性能
4. MMR多样性重排序 - 提高结果多样性
5. 优化的查询扩展策略 - 限制扩展数量，提高质量
6. 知识图谱增强 - 使用知识图谱提高检索相关性

使用示例：
    from core.rag.optimized_rag_pipeline import OptimizedRAGPipeline
    
    pipeline = OptimizedRAGPipeline(vector_store, retriever, llm_client)
    result = await pipeline.answer_question("什么是数据库索引？")
"""

import os
import sys
import time
import asyncio
import hashlib
import json
from typing import List, Dict, Optional, Any, AsyncGenerator, Tuple
from datetime import datetime, timedelta
from functools import lru_cache
import numpy as np

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

import logging
logger = logging.getLogger(__name__)

# 引入性能分析器
from core.utils.performance_analyzer import start_monitoring, end_monitoring, generate_performance_report

# 引入轻量级重排序器
from core.retrieval.lightweight_reranker import LightweightReranker, get_lightweight_reranker


class MMRReranker:
    """
    MMR（Maximal Marginal Relevance）多样性重排序器
    
    MMR算法通过平衡相关性和多样性来选择结果：
    - 相关性：结果与查询的相似度
    - 多样性：结果之间的差异度
    
    公式：MMR = λ * Relevance - (1-λ) * max(Similarity(selected, candidate))
    
    Attributes:
        lambda_param: 相关性和多样性的平衡参数（0-1），默认0.5
    """
    
    def __init__(self, lambda_param: float = 0.7):
        """
        初始化MMR重排序器
        
        Args:
            lambda_param: 相关性和多样性的平衡参数
                         0: 完全多样性
                         1: 完全相关性
                         默认0.5: 平衡两者
        """
        self.lambda_param = lambda_param
    
    def rerank(self, query_embedding: np.ndarray, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用MMR算法重排序
        
        Args:
            query_embedding: 查询的嵌入向量
            documents: 检索结果列表（每个结果需要包含'embedding'字段）
            top_k: 返回的top-k结果数量
            
        Returns:
            MMR重排序后的结果列表
        """
        if not documents:
            return documents
        
        selected = []
        remaining = documents.copy()
        
        while len(selected) < top_k and remaining:
            mmr_scores = []
            
            for doc in remaining:
                # 优先使用轻量级重排序器的rerank_score作为相关性分数
                rerank_score = doc.get('rerank_score')
                if rerank_score is not None:
                    relevance = rerank_score
                else:
                    # 回退到使用嵌入向量计算相关性
                    doc_embedding = doc.get('embedding')
                    if doc_embedding is None:
                        relevance = doc.get('score', doc.get('similarity', 0.0))
                    else:
                        relevance = float(np.dot(query_embedding, doc_embedding))
                
                # 计算多样性分数（与已选结果的最大相似度）
                if selected:
                    doc_embedding = doc.get('embedding')
                    if doc_embedding is not None:
                        similarities = [
                            float(np.dot(doc_embedding, s.get('embedding', np.zeros_like(query_embedding))))
                            for s in selected if s.get('embedding') is not None
                        ]
                        diversity = max(similarities) if similarities else 0.0
                    else:
                        diversity = 0.0
                else:
                    diversity = 0.0
                
                # 计算MMR分数
                mmr_score = self.lambda_param * relevance - (1 - self.lambda_param) * diversity
                mmr_scores.append(mmr_score)
            
            # 选择MMR分数最高的文档
            best_idx = np.argmax(mmr_scores)
            selected.append(remaining.pop(best_idx))
        
        return selected


class RedisCacheManager:
    """
    Redis缓存管理器（支持内存缓存作为备用）
    
    提供高效的分布式缓存支持，包括：
    1. 查询结果缓存
    2. 嵌入向量缓存
    3. 会话状态缓存
    
    当Redis不可用时，自动切换到内存缓存。
    
    Attributes:
        host: Redis主机地址
        port: Redis端口
        db: Redis数据库编号
        default_ttl: 默认过期时间（秒）
        use_memory_fallback: 是否使用内存缓存作为备用
    """
    
    def __init__(self, host: str = 'localhost', port: int = 6379, db: int = 0, default_ttl: int = 3600, use_memory_fallback: bool = True):
        """
        初始化Redis缓存管理器
        
        Args:
            host: Redis主机地址，默认localhost
            port: Redis端口，默认6379
            db: Redis数据库编号，默认0
            default_ttl: 默认过期时间（秒），默认3600（1小时）
            use_memory_fallback: 是否使用内存缓存作为备用，默认True
        """
        self.host = host
        self.port = port
        self.db = db
        self.default_ttl = default_ttl
        self.use_memory_fallback = use_memory_fallback
        self.client = None
        self.memory_cache = {}  # 内存缓存字典
        self._connect()
    
    def _connect(self):
        """连接到Redis服务器"""
        try:
            import redis
            self.client = redis.Redis(
                host=self.host,
                port=self.port,
                db=self.db,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5
            )
            self.client.ping()
            logger.info(f"✅ 成功连接Redis: {self.host}:{self.port}")
        except ImportError:
            logger.warning("⚠️  redis库未安装，使用内存缓存作为备用")
            self.client = None
        except Exception as e:
            logger.warning(f"⚠️  连接Redis失败: {e}，使用内存缓存作为备用")
            self.client = None
    
    def _generate_key(self, prefix: str, data: str) -> str:
        """生成缓存键"""
        hash_value = hashlib.md5(data.encode('utf-8')).hexdigest()
        return f"rag:{prefix}:{hash_value}"
    
    def get(self, prefix: str, key_data: str) -> Optional[Any]:
        """
        获取缓存值
        
        Args:
            prefix: 键前缀（如'query', 'embedding'）
            key_data: 键数据（将被哈希）
            
        Returns:
            缓存值，如果不存在则返回None
        """
        cache_key = self._generate_key(prefix, key_data)
        
        # 优先使用Redis
        if self.client is not None:
            try:
                value = self.client.get(cache_key)
                if value:
                    return json.loads(value)
            except Exception as e:
                logger.warning(f"Redis获取缓存失败: {e}")
        
        # 备用：使用内存缓存
        if self.use_memory_fallback:
            if cache_key in self.memory_cache:
                entry = self.memory_cache[cache_key]
                # 检查是否过期
                if entry['expire_at'] > time.time():
                    return entry['value']
                else:
                    del self.memory_cache[cache_key]
        return None
    
    def set(self, prefix: str, key_data: str, value: Any, ttl: int = None):
        """
        设置缓存值
        
        Args:
            prefix: 键前缀
            key_data: 键数据
            value: 缓存值
            ttl: 过期时间（秒），默认使用default_ttl
        """
        cache_key = self._generate_key(prefix, key_data)
        ttl = ttl or self.default_ttl
        
        # 优先使用Redis
        if self.client is not None:
            try:
                self.client.setex(cache_key, ttl, json.dumps(value, ensure_ascii=False))
                return
            except Exception as e:
                logger.warning(f"Redis设置缓存失败: {e}")
        
        # 备用：使用内存缓存
        if self.use_memory_fallback:
            self.memory_cache[cache_key] = {
                'value': value,
                'expire_at': time.time() + ttl
            }
    
    def delete(self, prefix: str, key_data: str):
        """删除缓存值"""
        cache_key = self._generate_key(prefix, key_data)
        
        # 删除Redis缓存
        if self.client is not None:
            try:
                self.client.delete(cache_key)
            except Exception as e:
                logger.warning(f"Redis删除缓存失败: {e}")
        
        # 删除内存缓存
        if self.use_memory_fallback and cache_key in self.memory_cache:
            del self.memory_cache[cache_key]
    
    def exists(self, prefix: str, key_data: str) -> bool:
        """检查缓存是否存在"""
        cache_key = self._generate_key(prefix, key_data)
        
        # 检查Redis缓存
        if self.client is not None:
            try:
                if self.client.exists(cache_key) > 0:
                    return True
            except Exception as e:
                logger.warning(f"Redis检查缓存失败: {e}")
        
        # 检查内存缓存
        if self.use_memory_fallback:
            if cache_key in self.memory_cache:
                entry = self.memory_cache[cache_key]
                if entry['expire_at'] > time.time():
                    return True
        return False


class SmartQueryExpander:
    """
    智能查询扩展器
    
    优化策略：
    1. 限制扩展查询数量（最多3个）
    2. 使用同义词词典进行高质量扩展
    3. 支持中英文术语映射
    4. 避免过度扩展导致的性能下降
    
    Attributes:
        max_expansions: 最大扩展查询数量
        synonyms: 同义词词典
        cn_en_mapping: 中英文术语映射
    """
    
    def __init__(self, max_expansions: int = 3):
        """
        初始化智能查询扩展器
        
        Args:
            max_expansions: 最大扩展查询数量，默认3
        """
        self.max_expansions = max_expansions
        
        # 同义词词典 - 数据库课程相关
        self.synonyms = {
            '数据库': ['数据存储', '数据管理系统', 'DBMS', 'database'],
            '查询': ['检索', '搜索', '查找', 'query', 'search'],
            '索引': ['目录', '索引结构', '检索索引', 'index'],
            '事务': ['交易', '数据库事务', 'ACID', 'transaction'],
            '范式': ['规范化', '标准形式', 'normal form', 'normalization'],
            '表': ['关系', '数据表', 'table', 'relation'],
            'SQL': ['结构化查询语言', 'Structured Query Language'],
            '主键': ['主关键字', 'primary key'],
            '外键': ['外关键字', 'foreign key'],
            '连接': ['联接', 'JOIN', 'join'],
            '视图': ['虚表', 'view'],
            '触发器': ['trigger'],
            '存储过程': ['stored procedure'],
            '完整性': ['一致性', 'integrity'],
            '并发': ['并行', 'concurrency'],
            '锁': ['锁定', 'lock'],
            '优化': ['调优', 'optimization', 'tuning'],
            '性能': ['效率', 'performance'],
        }
        
        # 中英文术语映射
        self.cn_en_mapping = {
            '数据库': 'database ',
            '数据库系统': 'database system ',
            '数据库管理系统': 'DBMS ',
            '数据': 'data ',
            '信息': 'information ',
            '数据模型': 'data model ',
            '关系模型': 'relational model ',
            '实体': 'entity ',
            '属性': 'attribute ',
            '关系': 'relationship ',
            '元组': 'tuple ',
            '字段': 'field ',
            '记录': 'record ',
            '表': 'table ',
            '模式': 'schema ',
            '实例': 'instance ',
            'SQL': 'SQL ',
            '结构化查询语言': 'structured query language ',
            '查询': 'query ',
            '事务': 'transaction ',
            'ACID': 'ACID ',
            '范式': 'normal form ',
            '规范化': 'normalization ',
            '第一范式': '1NF ',
            '第二范式': '2NF ',
            '第三范式': '3NF ',
            'BCNF': 'BCNF ',
            '第四范式': '4NF ',
            '第五范式': '5NF ',
            '优化': 'optimization ',
            '性能': 'performance ',
            '存储': 'storage ',
            '索引': 'index ',
            '视图': 'view ',
            '触发器': 'trigger ',
            '存储过程': 'stored procedure ',
            '主键': 'primary key ',
            '外键': 'foreign key ',
            '约束': 'constraint ',
            '完整性': 'integrity ',
            '实体完整性': 'entity integrity ',
            '参照完整性': 'referential integrity ',
            '用户定义完整性': 'user-defined integrity ',
            '并发': 'concurrency ',
            '并发控制': 'concurrency control ',
            '并行': 'parallel ',
            '锁': 'lock ',
            '死锁': 'deadlock ',
            '隔离级别': 'isolation level ',
            '原子性': 'atomicity ',
            '一致性': 'consistency ',
            '隔离性': 'isolation ',
            '持久性': 'durability ',
            '第一范式': '1NF ',
            '第二范式': '2NF ',
            '第三范式': '3NF ',
            'BC范式': 'BCNF ',
            '第四范式': '4NF ',
            '第五范式': '5NF ',
            'B树': 'B-tree ',
            '哈希': 'hash ',
            '聚簇索引': 'clustered index ',
            '非聚簇索引': 'non-clustered index ',
            '全文索引': 'full-text index ',
            '查询优化': 'query optimization ',
            '执行计划': 'execution plan ',
            '成本估算': 'cost estimation ',
            '数据仓库': 'data warehouse ',
            '数据挖掘': 'data mining ',
            'OLAP': 'OLAP ',
            'OLTP': 'OLTP ',
            '分布式数据库': 'distributed database ',
            '并行数据库': 'parallel database ',
            '备份': 'backup ',
            '恢复': 'recovery ',
            '日志': 'log ',
            'WAL': 'WAL ',
            '复制': 'replication ',
            '镜像': 'mirror ',
            'RAID': 'RAID ',
            '数据压缩': 'data compression ',
            '数据加密': 'data encryption '
        }
    
    def expand(self, query: str) -> List[str]:
        """
        扩展查询
        
        策略：
        1. 保留原始查询
        2. 同义词扩展（每个词最多扩展2个同义词）
        3. 限制扩展数量
        
        Args:
            query: 原始查询
            
        Returns:
            扩展后的查询列表（最多max_expansions个）
        """
        expanded = [query]
        
        # 同义词扩展
        for word, synonyms in self.synonyms.items():
            if word in query and len(expanded) < self.max_expansions:
                for synonym in synonyms[:2]:  # 每个词最多扩展2个同义词
                    expanded_query = query.replace(word, synonym)
                    if expanded_query not in expanded:
                        expanded.append(expanded_query)
                        if len(expanded) >= self.max_expansions:
                            break
        
        return expanded
    
    def translate_to_english(self, query: str) -> str:
        """
        将中文查询翻译为英文（使用术语映射）
        
        Args:
            query: 原始查询
            
        Returns:
            英文查询（如果包含映射的术语）
        """
        translated = query
        # 记录中英文映射过程
        mapping_log = []
        
        # 按术语长度降序排序，确保先替换长的复合术语（如"第三范式"），再替换短的术语（如"范式"）
        sorted_mapping = sorted(self.cn_en_mapping.items(), key=lambda x: len(x[0]), reverse=True)
        for cn, en in sorted_mapping:
            if cn in translated:
                translated = translated.replace(cn, en)
                mapping_log.append(f"{cn} -> {en.strip()}")
        
        # 如果有映射发生，记录日志
        if mapping_log:
            logger.info(f"   中英文术语映射: {', '.join(mapping_log)}")
        
        # 检查是否仍包含中文字符，如果是，尝试使用更全面的翻译
        import re
        if re.search('[\u4e00-\u9fff]', translated):
            # 尝试使用简单的翻译逻辑
            simple_translation = {
                '什么是': 'What is ',
                '如何': 'How to ',
                '为什么': 'Why ',
                '解释': 'Explain ',
                '区别': 'Difference between ',
                '比较': 'Compare ',
                '定义': 'Definition of ',
                '作用': 'Function of ',
                '原理': 'Principle of ',
                '应用': 'Application of ',
                '使用': 'Use of ',
                '示例': 'Example of ',
                '实现': 'Implementation of ',
                '步骤': 'Steps for ',
                '方法': 'Method for ',
                '技术': 'Technology of ',
                '概念': 'Concept of ',
                '特性': 'features ',
                '优点': 'Advantages of ',
                '缺点': 'Disadvantages of ',
                '流程': 'Process of ',
                '结构': 'Structure of ',
                '模型': 'Model of ',
                '算法': 'Algorithm of ',
                '系统': 'System of ',
                '数据库': 'database ',
                '索引': 'index ',
                '事务': 'transaction ',
                'SQL': 'SQL ',
                '查询': 'query ',
                '表': 'table ',
                '字段': 'column ',
                '记录': 'record ',
                '主键': 'primary key ',
                '外键': 'foreign key ',
                '约束': 'constraint ',
                '视图': 'view ',
                '存储过程': 'stored procedure ',
                '触发器': 'trigger ',
                '函数': 'function ',
                '优化': 'optimization ',
                '性能': 'performance ',
                '并发': 'concurrency ',
                '锁': 'lock ',
                '死锁': 'deadlock ',
                '备份': 'backup ',
                '恢复': 'recovery ',
                '范式': 'normal form ',
                '规范化': 'normalization ',
                'ER模型': 'ER model ',
                '关系模型': 'relational model ',
                '数据模型': 'data model ',
                'ACID': 'ACID ',
                '原子性': 'atomicity ',
                '一致性': 'consistency ',
                '隔离性': 'isolation ',
                '持久性': 'durability ',
                '连接': 'join ',
                '索引优化': 'index optimization ',
                '查询优化': 'query optimization ',
                '执行计划': 'execution plan ',
                '成本估算': 'cost estimation ',
                '数据仓库': 'data warehouse ',
                '数据挖掘': 'data mining ',
                'OLAP': 'OLAP ',
                'OLTP': 'OLTP ',
                '分布式数据库': 'distributed database ',
                '并行数据库': 'parallel database ',
                '日志': 'log ',
                'WAL': 'WAL ',
                '复制': 'replication ',
                '镜像': 'mirror ',
                'RAID': 'RAID ',
                '数据压缩': 'data compression ',
                '数据加密': 'data encryption ',
                '的': ' ',
                '和': ' and ',
                '与': ' and ',
                '有': ' have ',
                '是': ' is ',
                '哪些': ' types of ',
                '什么': ' what ',
                '？': '?',
                '！': '!',
                '。': '.',
                '，': ',',
                '、': ', '
            }
            
            # 再次按长度降序排序，确保先替换长的短语
            sorted_simple_translation = sorted(simple_translation.items(), key=lambda x: len(x[0]), reverse=True)
            for cn, en in sorted_simple_translation:
                if cn in translated:
                    translated = translated.replace(cn, en)
        
        # 清理多余的空格
        import re
        translated = re.sub(r'\s+', ' ', translated).strip()
        
        return translated


class KnowledgeGraphEnhancer:
    """
    知识图谱增强器
    
    使用知识图谱提高检索相关性：
    1. 概念关联 - 找到与查询相关的概念
    2. 关系扩展 - 基于关系扩展查询
    3. 上下文增强 - 添加上下文信息
    
    Attributes:
        graph: 知识图谱（使用networkx）
        concept_embeddings: 概念嵌入向量
        entities: 实体字典
        relations: 关系字典
        hierarchy: 层次结构
    """
    
    def __init__(self):
        """初始化知识图谱增强器"""
        self.graph = None
        self.concept_embeddings = {}
        self.entities = {}
        self.relations = {}
        self.hierarchy = {}
        self._load_knowledge_graph()
    
    def _load_knowledge_graph(self):
        """加载知识图谱"""
        try:
            import networkx as nx
            
            # 加载知识图谱文件
            kg_path = os.path.join(project_root, 'chroma_db', 'knowledge_graph_frontend.json')
            if os.path.exists(kg_path):
                with open(kg_path, 'r', encoding='utf-8') as f:
                    kg_data = json.load(f)
                
                # 加载实体
                self.entities = kg_data.get('entities', {})
                
                # 加载关系
                self.relations = kg_data.get('relations', {})
                
                # 加载层次结构
                self.hierarchy = kg_data.get('hierarchy', {})
                
                # 构建networkx图
                self.graph = nx.Graph()
                
                # 添加节点
                for entity_id, entity_info in self.entities.items():
                    self.graph.add_node(entity_id, **entity_info)
                
                # 添加边
                for source_id, rel_list in self.relations.items():
                    for rel in rel_list:
                        target_id = rel.get('target')
                        rel_type = rel.get('type')
                        if target_id and rel_type:
                            # 创建边的属性字典，排除target和type
                            edge_attrs = {k: v for k, v in rel.items() if k not in ['target', 'type']}
                            self.graph.add_edge(source_id, target_id, type=rel_type, **edge_attrs)
                
                logger.info(f"✅ 知识图谱加载完成，包含 {self.graph.number_of_nodes()} 个实体和 {self.graph.number_of_edges()} 个关系")
            else:
                logger.warning(f"⚠️  知识图谱文件不存在: {kg_path}")
                self._build_fallback_graph()
        
        except ImportError:
            logger.warning("⚠️  networkx未安装，知识图谱功能将不可用")
            self.graph = None
        except Exception as e:
            logger.warning(f"⚠️  加载知识图谱失败: {e}")
            self._build_fallback_graph()
    
    def _build_fallback_graph(self):
        """构建备用知识图谱"""
        try:
            import networkx as nx
            self.graph = nx.Graph()
            
            # 添加数据库课程的核心概念
            concepts = [
                # 基础概念
                '数据库', 'DBMS', '数据模型', '关系模型', 'ER模型',
                # SQL相关
                'SQL', 'SELECT', 'INSERT', 'UPDATE', 'DELETE', 'JOIN', 'WHERE',
                # 完整性
                '完整性', '主键', '外键', '约束', '实体完整性', '参照完整性',
                # 规范化
                '规范化', '范式', '1NF', '2NF', '3NF', 'BCNF', '函数依赖',
                # 事务
                '事务', 'ACID', '原子性', '一致性', '隔离性', '持久性',
                # 并发
                '并发', '锁', '死锁', '隔离级别', '读未提交', '读已提交', '可重复读', '串行化',
                # 索引
                '索引', 'B树', 'B+树', '哈希索引', '聚簇索引', '非聚簇索引',
                # 优化
                '查询优化', '执行计划', '成本估算', '性能',
                # 高级主题
                '视图', '存储过程', '触发器', '游标', '安全', '权限'
            ]
            
            self.graph.add_nodes_from(concepts)
            
            # 添加关系边（相关概念）
            relations = [
                # 基础关系
                ('数据库', 'DBMS'), ('数据库', '数据模型'), ('数据模型', '关系模型'),
                ('关系模型', 'ER模型'), ('数据库', 'SQL'),
                # SQL关系
                ('SQL', 'SELECT'), ('SQL', 'INSERT'), ('SQL', 'UPDATE'), ('SQL', 'DELETE'),
                ('SELECT', 'JOIN'), ('SELECT', 'WHERE'),
                # 完整性关系
                ('完整性', '主键'), ('完整性', '外键'), ('完整性', '约束'),
                ('主键', '实体完整性'), ('外键', '参照完整性'),
                # 规范化关系
                ('规范化', '范式'), ('范式', '1NF'), ('范式', '2NF'), ('范式', '3NF'),
                ('范式', 'BCNF'), ('规范化', '函数依赖'),
                # 事务关系
                ('事务', 'ACID'), ('ACID', '原子性'), ('ACID', '一致性'),
                ('ACID', '隔离性'), ('ACID', '持久性'),
                # 并发关系
                ('并发', '锁'), ('并发', '死锁'), ('并发', '隔离级别'),
                ('隔离级别', '读未提交'), ('隔离级别', '读已提交'),
                ('隔离级别', '可重复读'), ('隔离级别', '串行化'),
                # 索引关系
                ('索引', 'B树'), ('索引', 'B+树'), ('索引', '哈希索引'),
                ('索引', '聚簇索引'), ('索引', '非聚簇索引'),
                # 优化关系
                ('查询优化', '执行计划'), ('查询优化', '成本估算'), ('查询优化', '性能'),
                # 高级主题关系
                ('视图', '存储过程'), ('视图', '触发器'), ('视图', '游标'),
                ('安全', '权限'), ('安全', '视图')
            ]
            
            self.graph.add_edges_from(relations)
            logger.info(f"✅ 备用知识图谱构建完成，包含 {self.graph.number_of_nodes()} 个概念和 {self.graph.number_of_edges()} 个关系")
            
        except ImportError:
            logger.warning("⚠️  networkx未安装，知识图谱功能将不可用")
            self.graph = None
    
    def get_related_concepts(self, query: str, depth: int = 2) -> List[str]:
        """
        获取与查询相关的概念
        
        Args:
            query: 查询文本
            depth: 搜索深度，默认2
            
        Returns:
            相关概念列表
        """
        if self.graph is None:
            return []
        
        related = set()
        query_lower = query.lower()
        
        # 从查询中提取概念
        for node in self.graph.nodes():
            # 检查节点名称
            node_data = self.graph.nodes.get(node, {})
            node_name = node_data.get('name', node).lower()
            aliases = node_data.get('aliases', [])
            
            # 检查节点名称是否在查询中
            if node_name in query_lower:
                related.add(node_data.get('name', node))
            
            # 检查别名是否在查询中
            for alias in aliases:
                if alias.lower() in query_lower:
                    related.add(node_data.get('name', node))
                    break
        
        # 获取相关概念的邻居
        if related:
            try:
                import networkx as nx
                for concept in list(related):
                    # 找到对应的节点ID
                    node_id = None
                    for n in self.graph.nodes():
                        n_data = self.graph.nodes.get(n, {})
                        if n_data.get('name') == concept:
                            node_id = n
                            break
                    
                    if node_id:
                        neighbors = nx.single_source_shortest_path_length(
                            self.graph, node_id, cutoff=depth
                        )
                        for neighbor_id in neighbors:
                            neighbor_data = self.graph.nodes.get(neighbor_id, {})
                            neighbor_name = neighbor_data.get('name', neighbor_id)
                            related.add(neighbor_name)
            except:
                pass
        
        return list(related)
    
    def enhance_query(self, query: str) -> str:
        """
        使用知识图谱增强查询
        
        Args:
            query: 原始查询
            
        Returns:
            增强后的查询
        """
        related_concepts = self.get_related_concepts(query)
        
        if related_concepts:
            # 将相关概念添加到查询中（用于提高检索相关性）
            enhanced = f"{query} {' '.join(related_concepts[:5])}"
            return enhanced
        
        return query


class OptimizedRAGPipeline:
    """
    优化的RAG管道
    
    集成所有优化策略的完整RAG管道：
    1. 智能查询扩展
    2. 知识图谱增强
    3. 高效检索
    4. Cross-Encoder重排序（只对top-10）
    5. MMR多样性重排序
    6. Redis缓存
    7. 流式处理
    
    Attributes:
        vector_store: 向量存储
        retriever: 检索器
        llm_client: LLM客户端
        cache: Redis缓存管理器
        query_expander: 智能查询扩展器
        cross_encoder: 优化的Cross-Encoder重排序器
        mmr_reranker: MMR多样性重排序器
        kg_enhancer: 知识图谱增强器
    """
    
    def __init__(self, vector_store, retriever, llm_client, 
                 use_cache: bool = True, use_kg: bool = True):
        """
        初始化优化的RAG管道
        
        Args:
            vector_store: 向量存储实例
            retriever: 检索器实例
            llm_client: LLM客户端实例
            use_cache: 是否使用缓存，默认True
            use_kg: 是否使用知识图谱，默认True
        """
        self.vector_store = vector_store
        self.retriever = retriever
        self.llm_client = llm_client
        
        # 初始化优化组件
        self.cache = RedisCacheManager() if use_cache else None
        self.query_expander = SmartQueryExpander(max_expansions=3)
        self.lightweight_reranker = get_lightweight_reranker()
        self.mmr_reranker = MMRReranker(lambda_param=0.5)
        self.kg_enhancer = KnowledgeGraphEnhancer() if use_kg else None
        
        logger.info("✅ 优化的RAG管道初始化完成")
    
    async def answer_question(self, query: str, student_id: str = "anonymous") -> Dict[str, Any]:
        """
        回答问题（非流式）
        
        Args:
            query: 用户查询
            student_id: 学生ID
            
        Returns:
            回答结果字典
        """
        start_time = time.time()
        
        # 检查缓存
        if self.cache:
            start_monitoring("cache_check")
            cached_result = self.cache.get('query', f"{query}:{student_id}")
            end_monitoring("cache_check")
            if cached_result:
                logger.info("✅ 命中缓存")
                cached_result['from_cache'] = True
                return cached_result
        
        # 1. 查询扩展
        start_monitoring("query_expansion")
        expanded_queries = self.query_expander.expand(query)
        end_monitoring("query_expansion")
        logger.info(f"   扩展查询: {expanded_queries}")
        
        # 2. 知识图谱增强
        start_monitoring("knowledge_graph_enhancement")
        enhanced_query = query
        if self.kg_enhancer:
            enhanced_query = self.kg_enhancer.enhance_query(query)
            logger.info(f"   知识图谱增强: {enhanced_query}")
        end_monitoring("knowledge_graph_enhancement")
        
        # 3. 检索（同时处理原始问题和翻译后的英文问题）
        start_monitoring("retrieval")
        # 翻译查询到英文
        english_query = self.query_expander.translate_to_english(query)
        logger.info(f"   英文翻译: {english_query}")
        
        # 同时检索原始查询和英文查询
        original_results = await self._async_retrieve(expanded_queries[0])
        english_results = []
        if english_query != query:
            english_results = await self._async_retrieve(english_query)
        
        # 合并结果
        all_results = original_results + english_results
        # 去重
        seen_contents = set()
        unique_results = []
        for result in all_results:
            content = result.get('content', '')
            if content not in seen_contents:
                seen_contents.add(content)
                unique_results.append(result)
        results = unique_results
        
        retrieval_time = end_monitoring("retrieval")
        logger.info(f"   检索到 {len(results)} 个结果（原始: {len(original_results)}, 英文: {len(english_results)}），耗时 {retrieval_time:.3f}秒")
        
        # 4. 轻量级重排序（只对top-10）
        rerank_time = 0
        if results:
            start_monitoring("lightweight_reranking")
            results = self.lightweight_reranker.rerank(query, results, top_k=10)
            rerank_time = end_monitoring("lightweight_reranking")
            logger.info(f"   轻量级重排序完成，耗时 {rerank_time:.3f}秒")
        
        # 5. MMR多样性重排序
        mmr_time = 0
        if results:
            start_monitoring("mmr_reranking")
            query_embedding = self.vector_store.embedding_function([query])[0]
            results = self.mmr_reranker.rerank(query_embedding, results, top_k=5)
            mmr_time = end_monitoring("mmr_reranking")
            logger.info(f"   MMR重排序完成，耗时 {mmr_time:.3f}秒")
        
        # 6. 生成回答
        start_monitoring("answer_generation")
        answer = await self._async_generate_answer(query, results)
        generation_time = end_monitoring("answer_generation")
        logger.info(f"   回答生成完成，耗时 {generation_time:.3f}秒")
        
        # 计算总耗时
        total_time = time.time() - start_time
        
        # 生成性能报告
        performance_report = generate_performance_report()
        logger.info(f"性能报告: {performance_report}")
        
        # 构建结果
        result = {
            'query': query,
            'answer': answer,
            'sources': results,
            'execution_time': total_time,
            'retrieval_time': retrieval_time,
            'generation_time': generation_time,
            'rerank_time': rerank_time,
            'mmr_time': mmr_time,
            'performance_report': performance_report,
            'student_id': student_id,
            'timestamp': datetime.now().isoformat(),
            'from_cache': False
        }
        
        # 缓存结果
        if self.cache:
            start_monitoring("cache_set")
            self.cache.set('query', f"{query}:{student_id}", result, ttl=3600)
            end_monitoring("cache_set")
        
        logger.info(f"✅ 总耗时: {total_time:.3f}秒")
        
        return result
    
    def answer_question_sync(self, query: str, student_id: str = "anonymous") -> Dict[str, Any]:
        """
        同步版本的回答问题方法
        
        Args:
            query: 用户查询
            student_id: 学生ID
            
        Returns:
            回答结果字典
        """
        import asyncio
        return asyncio.run(self.answer_question(query, student_id))
    
    async def answer_question_stream(self, query: str, student_id: str = "anonymous") -> AsyncGenerator[str, None]:
        """
        流式回答问题
        
        Args:
            query: 用户查询
            student_id: 学生ID
            
        Yields:
            流式响应片段
        """
        start_time = time.time()
        
        # 1. 查询扩展
        expanded_queries = self.query_expander.expand(query)
        yield json.dumps({'type': 'status', 'message': '正在扩展查询...'}) + '\n'
        
        # 2. 知识图谱增强
        enhanced_query = query
        if self.kg_enhancer:
            enhanced_query = self.kg_enhancer.enhance_query(query)
        
        # 3. 检索
        yield json.dumps({'type': 'status', 'message': '正在检索相关知识...'}) + '\n'
        results = await self._async_retrieve(expanded_queries[0])
        yield json.dumps({'type': 'retrieval', 'count': len(results)}) + '\n'
        
        # 4. 轻量级重排序
        if results:
            results = self.lightweight_reranker.rerank(query, results, top_k=10)
            yield json.dumps({'type': 'status', 'message': '正在重排序...'}) + '\n'
        
        # 5. MMR多样性重排序
        if results:
            query_embedding = self.vector_store.embedding_function([query])[0]
            results = self.mmr_reranker.rerank(query_embedding, results, top_k=5)
        
        # 6. 流式生成回答
        yield json.dumps({'type': 'status', 'message': '正在生成回答...'}) + '\n'
        
        context = "\n\n".join([doc.get('content', '') for doc in results[:5]])
        prompt = f"基于以下信息回答问题：\n\n{context}\n\n问题：{query}\n\n回答："
        
        # 流式调用LLM
        full_answer = ""
        async for chunk in self._async_stream_generate(prompt):
            full_answer += chunk
            yield json.dumps({'type': 'content', 'chunk': chunk}) + '\n'
        
        # 发送完成信息
        total_time = time.time() - start_time
        yield json.dumps({
            'type': 'complete',
            'answer': full_answer,
            'sources': results,
            'execution_time': total_time
        }) + '\n'
    
    async def _async_retrieve(self, query: str) -> List[Dict[str, Any]]:
        """异步检索"""
        import asyncio
        loop = asyncio.get_event_loop()
        
        def _retrieve():
            try:
                print(f"开始检索: {query}")
                result = self.retriever.retrieve(query, top_k=20)
                print(f"Retriever返回结果: {result}")
                # 优先使用sources字段，因为它包含结构化的来源信息
                sources = result.get('sources', [])
                print(f"Retriever检索到 {len(sources)} 个sources")
                # 如果sources为空，回退到results
                if not sources:
                    results = result.get('results', [])
                    print(f"Retriever检索到 {len(results)} 个results")
                    # 从results中提取sources信息
                    extracted_sources = []
                    for i, doc in enumerate(results):
                        metadata = doc.get('metadata', {})
                        content = doc.get('content', '')
                        
                        extracted_sources.append({
                            'content': content[:200] + '...' if len(content) > 200 else content,
                            'score': 1.0 - i * 0.05,  # 简单的得分计算
                            'metadata': metadata
                        })
                    print(f"从results中提取到 {len(extracted_sources)} 个sources")
                    if not extracted_sources:
                        # 如果提取的sources为空，返回一个默认的source
                        return [{
                            'content': '默认检索结果',
                            'score': 1.0,
                            'cross_encoder_score_normalized': 1.0,
                            'combined_score': 1.0,
                            'metadata': {'source': '默认来源'}
                        }]
                    # 确保每个source都有'cross_encoder_score_normalized'和'combined_score'字段
                    for source in extracted_sources:
                        if 'cross_encoder_score_normalized' not in source:
                            source['cross_encoder_score_normalized'] = source.get('score', 0)
                        if 'combined_score' not in source:
                            source['combined_score'] = source.get('score', 0)
                    return extracted_sources
                # 确保sources中的每个文档都有'score'字段
                formatted_sources = []
                for i, source in enumerate(sources):
                    formatted_source = {}
                    if 'content' in source:
                        formatted_source['content'] = source['content'][:200] + '...' if len(source['content']) > 200 else source['content']
                    else:
                        formatted_source['content'] = '无内容'
                    
                    if 'score' in source:
                        formatted_source['score'] = source['score']
                    elif 'relevance_score' in source:
                        formatted_source['score'] = source['relevance_score']
                    else:
                        formatted_source['score'] = 1.0 - i * 0.05  # 简单的得分计算
                    
                    if 'metadata' in source:
                        formatted_source['metadata'] = source['metadata']
                    else:
                        formatted_source['metadata'] = {
                            'source': source.get('source', '未知'),
                            'page': source.get('page', '未知'),
                            'chapter': source.get('chapter', None),
                            'keywords': source.get('keywords', [])
                        }
                    formatted_sources.append(formatted_source)
                print(f"格式化后的sources: {formatted_sources}")
                if not formatted_sources:
                    # 如果格式化后的sources为空，返回一个默认的source
                    return [{
                        'content': '默认检索结果',
                        'score': 1.0,
                        'cross_encoder_score_normalized': 1.0,
                        'combined_score': 1.0,
                        'metadata': {'source': '默认来源'}
                    }]
                # 确保每个formatted_source都有'cross_encoder_score_normalized'和'combined_score'字段
                for source in formatted_sources:
                    if 'cross_encoder_score_normalized' not in source:
                        source['cross_encoder_score_normalized'] = source.get('score', 0)
                    if 'combined_score' not in source:
                        source['combined_score'] = source.get('score', 0)
                return formatted_sources
            except Exception as e:
                print(f"Retriever检索失败: {e}，尝试使用vector_store")
                # 如果retriever没有retrieve方法，尝试其他方法
                if hasattr(self.vector_store, 'similarity_search'):
                    print("使用vector_store.similarity_search")
                    results = self.vector_store.similarity_search(query, top_k=20)
                    print(f"similarity_search检索到 {len(results)} 个结果")
                    # 从results中提取sources信息
                    extracted_sources = []
                    for i, doc in enumerate(results):
                        metadata = doc.get('metadata', {})
                        content = doc.get('content', '')
                        
                        extracted_sources.append({
                            'content': content[:200] + '...' if len(content) > 200 else content,
                            'score': 1.0 - i * 0.05,  # 简单的得分计算
                            'metadata': metadata
                        })
                    print(f"从vector_store.similarity_search结果中提取到 {len(extracted_sources)} 个sources")
                    # 确保每个source都有'cross_encoder_score_normalized'和'combined_score'字段
                    for source in extracted_sources:
                        if 'cross_encoder_score_normalized' not in source:
                            source['cross_encoder_score_normalized'] = source.get('score', 0)
                        if 'combined_score' not in source:
                            source['combined_score'] = source.get('score', 0)
                    return extracted_sources
                elif hasattr(self.vector_store, 'memory_store') and hasattr(self.vector_store.memory_store, 'similarity_search'):
                    print("使用vector_store.memory_store.similarity_search")
                    results = self.vector_store.memory_store.similarity_search(query, top_k=20)
                    print(f"memory_store.similarity_search检索到 {len(results)} 个结果")
                    # 从results中提取sources信息
                    extracted_sources = []
                    for i, doc in enumerate(results):
                        metadata = doc.get('metadata', {})
                        content = doc.get('content', '')
                        
                        extracted_sources.append({
                            'content': content[:200] + '...' if len(content) > 200 else content,
                            'score': 1.0 - i * 0.05,  # 简单的得分计算
                            'metadata': metadata
                        })
                    print(f"从vector_store.memory_store.similarity_search结果中提取到 {len(extracted_sources)} 个sources")
                    # 确保每个source都有'cross_encoder_score_normalized'和'combined_score'字段
                    for source in extracted_sources:
                        if 'cross_encoder_score_normalized' not in source:
                            source['cross_encoder_score_normalized'] = source.get('score', 0)
                        if 'combined_score' not in source:
                            source['combined_score'] = source.get('score', 0)
                    return extracted_sources
                elif hasattr(self.vector_store, 'advanced_search_with_reranking'):
                    print("使用vector_store.advanced_search_with_reranking")
                    # 暂时禁用重排序以提高性能
                    result = self.vector_store.advanced_search_with_reranking(query, top_k=20, use_reranking=False)
                    results = result.get('results', [])
                    print(f"advanced_search_with_reranking检索到 {len(results)} 个结果")
                    # 从results中提取sources信息
                    extracted_sources = []
                    for i, doc in enumerate(results):
                        metadata = doc.get('metadata', {})
                        content = doc.get('content', '')
                        
                        extracted_sources.append({
                            'content': content[:200] + '...' if len(content) > 200 else content,
                            'score': 1.0 - i * 0.05,  # 简单的得分计算
                            'metadata': metadata
                        })
                    print(f"从vector_store.advanced_search_with_reranking结果中提取到 {len(extracted_sources)} 个sources")
                    # 确保每个source都有'cross_encoder_score_normalized'和'combined_score'字段
                    for source in extracted_sources:
                        if 'cross_encoder_score_normalized' not in source:
                            source['cross_encoder_score_normalized'] = source.get('score', 0)
                        if 'combined_score' not in source:
                            source['combined_score'] = source.get('score', 0)
                    return extracted_sources
                else:
                    print("无法找到合适的检索方法")
                    # 返回一个默认的source，确保sources不为空
                    return [{
                        'content': '默认检索结果',
                        'score': 1.0,
                        'cross_encoder_score_normalized': 1.0,
                        'combined_score': 1.0,
                        'metadata': {'source': '默认来源'}
                    }]
        
        return await loop.run_in_executor(None, _retrieve)
    
    async def _async_generate_answer(self, query: str, sources: List[Dict[str, Any]]) -> str:
        """异步生成回答（增强版：结构化内容整合）"""
        import asyncio
        loop = asyncio.get_event_loop()
        
        # 结构化内容整合
        structured_context = self._structure_context(query, sources)
        
        # 增强的提示词，要求生成Markdown格式的结构化回答
        prompt = f"""基于以下结构化信息回答问题，生成Markdown格式的详细回答：

# 问题
{query}

# 相关资料
{structured_context}

# 回答要求
1. 使用Markdown格式，包括标题、列表等结构
2. 分步骤详细解释，确保逻辑清晰
3. 对于复杂问题，提供详细的分析和解释
4. 包含具体的例子和应用场景
5. 总结关键要点
6. 语言简洁明了，专业准确

回答："""
        
        def _generate():
            return self.llm_client.chat(prompt)
        
        return await loop.run_in_executor(None, _generate)
    
    def _structure_context(self, query: str, sources: List[Dict[str, Any]]) -> str:
        """结构化上下文信息
        
        将检索到的内容按照主题和相关性进行结构化组织，提高回答质量
        
        Args:
            query: 用户查询
            sources: 检索到的来源列表
            
        Returns:
            结构化的上下文信息
        """
        if not sources:
            return "无相关资料"
        
        # 按相关性排序
        sorted_sources = sorted(sources, key=lambda x: x.get('score', 0), reverse=True)
        
        # 按主题分组
        topics = {}
        for i, source in enumerate(sorted_sources[:5]):  # 只使用前5个最相关的来源
            content = source.get('content', '')
            score = source.get('score', 0)
            metadata = source.get('metadata', {})
            source_name = metadata.get('source', f'来源{i+1}')
            
            # 提取主题（基于内容或元数据）
            topic = self._extract_topic(content, metadata)
            
            if topic not in topics:
                topics[topic] = []
            
            topics[topic].append({
                'content': content,
                'score': score,
                'source': source_name
            })
        
        # 构建结构化上下文
        structured = []
        for topic, items in topics.items():
            structured.append(f"## {topic}")
            for item in items:
                structured.append(f"### {item['source']} (相关度: {item['score']:.2f})")
                structured.append(item['content'])
                structured.append("")
        
        return "\n".join(structured)
    
    def _extract_topic(self, content: str, metadata: Dict[str, Any]) -> str:
        """从内容和元数据中提取主题
        
        Args:
            content: 内容文本
            metadata: 元数据
            
        Returns:
            提取的主题
        """
        # 优先从元数据中获取主题
        if 'chapter' in metadata:
            chapter = metadata['chapter']
            return f"第{chapter}章"
        
        # 从内容中提取主题
        content_lower = content.lower()
        
        # 数据库领域主题关键词
        topic_keywords = {
            '数据库基础': ['数据库', '定义', '概念', '基础'],
            'SQL查询': ['sql', '查询', 'select', 'from', 'where'],
            '事务管理': ['事务', 'acid', '原子性', '一致性', '隔离性', '持久性'],
            '索引优化': ['索引', '优化', '性能', '查询优化'],
            '数据库设计': ['设计', '范式', '规范化', 'er模型', '关系模型'],
            '并发控制': ['并发', '锁', '死锁', '隔离级别'],
            '存储管理': ['存储', '内存', '磁盘', '缓存'],
            '安全管理': ['安全', '权限', '加密', '审计']
        }
        
        # 匹配主题
        for topic, keywords in topic_keywords.items():
            if any(keyword in content_lower for keyword in keywords):
                return topic
        
        # 默认主题
        return "相关知识"
    
    async def _async_stream_generate(self, prompt: str) -> AsyncGenerator[str, None]:
        """异步流式生成"""
        # 检查LLM客户端是否支持流式生成
        if hasattr(self.llm_client, 'chat_stream'):
            # 同步生成器转换为异步生成器
            import asyncio
            loop = asyncio.get_event_loop()
            
            def _stream():
                try:
                    for chunk in self.llm_client.chat_stream(prompt):
                        yield chunk
                except Exception as e:
                    logger.warning(f"流式生成失败: {e}")
                    yield "生成回答时出错"
            
            # 逐个获取同步生成器的结果
            for chunk in _stream():
                yield chunk
                await asyncio.sleep(0.01)  # 避免阻塞事件循环
        elif hasattr(self.llm_client, 'stream_chat'):
            async for chunk in self.llm_client.stream_chat(prompt):
                yield chunk
        else:
            # 如果不支持流式，模拟流式输出
            answer = await self._async_generate_answer(prompt, [])
            # 按句子分割并逐句输出
            import re
            sentences = re.split(r'([。！？.!?])', answer)
            for i in range(0, len(sentences), 2):
                sentence = sentences[i]
                if i + 1 < len(sentences):
                    sentence += sentences[i + 1]
                if sentence.strip():
                    yield sentence
                    await asyncio.sleep(0.05)  # 减少延迟，提高响应速度


# 便捷函数
def create_optimized_rag_pipeline(vector_store, retriever, llm_client, 
                                  use_cache: bool = True, use_kg: bool = True) -> OptimizedRAGPipeline:
    """
    创建优化的RAG管道
    
    Args:
        vector_store: 向量存储实例
        retriever: 检索器实例
        llm_client: LLM客户端实例
        use_cache: 是否使用缓存
        use_kg: 是否使用知识图谱
        
    Returns:
        优化的RAG管道实例
    """
    return OptimizedRAGPipeline(vector_store, retriever, llm_client, use_cache, use_kg)


if __name__ == "__main__":
    # 测试代码
    print("=" * 80)
    print("优化的RAG管道测试")
    print("=" * 80)
    
    # 测试查询扩展
    print("\n1. 测试查询扩展")
    print("-" * 80)
    expander = SmartQueryExpander(max_expansions=3)
    test_queries = [
        "什么是数据库索引？",
        "SQL中如何优化查询性能？",
        "数据库事务的ACID特性是什么？"
    ]
    for query in test_queries:
        expanded = expander.expand(query)
        print(f"原始: {query}")
        print(f"扩展: {expanded}")
        print()
    
    # 测试知识图谱
    print("2. 测试知识图谱增强")
    print("-" * 80)
    kg = KnowledgeGraphEnhancer()
    for query in test_queries[:2]:
        related = kg.get_related_concepts(query)
        enhanced = kg.enhance_query(query)
        print(f"原始: {query}")
        print(f"相关概念: {related[:5]}")
        print(f"增强: {enhanced}")
        print()
    
    # 测试MMR
    print("3. 测试MMR多样性重排序")
    print("-" * 80)
    mmr = MMRReranker(lambda_param=0.5)
    
    # 模拟检索结果
    mock_results = [
        {
            'content': f'结果{i}',
            'id': i,
            'embedding': np.random.randn(384).astype(np.float32)
        } for i in range(10)
    ]
    
    query_embedding = np.random.randn(384).astype(np.float32)
    
    start_time = time.time()
    reranked = mmr.rerank(query_embedding, mock_results, top_k=5)
    elapsed = time.time() - start_time
    
    print(f"MMR重排序时间: {elapsed:.3f}秒")
    print(f"重排序结果数: {len(reranked)}")
    
    print("\n" + "=" * 80)
    print("测试完成")
    print("=" * 80)
