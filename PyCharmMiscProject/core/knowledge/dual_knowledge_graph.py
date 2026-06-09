"""
双知识图谱系统

设计目标：
1. 第一个知识图谱（CourseKnowledgeGraph）：负责课程理论知识
2. 第二个知识图谱（SQLApplicationKnowledgeGraph）：负责SQL语言应用

架构优势：
- 分离关注点：课程知识和SQL应用分别管理
- 提高检索精度：根据查询类型选择合适的知识图谱
- 便于维护：两个知识图谱可以独立更新和优化
"""

import sqlite3
import json
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Entity:
    """实体类"""
    id: str
    name: str
    type: str  # 'concept', 'sql_command', 'example', 'pattern'
    aliases: List[str]
    definition: Optional[str] = None
    attributes: Optional[Dict[str, Any]] = None


@dataclass
class Relation:
    """关系类"""
    id: str
    source_entity_id: str
    target_entity_id: str
    relation_type: str
    weight: float = 1.0
    attributes: Optional[Dict[str, Any]] = None


class CourseKnowledgeGraph:
    """课程知识图谱
    
    负责数据库课程的理论知识，包括：
    - 核心概念（数据库、事务、ACID等）
    - 理论知识（关系模型、规范化、并发控制等）
    - 设计原则（完整性约束、安全性等）
    """
    
    def __init__(self, db_path: str = "./database_tutor.db"):
        """初始化课程知识图谱
        
        Args:
            db_path: 数据库文件路径
        """
        self.db_path = db_path
        self.entities: Dict[str, Entity] = {}
        self.relations: Dict[str, List[Relation]] = {}
        self._load_from_database()
        self._add_default_entities()
        self._enhance_entity_aliases()
        
    def _load_from_database(self):
        """从database_tutor.db加载课程知识"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # 获取所有表
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [t[0] for t in cursor.fetchall()]
            logger.info(f"数据库中的表: {tables}")
            
            # 加载知识点（如果有knowledge_points表）
            if 'knowledge_points' in tables:
                cursor.execute("SELECT * FROM knowledge_points")
                knowledge_points = cursor.fetchall()
                self._load_knowledge_points(knowledge_points)
            
            # 加载章节信息
            if 'chapters' in tables:
                cursor.execute("SELECT * FROM chapters")
                chapters = cursor.fetchall()
                self._load_chapters(chapters)
            
            # 加载练习题
            if 'exercises' in tables:
                cursor.execute("SELECT * FROM exercises")
                exercises = cursor.fetchall()
                self._load_exercises(exercises)
            
            conn.close()
            logger.info(f"课程知识图谱加载完成：{len(self.entities)}个实体，{sum(len(r) for r in self.relations.values())}个关系")
            
        except Exception as e:
            logger.error(f"加载课程知识图谱失败: {e}")
    
    def _load_knowledge_points(self, knowledge_points: List[tuple]):
        """加载知识点"""
        for kp in knowledge_points:
            entity_id = f"kp_{kp[0]}"
            entity = Entity(
                id=entity_id,
                name=kp[1] if len(kp) > 1 else "Unknown",
                type='concept',
                aliases=[],
                definition=kp[2] if len(kp) > 2 else None,
                attributes={
                    'chapter': kp[3] if len(kp) > 3 else None,
                    'difficulty': kp[4] if len(kp) > 4 else None
                }
            )
            self.entities[entity_id] = entity
    
    def _load_chapters(self, chapters: List[tuple]):
        """加载章节信息"""
        for chapter in chapters:
            entity_id = f"chapter_{chapter[0]}"
            entity = Entity(
                id=entity_id,
                name=chapter[1] if len(chapter) > 1 else "Unknown",
                type='concept',
                aliases=[],
                definition=f"第{chapter[1]}章",
                attributes={
                    'chapter_number': chapter[0],
                    'content_summary': chapter[2] if len(chapter) > 2 else None
                }
            )
            self.entities[entity_id] = entity
    
    def _load_exercises(self, exercises: List[tuple]):
        """加载练习题"""
        for exercise in exercises:
            entity_id = f"exercise_{exercise[0]}"
            entity = Entity(
                id=entity_id,
                name=f"练习题: {exercise[1][:30]}..." if len(exercise) > 1 else "Unknown",
                type='example',
                aliases=[],
                definition=exercise[2] if len(exercise) > 2 else None,
                attributes={
                    'chapter': exercise[3] if len(exercise) > 3 else None,
                    'difficulty': exercise[4] if len(exercise) > 4 else None,
                    'exercise_type': exercise[5] if len(exercise) > 5 else None
                }
            )
            self.entities[entity_id] = entity
    
    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """搜索课程知识图谱
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            
        Returns:
            搜索结果列表
        """
        query_lower = query.lower()
        results = []
        
        # 基于实体名称和定义的匹配
        for entity in self.entities.values():
            score = 0.0
            
            # 名称匹配
            if query_lower in entity.name.lower():
                score += 0.5
            
            # 别名匹配
            for alias in entity.aliases:
                if query_lower in alias.lower():
                    score += 0.3
                    break
            
            # 定义匹配
            if entity.definition and query_lower in entity.definition.lower():
                score += 0.2
            
            if score > 0:
                results.append({
                    'content': f"{entity.name}: {entity.definition or ''}",
                    'metadata': {
                        'entity_id': entity.id,
                        'entity_type': entity.type,
                        'attributes': entity.attributes
                    },
                    'score': min(score, 1.0)
                })
        
        # 按分数排序
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]
    
    def _add_default_entities(self):
        """添加默认实体"""
        # 核心概念
        core_concepts = [
            ('database', '数据库', 'concept', ['DB', '数据库系统', '数据仓库'], '数据库是按照数据结构来组织、存储和管理数据的仓库。它是一个长期存储在计算机内的、有组织的、可共享的、统一管理的大量数据的集合。'),
            ('dbms', '数据库管理系统', 'concept', ['DBMS', '数据库系统'], '数据库管理系统是一种操纵和管理数据库的大型软件，用于建立、使用和维护数据库。'),
            ('data_model', '数据模型', 'concept', ['数据模式'], '数据模型是对现实世界数据特征的抽象，是数据库系统的核心和基础。'),
            ('relational_model', '关系模型', 'concept', ['关系数据库模型'], '关系模型是一种基于关系代数的数据库模型，用表格结构来表示实体及其之间的联系。'),
            ('er_model', '实体关系模型', 'concept', ['ER模型', 'E-R模型'], '实体关系模型是一种用于数据库设计的概念模型，通过实体、属性和关系来描述现实世界。'),
            ('transaction', '事务', 'concept', ['事务处理'], '事务是数据库操作的一个逻辑单元，要么全部执行成功，要么全部回滚。'),
            ('acid', 'ACID特性', 'concept', ['原子性', '一致性', '隔离性', '持久性'], 'ACID是事务的四个特性：原子性、一致性、隔离性和持久性，用于保证数据库事务的可靠性。'),
            ('index', '索引', 'concept', ['索引结构', '检索索引'], '索引是数据库表中一列或多列值的排序结构，用于快速查找数据。'),
            ('normalization', '规范化', 'concept', ['范式', '数据库规范化'], '规范化是数据库设计的过程，用于减少数据冗余和提高数据完整性。'),
            ('primary_key', '主键', 'concept', ['主关键字'], '主键是表中用于唯一标识每条记录的列或列组合。'),
            ('foreign_key', '外键', 'concept', ['外关键字'], '外键是表中用于建立与其他表关联的列。'),
            ('integrity', '完整性', 'concept', ['数据完整性'], '完整性是指数据库中的数据在逻辑上的一致性和正确性。'),
            ('concurrency', '并发控制', 'concept', ['并发', '并发管理'], '并发控制是数据库管理系统中用于处理多个用户同时访问数据库的机制。'),
            ('lock', '锁', 'concept', ['锁定', '并发锁'], '锁是数据库中用于控制并发访问的机制，防止数据不一致。'),
            ('deadlock', '死锁', 'concept', ['死锁检测'], '死锁是指两个或多个事务相互等待对方释放资源的状态。'),
            ('recovery', '恢复', 'concept', ['数据恢复', '故障恢复'], '恢复是数据库系统从故障中恢复到一致状态的过程。'),
            ('backup', '备份', 'concept', ['数据备份'], '备份是数据库中数据的副本，用于在故障时恢复数据。'),
            ('sql', 'SQL', 'concept', ['结构化查询语言', '查询语言'], 'SQL是一种用于管理关系数据库的标准编程语言。'),
            ('query_optimization', '查询优化', 'concept', ['SQL优化', '查询性能'], '查询优化是提高SQL查询执行效率的过程。'),
            ('execution_plan', '执行计划', 'concept', ['查询计划'], '执行计划是数据库系统为执行SQL查询而生成的步骤序列。')
        ]
        
        for entity_id, name, entity_type, aliases, definition in core_concepts:
            if entity_id not in self.entities:
                entity = Entity(
                    id=entity_id,
                    name=name,
                    type=entity_type,
                    aliases=aliases,
                    definition=definition,
                    attributes={'category': 'core_concept'}
                )
                self.entities[entity_id] = entity
        
        logger.info(f"添加了 {len(core_concepts)} 个默认实体到课程知识图谱")
    
    def _enhance_entity_aliases(self):
        """增强实体别名映射"""
        enhanced_aliases = {
            'database': ['数据库', 'DB', '数据仓库', '数据存储', '资料库', '数据管理系统'],
            'dbms': ['数据库管理系统', 'DBMS', '数据库系统', '数据管理软件'],
            'data_model': ['数据模型', '数据模式', '数据结构', '数据组织方式'],
            'relational_model': ['关系模型', '关系数据库模型', '表模型', '关系数据模型'],
            'er_model': ['实体关系模型', 'ER模型', 'E-R模型', '实体联系模型'],
            'transaction': ['事务', '事务处理', '数据库事务', '交易'],
            'acid': ['ACID特性', '原子性', '一致性', '隔离性', '持久性', 'ACID'],
            'index': ['索引', '索引结构', '检索索引', '索引优化', '索引技术'],
            'normalization': ['规范化', '范式', '数据库规范化', '数据规范化', '范式化'],
            'primary_key': ['主键', '主关键字', '主码', '主键约束'],
            'foreign_key': ['外键', '外关键字', '外码', '外键约束', '参照完整性'],
            'integrity': ['完整性', '数据完整性', '完整性约束', '数据一致性'],
            'concurrency': ['并发控制', '并发', '并发管理', '并发处理'],
            'lock': ['锁', '锁定', '并发锁', '锁机制', '锁定策略'],
            'deadlock': ['死锁', '死锁检测', '死锁预防', '死锁解决'],
            'recovery': ['恢复', '数据恢复', '故障恢复', '数据库恢复'],
            'backup': ['备份', '数据备份', '数据库备份', '备份策略'],
            'sql': ['SQL', '结构化查询语言', '查询语言', '数据库语言', 'SQL语句'],
            'query_optimization': ['查询优化', 'SQL优化', '查询性能', '查询效率', 'SQL性能'],
            'execution_plan': ['执行计划', '查询计划', '执行策略', '查询执行计划']
        }
        
        for entity_id, aliases in enhanced_aliases.items():
            if entity_id in self.entities:
                # 扩展别名并去重
                self.entities[entity_id].aliases.extend(aliases)
                self.entities[entity_id].aliases = list(set(self.entities[entity_id].aliases))
        
        logger.info("实体别名映射增强完成")


class SQLApplicationKnowledgeGraph:
    """SQL应用知识图谱
    
    负责SQL语言的实际应用，包括：
    - SQL命令（SELECT, INSERT, UPDATE, DELETE等）
    - SQL语法模式（各种SQL语句的语法结构）
    - SQL示例（实际的SQL代码示例）
    - SQL最佳实践（性能优化、安全注意事项等）
    """
    
    def __init__(self, db_path: str = "./exercise_sql.db"):
        """初始化SQL应用知识图谱
        
        Args:
            db_path: 数据库文件路径
        """
        self.db_path = db_path
        self.entities: Dict[str, Entity] = {}
        self.relations: Dict[str, List[Relation]] = {}
        self._initialize_sql_knowledge()
        self._load_from_database()
        
    def _initialize_sql_knowledge(self):
        """初始化SQL语言知识"""
        # SQL命令实体
        sql_commands = [
            ('cmd_select', 'SELECT', 'sql_command', ['查询', '选择', '检索'], '从数据库中检索数据'),
            ('cmd_insert', 'INSERT', 'sql_command', ['插入', '添加', '新增'], '向表中插入新记录'),
            ('cmd_update', 'UPDATE', 'sql_command', ['更新', '修改', '编辑'], '修改表中已存在的记录'),
            ('cmd_delete', 'DELETE', 'sql_command', ['删除', '移除', '清除'], '从表中删除记录'),
            ('cmd_create', 'CREATE', 'sql_command', ['创建', '建立', '生成'], '创建数据库对象如表、视图、索引等'),
            ('cmd_alter', 'ALTER', 'sql_command', ['修改', '改变', '调整'], '修改数据库对象的结构'),
            ('cmd_drop', 'DROP', 'sql_command', ['删除', '移除', '销毁'], '删除数据库对象'),
            ('cmd_join', 'JOIN', 'sql_command', ['连接', '联接', '关联'], '连接多个表的数据'),
            ('cmd_group_by', 'GROUP BY', 'sql_command', ['分组', '归类', '聚合'], '按指定列分组统计'),
            ('cmd_order_by', 'ORDER BY', 'sql_command', ['排序', '排列', '顺序'], '按指定列排序结果'),
            ('cmd_where', 'WHERE', 'sql_command', ['条件', '筛选', '过滤'], '指定查询条件'),
            ('cmd_having', 'HAVING', 'sql_command', ['分组条件', '分组筛选'], '指定分组后的条件'),
        ]
        
        for cmd_id, name, cmd_type, aliases, definition in sql_commands:
            entity = Entity(
                id=cmd_id,
                name=name,
                type=cmd_type,
                aliases=aliases,
                definition=definition,
                attributes={'category': 'command'}
            )
            self.entities[cmd_id] = entity
        
        # SQL语法模式实体
        syntax_patterns = [
            ('syntax_select', 'SELECT语法', 'syntax_pattern', ['select语法', '查询语法'], 
             'SELECT [DISTINCT] column_list FROM table_list [WHERE condition] [GROUP BY group_list] [HAVING condition] [ORDER BY order_list] [LIMIT count]'),
            ('syntax_insert', 'INSERT语法', 'syntax_pattern', ['insert语法', '插入语法'],
             'INSERT INTO table_name [(column_list)] VALUES (value_list)'),
            ('syntax_update', 'UPDATE语法', 'syntax_pattern', ['update语法', '更新语法'],
             'UPDATE table_name SET column = value [, column = value ...] [WHERE condition]'),
            ('syntax_delete', 'DELETE语法', 'syntax_pattern', ['delete语法', '删除语法'],
             'DELETE FROM table_name [WHERE condition]'),
            ('syntax_join', 'JOIN语法', 'syntax_pattern', ['join语法', '连接语法'],
             'table1 [INNER|LEFT|RIGHT|FULL] JOIN table2 ON join_condition'),
        ]
        
        for pattern_id, name, pattern_type, aliases, definition in syntax_patterns:
            entity = Entity(
                id=pattern_id,
                name=name,
                type=pattern_type,
                aliases=aliases,
                definition=definition,
                attributes={'category': 'syntax'}
            )
            self.entities[pattern_id] = entity
        
        # SQL最佳实践实体
        best_practices = [
            ('bp_index', '索引优化', 'best_practice', ['索引', '优化', '性能'],
             '在经常查询的列上创建索引，避免在频繁更新的列上创建索引'),
            ('bp_transaction', '事务使用', 'best_practice', ['事务', 'ACID', '一致性'],
             '使用事务保证数据一致性，及时提交或回滚，避免长事务'),
            ('bp_security', 'SQL安全', 'best_practice', ['安全', '注入', '参数化'],
             '使用参数化查询防止SQL注入，避免直接拼接SQL字符串'),
            ('bp_performance', '查询优化', 'best_practice', ['性能', '优化', '效率'],
             '避免SELECT *，只查询需要的列，使用LIMIT限制结果数量'),
        ]
        
        for bp_id, name, bp_type, aliases, definition in best_practices:
            entity = Entity(
                id=bp_id,
                name=name,
                type=bp_type,
                aliases=aliases,
                definition=definition,
                attributes={'category': 'practice'}
            )
            self.entities[bp_id] = entity
        
        logger.info(f"SQL应用知识图谱初始化完成：{len(self.entities)}个实体")
    
    def _load_from_database(self):
        """从exercise_sql.db加载SQL示例"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # 获取所有表
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [t[0] for t in cursor.fetchall()]
            logger.info(f"SQL数据库中的表: {tables}")
            
            # 加载SQL示例
            if 'sql_examples' in tables:
                cursor.execute("SELECT * FROM sql_examples")
                sql_examples = cursor.fetchall()
                self._load_sql_examples(sql_examples)
            
            # 加载练习题
            if 'exercises' in tables:
                cursor.execute("SELECT * FROM exercises")
                exercises = cursor.fetchall()
                self._load_exercises(exercises)
            
            conn.close()
            logger.info(f"SQL应用知识图谱加载完成：{len(self.entities)}个实体")
            
        except Exception as e:
            logger.error(f"加载SQL应用知识图谱失败: {e}")
    
    def _load_sql_examples(self, sql_examples: List[tuple]):
        """加载SQL示例"""
        for i, example in enumerate(sql_examples):
            entity_id = f"sql_example_{example[0] if len(example) > 0 else i}"
            sql_text = example[1] if len(example) > 1 else ""
            description = example[2] if len(example) > 2 else ""
            
            entity = Entity(
                id=entity_id,
                name=f"SQL示例: {sql_text[:30]}...",
                type='example',
                aliases=[],
                definition=description,
                attributes={
                    'sql_text': sql_text,
                    'category': example[3] if len(example) > 3 else 'general',
                    'difficulty': example[4] if len(example) > 4 else 'medium',
                    'chapter': example[5] if len(example) > 5 else None
                }
            )
            self.entities[entity_id] = entity
    
    def _load_exercises(self, exercises: List[tuple]):
        """加载练习题"""
        for i, exercise in enumerate(exercises):
            entity_id = f"exercise_{exercise[0] if len(exercise) > 0 else i}"
            question_text = exercise[1] if len(exercise) > 1 else ""
            
            entity = Entity(
                id=entity_id,
                name=f"练习: {question_text[:30]}...",
                type='example',
                aliases=[],
                definition=exercise[2] if len(exercise) > 2 else None,
                attributes={
                    'question_text': question_text,
                    'answer': exercise[3] if len(exercise) > 3 else None,
                    'difficulty': exercise[4] if len(exercise) > 4 else 'medium',
                    'exercise_type': exercise[5] if len(exercise) > 5 else 'general'
                }
            )
            self.entities[entity_id] = entity
    
    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """搜索SQL应用知识图谱
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            
        Returns:
            搜索结果列表
        """
        query_lower = query.lower()
        results = []
        
        # 基于实体名称、别名和定义的匹配
        for entity in self.entities.values():
            score = 0.0
            
            # 名称匹配
            if query_lower in entity.name.lower():
                score += 0.4
            
            # 别名匹配
            for alias in entity.aliases:
                if query_lower in alias.lower():
                    score += 0.3
                    break
            
            # 定义匹配
            if entity.definition and query_lower in entity.definition.lower():
                score += 0.2
            
            # SQL文本匹配（针对SQL示例）
            if entity.attributes and 'sql_text' in entity.attributes:
                sql_text = entity.attributes['sql_text'].lower()
                if query_lower in sql_text:
                    score += 0.1
            
            if score > 0:
                results.append({
                    'content': f"{entity.name}: {entity.definition or ''}",
                    'metadata': {
                        'entity_id': entity.id,
                        'entity_type': entity.type,
                        'attributes': entity.attributes
                    },
                    'score': min(score, 1.0)
                })
        
        # 按分数排序
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]


class DualKnowledgeGraphManager:
    """双知识图谱管理器
    
    统一管理两个知识图谱，根据查询类型智能选择合适的知识图谱
    """
    
    def __init__(self, 
                 course_db_path: str = "./database_tutor.db",
                 sql_db_path: str = "./exercise_sql.db"):
        """初始化双知识图谱管理器
        
        Args:
            course_db_path: 课程数据库路径
            sql_db_path: SQL数据库路径
        """
        self.course_kg = CourseKnowledgeGraph(course_db_path)
        self.sql_kg = SQLApplicationKnowledgeGraph(sql_db_path)
        
        logger.info("双知识图谱系统初始化完成")
        logger.info(f"课程知识图谱: {len(self.course_kg.entities)}个实体")
        logger.info(f"SQL应用知识图谱: {len(self.sql_kg.entities)}个实体")
    
    def search(self, query: str, query_type: str = 'concept', top_k: int = 10) -> List[Dict[str, Any]]:
        """智能搜索知识图谱
        
        根据查询类型选择合适的知识图谱：
        - concept, comparison, explanation: 使用课程知识图谱
        - application, example, sql_programming: 使用SQL应用知识图谱
        
        Args:
            query: 查询文本
            query_type: 查询类型
            top_k: 返回结果数量
            
        Returns:
            搜索结果列表
        """
        # 根据查询类型选择知识图谱
        if query_type in ['concept', 'comparison', 'explanation']:
            logger.info(f"使用课程知识图谱查询: {query_type}")
            return self.course_kg.search(query, top_k)
        elif query_type in ['application', 'example', 'sql_programming']:
            logger.info(f"使用SQL应用知识图谱查询: {query_type}")
            return self.sql_kg.search(query, top_k)
        else:
            # 默认使用两个知识图谱的混合结果
            logger.info(f"使用混合知识图谱查询: {query_type}")
            course_results = self.course_kg.search(query, top_k // 2)
            sql_results = self.sql_kg.search(query, top_k // 2)
            
            # 合并结果
            combined = course_results + sql_results
            combined.sort(key=lambda x: x['score'], reverse=True)
            return combined[:top_k]
    
    def get_stats(self) -> Dict[str, Any]:
        """获取双知识图谱统计信息
        
        Returns:
            统计信息字典
        """
        return {
            'course_kg': {
                'entity_count': len(self.course_kg.entities),
                'relation_count': sum(len(r) for r in self.course_kg.relations.values())
            },
            'sql_kg': {
                'entity_count': len(self.sql_kg.entities),
                'relation_count': sum(len(r) for r in self.sql_kg.relations.values())
            },
            'total': {
                'entity_count': len(self.course_kg.entities) + len(self.sql_kg.entities),
                'relation_count': sum(len(r) for r in self.course_kg.relations.values()) + 
                               sum(len(r) for r in self.sql_kg.relations.values())
            }
        }


def get_dual_knowledge_graph(course_db_path: str = "./database_tutor.db",
                        sql_db_path: str = "./exercise_sql.db") -> DualKnowledgeGraphManager:
    """获取双知识图谱管理器实例
    
    Args:
        course_db_path: 课程数据库路径
        sql_db_path: SQL数据库路径
        
    Returns:
        双知识图谱管理器实例
    """
    return DualKnowledgeGraphManager(course_db_path, sql_db_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("初始化双知识图谱系统...")
    kg_manager = get_dual_knowledge_graph()
    
    print("\n知识图谱统计:")
    stats = kg_manager.get_stats()
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    
    print("\n测试搜索:")
    test_queries = [
        ("什么是数据库？", "concept"),
        ("如何使用SELECT查询？", "application"),
        ("给出一个JOIN的例子", "example"),
        ("为什么需要索引？", "explanation"),
        ("写一个创建表的SQL语句", "sql_programming")
    ]
    
    for query, query_type in test_queries:
        print(f"\n查询: {query} (类型: {query_type})")
        results = kg_manager.search(query, query_type, top_k=3)
        for i, result in enumerate(results, 1):
            print(f"  {i}. {result['content'][:100]}... (分数: {result['score']:.3f})")
