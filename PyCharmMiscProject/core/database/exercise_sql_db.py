"""
练习题和SQL示例独立数据库模块

为练习题和SQL示例创建独立的数据库，提高检索效率。
"""

import os
import sqlite3
import json
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


@dataclass
class Exercise:
    """练习题数据类"""
    id: Optional[int] = None
    chapter: str = ""
    exercise_type: str = ""  # 'fill_blank', 'sql_write', 'choice', 'judge'
    question_text: str = ""
    answer: str = ""
    solution_sql: str = ""
    hints: str = ""
    difficulty: str = "medium"  # 'easy', 'medium', 'hard'
    knowledge_points: List[str] = None
    source_file: str = ""
    created_at: str = ""
    
    def __post_init__(self):
        if self.knowledge_points is None:
            self.knowledge_points = []


@dataclass
class SQLExample:
    """SQL示例数据类"""
    id: Optional[int] = None
    chapter: str = ""
    category: str = ""  # 'select', 'insert', 'update', 'delete', 'join', etc.
    sql_text: str = ""
    description: str = ""
    explanation: str = ""
    difficulty: str = "medium"
    knowledge_points: List[str] = None
    source_file: str = ""
    created_at: str = ""
    
    def __post_init__(self):
        if self.knowledge_points is None:
            self.knowledge_points = []


class ExerciseSQLDBManager:
    """练习题和SQL示例数据库管理器
    
    管理练习题和SQL示例的独立数据库，提供高效的检索功能。
    """
    
    def __init__(self, db_path: Optional[str] = None):
        """初始化数据库管理器
        
        Args:
            db_path: 数据库文件路径，默认为项目根目录下的exercise_sql.db
        """
        if db_path is None:
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            db_path = os.path.join(project_root, 'exercise_sql.db')
        
        self.db_path = db_path
        self.connection = None
        self.cursor = None
        
        self._connect()
        self._create_tables()
        
        logger.info(f"练习题和SQL示例数据库初始化完成: {db_path}")
    
    def _connect(self):
        """连接数据库"""
        try:
            self.connection = sqlite3.connect(self.db_path)
            self.connection.row_factory = sqlite3.Row
            self.cursor = self.connection.cursor()
            logger.info(f"数据库连接成功: {self.db_path}")
        except Exception as e:
            logger.error(f"数据库连接失败: {e}")
            raise
    
    def _create_tables(self):
        """创建必要的表"""
        try:
            # 创建练习题表
            exercises_table = """
            CREATE TABLE IF NOT EXISTS exercises (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chapter VARCHAR(255) NOT NULL,
                exercise_type VARCHAR(50) NOT NULL,
                question_text TEXT NOT NULL,
                answer TEXT,
                solution_sql TEXT,
                hints TEXT,
                difficulty VARCHAR(20) DEFAULT 'medium',
                knowledge_points TEXT,  -- JSON格式
                source_file VARCHAR(500),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
            
            # 创建SQL示例表
            sql_examples_table = """
            CREATE TABLE IF NOT EXISTS sql_examples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chapter VARCHAR(255) NOT NULL,
                category VARCHAR(50) NOT NULL,
                sql_text TEXT NOT NULL,
                description TEXT,
                explanation TEXT,
                difficulty VARCHAR(20) DEFAULT 'medium',
                knowledge_points TEXT,  -- JSON格式
                source_file VARCHAR(500),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
            
            # 创建全文搜索索引
            exercises_fts = """
            CREATE VIRTUAL TABLE IF NOT EXISTS exercises_fts USING fts5(
                question_text,
                answer,
                content='exercises',
                content_rowid='id'
            )
            """
            
            sql_examples_fts = """
            CREATE VIRTUAL TABLE IF NOT EXISTS sql_examples_fts USING fts5(
                sql_text,
                description,
                explanation,
                content='sql_examples',
                content_rowid='id'
            )
            """
            
            # 创建触发器保持FTS索引同步
            exercises_trigger_insert = """
            CREATE TRIGGER IF NOT EXISTS exercises_fts_insert AFTER INSERT ON exercises BEGIN
                INSERT INTO exercises_fts(rowid, question_text, answer)
                VALUES (new.id, new.question_text, new.answer);
            END
            """
            
            exercises_trigger_delete = """
            CREATE TRIGGER IF NOT EXISTS exercises_fts_delete AFTER DELETE ON exercises BEGIN
                INSERT INTO exercises_fts(exercises_fts, rowid, question_text, answer)
                VALUES ('delete', old.id, old.question_text, old.answer);
            END
            """
            
            sql_examples_trigger_insert = """
            CREATE TRIGGER IF NOT EXISTS sql_examples_fts_insert AFTER INSERT ON sql_examples BEGIN
                INSERT INTO sql_examples_fts(rowid, sql_text, description, explanation)
                VALUES (new.id, new.sql_text, new.description, new.explanation);
            END
            """
            
            sql_examples_trigger_delete = """
            CREATE TRIGGER IF NOT EXISTS sql_examples_fts_delete AFTER DELETE ON sql_examples BEGIN
                INSERT INTO sql_examples_fts(sql_examples_fts, rowid, sql_text, description, explanation)
                VALUES ('delete', old.id, old.sql_text, old.description, old.explanation);
            END
            """
            
            # 执行创建语句
            self.cursor.execute(exercises_table)
            self.cursor.execute(sql_examples_table)
            self.cursor.execute(exercises_fts)
            self.cursor.execute(sql_examples_fts)
            self.cursor.execute(exercises_trigger_insert)
            self.cursor.execute(exercises_trigger_delete)
            self.cursor.execute(sql_examples_trigger_insert)
            self.cursor.execute(sql_examples_trigger_delete)
            
            self.connection.commit()
            logger.info("数据库表创建成功")
            
        except Exception as e:
            logger.error(f"创建表失败: {e}")
            self.connection.rollback()
            raise
    
    def add_exercise(self, exercise: Exercise) -> int:
        """添加练习题
        
        Args:
            exercise: 练习题对象
            
        Returns:
            新添加的练习题ID
        """
        try:
            sql = """
            INSERT INTO exercises 
            (chapter, exercise_type, question_text, answer, solution_sql, hints, 
             difficulty, knowledge_points, source_file)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            
            self.cursor.execute(sql, (
                exercise.chapter,
                exercise.exercise_type,
                exercise.question_text,
                exercise.answer,
                exercise.solution_sql,
                exercise.hints,
                exercise.difficulty,
                json.dumps(exercise.knowledge_points, ensure_ascii=False),
                exercise.source_file
            ))
            
            self.connection.commit()
            exercise_id = self.cursor.lastrowid
            logger.info(f"添加练习题成功，ID: {exercise_id}")
            return exercise_id
            
        except Exception as e:
            logger.error(f"添加练习题失败: {e}")
            self.connection.rollback()
            raise

    def add_sql_example(self, sql_example: SQLExample) -> int:
        """添加SQL示例
        
        Args:
            sql_example: SQL示例对象
            
        Returns:
            新添加的SQL示例ID
        """
        try:
            sql = """
            INSERT INTO sql_examples 
            (chapter, category, sql_text, description, explanation, 
             difficulty, knowledge_points, source_file)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """
            
            self.cursor.execute(sql, (
                sql_example.chapter,
                sql_example.category,
                sql_example.sql_text,
                sql_example.description,
                sql_example.explanation,
                sql_example.difficulty,
                json.dumps(sql_example.knowledge_points, ensure_ascii=False),
                sql_example.source_file
            ))
            
            self.connection.commit()
            example_id = self.cursor.lastrowid
            logger.info(f"添加SQL示例成功，ID: {example_id}")
            return example_id
            
        except Exception as e:
            logger.error(f"添加SQL示例失败: {e}")
            self.connection.rollback()
            raise
    
    def search_exercises(self, query: str, limit: int = 10) -> List[Dict]:
        """搜索练习题
        
        Args:
            query: 搜索查询
            limit: 返回结果数量限制
            
        Returns:
            练习题列表
        """
        try:
            # 使用全文搜索
            fts_sql = """
            SELECT e.*, rank
            FROM exercises e
            JOIN exercises_fts fts ON e.id = fts.rowid
            WHERE exercises_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """
            
            self.cursor.execute(fts_sql, (query, limit))
            rows = self.cursor.fetchall()
            
            results = []
            for row in rows:
                result = dict(row)
                result['knowledge_points'] = json.loads(result.get('knowledge_points', '[]'))
                results.append(result)
            
            # 如果全文搜索没有结果，使用LIKE搜索
            if not results:
                like_sql = """
                SELECT * FROM exercises
                WHERE question_text LIKE ? OR answer LIKE ? OR hints LIKE ?
                ORDER BY id DESC
                LIMIT ?
                """
                
                pattern = f"%{query}%"
                self.cursor.execute(like_sql, (pattern, pattern, pattern, limit))
                rows = self.cursor.fetchall()
                
                for row in rows:
                    result = dict(row)
                    result['knowledge_points'] = json.loads(result.get('knowledge_points', '[]'))
                    results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"搜索练习题失败: {e}")
            return []

    def search_sql_examples(self, query: str, limit: int = 10) -> List[Dict]:
        """搜索SQL示例
        
        Args:
            query: 搜索查询
            limit: 返回结果数量限制
            
        Returns:
            SQL示例列表
        """
        try:
            # 使用全文搜索
            fts_sql = """
            SELECT s.*, rank
            FROM sql_examples s
            JOIN sql_examples_fts fts ON s.id = fts.rowid
            WHERE sql_examples_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """
            
            self.cursor.execute(fts_sql, (query, limit))
            rows = self.cursor.fetchall()
            
            results = []
            for row in rows:
                result = dict(row)
                result['knowledge_points'] = json.loads(result.get('knowledge_points', '[]'))
                results.append(result)
            
            # 如果全文搜索没有结果，使用LIKE搜索
            if not results:
                like_sql = """
                SELECT * FROM sql_examples
                WHERE sql_text LIKE ? OR description LIKE ? OR explanation LIKE ?
                ORDER BY id DESC
                LIMIT ?
                """
                
                pattern = f"%{query}%"
                self.cursor.execute(like_sql, (pattern, pattern, pattern, limit))
                rows = self.cursor.fetchall()
                
                for row in rows:
                    result = dict(row)
                    result['knowledge_points'] = json.loads(result.get('knowledge_points', '[]'))
                    results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"搜索SQL示例失败: {e}")
            return []

    def get_exercises_by_chapter(self, chapter: str, limit: int = 100) -> List[Dict]:
        """按章节获取练习题
        
        Args:
            chapter: 章节名称
            limit: 返回结果数量限制
            
        Returns:
            练习题列表
        """
        try:
            sql = """
            SELECT * FROM exercises
            WHERE chapter = ?
            ORDER BY id
            LIMIT ?
            """
            
            self.cursor.execute(sql, (chapter, limit))
            rows = self.cursor.fetchall()
            
            results = []
            for row in rows:
                result = dict(row)
                result['knowledge_points'] = json.loads(result.get('knowledge_points', '[]'))
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"获取练习题失败: {e}")
            return []

    def get_sql_examples_by_category(self, category: str, limit: int = 100) -> List[Dict]:
        """按类别获取SQL示例
        
        Args:
            category: SQL类别
            limit: 返回结果数量限制
            
        Returns:
            SQL示例列表
        """
        try:
            sql = """
            SELECT * FROM sql_examples
            WHERE category = ?
            ORDER BY id
            LIMIT ?
            """
            
            self.cursor.execute(sql, (category, limit))
            rows = self.cursor.fetchall()
            
            results = []
            for row in rows:
                result = dict(row)
                result['knowledge_points'] = json.loads(result.get('knowledge_points', '[]'))
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"获取SQL示例失败: {e}")
            return []

    def get_statistics(self) -> Dict:
        """获取数据库统计信息
        
        Returns:
            统计信息字典
        """
        try:
            # 练习题统计
            self.cursor.execute("SELECT COUNT(*) FROM exercises")
            exercise_count = self.cursor.fetchone()[0]
            
            # SQL示例统计
            self.cursor.execute("SELECT COUNT(*) FROM sql_examples")
            sql_example_count = self.cursor.fetchone()[0]
            
            # 章节分布
            self.cursor.execute("SELECT chapter, COUNT(*) FROM exercises GROUP BY chapter")
            exercise_chapters = {row[0]: row[1] for row in self.cursor.fetchall()}
            
            # 类别分布
            self.cursor.execute("SELECT category, COUNT(*) FROM sql_examples GROUP BY category")
            sql_categories = {row[0]: row[1] for row in self.cursor.fetchall()}
            
            return {
                'exercise_count': exercise_count,
                'sql_example_count': sql_example_count,
                'exercise_chapters': exercise_chapters,
                'sql_categories': sql_categories,
                'total': exercise_count + sql_example_count
            }
            
        except Exception as e:
            logger.error(f"获取统计信息失败: {e}")
            return {}

    def close(self):
        """关闭数据库连接"""
        if self.connection:
            self.connection.close()
            logger.info("数据库连接已关闭")
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.close()


# 便捷函数
def get_exercise_sql_db(db_path: Optional[str] = None) -> ExerciseSQLDBManager:
    """获取练习题和SQL示例数据库管理器实例
    
    Args:
        db_path: 数据库文件路径
        
    Returns:
        数据库管理器实例
    """
    return ExerciseSQLDBManager(db_path)


if __name__ == "__main__":
    # 测试代码
    print("=" * 80)
    print("练习题和SQL示例数据库测试")
    print("=" * 80)
    
    try:
        with ExerciseSQLDBManager() as db:
            # 添加测试练习题
            exercise = Exercise(
                chapter="第3章 SQL基础",
                exercise_type="sql_write",
                question_text="编写SQL语句查询所有学生的姓名和年龄",
                answer="SELECT name, age FROM students",
                solution_sql="SELECT name, age FROM students",
                hints="使用SELECT语句",
                difficulty="easy",
                knowledge_points=["SELECT语句", "基本查询"],
                source_file="test.pdf"
            )
            
            exercise_id = db.add_exercise(exercise)
            print(f"添加练习题成功，ID: {exercise_id}")
            
            # 添加测试SQL示例
            sql_example = SQLExample(
                chapter="第3章 SQL基础",
                category="select",
                sql_text="SELECT * FROM students WHERE age > 18",
                description="查询年龄大于18岁的学生",
                explanation="使用WHERE子句进行条件筛选",
                difficulty="easy",
                knowledge_points=["SELECT语句", "WHERE子句", "条件筛选"],
                source_file="test.pdf"
            )
            
            example_id = db.add_sql_example(sql_example)
            print(f"添加SQL示例成功，ID: {example_id}")
            
            # 搜索测试
            print("\n搜索练习题:")
            exercises = db.search_exercises("学生", limit=5)
            for i, ex in enumerate(exercises, 1):
                print(f"  {i}. {ex['question_text'][:50]}...")
            
            print("\n搜索SQL示例:")
            sql_examples = db.search_sql_examples("SELECT", limit=5)
            for i, ex in enumerate(sql_examples, 1):
                print(f"  {i}. {ex['sql_text'][:50]}...")
            
            # 统计信息
            print("\n数据库统计:")
            stats = db.get_statistics()
            print(f"  练习题数量: {stats['exercise_count']}")
            print(f"  SQL示例数量: {stats['sql_example_count']}")
            print(f"  总计: {stats['total']}")
    
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("测试完成")
    print("=" * 80)
