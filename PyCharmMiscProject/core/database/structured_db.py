import mysql.connector
import sqlite3
import json
import os
from typing import Dict, List, Optional
from config.database_config import DatabaseConfig


class StructuredDBManager:
    """结构化数据库管理器
    
    负责MySQL数据库的操作，包括：
    1. 表的创建
    2. 练习题的CRUD操作
    3. SQL示例的CRUD操作
    
    支持MySQL和SQLite两种数据库，当MySQL连接失败时自动切换到SQLite
    """
    
    def __init__(self, use_sqlite: bool = False, sqlite_path: Optional[str] = None):
        """初始化数据库管理器
        
        Args:
            use_sqlite: 是否强制使用SQLite
            sqlite_path: SQLite数据库文件路径
        """
        self.use_sqlite = use_sqlite
        self.sqlite_path = sqlite_path or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'structured_data.db')
        self.config = DatabaseConfig.get_mysql_config()
        self.connection = None
        self.cursor = None
        self.db_type = None
        self._connect()
        self._create_tables()
    
    def _connect(self):
        """连接数据库"""
        if self.use_sqlite:
            self._connect_sqlite()
        else:
            try:
                self._connect_mysql()
            except Exception as e:
                print(f"MySQL连接失败: {str(e)}")
                print("自动切换到SQLite...")
                self._connect_sqlite()
    
    def _connect_mysql(self):
        """连接MySQL数据库"""
        try:
            self.connection = mysql.connector.connect(**self.config)
            self.cursor = self.connection.cursor()
            self.db_type = 'mysql'
            print(f"[INFO] MySQL数据库连接成功")
        except Exception as e:
            print(f"[ERROR] MySQL数据库连接失败: {str(e)}")
            raise
    
    def _connect_sqlite(self):
        """连接SQLite数据库"""
        try:
            # 添加 check_same_thread=False 以支持多线程访问
            self.connection = sqlite3.connect(self.sqlite_path, check_same_thread=False)
            self.cursor = self.connection.cursor()
            self.db_type = 'sqlite'
            print(f"[INFO] SQLite数据库连接成功: {self.sqlite_path}")
        except Exception as e:
            print(f"[ERROR] SQLite数据库连接失败: {str(e)}")
            raise
    
    def _create_tables(self):
        """创建必要的表"""
        try:
            if self.db_type == 'mysql':
                self._create_mysql_tables()
            elif self.db_type == 'sqlite':
                self._create_sqlite_tables()
            
            self.connection.commit()
            print("[INFO] 数据库表创建成功")
            
        except Exception as e:
            print(f"[ERROR] 创建表失败: {str(e)}")
            self.connection.rollback()
    
    def _create_mysql_tables(self):
        """创建MySQL表"""
        # 创建练习题表
        exercises_table = """
        CREATE TABLE IF NOT EXISTS exercises (
            id INT AUTO_INCREMENT PRIMARY KEY,
            chapter VARCHAR(255) NOT NULL,
            exercise_type ENUM('fill_blank', 'sql_write') NOT NULL,
            question_text TEXT NOT NULL,
            answer TEXT,
            solution_sql TEXT,
            hints TEXT,
            difficulty ENUM('easy', 'medium', 'hard') DEFAULT 'medium',
            knowledge_points JSON,
            source_file VARCHAR(500),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_chapter (chapter),
            INDEX idx_exercise_type (exercise_type),
            FULLTEXT idx_question (question_text)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        """
        
        # 创建SQL示例表
        sql_examples_table = """
        CREATE TABLE IF NOT EXISTS sql_examples (
            id INT AUTO_INCREMENT PRIMARY KEY,
            chapter VARCHAR(255) NOT NULL,
            category ENUM('example', 'exercise', 'solution') NOT NULL,
            sql_text TEXT NOT NULL,
            description TEXT,
            difficulty ENUM('easy', 'medium', 'hard'),
            tags JSON,
            source_file VARCHAR(500),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_chapter (chapter),
            INDEX idx_category (category),
            FULLTEXT idx_sql (sql_text)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        """
        
        self.cursor.execute(exercises_table)
        self.cursor.execute(sql_examples_table)
    
    def _create_sqlite_tables(self):
        """创建SQLite表"""
        # 创建练习题表
        exercises_table = """
        CREATE TABLE IF NOT EXISTS exercises (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chapter TEXT NOT NULL,
            exercise_type TEXT NOT NULL CHECK(exercise_type IN ('fill_blank', 'sql_write')),
            question_text TEXT NOT NULL,
            answer TEXT,
            solution_sql TEXT,
            hints TEXT,
            difficulty TEXT DEFAULT 'medium' CHECK(difficulty IN ('easy', 'medium', 'hard')),
            knowledge_points TEXT,
            source_file TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
        
        # 创建SQL示例表
        sql_examples_table = """
        CREATE TABLE IF NOT EXISTS sql_examples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chapter TEXT NOT NULL,
            category TEXT NOT NULL CHECK(category IN ('example', 'exercise', 'solution')),
            sql_text TEXT NOT NULL,
            description TEXT,
            difficulty TEXT CHECK(difficulty IN ('easy', 'medium', 'hard')),
            tags TEXT,
            source_file TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
        
        self.cursor.execute(exercises_table)
        self.cursor.execute(sql_examples_table)
        
        # 创建索引
        self.cursor.execute("CREATE INDEX IF NOT EXISTS idx_exercises_chapter ON exercises(chapter);")
        self.cursor.execute("CREATE INDEX IF NOT EXISTS idx_exercises_type ON exercises(exercise_type);")
        self.cursor.execute("CREATE INDEX IF NOT EXISTS idx_sql_examples_chapter ON sql_examples(chapter);")
        self.cursor.execute("CREATE INDEX IF NOT EXISTS idx_sql_examples_category ON sql_examples(category);")
    
    def add_exercise(self, chapter: str, exercise_type: str, question_text: str,
                     answer: Optional[str] = None, solution_sql: Optional[str] = None,
                     hints: Optional[str] = None, difficulty: str = 'medium',
                     knowledge_points: Optional[Dict] = None, source_file: Optional[str] = None) -> int:
        """添加练习题
        
        Args:
            chapter: 章节
            exercise_type: 练习题类型
            question_text: 问题文本
            answer: 答案
            solution_sql: 解决方案SQL
            hints: 提示
            difficulty: 难度
            knowledge_points: 知识点
            source_file: 源文件
            
        Returns:
            练习题ID
        """
        try:
            knowledge_points_json = json.dumps(knowledge_points) if knowledge_points else None
            
            if self.db_type == 'mysql':
                query = """
                INSERT INTO exercises (chapter, exercise_type, question_text, answer, solution_sql, 
                                      hints, difficulty, knowledge_points, source_file)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """
                values = (
                    chapter, exercise_type, question_text, answer, solution_sql,
                    hints, difficulty, knowledge_points_json, source_file
                )
            else:  # sqlite
                query = """
                INSERT INTO exercises (chapter, exercise_type, question_text, answer, solution_sql, 
                                      hints, difficulty, knowledge_points, source_file)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """
                values = (
                    chapter, exercise_type, question_text, answer, solution_sql,
                    hints, difficulty, knowledge_points_json, source_file
                )
            
            self.cursor.execute(query, values)
            self.connection.commit()
            
            return self.cursor.lastrowid
            
        except Exception as e:
            print(f"[ERROR] 添加练习题失败: {str(e)}")
            self.connection.rollback()
            raise

    def add_sql_example(self, chapter: str, category: str, sql_text: str,
                       description: Optional[str] = None, difficulty: Optional[str] = None,
                       tags: Optional[List[str]] = None, source_file: Optional[str] = None) -> int:
        """添加SQL示例
        
        Args:
            chapter: 章节
            category: 类别
            sql_text: SQL文本
            description: 描述
            difficulty: 难度
            tags: 标签
            source_file: 源文件
            
        Returns:
            SQL示例ID
        """
        try:
            tags_json = json.dumps(tags) if tags else None
            
            if self.db_type == 'mysql':
                query = """
                INSERT INTO sql_examples (chapter, category, sql_text, description, 
                                         difficulty, tags, source_file)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """
                values = (
                    chapter, category, sql_text, description, difficulty,
                    tags_json, source_file
                )
            else:  # sqlite
                query = """
                INSERT INTO sql_examples (chapter, category, sql_text, description, 
                                         difficulty, tags, source_file)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """
                values = (
                    chapter, category, sql_text, description, difficulty,
                    tags_json, source_file
                )
            
            self.cursor.execute(query, values)
            self.connection.commit()
            
            return self.cursor.lastrowid
            
        except Exception as e:
            print(f"[ERROR] 添加SQL示例失败: {str(e)}")
            self.connection.rollback()
            raise
    
    def get_exercises(self, chapter: Optional[str] = None, 
                     exercise_type: Optional[str] = None, 
                     limit: int = 100) -> List[Dict]:
        """获取练习题
        
        Args:
            chapter: 章节
            exercise_type: 练习题类型
            limit: 限制数量
            
        Returns:
            练习题列表
        """
        try:
            query = "SELECT * FROM exercises WHERE 1=1"
            params = []
            
            if chapter:
                query += " AND chapter = %s"
                params.append(chapter)
            
            if exercise_type:
                query += " AND exercise_type = %s"
                params.append(exercise_type)
            
            query += f" LIMIT {limit}"
            
            self.cursor.execute(query, params)
            results = self.cursor.fetchall()
            
            exercises = []
            for row in results:
                exercise = {
                    'id': row[0],
                    'chapter': row[1],
                    'exercise_type': row[2],
                    'question_text': row[3],
                    'answer': row[4],
                    'solution_sql': row[5],
                    'hints': row[6],
                    'difficulty': row[7],
                    'knowledge_points': json.loads(row[8]) if row[8] else None,
                    'source_file': row[9],
                    'created_at': row[10]
                }
                exercises.append(exercise)
            
            return exercises
            
        except Exception as e:
            print(f"获取练习题失败: {str(e)}")
            return []
    
    def search_exercises(self, keyword: str, limit: int = 20) -> List[Dict]:
        """搜索练习题
        
        Args:
            keyword: 关键词
            limit: 限制数量
            
        Returns:
            练习题列表
        """
        try:
            # 使用独立cursor避免线程安全问题
            cursor = self.connection.cursor()
            
            if self.db_type == 'mysql':
                query = """
                SELECT * FROM exercises 
                WHERE MATCH(question_text) AGAINST(%s IN NATURAL LANGUAGE MODE)
                LIMIT %s
                """
                cursor.execute(query, (keyword, limit))
            else:  # sqlite
                query = """
                SELECT * FROM exercises 
                WHERE question_text LIKE ?
                LIMIT ?
                """
                cursor.execute(query, (f'%{keyword}%', limit))
            
            results = cursor.fetchall()
            cursor.close()
            
            exercises = []
            for row in results:
                exercise = {
                    'id': row[0],
                    'chapter': row[1],
                    'exercise_type': row[2],
                    'question_text': row[3],
                    'answer': row[4],
                    'solution_sql': row[5],
                    'hints': row[6],
                    'difficulty': row[7],
                    'knowledge_points': json.loads(row[8]) if row[8] else None,
                    'source_file': row[9],
                    'created_at': row[10]
                }
                exercises.append(exercise)
            
            return exercises
            
        except Exception as e:
            print(f"[ERROR] 搜索练习题失败: {str(e)}")
            return []
    
    def get_sql_examples(self, chapter: Optional[str] = None, 
                        category: Optional[str] = None, 
                        limit: int = 100) -> List[Dict]:
        """获取SQL示例
        
        Args:
            chapter: 章节
            category: 类别
            limit: 限制数量
            
        Returns:
            SQL示例列表
        """
        try:
            # 使用独立cursor避免线程安全问题
            cursor = self.connection.cursor()
            
            query = "SELECT * FROM sql_examples WHERE 1=1"
            params = []
            
            if chapter:
                query += " AND chapter = %s"
                params.append(chapter)
            
            if category:
                query += " AND category = %s"
                params.append(category)
            
            query += f" LIMIT {limit}"
            
            cursor.execute(query, params)
            results = cursor.fetchall()
            cursor.close()
            
            examples = []
            for row in results:
                example = {
                    'id': row[0],
                    'chapter': row[1],
                    'category': row[2],
                    'sql_text': row[3],
                    'description': row[4],
                    'difficulty': row[5],
                    'tags': json.loads(row[6]) if row[6] else None,
                    'source_file': row[7],
                    'created_at': row[8]
                }
                examples.append(example)
            
            return examples
            
        except Exception as e:
            print(f"获取SQL示例失败: {str(e)}")
            return []
    
    def search_sql_examples(self, keyword: str, limit: int = 20) -> List[Dict]:
        """搜索SQL示例
        
        Args:
            keyword: 关键词
            limit: 限制数量
            
        Returns:
            SQL示例列表
        """
        try:
            # 使用独立cursor避免线程安全问题
            cursor = self.connection.cursor()
            
            if self.db_type == 'mysql':
                query = """
                SELECT * FROM sql_examples 
                WHERE MATCH(sql_text) AGAINST(%s IN NATURAL LANGUAGE MODE)
                LIMIT %s
                """
                cursor.execute(query, (keyword, limit))
            else:  # sqlite
                query = """
                SELECT * FROM sql_examples 
                WHERE sql_text LIKE ?
                LIMIT ?
                """
                cursor.execute(query, (f'%{keyword}%', limit))
            
            results = cursor.fetchall()
            cursor.close()
            
            examples = []
            for row in results:
                example = {
                    'id': row[0],
                    'chapter': row[1],
                    'category': row[2],
                    'sql_text': row[3],
                    'description': row[4],
                    'difficulty': row[5],
                    'tags': json.loads(row[6]) if row[6] else None,
                    'source_file': row[7],
                    'created_at': row[8]
                }
                examples.append(example)
            
            return examples
            
        except Exception as e:
            print(f"[ERROR] 搜索SQL示例失败: {str(e)}")
            return []
    
    def close(self):
        """关闭数据库连接"""
        if self.cursor:
            self.cursor.close()
        if self.connection:
            self.connection.close()
        print(f"[INFO] {self.db_type.upper()}数据库连接已关闭")


if __name__ == "__main__":
    # 测试代码
    db = StructuredDBManager()
    
    # 测试添加练习题
    try:
        exercise_id = db.add_exercise(
            chapter="第三章",
            exercise_type="sql_write",
            question_text="查询所有员工信息",
            answer="SELECT * FROM employees;",
            solution_sql="SELECT * FROM employees;",
            difficulty="easy",
            source_file="test.pdf"
        )
        print(f"添加练习题成功，ID: {exercise_id}")
    except Exception as e:
        print(f"测试失败: {str(e)}")
    
    # 测试添加SQL示例
    try:
        example_id = db.add_sql_example(
            chapter="SQL基础",
            category="example",
            sql_text="SELECT * FROM employees WHERE age > 30;",
            description="查询年龄大于30的员工",
            difficulty="easy",
            tags=["SELECT", "WHERE"],
            source_file="example.sql"
        )
        print(f"添加SQL示例成功，ID: {example_id}")
    except Exception as e:
        print(f"测试失败: {str(e)}")
    
    # 测试获取练习题
    exercises = db.get_exercises(limit=5)
    print(f"获取到 {len(exercises)} 个练习题")
    
    # 测试搜索练习题
    search_results = db.search_exercises("查询")
    print(f"搜索到 {len(search_results)} 个练习题")
    
    db.close()
