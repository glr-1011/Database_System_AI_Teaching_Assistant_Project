import sqlite3
from typing import List, Optional
from domain.entities.student import StudentEntity
from domain.repositories.student_repository import StudentRepository
from datetime import datetime
import os


class SQLiteStudentRepository(StudentRepository):
    """基于SQLite的学生仓库实现"""
    
    def __init__(self, db_path: str = None):
        if db_path is None:
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            db_path = os.path.join(project_root, "database_tutor.db")
        
        self.db_path = db_path
        self._init_database()
    
    def _get_connection(self):
        """获取数据库连接"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def _init_database(self):
        """初始化数据库表"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                email TEXT,
                class_name TEXT,
                skill_level TEXT,
                current_chapter INTEGER,
                total_experiments_completed INTEGER DEFAULT 0,
                password TEXT,
                created_at TEXT,
                updated_at TEXT
            )
        """)
        
        conn.commit()
        conn.close()
    
    def save(self, student: StudentEntity) -> StudentEntity:
        """保存学生信息"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        if student.id:
            # 更新现有学生
            cursor.execute("""
                UPDATE students 
                SET name = ?, email = ?, class_name = ?, 
                    skill_level = ?, current_chapter = ?, 
                    total_experiments_completed = ?, updated_at = ?
                WHERE id = ?
            """, (
                student.name,
                student.email,
                student.class_name,
                student.skill_level,
                student.current_chapter,
                student.total_experiments_completed,
                datetime.now().isoformat(),
                student.id
            ))
        else:
            # 插入新学生
            cursor.execute("""
                INSERT INTO students 
                (student_id, name, email, class_name, skill_level, 
                 current_chapter, total_experiments_completed, password, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                student.student_id,
                student.name,
                student.email,
                student.class_name,
                student.skill_level,
                student.current_chapter,
                student.total_experiments_completed,
                student.password,
                datetime.now().isoformat(),
                datetime.now().isoformat()
            ))
            student.id = cursor.lastrowid
        
        conn.commit()
        conn.close()
        return student
    
    def get_by_id(self, student_id: str) -> Optional[StudentEntity]:
        """根据学生ID获取学生信息"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM students WHERE student_id = ?", (student_id,))
        row = cursor.fetchone()
        
        conn.close()
        
        if row:
            return StudentEntity.from_dict(dict(row))
        return None
    
    def get_all(self) -> List[StudentEntity]:
        """获取所有学生信息"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM students ORDER BY created_at DESC")
        rows = cursor.fetchall()
        
        conn.close()
        
        return [StudentEntity.from_dict(dict(row)) for row in rows]
    
    def update(self, student: StudentEntity) -> StudentEntity:
        """更新学生信息"""
        return self.save(student)
    
    def delete(self, student_id: str) -> bool:
        """删除学生信息"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
        affected = cursor.rowcount
        
        conn.commit()
        conn.close()
        
        return affected > 0
