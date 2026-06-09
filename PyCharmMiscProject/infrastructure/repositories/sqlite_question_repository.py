from typing import List, Optional
from domain.entities.question import QuestionEntity
from domain.repositories.question_repository import QuestionRepository
from datetime import datetime
import json
import sqlite3
import os


class SQLiteQuestionRepository(QuestionRepository):
    """基于SQLite的问题仓库实现"""
    
    def __init__(self, db_path: str = None):
        if db_path is None:
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            db_path = os.path.join(project_root, "database_tutor.db")
        self.db_path = db_path
        self._ensure_table_exists()
    
    def _ensure_table_exists(self):
        """确保questions表存在"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 确保使用UTF-8编码
        conn.text_factory = str
        
        create_table_query = """
        CREATE TABLE IF NOT EXISTS questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            sources TEXT,
            session_id TEXT NOT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL
        )
        """
        
        try:
            cursor.execute(create_table_query)
            # 创建索引
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_student_id ON questions(student_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_session_id ON questions(session_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_created_at ON questions(created_at)")
            conn.commit()
            print("[SQLite] questions表创建成功")
        except Exception as e:
            print(f"[SQLite] 创建questions表失败: {e}")
            conn.rollback()
        finally:
            conn.close()
    
    def save(self, question: QuestionEntity) -> QuestionEntity:
        """保存问题信息"""
        conn = sqlite3.connect(self.db_path)
        # 确保使用UTF-8编码
        conn.text_factory = lambda x: x.decode('utf-8') if isinstance(x, bytes) else str(x)
        cursor = conn.cursor()
        
        try:
            if question.id:
                # 更新现有问题
                query = """
                    UPDATE questions 
                    SET question = ?, answer = ?, sources = ?, 
                        session_id = ?, updated_at = ?
                    WHERE id = ?
                """
                sources_json = json.dumps(question.sources) if question.sources else None
                params = (
                    question.question,
                    question.answer,
                    sources_json,
                    question.session_id,
                    datetime.now(),
                    question.id
                )
                cursor.execute(query, params)
            else:
                # 插入新问题
                query = """
                    INSERT INTO questions 
                    (student_id, question, answer, sources, session_id, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """
                sources_json = json.dumps(question.sources) if question.sources else None
                params = (
                    question.student_id,
                    question.question,
                    question.answer,
                    sources_json,
                    question.session_id,
                    datetime.now(),
                    datetime.now()
                )
                cursor.execute(query, params)
                question.id = cursor.lastrowid
            
            conn.commit()
            return question
        finally:
            conn.close()
    
    def get_by_id(self, question_id: int) -> Optional[QuestionEntity]:
        """根据问题ID获取问题信息"""
        conn = sqlite3.connect(self.db_path)
        # 确保使用UTF-8编码
        conn.text_factory = str
        cursor = conn.cursor()
        
        try:
            query = "SELECT * FROM questions WHERE id = ?"
            cursor.execute(query, (question_id,))
            result = cursor.fetchone()
            
            if result:
                data = {
                    'id': result[0],
                    'student_id': result[1],
                    'question': result[2],
                    'answer': result[3],
                    'sources': result[4],
                    'session_id': result[5],
                    'created_at': result[6],
                    'updated_at': result[7]
                }
                return self._from_dict(data)
            return None
        finally:
            conn.close()
    
    def get_by_student_id(self, student_id: str) -> List[QuestionEntity]:
        """根据学生ID获取问题列表"""
        conn = sqlite3.connect(self.db_path)
        # 确保使用UTF-8编码
        conn.text_factory = str
        cursor = conn.cursor()
        
        try:
            query = "SELECT * FROM questions WHERE student_id = ? ORDER BY created_at DESC"
            cursor.execute(query, (student_id,))
            results = cursor.fetchall()
            
            questions = []
            for result in results:
                data = {
                    'id': result[0],
                    'student_id': result[1],
                    'question': result[2],
                    'answer': result[3],
                    'sources': result[4],
                    'session_id': result[5],
                    'created_at': result[6],
                    'updated_at': result[7]
                }
                questions.append(self._from_dict(data))
            return questions
        finally:
            conn.close()
    
    def get_by_session_id(self, session_id: str) -> List[QuestionEntity]:
        """根据会话ID获取问题列表"""
        conn = sqlite3.connect(self.db_path)
        # 确保使用UTF-8编码
        conn.text_factory = str
        cursor = conn.cursor()
        
        try:
            query = "SELECT * FROM questions WHERE session_id = ? ORDER BY created_at DESC"
            cursor.execute(query, (session_id,))
            results = cursor.fetchall()
            
            questions = []
            for result in results:
                data = {
                    'id': result[0],
                    'student_id': result[1],
                    'question': result[2],
                    'answer': result[3],
                    'sources': result[4],
                    'session_id': result[5],
                    'created_at': result[6],
                    'updated_at': result[7]
                }
                questions.append(self._from_dict(data))
            return questions
        finally:
            conn.close()
    
    def update(self, question: QuestionEntity) -> QuestionEntity:
        """更新问题信息"""
        return self.save(question)
    
    def delete(self, question_id: int) -> bool:
        """删除问题信息"""
        conn = sqlite3.connect(self.db_path)
        # 确保使用UTF-8编码
        conn.text_factory = str
        cursor = conn.cursor()
        
        try:
            query = "DELETE FROM questions WHERE id = ?"
            cursor.execute(query, (question_id,))
            affected_rows = cursor.rowcount
            conn.commit()
            return affected_rows > 0
        finally:
            conn.close()
    
    def _from_dict(self, data: dict) -> QuestionEntity:
        """从字典创建QuestionEntity"""
        sources = None
        if data.get('sources'):
            try:
                sources = json.loads(data['sources'])
            except Exception:
                sources = None
        
        # 转换日期时间字符串为datetime对象
        created_at = data.get('created_at')
        if isinstance(created_at, str):
            try:
                created_at = datetime.fromisoformat(created_at)
            except Exception:
                created_at = None
        
        updated_at = data.get('updated_at')
        if isinstance(updated_at, str):
            try:
                updated_at = datetime.fromisoformat(updated_at)
            except Exception:
                updated_at = None
        
        return QuestionEntity(
            id=data.get('id'),
            student_id=data.get('student_id'),
            question=data.get('question'),
            answer=data.get('answer'),
            sources=sources,
            session_id=data.get('session_id'),
            created_at=created_at,
            updated_at=updated_at
        )
