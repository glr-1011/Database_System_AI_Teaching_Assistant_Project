from typing import List, Optional
from domain.entities.question import QuestionEntity
from domain.repositories.question_repository import QuestionRepository
from infrastructure.database.mysql.mysql_manager import MySQLManager
from datetime import datetime
import json


class MySQLQuestionRepository(QuestionRepository):
    """基于MySQL的问题仓库实现"""
    
    def __init__(self, mysql_manager: MySQLManager):
        self.mysql_manager = mysql_manager
        self._ensure_table_exists()
    
    def _ensure_table_exists(self):
        """确保questions表存在"""
        create_table_query = """
        CREATE TABLE IF NOT EXISTS questions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            student_id VARCHAR(50) NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            sources JSON,
            session_id VARCHAR(100) NOT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            INDEX idx_student_id (student_id),
            INDEX idx_session_id (session_id),
            INDEX idx_created_at (created_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """
        self.mysql_manager.execute_query(create_table_query)
    
    def save(self, question: QuestionEntity) -> QuestionEntity:
        """保存问题信息"""
        if question.id:
            # 更新现有问题
            query = """
                UPDATE questions 
                SET question = %s, answer = %s, sources = %s, 
                    session_id = %s, updated_at = %s
                WHERE id = %s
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
            self.mysql_manager.execute_query(query, params)
            return question
        else:
            # 插入新问题
            query = """
                INSERT INTO questions 
                (student_id, question, answer, sources, session_id, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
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
            result = self.mysql_manager.execute_query(query, params)
            if result:
                question.id = result[0]['lastrowid']
            return question
    
    def get_by_id(self, question_id: int) -> Optional[QuestionEntity]:
        """根据问题ID获取问题信息"""
        query = "SELECT * FROM questions WHERE id = %s"
        result = self.mysql_manager.execute_query(query, (question_id,))
        if result and len(result) > 0:
            return self._from_dict(result[0])
        return None
    
    def get_by_student_id(self, student_id: str) -> List[QuestionEntity]:
        """根据学生ID获取问题列表"""
        query = "SELECT * FROM questions WHERE student_id = %s ORDER BY created_at DESC"
        result = self.mysql_manager.execute_query(query, (student_id,))
        return [self._from_dict(item) for item in result] if result else []
    
    def get_by_session_id(self, session_id: str) -> List[QuestionEntity]:
        """根据会话ID获取问题列表"""
        query = "SELECT * FROM questions WHERE session_id = %s ORDER BY created_at DESC"
        result = self.mysql_manager.execute_query(query, (session_id,))
        return [self._from_dict(item) for item in result] if result else []
    
    def update(self, question: QuestionEntity) -> QuestionEntity:
        """更新问题信息"""
        return self.save(question)
    
    def delete(self, question_id: int) -> bool:
        """删除问题信息"""
        query = "DELETE FROM questions WHERE id = %s"
        result = self.mysql_manager.execute_query(query, (question_id,))
        return result is not None and len(result) > 0 and result[0]['rowcount'] > 0
    
    def _from_dict(self, data: dict) -> QuestionEntity:
        """从字典创建QuestionEntity"""
        sources = None
        if data.get('sources'):
            try:
                sources = json.loads(data['sources'])
            except Exception:
                sources = None
        
        return QuestionEntity(
            id=data.get('id'),
            student_id=data.get('student_id'),
            question=data.get('question'),
            answer=data.get('answer'),
            sources=sources,
            session_id=data.get('session_id'),
            created_at=data.get('created_at'),
            updated_at=data.get('updated_at')
        )
