from typing import List, Optional, Dict, Any
from datetime import datetime

from domain.entities.question_practice_history import QuestionPracticeHistoryEntity
from domain.repositories.question_practice_history_repository import QuestionPracticeHistoryRepository
from infrastructure.database.mysql.mysql_manager import MySQLManager


class MySQLQuestionPracticeHistoryRepository(QuestionPracticeHistoryRepository):
    """题目练习历史记录仓储MySQL实现"""
    
    def __init__(self, mysql_manager: MySQLManager):
        self.mysql_manager = mysql_manager
        self._create_table()
    
    def _create_table(self):
        """创建题目练习历史记录表"""
        create_table_query = """
        CREATE TABLE IF NOT EXISTS question_practice_history (
            id INT AUTO_INCREMENT PRIMARY KEY,
            student_id VARCHAR(64) NOT NULL,
            question TEXT NOT NULL,
            question_type VARCHAR(32),
            user_answer TEXT,
            correct_answer TEXT,
            is_correct BOOLEAN,
            score INT,
            evaluation TEXT,
            created_at DATETIME NOT NULL,
            INDEX idx_student_id (student_id),
            INDEX idx_created_at (created_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
        """
        self.mysql_manager.execute_query(create_table_query)
    
    def save(self, history: QuestionPracticeHistoryEntity) -> QuestionPracticeHistoryEntity:
        """保存题目练习历史记录"""
        if not history.created_at:
            history.created_at = datetime.now()
        
        if history.id:
            # 更新
            update_query = """
            UPDATE question_practice_history 
            SET question = %s, question_type = %s, user_answer = %s, 
                correct_answer = %s, is_correct = %s, score = %s, evaluation = %s
            WHERE id = %s
            """
            params = (
                history.question, history.question_type, history.user_answer,
                history.correct_answer, history.is_correct, history.score, 
                history.evaluation, history.id
            )
            result = self.mysql_manager.execute_query(update_query, params)
            if result and hasattr(result, 'rowcount') and result.rowcount > 0:
                return history
            return None
        else:
            # 插入
            insert_query = """
            INSERT INTO question_practice_history 
            (student_id, question, question_type, user_answer, correct_answer, 
             is_correct, score, evaluation, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """
            params = (
                history.student_id, history.question, history.question_type,
                history.user_answer, history.correct_answer, history.is_correct,
                history.score, history.evaluation, history.created_at
            )
            result = self.mysql_manager.execute_query(insert_query, params)
            if result and hasattr(result, 'lastrowid'):
                history.id = result.lastrowid
                return history
            return None
    
    def get_by_id(self, history_id: int) -> Optional[QuestionPracticeHistoryEntity]:
        """根据ID获取题目练习历史记录"""
        query = "SELECT * FROM question_practice_history WHERE id = %s"
        result = self.mysql_manager.execute_query(query, (history_id,))
        if result and len(result) > 0:
            row = result[0]
            return QuestionPracticeHistoryEntity(
                id=row.get('id'),
                student_id=row.get('student_id'),
                question=row.get('question'),
                question_type=row.get('question_type'),
                user_answer=row.get('user_answer'),
                correct_answer=row.get('correct_answer'),
                is_correct=bool(row.get('is_correct', False)),
                score=row.get('score'),
                evaluation=row.get('evaluation'),
                created_at=row.get('created_at')
            )
        return None
    
    def get_by_student_id(self, student_id: str, page: int = 1, page_size: int = 20) -> List[QuestionPracticeHistoryEntity]:
        """获取学生的题目练习历史记录（支持分页）"""
        offset = (page - 1) * page_size
        query = """
        SELECT * FROM question_practice_history 
        WHERE student_id = %s 
        ORDER BY created_at DESC 
        LIMIT %s OFFSET %s
        """
        result = self.mysql_manager.execute_query(query, (student_id, page_size, offset))
        history_list = []
        if result:
            for row in result:
                history_list.append(QuestionPracticeHistoryEntity(
                    id=row.get('id'),
                    student_id=row.get('student_id'),
                    question=row.get('question'),
                    question_type=row.get('question_type'),
                    user_answer=row.get('user_answer'),
                    correct_answer=row.get('correct_answer'),
                    is_correct=bool(row.get('is_correct', False)),
                    score=row.get('score'),
                    evaluation=row.get('evaluation'),
                    created_at=row.get('created_at')
                ))
        return history_list
    
    def delete_by_id(self, history_id: int) -> bool:
        """删除单条历史记录"""
        query = "DELETE FROM question_practice_history WHERE id = %s"
        result = self.mysql_manager.execute_query(query, (history_id,))
        return result and hasattr(result, 'rowcount') and result.rowcount > 0
    
    def delete_by_student_id(self, student_id: str) -> int:
        """删除学生的所有历史记录"""
        query = "DELETE FROM question_practice_history WHERE student_id = %s"
        result = self.mysql_manager.execute_query(query, (student_id,))
        return result.rowcount if hasattr(result, 'rowcount') else 0