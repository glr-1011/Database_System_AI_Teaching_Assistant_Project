from typing import List, Optional
from domain.entities.sql_practice_history import SQLPracticeHistoryEntity
from domain.repositories.sql_practice_history_repository import SQLPracticeHistoryRepository
from infrastructure.database.mysql.mysql_manager import MySQLManager
from datetime import datetime
import json


class MySQLSQLPracticeHistoryRepository(SQLPracticeHistoryRepository):
    """基于MySQL的SQL练习历史记录仓储实现"""
    
    def __init__(self, mysql_manager: MySQLManager):
        self.mysql_manager = mysql_manager
        self._ensure_table_exists()
    
    def _ensure_table_exists(self):
        """确保sql_practice_history表存在"""
        create_table_query = """
        CREATE TABLE IF NOT EXISTS sql_practice_history (
            id INT AUTO_INCREMENT PRIMARY KEY,
            student_id VARCHAR(50) NOT NULL,
            question TEXT NOT NULL,
            student_sql TEXT NOT NULL,
            correct_sql TEXT,
            evaluation TEXT,
            score DECIMAL(5,2) NOT NULL,
            table_schema JSON,
            created_at DATETIME NOT NULL,
            INDEX idx_student_id (student_id),
            INDEX idx_created_at (created_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """
        self.mysql_manager.execute_query(create_table_query)
    
    def save(self, history: SQLPracticeHistoryEntity) -> SQLPracticeHistoryEntity:
        """保存SQL练习历史记录"""
        if history.id:
            # 更新现有记录
            query = """
                UPDATE sql_practice_history 
                SET question = %s, student_sql = %s, correct_sql = %s, 
                    evaluation = %s, score = %s, table_schema = %s
                WHERE id = %s
            """
            table_schema_json = json.dumps(history.table_schema) if history.table_schema else None
            params = (
                history.question,
                history.student_sql,
                history.correct_sql,
                history.evaluation,
                history.score,
                table_schema_json,
                history.id
            )
            self.mysql_manager.execute_query(query, params)
            return history
        else:
            # 插入新记录
            query = """
                INSERT INTO sql_practice_history 
                (student_id, question, student_sql, correct_sql, evaluation, score, table_schema, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """
            table_schema_json = json.dumps(history.table_schema) if history.table_schema else None
            params = (
                history.student_id,
                history.question,
                history.student_sql,
                history.correct_sql,
                history.evaluation,
                history.score,
                table_schema_json,
                datetime.now()
            )
            result = self.mysql_manager.execute_query(query, params)
            if result:
                history.id = result[0]['lastrowid']
            return history
    
    def get_by_id(self, history_id: int) -> Optional[SQLPracticeHistoryEntity]:
        """根据ID获取历史记录"""
        query = "SELECT * FROM sql_practice_history WHERE id = %s"
        result = self.mysql_manager.execute_query(query, (history_id,))
        if result and len(result) > 0:
            return self._from_dict(result[0])
        return None
    
    def get_by_student_id(self, student_id: str, page: int = 1, page_size: int = 20) -> List[SQLPracticeHistoryEntity]:
        """根据学生ID获取历史记录列表（支持分页）"""
        offset = (page - 1) * page_size
        query = """
            SELECT * FROM sql_practice_history 
            WHERE student_id = %s 
            ORDER BY created_at DESC 
            LIMIT %s OFFSET %s
        """
        result = self.mysql_manager.execute_query(query, (student_id, page_size, offset))
        return [self._from_dict(item) for item in result] if result else []
    
    def delete_by_id(self, history_id: int) -> bool:
        """根据ID删除历史记录"""
        query = "DELETE FROM sql_practice_history WHERE id = %s"
        result = self.mysql_manager.execute_query(query, (history_id,))
        return result is not None and len(result) > 0 and result[0]['rowcount'] > 0
    
    def delete_by_student_id(self, student_id: str) -> int:
        """删除学生的所有历史记录，返回删除的数量"""
        query = "DELETE FROM sql_practice_history WHERE student_id = %s"
        result = self.mysql_manager.execute_query(query, (student_id,))
        if result and len(result) > 0:
            return result[0]['rowcount']
        return 0
    
    def _from_dict(self, data: dict) -> SQLPracticeHistoryEntity:
        """从字典创建SQLPracticeHistoryEntity"""
        table_schema = None
        if data.get('table_schema'):
            try:
                table_schema = json.loads(data['table_schema'])
            except Exception:
                table_schema = None
        
        return SQLPracticeHistoryEntity(
            id=data.get('id'),
            student_id=data.get('student_id'),
            question=data.get('question'),
            student_sql=data.get('student_sql'),
            correct_sql=data.get('correct_sql'),
            evaluation=data.get('evaluation'),
            score=float(data.get('score', 0)),
            table_schema=table_schema,
            created_at=data.get('created_at')
        )