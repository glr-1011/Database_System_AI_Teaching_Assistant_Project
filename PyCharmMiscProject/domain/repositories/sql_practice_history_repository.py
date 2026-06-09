from typing import List, Optional
from domain.entities.sql_practice_history import SQLPracticeHistoryEntity


class SQLPracticeHistoryRepository:
    """SQL练习历史记录仓储接口"""
    
    def save(self, history: SQLPracticeHistoryEntity) -> SQLPracticeHistoryEntity:
        """保存SQL练习历史记录"""
        pass
    
    def get_by_id(self, history_id: int) -> Optional[SQLPracticeHistoryEntity]:
        """根据ID获取历史记录"""
        pass
    
    def get_by_student_id(self, student_id: str, page: int = 1, page_size: int = 20) -> List[SQLPracticeHistoryEntity]:
        """根据学生ID获取历史记录列表（支持分页）"""
        pass
    
    def delete_by_id(self, history_id: int) -> bool:
        """根据ID删除历史记录"""
        pass
    
    def delete_by_student_id(self, student_id: str) -> int:
        """删除学生的所有历史记录，返回删除的数量"""
        pass