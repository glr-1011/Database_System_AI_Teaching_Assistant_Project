from typing import List, Optional
from abc import ABC, abstractmethod
from domain.entities.question_practice_history import QuestionPracticeHistoryEntity

class QuestionPracticeHistoryRepository(ABC):
    """题目练习历史记录仓储接口"""
    
    @abstractmethod
    def save(self, history: QuestionPracticeHistoryEntity) -> QuestionPracticeHistoryEntity:
        """保存题目练习历史记录"""
        pass
    
    @abstractmethod
    def get_by_id(self, history_id: int) -> Optional[QuestionPracticeHistoryEntity]:
        """根据ID获取历史记录"""
        pass
    
    @abstractmethod
    def get_by_student_id(self, student_id: str, page: int = 1, page_size: int = 20) -> List[QuestionPracticeHistoryEntity]:
        """获取学生的题目练习历史记录（支持分页）"""
        pass
    
    @abstractmethod
    def delete_by_id(self, history_id: int) -> bool:
        """删除单条历史记录"""
        pass
    
    @abstractmethod
    def delete_by_student_id(self, student_id: str) -> int:
        """删除学生的所有历史记录"""
        pass