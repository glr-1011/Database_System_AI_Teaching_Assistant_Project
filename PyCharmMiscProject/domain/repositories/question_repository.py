from abc import ABC, abstractmethod
from typing import List, Optional
from domain.entities.question import QuestionEntity


class QuestionRepository(ABC):
    """问题仓库接口"""
    
    @abstractmethod
    def save(self, question: QuestionEntity) -> QuestionEntity:
        """保存问题信息"""
        pass
    
    @abstractmethod
    def get_by_id(self, question_id: int) -> Optional[QuestionEntity]:
        """根据问题ID获取问题信息"""
        pass
    
    @abstractmethod
    def get_by_student_id(self, student_id: str) -> List[QuestionEntity]:
        """根据学生ID获取问题列表"""
        pass
    
    @abstractmethod
    def get_by_session_id(self, session_id: str) -> List[QuestionEntity]:
        """根据会话ID获取问题列表"""
        pass
    
    @abstractmethod
    def update(self, question: QuestionEntity) -> QuestionEntity:
        """更新问题信息"""
        pass
    
    @abstractmethod
    def delete(self, question_id: int) -> bool:
        """删除问题信息"""
        pass
