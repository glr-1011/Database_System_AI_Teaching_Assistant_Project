from abc import ABC, abstractmethod
from typing import List, Optional
from domain.entities.question_item import QuestionItemEntity


class QuestionItemRepository(ABC):
    """题目仓库接口"""
    
    @abstractmethod
    def save(self, question_item: QuestionItemEntity) -> QuestionItemEntity:
        """保存题目信息"""
        pass
    
    @abstractmethod
    def get_by_id(self, question_item_id: int) -> Optional[QuestionItemEntity]:
        """根据题目ID获取题目信息"""
        pass
    
    @abstractmethod
    def get_by_student_id(self, student_id: str) -> List[QuestionItemEntity]:
        """根据学生ID获取题目列表"""
        pass
    
    @abstractmethod
    def get_by_type(self, question_type: str) -> List[QuestionItemEntity]:
        """根据题目类型获取题目列表"""
        pass
    
    @abstractmethod
    def get_by_chapter(self, chapter: int) -> List[QuestionItemEntity]:
        """根据章节获取题目列表"""
        pass
    
    @abstractmethod
    def update(self, question_item: QuestionItemEntity) -> QuestionItemEntity:
        """更新题目信息"""
        pass
    
    @abstractmethod
    def delete(self, question_item_id: int) -> bool:
        """删除题目信息"""
        pass