from typing import List, Optional
from domain.entities.question_item import QuestionItemEntity
from domain.repositories.question_item_repository import QuestionItemRepository


class MemoryQuestionItemRepository(QuestionItemRepository):
    """基于内存的题目仓库实现"""
    
    def __init__(self):
        self.question_items = []
        self.next_id = 1
    
    def save(self, question_item: QuestionItemEntity) -> QuestionItemEntity:
        """保存题目信息"""
        if not question_item.id:
            question_item.id = self.next_id
            self.next_id += 1
            self.question_items.append(question_item)
        else:
            # 更新现有题目
            for i, item in enumerate(self.question_items):
                if item.id == question_item.id:
                    self.question_items[i] = question_item
                    break
        return question_item
    
    def get_by_id(self, question_item_id: int) -> Optional[QuestionItemEntity]:
        """根据题目ID获取题目信息"""
        for item in self.question_items:
            if item.id == question_item_id:
                return item
        return None
    
    def get_by_student_id(self, student_id: str) -> List[QuestionItemEntity]:
        """根据学生ID获取题目列表"""
        return [item for item in self.question_items if item.student_id == student_id]
    
    def get_by_type(self, question_type: str) -> List[QuestionItemEntity]:
        """根据题目类型获取题目列表"""
        return [item for item in self.question_items if item.question_type == question_type]
    
    def get_by_chapter(self, chapter: int) -> List[QuestionItemEntity]:
        """根据章节获取题目列表"""
        return [item for item in self.question_items if item.chapter == chapter]
    
    def update(self, question_item: QuestionItemEntity) -> QuestionItemEntity:
        """更新题目信息"""
        return self.save(question_item)
    
    def delete(self, question_item_id: int) -> bool:
        """删除题目信息"""
        for i, item in enumerate(self.question_items):
            if item.id == question_item_id:
                self.question_items.pop(i)
                return True
        return False