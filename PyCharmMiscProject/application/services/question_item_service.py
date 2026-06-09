from typing import Dict, Any, List, Optional
from datetime import datetime
from domain.entities.question_item import QuestionItemEntity
from domain.repositories.question_item_repository import QuestionItemRepository


class QuestionItemService:
    """题目服务"""
    
    def __init__(self, question_item_repository: QuestionItemRepository):
        self.question_item_repository = question_item_repository
    
    def create_question_item(self, student_id: str, question: str, 
                            question_type: str, answer: Optional[str] = None, 
                            chapter: Optional[int] = None) -> Dict[str, Any]:
        """创建题目
        
        Args:
            student_id: 学生ID
            question: 题目内容
            question_type: 题目类型
            answer: 解答
            chapter: 相关章节
        
        Returns:
            创建的题目信息
        """
        question_item = QuestionItemEntity(
            student_id=student_id,
            question=question,
            question_type=question_type,
            answer=answer,
            chapter=chapter
        )
        
        saved_item = self.question_item_repository.save(question_item)
        
        return {
            "id": saved_item.id,
            "question": saved_item.question,
            "question_type": saved_item.question_type,
            "answer": saved_item.answer,
            "chapter": saved_item.chapter,
            "student_id": saved_item.student_id,
            "created_at": saved_item.created_at.isoformat(),
            "updated_at": saved_item.updated_at.isoformat()
        }
    
    def get_question_item(self, item_id: int) -> Optional[Dict[str, Any]]:
        """获取题目详情
        
        Args:
            item_id: 题目ID
        
        Returns:
            题目详情
        """
        question_item = self.question_item_repository.get_by_id(item_id)
        if question_item:
            return question_item.to_dict()
        return None
    
    def get_question_items_by_student(self, student_id: str) -> List[Dict[str, Any]]:
        """获取学生的题目列表
        
        Args:
            student_id: 学生ID
        
        Returns:
            题目列表
        """
        items = self.question_item_repository.get_by_student_id(student_id)
        return [item.to_dict() for item in items]
    
    def get_question_items_by_type(self, question_type: str) -> List[Dict[str, Any]]:
        """获取指定类型的题目列表
        
        Args:
            question_type: 题目类型
        
        Returns:
            题目列表
        """
        items = self.question_item_repository.get_by_type(question_type)
        return [item.to_dict() for item in items]
    
    def get_question_items_by_chapter(self, chapter: int) -> List[Dict[str, Any]]:
        """获取指定章节的题目列表
        
        Args:
            chapter: 章节
        
        Returns:
            题目列表
        """
        items = self.question_item_repository.get_by_chapter(chapter)
        return [item.to_dict() for item in items]
    
    def update_question_item(self, item_id: int, **kwargs) -> Optional[Dict[str, Any]]:
        """更新题目
        
        Args:
            item_id: 题目ID
            **kwargs: 更新的字段
        
        Returns:
            更新后的题目信息
        """
        question_item = self.question_item_repository.get_by_id(item_id)
        if not question_item:
            return None
        
        # 更新字段
        if 'question' in kwargs:
            question_item.question = kwargs['question']
        if 'question_type' in kwargs:
            question_item.question_type = kwargs['question_type']
        if 'answer' in kwargs:
            question_item.answer = kwargs['answer']
        if 'chapter' in kwargs:
            question_item.chapter = kwargs['chapter']
        
        updated_item = self.question_item_repository.update(question_item)
        return updated_item.to_dict()
    
    def delete_question_item(self, item_id: int) -> bool:
        """删除题目
        
        Args:
            item_id: 题目ID
        
        Returns:
            是否删除成功
        """
        return self.question_item_repository.delete(item_id)
    
    def delete_question_items_by_student(self, student_id: str) -> int:
        """删除学生的所有题目
        
        Args:
            student_id: 学生ID
        
        Returns:
            删除的题目数量
        """
        items = self.question_item_repository.get_by_student_id(student_id)
        deleted_count = 0
        for item in items:
            if self.question_item_repository.delete(item.id):
                deleted_count += 1
        return deleted_count