from typing import Optional
from datetime import datetime


class QuestionItemEntity:
    """题目实体类"""
    
    def __init__(self, 
                 student_id: str, 
                 question: str, 
                 question_type: str, 
                 answer: Optional[str] = None, 
                 chapter: Optional[int] = None, 
                 id: Optional[int] = None, 
                 created_at: Optional[datetime] = None, 
                 updated_at: Optional[datetime] = None):
        """初始化题目实体
        
        Args:
            student_id: 学生ID
            question: 题目内容
            question_type: 题目类型
            answer: 解答
            chapter: 相关章节
            id: 题目ID
            created_at: 创建时间
            updated_at: 更新时间
        """
        self.id = id
        self.student_id = student_id
        self.question = question
        self.question_type = question_type
        self.answer = answer
        self.chapter = chapter
        self.created_at = created_at or datetime.now()
        self.updated_at = updated_at or datetime.now()
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            'id': self.id,
            'student_id': self.student_id,
            'question': self.question,
            'question_type': self.question_type,
            'answer': self.answer,
            'chapter': self.chapter,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'QuestionItemEntity':
        """从字典创建实体"""
        return cls(
            id=data.get('id'),
            student_id=data['student_id'],
            question=data['question'],
            question_type=data['question_type'],
            answer=data.get('answer'),
            chapter=data.get('chapter'),
            created_at=datetime.fromisoformat(data['created_at']) if data.get('created_at') else None,
            updated_at=datetime.fromisoformat(data['updated_at']) if data.get('updated_at') else None
        )