from typing import Optional, List, Dict, Any
from datetime import datetime


class QuestionEntity:
    """问题实体"""
    
    def __init__(self,
                 student_id: str,
                 question: str,
                 answer: Optional[str] = None,
                 sources: Optional[List[Dict[str, Any]]] = None,
                 session_id: str = "default",
                 is_resolved: bool = False,
                 id: Optional[int] = None,
                 created_at: Optional[datetime] = None,
                 updated_at: Optional[datetime] = None,
                 answered_at: Optional[datetime] = None):
        self.id = id
        self.student_id = student_id
        self.question = question
        self.answer = answer
        self.sources = sources
        self.session_id = session_id
        self.is_resolved = is_resolved
        self.created_at = created_at or datetime.now()
        self.updated_at = updated_at or datetime.now()
        self.answered_at = answered_at
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "id": self.id,
            "student_id": self.student_id,
            "question": self.question,
            "answer": self.answer,
            "sources": self.sources,
            "session_id": self.session_id,
            "is_resolved": self.is_resolved,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "answered_at": self.answered_at.isoformat() if self.answered_at else None
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'QuestionEntity':
        """从字典创建实体"""
        return cls(
            id=data.get('id'),
            student_id=data['student_id'],
            question=data['question'],
            answer=data.get('answer'),
            sources=data.get('sources'),
            session_id=data.get('session_id', 'default'),
            is_resolved=data.get('is_resolved', False),
            created_at=datetime.fromisoformat(data['created_at']) if data.get('created_at') else None,
            updated_at=datetime.fromisoformat(data['updated_at']) if data.get('updated_at') else None,
            answered_at=datetime.fromisoformat(data['answered_at']) if data.get('answered_at') else None
        )
