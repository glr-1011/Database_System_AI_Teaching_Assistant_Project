from typing import Optional, List, Dict, Any
from datetime import datetime


class AnswerEntity:
    """回答实体"""
    
    def __init__(self,
                 question_id: int,
                 content: str,
                 sources: Optional[List[Dict[str, Any]]] = None,
                 quality_metrics: Optional[Dict[str, Any]] = None,
                 id: Optional[int] = None,
                 created_at: Optional[datetime] = None):
        self.id = id
        self.question_id = question_id
        self.content = content
        self.sources = sources or []
        self.quality_metrics = quality_metrics or {}
        self.created_at = created_at or datetime.now()
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "id": self.id,
            "question_id": self.question_id,
            "content": self.content,
            "sources": self.sources,
            "quality_metrics": self.quality_metrics,
            "created_at": self.created_at.isoformat() if self.created_at else None
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'AnswerEntity':
        """从字典创建实体"""
        return cls(
            id=data.get('id'),
            question_id=data['question_id'],
            content=data['content'],
            sources=data.get('sources', []),
            quality_metrics=data.get('quality_metrics', {}),
            created_at=datetime.fromisoformat(data['created_at']) if data.get('created_at') else None
        )
