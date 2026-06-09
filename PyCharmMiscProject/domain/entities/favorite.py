from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any


@dataclass
class FavoriteEntity:
    """收藏实体类
    
    用于存储用户收藏的内容，支持智能问答、题目练习和SQL编写练习三种类型。
    
    Attributes:
        id: 收藏记录ID
        student_id: 学生ID
        content_type: 内容类型（question/question_item/sql_practice）
        content_id: 内容ID
        content_title: 内容标题/问题（用于显示）
        content_summary: 内容摘要/答案（用于显示）
        extra_data: 额外数据（JSON格式，存储特定类型的额外信息）
        created_at: 创建时间
    """
    
    id: Optional[int] = None
    student_id: str = field(default="")
    content_type: str = field(default="")  # question, question_item, sql_practice
    content_id: str = field(default="")
    content_title: str = field(default="")
    content_summary: str = field(default="")
    extra_data: Optional[Dict[str, Any]] = field(default=None)
    created_at: Optional[datetime] = field(default=None)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'id': self.id,
            'student_id': self.student_id,
            'content_type': self.content_type,
            'content_id': self.content_id,
            'content_title': self.content_title,
            'content_summary': self.content_summary,
            'extra_data': self.extra_data,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FavoriteEntity':
        """从字典创建实体"""
        return cls(
            id=data.get('id'),
            student_id=data.get('student_id', ''),
            content_type=data.get('content_type', ''),
            content_id=data.get('content_id', ''),
            content_title=data.get('content_title', ''),
            content_summary=data.get('content_summary', ''),
            extra_data=data.get('extra_data'),
            created_at=datetime.fromisoformat(data['created_at']) if data.get('created_at') else None
        )