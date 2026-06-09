from typing import Optional
from datetime import datetime


class StudentEntity:
    """学生实体"""
    
    def __init__(self,
                 student_id: str,
                 name: str,
                 email: Optional[str] = None,
                 class_name: Optional[str] = None,
                 skill_level: Optional[str] = None,
                 current_chapter: Optional[int] = None,
                 total_experiments_completed: int = 0,
                 password: Optional[str] = None,
                 id: Optional[int] = None,
                 created_at: Optional[datetime] = None,
                 updated_at: Optional[datetime] = None):
        self.id = id
        self.student_id = student_id
        self.name = name
        self.email = email
        self.class_name = class_name
        self.skill_level = skill_level
        self.current_chapter = current_chapter
        self.total_experiments_completed = total_experiments_completed
        self.password = password
        self.created_at = created_at or datetime.now()
        self.updated_at = updated_at or datetime.now()
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "id": self.id,
            "student_id": self.student_id,
            "name": self.name,
            "email": self.email,
            "class_name": self.class_name,
            "skill_level": self.skill_level,
            "current_chapter": self.current_chapter,
            "total_experiments_completed": self.total_experiments_completed,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'StudentEntity':
        """从字典创建实体"""
        # 处理日期字段
        def parse_datetime(date_str):
            if not date_str:
                return None
            try:
                return datetime.fromisoformat(date_str)
            except Exception:
                return None
        
        return cls(
            id=data.get('id'),
            student_id=data['student_id'],
            name=data['name'],
            email=data.get('email'),
            class_name=data.get('class_name'),
            skill_level=data.get('skill_level'),
            current_chapter=data.get('current_chapter'),
            total_experiments_completed=data.get('total_experiments_completed', 0),
            created_at=parse_datetime(data.get('created_at')),
            updated_at=parse_datetime(data.get('updated_at'))
        )
