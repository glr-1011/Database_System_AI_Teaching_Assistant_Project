from typing import Optional, Dict, Any
from datetime import datetime


class SQLPracticeHistoryEntity:
    """SQL练习历史记录实体类"""
    
    def __init__(self, 
                 student_id: str, 
                 question: str, 
                 student_sql: str, 
                 correct_sql: str, 
                 evaluation: str, 
                 score: float,
                 table_schema: Optional[Dict[str, Any]] = None,
                 id: Optional[int] = None, 
                 created_at: Optional[datetime] = None):
        """初始化SQL练习历史实体
        
        Args:
            student_id: 学生ID
            question: 题目内容
            student_sql: 学生提交的SQL语句
            correct_sql: 正确的SQL语句
            evaluation: 评估结果
            score: 得分
            table_schema: 表结构信息
            id: 记录ID
            created_at: 创建时间
        """
        self.id = id
        self.student_id = student_id
        self.question = question
        self.student_sql = student_sql
        self.correct_sql = correct_sql
        self.evaluation = evaluation
        self.score = score
        self.table_schema = table_schema
        self.created_at = created_at or datetime.now()
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            'id': self.id,
            'student_id': self.student_id,
            'question': self.question,
            'student_sql': self.student_sql,
            'correct_sql': self.correct_sql,
            'evaluation': self.evaluation,
            'score': self.score,
            'table_schema': self.table_schema,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'SQLPracticeHistoryEntity':
        """从字典创建实体"""
        return cls(
            id=data.get('id'),
            student_id=data['student_id'],
            question=data['question'],
            student_sql=data['student_sql'],
            correct_sql=data['correct_sql'],
            evaluation=data['evaluation'],
            score=data['score'],
            table_schema=data.get('table_schema'),
            created_at=datetime.fromisoformat(data['created_at']) if data.get('created_at') else None
        )