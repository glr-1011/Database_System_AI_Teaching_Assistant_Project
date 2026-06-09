from datetime import datetime
from typing import Optional, Dict, Any

class QuestionPracticeHistoryEntity:
    """题目练习历史记录实体"""
    
    def __init__(self, 
                 id: Optional[int] = None,
                 student_id: Optional[str] = None,
                 question: Optional[str] = None,
                 question_type: Optional[str] = None,
                 user_answer: Optional[str] = None,
                 correct_answer: Optional[str] = None,
                 is_correct: Optional[bool] = None,
                 score: Optional[int] = None,
                 evaluation: Optional[str] = None,
                 created_at: Optional[datetime] = None):
        self.id = id
        self.student_id = student_id
        self.question = question
        self.question_type = question_type
        self.user_answer = user_answer
        self.correct_answer = correct_answer
        self.is_correct = is_correct
        self.score = score
        self.evaluation = evaluation
        self.created_at = created_at or datetime.now()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "id": self.id,
            "student_id": self.student_id,
            "question": self.question,
            "question_type": self.question_type,
            "user_answer": self.user_answer,
            "correct_answer": self.correct_answer,
            "is_correct": self.is_correct,
            "score": self.score,
            "evaluation": self.evaluation,
            "created_at": self.created_at.isoformat() if self.created_at else None
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QuestionPracticeHistoryEntity":
        """从字典创建实体"""
        return cls(
            id=data.get("id"),
            student_id=data.get("student_id"),
            question=data.get("question"),
            question_type=data.get("question_type"),
            user_answer=data.get("user_answer"),
            correct_answer=data.get("correct_answer"),
            is_correct=data.get("is_correct"),
            score=data.get("score"),
            evaluation=data.get("evaluation"),
            created_at=datetime.fromisoformat(data["created_at"]) if data.get("created_at") else None
        )