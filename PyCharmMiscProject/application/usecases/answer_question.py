from typing import Dict, Any
from application.services.question_service import QuestionService


class AnswerQuestionUseCase:
    """回答问题用例"""
    
    def __init__(self, question_service: QuestionService):
        self.question_service = question_service
    
    def execute(self, student_id: str, question_text: str, session_id: str = "default") -> Dict[str, Any]:
        """执行用例
        
        Args:
            student_id: 学生ID
            question_text: 问题文本
            session_id: 会话ID
        
        Returns:
            回答结果
        """
        return self.question_service.answer_question(student_id, question_text, session_id)
