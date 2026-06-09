from typing import List, Optional, Tuple
from domain.entities.question import QuestionEntity
from domain.repositories.question_repository import QuestionRepository


class MemoryQuestionRepository(QuestionRepository):
    """基于内存的问题仓库实现
    
    优化特性：
    - 支持分页查询，避免加载全部数据
    - 使用索引加速查询
    - 支持按时间倒序排列
    - 优化排序性能
    """
    
    def __init__(self):
        self.questions = []
        self.next_id = 1
        
        # 优化的索引结构，存储排序后的问题列表
        self._student_index = {}  # student_id -> 按时间倒序排列的问题列表
        self._session_index = {}  # session_id -> 按时间倒序排列的问题列表
    
    def _update_index(self, question: QuestionEntity):
        """更新索引
        
        Args:
            question: 问题实体
        """
        if question.student_id:
            if question.student_id not in self._student_index:
                self._student_index[question.student_id] = []
            # 插入到正确的位置，保持按时间倒序排列
            insert_pos = 0
            while insert_pos < len(self._student_index[question.student_id]):
                existing_question = self._student_index[question.student_id][insert_pos]
                existing_time = existing_question.created_at if hasattr(existing_question, 'created_at') and existing_question.created_at else ''
                current_time = question.created_at if hasattr(question, 'created_at') and question.created_at else ''
                if current_time > existing_time:
                    break
                insert_pos += 1
            self._student_index[question.student_id].insert(insert_pos, question)
        
        if question.session_id:
            if question.session_id not in self._session_index:
                self._session_index[question.session_id] = []
            # 插入到正确的位置，保持按时间倒序排列
            insert_pos = 0
            while insert_pos < len(self._session_index[question.session_id]):
                existing_question = self._session_index[question.session_id][insert_pos]
                existing_time = existing_question.created_at if hasattr(existing_question, 'created_at') and existing_question.created_at else ''
                current_time = question.created_at if hasattr(question, 'created_at') and question.created_at else ''
                if current_time > existing_time:
                    break
                insert_pos += 1
            self._session_index[question.session_id].insert(insert_pos, question)
    
    def save(self, question: QuestionEntity) -> QuestionEntity:
        """保存问题信息
        
        Args:
            question: 问题实体
            
        Returns:
            保存后的问题实体
        """
        if not question.id:
            question.id = self.next_id
            self.next_id += 1
        self.questions.append(question)
        
        self._update_index(question)
        
        return question
    
    def get_by_id(self, question_id: int) -> Optional[QuestionEntity]:
        """根据问题ID获取问题信息
        
        Args:
            question_id: 问题ID
            
        Returns:
            问题实体，如果不存在返回None
        """
        for question in self.questions:
            if question.id == question_id:
                return question
        return None
    
    def get_by_student_id(self, student_id: str) -> List[QuestionEntity]:
        """根据学生ID获取问题列表
        
        Args:
            student_id: 学生ID
            
        Returns:
            问题列表
        """
        if student_id in self._student_index:
            return self._student_index[student_id]
        return [q for q in self.questions if q.student_id == student_id]
    
    def get_by_student_id_paginated(self, student_id: str, page: int = 1, page_size: int = 20) -> Tuple[List[QuestionEntity], int]:
        """根据学生ID获取问题列表（支持分页）
        
        时间复杂度: O(1) - 索引已排序，直接返回指定范围
        
        Args:
            student_id: 学生ID
            page: 页码，从1开始
            page_size: 每页记录数
            
        Returns:
            (问题列表, 总数) 元组
        """
        all_questions = self.get_by_student_id(student_id)
        
        # 索引已经按时间倒序排序，不需要再排序
        total = len(all_questions)
        
        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size
        
        return all_questions[start_idx:end_idx], total
    
    def get_by_session_id(self, session_id: str) -> List[QuestionEntity]:
        """根据会话ID获取问题列表
        
        时间复杂度: O(1) - 直接从索引中获取
        
        Args:
            session_id: 会话ID
            
        Returns:
            问题列表
        """
        if session_id in self._session_index:
            return self._session_index[session_id]
        return [q for q in self.questions if q.session_id == session_id]
    
    def get_by_session_id_paginated(self, session_id: str, page: int = 1, page_size: int = 20) -> Tuple[List[QuestionEntity], int]:
        """根据会话ID获取问题列表（支持分页）
        
        时间复杂度: O(1) - 索引已排序，直接返回指定范围
        
        Args:
            session_id: 会话ID
            page: 页码，从1开始
            page_size: 每页记录数
            
        Returns:
            (问题列表, 总数) 元组
        """
        all_questions = self.get_by_session_id(session_id)
        
        # 索引已经按时间倒序排序，不需要再排序
        total = len(all_questions)
        
        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size
        
        return all_questions[start_idx:end_idx], total
    
    def update(self, question: QuestionEntity) -> QuestionEntity:
        """更新问题信息
        
        Args:
            question: 问题实体
            
        Returns:
            更新后的问题实体
        """
        for i, q in enumerate(self.questions):
            if q.id == question.id:
                self.questions[i] = question
                return question
        return question
    
    def delete(self, question_id: int) -> bool:
        """删除问题信息
        
        Args:
            question_id: 问题ID
            
        Returns:
            是否删除成功
        """
        for i, question in enumerate(self.questions):
            if question.id == question_id:
                deleted_question = self.questions.pop(i)
                
                if deleted_question.student_id and deleted_question.student_id in self._student_index:
                    self._student_index[deleted_question.student_id] = [
                        q for q in self._student_index[deleted_question.student_id] if q.id != question_id
                    ]
                
                if deleted_question.session_id and deleted_question.session_id in self._session_index:
                    self._session_index[deleted_question.session_id] = [
                        q for q in self._session_index[deleted_question.session_id] if q.id != question_id
                    ]
                
                return True
        return False
    
    def count_by_student_id(self, student_id: str) -> int:
        """统计学生的问题数量
        
        Args:
            student_id: 学生ID
            
        Returns:
            问题数量
        """
        return len(self.get_by_student_id(student_id))
    
    def count_by_session_id(self, session_id: str) -> int:
        """统计会话的问题数量
        
        Args:
            session_id: 会话ID
            
        Returns:
            问题数量
        """
        return len(self.get_by_session_id(session_id))