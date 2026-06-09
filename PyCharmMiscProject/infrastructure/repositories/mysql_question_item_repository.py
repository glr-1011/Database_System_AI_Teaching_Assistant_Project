from typing import List, Optional
from domain.entities.question_item import QuestionItemEntity
from domain.repositories.question_item_repository import QuestionItemRepository
from infrastructure.database.mysql.mysql_manager import MySQLManager
from datetime import datetime


class MySQLQuestionItemRepository(QuestionItemRepository):
    """基于MySQL的题目仓库实现"""
    
    def __init__(self, mysql_manager: MySQLManager):
        self.mysql_manager = mysql_manager
    
    def save(self, question_item: QuestionItemEntity) -> QuestionItemEntity:
        """保存题目信息"""
        if question_item.id:
            # 更新现有题目
            query = """
                UPDATE question_items 
                SET question = %s, question_type = %s, answer = %s, 
                    chapter = %s, updated_at = %s
                WHERE id = %s
            """
            params = (
                question_item.question,
                question_item.question_type,
                question_item.answer,
                question_item.chapter,
                datetime.now(),
                question_item.id
            )
            self.mysql_manager.execute_query(query, params)
            return question_item
        else:
            # 插入新题目
            query = """
                INSERT INTO question_items 
                (student_id, question, question_type, answer, chapter, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """
            params = (
                question_item.student_id,
                question_item.question,
                question_item.question_type,
                question_item.answer,
                question_item.chapter,
                datetime.now(),
                datetime.now()
            )
            result = self.mysql_manager.execute_query(query, params)
            if result:
                question_item.id = result[0]['lastrowid']
            return question_item
    
    def get_by_id(self, question_item_id: int) -> Optional[QuestionItemEntity]:
        """根据题目ID获取题目信息"""
        query = "SELECT * FROM question_items WHERE id = %s"
        result = self.mysql_manager.execute_query(query, (question_item_id,))
        if result and len(result) > 0:
            return QuestionItemEntity.from_dict(result[0])
        return None
    
    def get_by_student_id(self, student_id: str) -> List[QuestionItemEntity]:
        """根据学生ID获取题目列表"""
        query = "SELECT * FROM question_items WHERE student_id = %s ORDER BY created_at DESC"
        result = self.mysql_manager.execute_query(query, (student_id,))
        return [QuestionItemEntity.from_dict(item) for item in result] if result else []
    
    def get_by_type(self, question_type: str) -> List[QuestionItemEntity]:
        """根据题目类型获取题目列表"""
        query = "SELECT * FROM question_items WHERE question_type = %s ORDER BY created_at DESC"
        result = self.mysql_manager.execute_query(query, (question_type,))
        return [QuestionItemEntity.from_dict(item) for item in result] if result else []
    
    def get_by_chapter(self, chapter: int) -> List[QuestionItemEntity]:
        """根据章节获取题目列表"""
        query = "SELECT * FROM question_items WHERE chapter = %s ORDER BY created_at DESC"
        result = self.mysql_manager.execute_query(query, (chapter,))
        return [QuestionItemEntity.from_dict(item) for item in result] if result else []
    
    def update(self, question_item: QuestionItemEntity) -> QuestionItemEntity:
        """更新题目信息"""
        return self.save(question_item)
    
    def delete(self, question_item_id: int) -> bool:
        """删除题目信息"""
        query = "DELETE FROM question_items WHERE id = %s"
        result = self.mysql_manager.execute_query(query, (question_item_id,))
        return result is not None and len(result) > 0 and result[0]['rowcount'] > 0