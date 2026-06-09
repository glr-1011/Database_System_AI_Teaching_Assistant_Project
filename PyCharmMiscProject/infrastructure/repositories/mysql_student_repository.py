from typing import List, Optional
from domain.entities.student import StudentEntity
from domain.repositories.student_repository import StudentRepository
from infrastructure.database.mysql.mysql_manager import MySQLManager
from datetime import datetime


class MySQLStudentRepository(StudentRepository):
    """基于MySQL的学生仓库实现"""
    
    def __init__(self, mysql_manager: MySQLManager):
        self.mysql_manager = mysql_manager
    
    def save(self, student: StudentEntity) -> StudentEntity:
        """保存学生信息"""
        if student.id:
            # 更新现有学生
            query = """
                UPDATE students 
                SET name = %s, email = %s, class_name = %s, 
                    skill_level = %s, current_chapter = %s, 
                    total_experiments_completed = %s, updated_at = %s
                WHERE id = %s
            """
            params = (
                student.name,
                student.email,
                student.class_name,
                student.skill_level,
                student.current_chapter,
                student.total_experiments_completed,
                datetime.now(),
                student.id
            )
            self.mysql_manager.execute_query(query, params)
            return student
        else:
            # 插入新学生
            query = """
                INSERT INTO students 
                (student_id, name, email, class_name, skill_level, 
                 current_chapter, total_experiments_completed, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """
            params = (
                student.student_id,
                student.name,
                student.email,
                student.class_name,
                student.skill_level,
                student.current_chapter,
                student.total_experiments_completed,
                datetime.now(),
                datetime.now()
            )
            result = self.mysql_manager.execute_query(query, params)
            if result:
                student.id = result[0]['lastrowid']
            return student
    
    def get_by_id(self, student_id: str) -> Optional[StudentEntity]:
        """根据学生ID获取学生信息"""
        query = "SELECT * FROM students WHERE student_id = %s"
        result = self.mysql_manager.execute_query(query, (student_id,))
        if result and len(result) > 0:
            return StudentEntity.from_dict(result[0])
        return None
    
    def get_all(self) -> List[StudentEntity]:
        """获取所有学生信息"""
        query = "SELECT * FROM students ORDER BY created_at DESC"
        result = self.mysql_manager.execute_query(query)
        return [StudentEntity.from_dict(item) for item in result] if result else []
    
    def update(self, student: StudentEntity) -> StudentEntity:
        """更新学生信息"""
        return self.save(student)
    
    def delete(self, student_id: str) -> bool:
        """删除学生信息"""
        query = "DELETE FROM students WHERE student_id = %s"
        result = self.mysql_manager.execute_query(query, (student_id,))
        return result is not None and len(result) > 0 and result[0]['rowcount'] > 0
