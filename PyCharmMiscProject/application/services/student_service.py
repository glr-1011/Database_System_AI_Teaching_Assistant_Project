from typing import Dict, Any, List, Optional
from domain.entities.student import StudentEntity
from domain.repositories.student_repository import StudentRepository


class StudentService:
    """学生服务"""
    
    def __init__(self, student_repository: StudentRepository):
        self.student_repository = student_repository
    
    def create_student(self, student_data: Dict[str, Any]) -> StudentEntity:
        """创建学生
        
        Args:
            student_data: 学生数据
        
        Returns:
            创建的学生实体
        """
        student = StudentEntity(
            student_id=student_data['student_id'],
            name=student_data['name'],
            email=student_data.get('email'),
            class_name=student_data.get('class_name'),
            skill_level=student_data.get('skill_level'),
            current_chapter=student_data.get('current_chapter'),
            total_experiments_completed=student_data.get('total_experiments_completed', 0)
        )
        return self.student_repository.save(student)
    
    def get_student(self, student_id: str) -> Optional[StudentEntity]:
        """获取学生信息
        
        Args:
            student_id: 学生ID
        
        Returns:
            学生实体
        """
        return self.student_repository.get_by_id(student_id)
    
    def update_student(self, student_id: str, student_data: Dict[str, Any]) -> Optional[StudentEntity]:
        """更新学生信息
        
        Args:
            student_id: 学生ID
            student_data: 学生数据
        
        Returns:
            更新后的学生实体
        """
        student = self.student_repository.get_by_id(student_id)
        if not student:
            return None
        
        # 更新学生信息
        if 'name' in student_data:
            student.name = student_data['name']
        if 'email' in student_data:
            student.email = student_data['email']
        if 'class_name' in student_data:
            student.class_name = student_data['class_name']
        if 'skill_level' in student_data:
            student.skill_level = student_data['skill_level']
        if 'current_chapter' in student_data:
            student.current_chapter = student_data['current_chapter']
        if 'total_experiments_completed' in student_data:
            student.total_experiments_completed = student_data['total_experiments_completed']
        
        return self.student_repository.update(student)
    
    def get_all_students(self) -> List[StudentEntity]:
        """获取所有学生信息
        
        Returns:
            学生实体列表
        """
        return self.student_repository.get_all()
    
    def delete_student(self, student_id: str) -> bool:
        """删除学生信息
        
        Args:
            student_id: 学生ID
        
        Returns:
            是否删除成功
        """
        return self.student_repository.delete(student_id)
