from typing import List, Optional
from domain.entities.student import StudentEntity
from domain.repositories.student_repository import StudentRepository


class MemoryStudentRepository(StudentRepository):
    """基于内存的学生仓库实现"""
    
    def __init__(self):
        self.students = []
        self.next_id = 1
    
    def save(self, student: StudentEntity) -> StudentEntity:
        """保存学生信息"""
        if not student.id:
            student.id = self.next_id
            self.next_id += 1
        self.students.append(student)
        return student
    
    def get_by_id(self, student_id: str) -> Optional[StudentEntity]:
        """根据学生ID获取学生信息"""
        for student in self.students:
            if student.student_id == student_id:
                return student
        return None
    
    def get_all(self) -> List[StudentEntity]:
        """获取所有学生信息"""
        return self.students
    
    def update(self, student: StudentEntity) -> StudentEntity:
        """更新学生信息"""
        for i, s in enumerate(self.students):
            if s.student_id == student.student_id:
                self.students[i] = student
                return student
        return student
    
    def delete(self, student_id: str) -> bool:
        """删除学生信息"""
        for i, student in enumerate(self.students):
            if student.student_id == student_id:
                self.students.pop(i)
                return True
        return False