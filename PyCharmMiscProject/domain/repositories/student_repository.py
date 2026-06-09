from abc import ABC, abstractmethod
from typing import List, Optional
from domain.entities.student import StudentEntity


class StudentRepository(ABC):
    """学生仓库接口"""
    
    @abstractmethod
    def save(self, student: StudentEntity) -> StudentEntity:
        """保存学生信息"""
        pass
    
    @abstractmethod
    def get_by_id(self, student_id: str) -> Optional[StudentEntity]:
        """根据学生ID获取学生信息"""
        pass
    
    @abstractmethod
    def get_all(self) -> List[StudentEntity]:
        """获取所有学生信息"""
        pass
    
    @abstractmethod
    def update(self, student: StudentEntity) -> StudentEntity:
        """更新学生信息"""
        pass
    
    @abstractmethod
    def delete(self, student_id: str) -> bool:
        """删除学生信息"""
        pass
