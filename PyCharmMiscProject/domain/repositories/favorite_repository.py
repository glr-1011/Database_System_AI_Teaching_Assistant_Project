from abc import ABC, abstractmethod
from typing import List, Optional
from domain.entities.favorite import FavoriteEntity


class FavoriteRepository(ABC):
    """收藏仓储接口
    
    定义收藏数据的持久化操作。
    """
    
    @abstractmethod
    def save(self, favorite: FavoriteEntity) -> FavoriteEntity:
        """保存收藏记录"""
        pass
    
    @abstractmethod
    def get_by_id(self, favorite_id: int) -> Optional[FavoriteEntity]:
        """根据ID获取收藏记录"""
        pass
    
    @abstractmethod
    def get_by_student_id(self, student_id: str, page: int = 1, page_size: int = 20) -> List[FavoriteEntity]:
        """获取学生的所有收藏记录（支持分页）"""
        pass
    
    @abstractmethod
    def get_by_type(self, student_id: str, content_type: str, page: int = 1, page_size: int = 20) -> List[FavoriteEntity]:
        """根据类型获取学生的收藏记录"""
        pass
    
    @abstractmethod
    def is_favorited(self, student_id: str, content_type: str, content_id: str) -> bool:
        """检查是否已收藏"""
        pass
    
    @abstractmethod
    def delete_by_id(self, favorite_id: int) -> bool:
        """根据ID删除收藏记录"""
        pass
    
    @abstractmethod
    def delete_by_content(self, student_id: str, content_type: str, content_id: str) -> bool:
        """根据内容类型和ID删除收藏记录"""
        pass
    
    @abstractmethod
    def delete_by_student_id(self, student_id: str) -> int:
        """删除学生的所有收藏记录"""
        pass