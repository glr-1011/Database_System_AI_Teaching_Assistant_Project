from typing import List, Optional, Dict, Any
import json
from datetime import datetime

from domain.entities.favorite import FavoriteEntity
from domain.repositories.favorite_repository import FavoriteRepository
from infrastructure.database.mysql.mysql_manager import MySQLManager


class MySQLFavoriteRepository(FavoriteRepository):
    """收藏仓储MySQL实现"""
    
    def __init__(self, mysql_manager: MySQLManager):
        self.mysql_manager = mysql_manager
        self._create_table()
    
    def _create_table(self):
        """创建收藏表"""
        create_table_query = """
        CREATE TABLE IF NOT EXISTS favorites (
            id INT AUTO_INCREMENT PRIMARY KEY,
            student_id VARCHAR(64) NOT NULL,
            content_type VARCHAR(32) NOT NULL,
            content_id VARCHAR(64) NOT NULL,
            content_title TEXT,
            content_summary TEXT,
            extra_data JSON,
            created_at DATETIME NOT NULL,
            UNIQUE KEY idx_unique_favorite (student_id, content_type, content_id),
            INDEX idx_student_id (student_id),
            INDEX idx_content_type (content_type),
            INDEX idx_created_at (created_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
        """
        self.mysql_manager.execute_query(create_table_query)
    
    def save(self, favorite: FavoriteEntity) -> FavoriteEntity:
        """保存收藏记录"""
        if not favorite.created_at:
            favorite.created_at = datetime.now()
        
        extra_data_json = json.dumps(favorite.extra_data) if favorite.extra_data else None
        
        if favorite.id:
            # 更新
            update_query = """
            UPDATE favorites 
            SET content_title = %s, content_summary = %s, extra_data = %s
            WHERE id = %s
            """
            self.mysql_manager.execute_query(
                update_query,
                (favorite.content_title, favorite.content_summary, extra_data_json, favorite.id)
            )
        else:
            # 插入
            insert_query = """
            INSERT INTO favorites (student_id, content_type, content_id, content_title, content_summary, extra_data, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE 
                content_title = VALUES(content_title),
                content_summary = VALUES(content_summary),
                extra_data = VALUES(extra_data)
            """
            result = self.mysql_manager.execute_query(
                insert_query,
                (favorite.student_id, favorite.content_type, favorite.content_id, 
                 favorite.content_title, favorite.content_summary, extra_data_json, favorite.created_at)
            )
            if result and len(result) > 0:
                favorite.id = result[0].get('lastrowid')
        
        return favorite
    
    def get_by_id(self, favorite_id: int) -> Optional[FavoriteEntity]:
        """根据ID获取收藏记录"""
        query = "SELECT * FROM favorites WHERE id = %s"
        result = self.mysql_manager.execute_query(query, (favorite_id,))
        if result and len(result) > 0:
            return self._convert_to_entity(result[0])
        return None
    
    def get_by_student_id(self, student_id: str, page: int = 1, page_size: int = 20) -> List[FavoriteEntity]:
        """获取学生的所有收藏记录（支持分页）"""
        offset = (page - 1) * page_size
        query = """
        SELECT * FROM favorites 
        WHERE student_id = %s 
        ORDER BY created_at DESC 
        LIMIT %s OFFSET %s
        """
        results = self.mysql_manager.execute_query(query, (student_id, page_size, offset))
        return [self._convert_to_entity(result) for result in results] if results else []
    
    def get_by_type(self, student_id: str, content_type: str, page: int = 1, page_size: int = 20) -> List[FavoriteEntity]:
        """根据类型获取学生的收藏记录"""
        offset = (page - 1) * page_size
        query = """
        SELECT * FROM favorites 
        WHERE student_id = %s AND content_type = %s 
        ORDER BY created_at DESC 
        LIMIT %s OFFSET %s
        """
        results = self.mysql_manager.execute_query(query, (student_id, content_type, page_size, offset))
        return [self._convert_to_entity(result) for result in results] if results else []
    
    def is_favorited(self, student_id: str, content_type: str, content_id: str) -> bool:
        """检查是否已收藏"""
        query = """
        SELECT COUNT(*) as count FROM favorites 
        WHERE student_id = %s AND content_type = %s AND content_id = %s
        """
        result = self.mysql_manager.execute_query(query, (student_id, content_type, content_id))
        return result[0]['count'] > 0 if result and len(result) > 0 else False
    
    def delete_by_id(self, favorite_id: int) -> bool:
        """根据ID删除收藏记录"""
        query = "DELETE FROM favorites WHERE id = %s"
        result = self.mysql_manager.execute_query(query, (favorite_id,))
        return result[0]['rowcount'] > 0 if result and len(result) > 0 else False
    
    def delete_by_content(self, student_id: str, content_type: str, content_id: str) -> bool:
        """根据内容类型和ID删除收藏记录"""
        query = "DELETE FROM favorites WHERE student_id = %s AND content_type = %s AND content_id = %s"
        result = self.mysql_manager.execute_query(query, (student_id, content_type, content_id))
        return result[0]['rowcount'] > 0 if result and len(result) > 0 else False
    
    def delete_by_student_id(self, student_id: str) -> int:
        """删除学生的所有收藏记录"""
        query = "DELETE FROM favorites WHERE student_id = %s"
        result = self.mysql_manager.execute_query(query, (student_id,))
        return result[0]['rowcount'] if result and len(result) > 0 else 0
    
    def _convert_to_entity(self, data: Dict[str, Any]) -> FavoriteEntity:
        """将数据库记录转换为实体"""
        return FavoriteEntity(
            id=data.get('id'),
            student_id=data.get('student_id', ''),
            content_type=data.get('content_type', ''),
            content_id=data.get('content_id', ''),
            content_title=data.get('content_title', ''),
            content_summary=data.get('content_summary', ''),
            extra_data=json.loads(data.get('extra_data', '{}')) if data.get('extra_data') else None,
            created_at=data.get('created_at')
        )