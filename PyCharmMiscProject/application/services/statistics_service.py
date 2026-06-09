from typing import Dict, Any
from infrastructure.database.mysql.mysql_manager import MySQLManager
from functools import lru_cache
import time


class StatisticsService:
    """统计服务"""
    
    def __init__(self, mysql_manager: MySQLManager, vector_store):
        self.mysql_manager = mysql_manager
        self.vector_store = vector_store
        self._cache = {}
        self._cache_expiry = 300  # 缓存过期时间（秒）
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息
        
        Returns:
            统计信息字典
        """
        # 检查缓存是否有效
        current_time = time.time()
        if "statistics" in self._cache and current_time - self._cache["statistics"]["timestamp"] < self._cache_expiry:
            return self._cache["statistics"]["data"]
        
        stats = {
            "total_questions": 0,
            "total_students": 0,
            "total_documents": 0,
            "total_chunks": 0
        }
        
        # 获取MySQL统计信息
        if self.mysql_manager.enabled:
            # 获取问题数量
            questions_result = self.mysql_manager.execute_query("SELECT COUNT(*) as count FROM question_logs")
            if questions_result:
                stats["total_questions"] = questions_result[0].get("count", 0)
            
            # 获取学生数量
            students_result = self.mysql_manager.execute_query("SELECT COUNT(*) as count FROM students")
            if students_result:
                stats["total_students"] = students_result[0].get("count", 0)
        
        # 获取向量数据库统计信息
        vector_stats = self.vector_store.get_collection_stats()
        stats["total_documents"] = vector_stats.get("document_count", 0)
        stats["total_chunks"] = vector_stats.get("document_count", 0)
        
        # 更新缓存
        self._cache["statistics"] = {
            "data": stats,
            "timestamp": current_time
        }
        
        return stats
    
    def get_health_status(self) -> Dict[str, bool]:
        """获取健康状态
        
        Returns:
            健康状态字典
        """
        # 检查缓存是否有效
        current_time = time.time()
        if "health" in self._cache and current_time - self._cache["health"]["timestamp"] < self._cache_expiry:
            return self._cache["health"]["data"]
        
        health_status = {
            "mysql_connected": self.mysql_manager.test_connection(),
            "vector_db_available": True  # 假设向量数据库总是可用
        }
        
        # 更新缓存
        self._cache["health"] = {
            "data": health_status,
            "timestamp": current_time
        }
        
        return health_status
    
    def clear_cache(self):
        """清除缓存"""
        self._cache = {}
