import mysql.connector
from mysql.connector import pooling
from typing import Optional, Any, List, Dict
from config.database_config import DatabaseConfig


class MySQLManager:
    """MySQL数据库管理器"""
    
    def __init__(self):
        self.connection_pool = None
        self.enabled = False
        self._init_connection_pool()
    
    def _init_connection_pool(self):
        """初始化连接池"""
        try:
            config = DatabaseConfig.get_mysql_config()

            self.connection_pool = pooling.MySQLConnectionPool(
                pool_name="api_pool",
                pool_size=DatabaseConfig.MYSQL_POOL_SIZE,
                pool_reset_session=True,
                **config
            )
            self.enabled = True
            print("[OK] MySQL连接池初始化成功")
        except Exception as e:
            print(f"[ERROR] MySQL连接池初始化失败: {e}")
            self.enabled = False
            self.connection_pool = None
    
    def get_connection(self):
        """获取数据库连接"""
        if not self.enabled or not self.connection_pool:
            return None
        
        try:
            connection = self.connection_pool.get_connection()
            connection.charset = 'utf8mb4'
            return connection
        except Exception as e:
            print(f"[ERROR] 获取连接失败: {e}")
            return None
    
    def execute_query(self, query: str, params: Optional[tuple] = None) -> Optional[List[Dict[str, Any]]]:
        """执行查询"""
        if not self.enabled:
            return None
        
        connection = None
        cursor = None
        
        try:
            connection = self.get_connection()
            if not connection:
                return None
            
            cursor = connection.cursor(dictionary=True)
            
            if params:
                cursor.execute(query, params)
            else:
                cursor.execute(query)
            
            if query.strip().upper().startswith(('SELECT', 'SHOW')):
                result = cursor.fetchall()
            else:
                connection.commit()
                result = [{'lastrowid': cursor.lastrowid, 'rowcount': cursor.rowcount}]
            
            return result
        except Exception as e:
            if connection:
                connection.rollback()
            print(f"[ERROR] 执行查询失败: {e}")
            return None
        finally:
            if cursor:
                cursor.close()
            if connection:
                connection.close()
    
    def test_connection(self) -> bool:
        """测试连接"""
        if not self.enabled:
            return False
        
        try:
            connection = self.get_connection()
            if not connection:
                return False
            
            cursor = connection.cursor()
            cursor.execute("SELECT 1")
            cursor.fetchone()
            cursor.close()
            connection.close()
            return True
        except Exception as e:
            print(f"[ERROR] 连接测试失败: {e}")
            return False
    
    def close(self):
        """关闭连接池"""
        if self.connection_pool:
            try:
                self.connection_pool._remove_connections()
            except:
                pass
            self.enabled = False
