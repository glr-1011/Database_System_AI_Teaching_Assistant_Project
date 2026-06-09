from .config import settings


class DatabaseConfig:
    """数据库配置类"""
    
    # 数据库类型选择
    DB_TYPE = settings.DB_TYPE
    
    # MySQL配置
    MYSQL_HOST = settings.MYSQL_HOST
    MYSQL_PORT = settings.MYSQL_PORT
    MYSQL_DATABASE = settings.MYSQL_DATABASE
    MYSQL_USER = settings.MYSQL_USER
    MYSQL_PASSWORD = settings.MYSQL_PASSWORD
    MYSQL_CHARSET = settings.MYSQL_CHARSET
    
    # 连接池配置
    MYSQL_POOL_SIZE = 5
    MYSQL_MAX_OVERFLOW = 10
    MYSQL_POOL_TIMEOUT = 30
    MYSQL_POOL_RECYCLE = 3600
    
    @classmethod
    def get_mysql_connection_string(cls):
        """获取MySQL连接字符串"""
        return f"mysql+mysqlconnector://{cls.MYSQL_USER}:{cls.MYSQL_PASSWORD}@{cls.MYSQL_HOST}:{cls.MYSQL_PORT}/{cls.MYSQL_DATABASE}?charset={cls.MYSQL_CHARSET}"
    
    @classmethod
    def get_mysql_config(cls):
        """获取MySQL配置字典"""
        return {
            'host': cls.MYSQL_HOST,
            'port': cls.MYSQL_PORT,
            'database': cls.MYSQL_DATABASE,
            'user': cls.MYSQL_USER,
            'password': cls.MYSQL_PASSWORD,
            'charset': cls.MYSQL_CHARSET
        }
    
    @classmethod
    def display_config(cls):
        """显示当前配置"""
        print("=" * 60)
        print("数据库配置信息")
        print("=" * 60)
        print(f"数据库类型: {cls.DB_TYPE}")
        print(f"MySQL主机: {cls.MYSQL_HOST}")
        print(f"MySQL端口: {cls.MYSQL_PORT}")
        print(f"MySQL数据库名: {cls.MYSQL_DATABASE}")
        print(f"MySQL用户名: {cls.MYSQL_USER}")
        print(f"MySQL字符集: {cls.MYSQL_CHARSET}")
        print(f"连接池大小: {cls.MYSQL_POOL_SIZE}")
        print("=" * 60)
