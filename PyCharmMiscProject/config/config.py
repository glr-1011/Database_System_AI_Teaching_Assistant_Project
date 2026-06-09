"""
主配置模块

本模块定义了应用程序的全局配置，包括：
1. 应用配置 - 应用名称、版本、调试模式
2. 数据库配置 - MySQL连接参数
3. 向量数据库配置 - 向量存储路径、嵌入模型
4. LLM配置 - 大语言模型API配置
5. API配置 - 服务器端口、CORS设置
6. RAG配置 - 上下文长度、检索参数

配置优先级：
1. 环境变量（最高优先级）
2. .env文件
3. 默认值（最低优先级）

使用示例：
    from config.config import settings
    
    db_host = settings.MYSQL_HOST
    llm_provider = settings.LLM_PROVIDER
"""
try:
    from pydantic_settings import BaseSettings
except ImportError:
    from pydantic import BaseSettings
from typing import Optional
import os


class Settings(BaseSettings):
    """主配置类
    
    使用pydantic的BaseSettings实现配置管理，
    支持从环境变量和.env文件加载配置。
    
    Attributes:
        APP_NAME: 应用名称
        APP_VERSION: 应用版本
        DEBUG: 调试模式开关
        MYSQL_*: MySQL数据库连接参数
        VECTOR_*: 向量数据库配置
        LLM_*: 大语言模型配置
        API_*: API服务器配置
    """
    
    # 应用配置
    APP_NAME: str = "数据库课程AI助教"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    
    # 数据库配置
    DB_TYPE: str = "mysql"
    MYSQL_HOST: str = "localhost"
    MYSQL_PORT: int = 3306
    MYSQL_DATABASE: str = "database_tutor"
    MYSQL_USER: str = "root"
    MYSQL_PASSWORD: str = ""
    MYSQL_CHARSET: str = "utf8mb4"
    MYSQL_POOL_SIZE: int = 5
    MYSQL_MAX_OVERFLOW: int = 10
    MYSQL_POOL_TIMEOUT: int = 30
    MYSQL_POOL_RECYCLE: int = 3600
    
    # 向量数据库配置
    VECTOR_DB_PATH: str = "./chroma_db"
    VECTOR_COLLECTION_NAME: str = "main"
    VECTOR_DB_ENABLED: bool = True
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    BACKUP_EMBEDDING_MODEL: str = "BAAI/bge-large-zh"
    EMBEDDING_DIM: int = 1024
    
    # LLM配置
    LLM_PROVIDER: str = "tencent"
    TENCENT_SECRET_ID: str = os.getenv("TENCENT_SECRET_ID", "")
    TENCENT_SECRET_KEY: str = os.getenv("TENCENT_SECRET_KEY", "")
    TENCENT_REGION: str = "ap-beijing"
    TENCENT_HUNYUAN_MODEL: str = "hunyuan-pro"
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-3.5-turbo"
    LLM_TEMPERATURE: float = 0.3
    LLM_MAX_TOKENS: int = 1024
    
    # 本地LLM配置（离线模式）
    LOCAL_LLM_ENABLED: bool =True
    LOCAL_LLM_MODEL_NAME: str = "Qwen/Qwen2-7B-Instruct"
    LOCAL_LLM_MODEL_PATH: str = "./model_cache"
    LOCAL_LLM_DEVICE: str = "cpu"
    LOCAL_LLM_QUANTIZATION: str = "4bit"
    
    # API配置
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    CORS_ORIGINS: list = ["*"]
    
    # 其他配置
    MAX_CONTEXT_LENGTH: int = 4000
    TOP_K: int = 5
    SIMILARITY_THRESHOLD: float = 0.5  # 降低阈值到0.3，让更多结果进入候选池
    
    # NLTK配置
    NLTK_DATA_PATH: str = "./model_cache"
    
    class Config:
        env_file = ".env"
        case_sensitive = True
        extra = "allow"  # 允许额外的字段


# 创建全局配置实例
settings = Settings()
