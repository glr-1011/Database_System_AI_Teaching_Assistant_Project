from .config import settings


class APIConfig:
    """API配置类"""
    
    # API配置
    APP_NAME = settings.APP_NAME
    APP_VERSION = settings.APP_VERSION
    DEBUG = settings.DEBUG
    API_HOST = settings.API_HOST
    API_PORT = settings.API_PORT
    CORS_ORIGINS = settings.CORS_ORIGINS
    
    # 业务配置
    MAX_CONTEXT_LENGTH = settings.MAX_CONTEXT_LENGTH
    TOP_K = settings.TOP_K
    SIMILARITY_THRESHOLD = 0.5  # 降低阈值以提高召回率
    
    @classmethod
    def get_cors_config(cls):
        """获取CORS配置"""
        return {
            "allow_origins": cls.CORS_ORIGINS,
            "allow_credentials": True,
            "allow_methods": ["*"],
            "allow_headers": ["*"]
        }
    
    @classmethod
    def display_config(cls):
        """显示当前配置"""
        print("=" * 60)
        print("API配置信息")
        print("=" * 60)
        print(f"应用名称: {cls.APP_NAME}")
        print(f"应用版本: {cls.APP_VERSION}")
        print(f"调试模式: {cls.DEBUG}")
        print(f"API主机: {cls.API_HOST}")
        print(f"API端口: {cls.API_PORT}")
        print(f"CORS源: {cls.CORS_ORIGINS}")
        print(f"最大上下文长度: {cls.MAX_CONTEXT_LENGTH}")
        print(f"检索文档数: {cls.TOP_K}")
        print(f"相似度阈值: {cls.SIMILARITY_THRESHOLD}")
        print("=" * 60)
