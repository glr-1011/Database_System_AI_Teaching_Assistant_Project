from .config import settings


class LLMConfig:
    """大语言模型配置类"""
    
    # LLM提供商
    LLM_PROVIDER = settings.LLM_PROVIDER
    
    # 腾讯混元配置
    TENCENT_SECRET_ID = settings.TENCENT_SECRET_ID
    TENCENT_SECRET_KEY = settings.TENCENT_SECRET_KEY
    TENCENT_REGION = settings.TENCENT_REGION
    TENCENT_HUNYUAN_MODEL = settings.TENCENT_HUNYUAN_MODEL
    
    # OpenAI配置
    OPENAI_API_KEY = settings.OPENAI_API_KEY
    OPENAI_MODEL = settings.OPENAI_MODEL
    
    # 本地LLM配置（离线模式）
    LOCAL_LLM_ENABLED = settings.LOCAL_LLM_ENABLED
    LOCAL_LLM_MODEL_NAME = settings.LOCAL_LLM_MODEL_NAME
    LOCAL_LLM_MODEL_PATH = settings.LOCAL_LLM_MODEL_PATH
    LOCAL_LLM_DEVICE = settings.LOCAL_LLM_DEVICE
    LOCAL_LLM_QUANTIZATION = settings.LOCAL_LLM_QUANTIZATION
    
    # 通用配置
    LLM_TEMPERATURE = settings.LLM_TEMPERATURE
    LLM_MAX_TOKENS = settings.LLM_MAX_TOKENS
    
    @classmethod
    def get_provider_config(cls):
        """获取当前提供商的配置"""
        if cls.LLM_PROVIDER == "tencent":
            return {
                "secret_id": cls.TENCENT_SECRET_ID,
                "secret_key": cls.TENCENT_SECRET_KEY,
                "region": cls.TENCENT_REGION,
                "model": cls.TENCENT_HUNYUAN_MODEL
            }
        elif cls.LLM_PROVIDER == "openai":
            return {
                "api_key": cls.OPENAI_API_KEY,
                "model": cls.OPENAI_MODEL
            }
        elif cls.LLM_PROVIDER == "local":
            return {
                "model_name": cls.LOCAL_LLM_MODEL_NAME,
                "model_path": cls.LOCAL_LLM_MODEL_PATH,
                "device": cls.LOCAL_LLM_DEVICE,
                "quantization": cls.LOCAL_LLM_QUANTIZATION
            }
        else:
            raise ValueError(f"不支持的LLM提供商: {cls.LLM_PROVIDER}")
    
    @classmethod
    def display_config(cls):
        """显示当前配置"""
        print("=" * 60)
        print("大语言模型配置信息")
        print("=" * 60)
        print(f"LLM提供商: {cls.LLM_PROVIDER}")
        if cls.LLM_PROVIDER == "tencent":
            print(f"腾讯云区域: {cls.TENCENT_REGION}")
            print(f"混元模型: {cls.TENCENT_HUNYUAN_MODEL}")
        elif cls.LLM_PROVIDER == "openai":
            print(f"OpenAI模型: {cls.OPENAI_MODEL}")
        elif cls.LLM_PROVIDER == "local":
            print(f"本地模型: {cls.LOCAL_LLM_MODEL_NAME}")
            print(f"模型路径: {cls.LOCAL_LLM_MODEL_PATH}")
            print(f"运行设备: {cls.LOCAL_LLM_DEVICE}")
            print(f"量化方式: {cls.LOCAL_LLM_QUANTIZATION}")
        print(f"温度参数: {cls.LLM_TEMPERATURE}")
        print(f"最大token数: {cls.LLM_MAX_TOKENS}")
        print("=" * 60)
