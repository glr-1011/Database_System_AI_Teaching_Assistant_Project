"""
统一配置管理模块

本模块整合了所有配置管理功能，提供统一的配置接口。

功能：
1. 统一配置加载 - 从环境变量、.env文件、默认值加载配置
2. 配置验证 - 验证配置的有效性和完整性
3. 配置文档 - 自动生成配置文档
4. 配置热更新 - 支持运行时更新配置

使用方式：
    from config.unified_config import get_config, validate_config
    
    config = get_config()
    validate_config()
"""

import os
import sys
from typing import Dict, Any, List, Optional
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import logging
logger = logging.getLogger(__name__)


class ConfigSource(Enum):
    """配置来源枚举"""
    DEFAULT = "default"
    ENV_FILE = "env_file"
    ENV_VAR = "env_var"
    RUNTIME = "runtime"


@dataclass
class ConfigItem:
    """配置项定义"""
    key: str
    value: Any
    default: Any
    description: str
    source: ConfigSource
    required: bool = False
    sensitive: bool = False


class UnifiedConfig:
    """统一配置管理类
    
    整合了所有配置管理功能，提供统一的配置接口。
    
    Attributes:
        config_items: 配置项字典
        validation_errors: 验证错误列表
    """
    
    def __init__(self):
        """初始化统一配置管理"""
        self.config_items: Dict[str, ConfigItem] = {}
        self.validation_errors: List[str] = []
        self._init_config_definitions()
        self._load_config()
    
    def _init_config_definitions(self):
        """初始化配置定义"""
        self.config_definitions = {
            # 应用配置
            'APP_NAME': {
                'default': '数据库课程AI助教',
                'description': '应用名称',
                'required': False,
                'sensitive': False
            },
            'APP_VERSION': {
                'default': '1.0.0',
                'description': '应用版本',
                'required': False,
                'sensitive': False
            },
            'DEBUG': {
                'default': False,
                'description': '调试模式',
                'required': False,
                'sensitive': False
            },
            
            # API配置
            'API_HOST': {
                'default': '0.0.0.0',
                'description': 'API服务主机',
                'required': False,
                'sensitive': False
            },
            'API_PORT': {
                'default': 8000,
                'description': 'API服务端口',
                'required': False,
                'sensitive': False
            },
            'CORS_ORIGINS': {
                'default': ['*'],
                'description': 'CORS允许的源',
                'required': False,
                'sensitive': False
            },
            
            # 数据库配置
            'DB_TYPE': {
                'default': 'mysql',
                'description': '数据库类型',
                'required': False,
                'sensitive': False
            },
            'MYSQL_HOST': {
                'default': 'localhost',
                'description': 'MySQL主机',
                'required': False,
                'sensitive': False
            },
            'MYSQL_PORT': {
                'default': 3306,
                'description': 'MySQL端口',
                'required': False,
                'sensitive': False
            },
            'MYSQL_DATABASE': {
                'default': 'database_tutor',
                'description': 'MySQL数据库名',
                'required': False,
                'sensitive': False
            },
            'MYSQL_USER': {
                'default': 'root',
                'description': 'MySQL用户名',
                'required': False,
                'sensitive': False
            },
            'MYSQL_PASSWORD': {
                'default': '',
                'description': 'MySQL密码',
                'required': False,
                'sensitive': True
            },
            
            # 向量数据库配置
            'VECTOR_DB_PATH': {
                'default': './chroma_db',
                'description': '向量数据库路径',
                'required': False,
                'sensitive': False
            },
            'VECTOR_COLLECTION_NAME': {
                'default': 'database_course',
                'description': '向量集合名称',
                'required': False,
                'sensitive': False
            },
            'EMBEDDING_MODEL': {
                'default': 'BAAI/bge-large-zh',
                'description': '嵌入模型名称',
                'required': False,
                'sensitive': False
            },
            
            # LLM配置
            'LLM_PROVIDER': {
                'default': 'tencent',
                'description': 'LLM提供商',
                'required': True,
                'sensitive': False
            },
            'TENCENT_SECRET_ID': {
                'default': None,
                'description': '腾讯云Secret ID',
                'required': False,
                'sensitive': True
            },
            'TENCENT_SECRET_KEY': {
                'default': None,
                'description': '腾讯云Secret Key',
                'required': False,
                'sensitive': True
            },
            'TENCENT_REGION': {
                'default': 'ap-beijing',
                'description': '腾讯云区域',
                'required': False,
                'sensitive': False
            },
            'TENCENT_HUNYUAN_MODEL': {
                'default': 'hunyuan-pro',
                'description': '腾讯混元模型',
                'required': False,
                'sensitive': False
            },
            'OPENAI_API_KEY': {
                'default': None,
                'description': 'OpenAI API Key',
                'required': False,
                'sensitive': True
            },
            'OPENAI_MODEL': {
                'default': 'gpt-3.5-turbo',
                'description': 'OpenAI模型',
                'required': False,
                'sensitive': False
            },
            'LLM_TEMPERATURE': {
                'default': 0.3,
                'description': 'LLM温度参数',
                'required': False,
                'sensitive': False
            },
            'LLM_MAX_TOKENS': {
                'default': 1024,
                'description': 'LLM最大token数',
                'required': False,
                'sensitive': False
            },
            
            # RAG配置
            'MAX_CONTEXT_LENGTH': {
                'default': 4000,
                'description': '最大上下文长度',
                'required': False,
                'sensitive': False
            },
            'TOP_K': {
                'default': 5,
                'description': '检索文档数量',
                'required': False,
                'sensitive': False
            },
            'SIMILARITY_THRESHOLD': {
                'default': 0.4,
                'description': '相似度阈值',
                'required': False,
                'sensitive': False
            },
        }
    
    def _load_config(self):
        """加载配置"""
        for key, definition in self.config_definitions.items():
            value = self._get_config_value(key)
            
            self.config_items[key] = ConfigItem(
                key=key,
                value=value,
                default=definition['default'],
                description=definition['description'],
                source=self._get_config_source(key),
                required=definition['required'],
                sensitive=definition['sensitive']
            )
    
    def _get_config_value(self, key: str) -> Any:
        """获取配置值
        
        优先级：环境变量 > .env文件 > 默认值
        """
        definition = self.config_definitions.get(key, {})
        default = definition.get('default')
        
        env_value = os.getenv(key)
        if env_value is not None:
            return self._parse_value(env_value, type(default))
        
        return default
    
    def _parse_value(self, value: str, value_type: type) -> Any:
        """解析配置值"""
        if value_type == bool:
            return value.lower() in ('true', '1', 'yes', 'on')
        elif value_type == int:
            return int(value)
        elif value_type == float:
            return float(value)
        elif value_type == list:
            return value.split(',')
        else:
            return value
    
    def _get_config_source(self, key: str) -> ConfigSource:
        """获取配置来源"""
        if os.getenv(key) is not None:
            return ConfigSource.ENV_VAR
        
        env_file = Path(project_root) / '.env'
        if env_file.exists():
            with open(env_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip().startswith(f'{key}='):
                        return ConfigSource.ENV_FILE
        
        return ConfigSource.DEFAULT
    
    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值
        
        Args:
            key: 配置键
            default: 默认值
            
        Returns:
            配置值
        """
        if key in self.config_items:
            return self.config_items[key].value
        return default
    
    def set(self, key: str, value: Any):
        """设置配置值（运行时）
        
        Args:
            key: 配置键
            value: 配置值
        """
        if key in self.config_items:
            self.config_items[key].value = value
            self.config_items[key].source = ConfigSource.RUNTIME
        else:
            self.config_items[key] = ConfigItem(
                key=key,
                value=value,
                default=value,
                description='运行时添加的配置',
                source=ConfigSource.RUNTIME,
                required=False,
                sensitive=False
            )
    
    def validate(self) -> bool:
        """验证配置
        
        Returns:
            是否验证通过
        """
        self.validation_errors = []
        
        for key, item in self.config_items.items():
            if item.required and item.value is None:
                self.validation_errors.append(f"必需配置项 {key} 未设置")
        
        if self.get('LLM_PROVIDER') == 'tencent':
            if not self.get('TENCENT_SECRET_ID'):
                self.validation_errors.append("使用腾讯云LLM时需要设置 TENCENT_SECRET_ID")
            if not self.get('TENCENT_SECRET_KEY'):
                self.validation_errors.append("使用腾讯云LLM时需要设置 TENCENT_SECRET_KEY")
        
        elif self.get('LLM_PROVIDER') == 'openai':
            if not self.get('OPENAI_API_KEY'):
                self.validation_errors.append("使用OpenAI LLM时需要设置 OPENAI_API_KEY")
        
        return len(self.validation_errors) == 0
    
    def get_validation_errors(self) -> List[str]:
        """获取验证错误
        
        Returns:
            验证错误列表
        """
        return self.validation_errors
    
    def display(self, show_sensitive: bool = False):
        """显示配置信息
        
        Args:
            show_sensitive: 是否显示敏感信息
        """
        print("=" * 80)
        print("配置信息")
        print("=" * 80)
        
        categories = {
            '应用配置': ['APP_NAME', 'APP_VERSION', 'DEBUG'],
            'API配置': ['API_HOST', 'API_PORT', 'CORS_ORIGINS'],
            '数据库配置': ['DB_TYPE', 'MYSQL_HOST', 'MYSQL_PORT', 'MYSQL_DATABASE', 'MYSQL_USER'],
            '向量数据库配置': ['VECTOR_DB_PATH', 'VECTOR_COLLECTION_NAME', 'EMBEDDING_MODEL'],
            'LLM配置': ['LLM_PROVIDER', 'LLM_TEMPERATURE', 'LLM_MAX_TOKENS'],
            'RAG配置': ['MAX_CONTEXT_LENGTH', 'TOP_K', 'SIMILARITY_THRESHOLD']
        }
        
        for category, keys in categories.items():
            print(f"\n{category}:")
            print("-" * 40)
            for key in keys:
                if key in self.config_items:
                    item = self.config_items[key]
                    value = item.value if not item.sensitive or show_sensitive else '******'
                    print(f"  {key}: {value} ({item.source.value})")
        
        print("\n" + "=" * 80)
    
    def to_dict(self, show_sensitive: bool = False) -> Dict[str, Any]:
        """转换为字典
        
        Args:
            show_sensitive: 是否显示敏感信息
            
        Returns:
            配置字典
        """
        result = {}
        for key, item in self.config_items.items():
            value = item.value if not item.sensitive or show_sensitive else '******'
            result[key] = value
        return result
    
    def generate_env_template(self, output_path: str = None):
        """生成.env模板文件
        
        Args:
            output_path: 输出文件路径
        """
        if output_path is None:
            output_path = str(Path(project_root) / '.env.template')
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("# 数据库课程AI助教配置文件\n")
            f.write("# 复制此文件为.env并填写相应的值\n\n")
            
            categories = {
                '应用配置': ['APP_NAME', 'APP_VERSION', 'DEBUG'],
                'API配置': ['API_HOST', 'API_PORT', 'CORS_ORIGINS'],
                '数据库配置': ['DB_TYPE', 'MYSQL_HOST', 'MYSQL_PORT', 'MYSQL_DATABASE', 'MYSQL_USER', 'MYSQL_PASSWORD'],
                '向量数据库配置': ['VECTOR_DB_PATH', 'VECTOR_COLLECTION_NAME', 'EMBEDDING_MODEL'],
                'LLM配置': ['LLM_PROVIDER', 'TENCENT_SECRET_ID', 'TENCENT_SECRET_KEY', 'TENCENT_REGION', 'TENCENT_HUNYUAN_MODEL', 'OPENAI_API_KEY', 'OPENAI_MODEL', 'LLM_TEMPERATURE', 'LLM_MAX_TOKENS'],
                'RAG配置': ['MAX_CONTEXT_LENGTH', 'TOP_K', 'SIMILARITY_THRESHOLD']
            }
            
            for category, keys in categories.items():
                f.write(f"# {category}\n")
                for key in keys:
                    if key in self.config_definitions:
                        definition = self.config_definitions[key]
                        f.write(f"# {definition['description']}\n")
                        if definition['required']:
                            f.write(f"# [必需]\n")
                        if definition['sensitive']:
                            f.write(f"# [敏感]\n")
                        f.write(f"{key}={definition['default'] if definition['default'] is not None else ''}\n\n")
                f.write("\n")
        
        logger.info(f"已生成配置模板文件: {output_path}")


_unified_config: Optional[UnifiedConfig] = None


def get_config() -> UnifiedConfig:
    """获取统一配置实例
    
    Returns:
        统一配置实例
    """
    global _unified_config
    if _unified_config is None:
        _unified_config = UnifiedConfig()
    return _unified_config


def validate_config() -> bool:
    """验证配置
    
    Returns:
        是否验证通过
    """
    config = get_config()
    is_valid = config.validate()
    
    if not is_valid:
        logger.error("配置验证失败:")
        for error in config.get_validation_errors():
            logger.error(f"  - {error}")
    
    return is_valid


def reload_config():
    """重新加载配置"""
    global _unified_config
    _unified_config = UnifiedConfig()
    logger.info("配置已重新加载")


if __name__ == "__main__":
    config = get_config()
    config.display(show_sensitive=False)
    
    print("\n验证配置...")
    if validate_config():
        print("✅ 配置验证通过")
    else:
        print("❌ 配置验证失败")
        for error in config.get_validation_errors():
            print(f"  - {error}")
    
    print("\n生成配置模板...")
    config.generate_env_template()
