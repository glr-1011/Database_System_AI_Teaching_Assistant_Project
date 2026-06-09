import logging
import os
from datetime import datetime


def setup_logger(name: str, log_file: str = None, level: int = logging.INFO) -> logging.Logger:
    """设置日志记录器
    
    Args:
        name: 日志记录器名称
        log_file: 日志文件路径
        level: 日志级别
    
    Returns:
        配置好的日志记录器
    """
    # 创建日志记录器
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 避免重复添加处理器
    if not logger.handlers:
        # 创建控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        
        # 创建文件处理器
        if log_file:
            # 确保日志目录存在
            log_dir = os.path.dirname(log_file)
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir)
            
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setLevel(level)
        
        # 定义日志格式
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # 设置处理器格式
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        if log_file:
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
    
    return logger


def get_default_logger() -> logging.Logger:
    """获取默认日志记录器
    
    Returns:
        默认日志记录器
    """
    log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'logs')
    log_file = os.path.join(log_dir, f"app_{datetime.now().strftime('%Y%m%d')}.log")
    return setup_logger('app', log_file)


def log_error(logger: logging.Logger, message: str, exc_info: bool = False):
    """记录错误日志
    
    Args:
        logger: 日志记录器
        message: 错误信息
        exc_info: 是否包含异常信息
    """
    logger.error(message, exc_info=exc_info)


def log_info(logger: logging.Logger, message: str):
    """记录信息日志
    
    Args:
        logger: 日志记录器
        message: 信息内容
    """
    logger.info(message)


def log_debug(logger: logging.Logger, message: str):
    """记录调试日志
    
    Args:
        logger: 日志记录器
        message: 调试信息
    """
    logger.debug(message)
