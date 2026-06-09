from typing import Dict, Any, Optional
from fastapi import HTTPException, status


class APIError(Exception):
    """API错误基类"""
    def __init__(self, message: str, status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


class DatabaseError(APIError):
    """数据库错误"""
    def __init__(self, message: str):
        super().__init__(message, status_code=status.HTTP_503_SERVICE_UNAVAILABLE)


class LLMError(APIError):
    """大语言模型错误"""
    def __init__(self, message: str):
        super().__init__(message, status_code=status.HTTP_503_SERVICE_UNAVAILABLE)


class VectorDBError(APIError):
    """向量数据库错误"""
    def __init__(self, message: str):
        super().__init__(message, status_code=status.HTTP_503_SERVICE_UNAVAILABLE)


class ValidationError(APIError):
    """验证错误"""
    def __init__(self, message: str):
        super().__init__(message, status_code=status.HTTP_400_BAD_REQUEST)


def create_error_response(error: APIError) -> Dict[str, Any]:
    """创建错误响应
    
    Args:
        error: API错误对象
    
    Returns:
        错误响应字典
    """
    return {
        "error": {
            "message": error.message,
            "status_code": error.status_code
        }
    }

def handle_api_error(error: Exception) -> HTTPException:
    """处理API错误
    
    Args:
        error: 异常对象
    
    Returns:
        HTTPException
    """
    if isinstance(error, APIError):
        return HTTPException(
            status_code=error.status_code,
            detail=error.message
        )
    elif isinstance(error, HTTPException):
        return error
    else:
        return HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="内部服务器错误"
        )
