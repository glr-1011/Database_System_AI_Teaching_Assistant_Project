class BaseApplicationException(Exception):
    """基础应用异常"""
    
    def __init__(self, message: str, code: int = 500):
        self.message = message
        self.code = code
        super().__init__(message)


class BusinessLogicException(BaseApplicationException):
    """业务逻辑异常"""
    
    def __init__(self, message: str, code: int = 400):
        super().__init__(message, code)


class ExternalServiceException(BaseApplicationException):
    """外部服务异常"""
    
    def __init__(self, message: str, code: int = 503):
        super().__init__(message, code)


class DataAccessException(BaseApplicationException):
    """数据访问异常"""
    
    def __init__(self, message: str, code: int = 500):
        super().__init__(message, code)


class ValidationException(BaseApplicationException):
    """数据验证异常"""
    
    def __init__(self, message: str, code: int = 400):
        super().__init__(message, code)