import logging
import traceback
from typing import Dict, Any, Optional
from datetime import datetime
from fastapi import Request, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from domain.exceptions.base_exceptions import (
    BaseApplicationException,
    BusinessLogicException,
    ExternalServiceException,
    DataAccessException,
    ValidationException
)


class APIResponse:
    """统一API响应格式"""
    
    @staticmethod
    def success(data=None, message="操作成功"):
        """成功响应"""
        return {
            "code": 200,
            "message": message,
            "data": data,
            "timestamp": datetime.now().isoformat()
        }
    
    @staticmethod
    def error(code, message):
        """错误响应"""
        return {
            "code": code,
            "message": message,
            "data": None,
            "timestamp": datetime.now().isoformat()
        }


class ErrorResponse:
    """统一错误响应格式"""
    
    @staticmethod
    def create(
        error: str,
        detail: Optional[str] = None,
        code: int = 500,
        timestamp: Optional[str] = None,
        request_id: Optional[str] = None,
        stack_trace: Optional[str] = None
    ) -> Dict[str, Any]:
        """创建错误响应
        
        Args:
            error: 错误信息
            detail: 详细错误信息
            code: 错误代码
            timestamp: 时间戳
            request_id: 请求ID（用于追踪）
            stack_trace: 堆栈跟踪（仅开发环境）
        
        Returns:
            错误响应字典
        """
        response = {
            "error": error,
            "code": code,
            "timestamp": timestamp or datetime.now().isoformat()
        }
        
        if detail:
            response["detail"] = detail
        
        if request_id:
            response["request_id"] = request_id
        
        if stack_trace:
            response["stack_trace"] = stack_trace
        
        return response


class ExceptionHandler:
    """统一异常处理器"""
    
    def __init__(self, logger: logging.Logger, debug: bool = False):
        self.logger = logger
        self.debug = debug
    
    def log_exception(self, exc: Exception, context: Dict[str, Any] = None):
        """记录异常信息
        
        Args:
            exc: 异常对象
            context: 上下文信息
        """
        context = context or {}
        
        log_data = {
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
            "context": context
        }
        
        if isinstance(exc, BaseApplicationException):
            self.logger.warning(f"业务异常: {log_data}")
        else:
            self.logger.error(f"系统异常: {log_data}", exc_info=True)
    
    def handle_base_exception(self, exc: BaseApplicationException, request: Request) -> JSONResponse:
        """处理基础应用异常"""
        self.log_exception(exc, {
            "path": request.url.path,
            "method": request.method,
            "client": request.client.host if request.client else None
        })
        
        error_response = ErrorResponse.create(
            error=exc.message,
            code=exc.code,
            request_id=self._get_request_id(request)
        )
        
        return JSONResponse(
            status_code=exc.code,
            content=error_response
        )
    
    def handle_validation_exception(self, exc: RequestValidationError, request: Request) -> JSONResponse:
        """处理验证异常"""
        self.log_exception(exc, {
            "path": request.url.path,
            "method": request.method,
            "errors": exc.errors()
        })
        
        error_details = []
        for error in exc.errors():
            field = ".".join(str(loc) for loc in error["loc"])
            error_details.append(f"{field}: {error['msg']}")
        
        error_response = ErrorResponse.create(
            error="请求参数验证失败",
            detail="; ".join(error_details),
            code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            request_id=self._get_request_id(request)
        )
        
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=error_response
        )
    
    def handle_generic_exception(self, exc: Exception, request: Request) -> JSONResponse:
        """处理通用异常"""
        self.log_exception(exc, {
            "path": request.url.path,
            "method": request.method,
            "client": request.client.host if request.client else None
        })
        
        stack_trace = traceback.format_exc() if self.debug else None
        
        error_response = ErrorResponse.create(
            error="服务器内部错误",
            detail=str(exc) if self.debug else "请稍后重试或联系管理员",
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            request_id=self._get_request_id(request),
            stack_trace=stack_trace
        )
        
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=error_response
        )
    
    def _get_request_id(self, request: Request) -> Optional[str]:
        """获取请求ID"""
        return getattr(request.state, 'request_id', None)


def setup_exception_handlers(app, debug: bool = False):
    """设置全局异常处理器
    
    Args:
        app: FastAPI应用实例
        debug: 是否为调试模式
    """
    logger = logging.getLogger(__name__)
    handler = ExceptionHandler(logger, debug)
    
    @app.exception_handler(BaseApplicationException)
    async def base_application_exception_handler(request: Request, exc: BaseApplicationException):
        return handler.handle_base_exception(exc, request)
    
    @app.exception_handler(BusinessLogicException)
    async def business_logic_exception_handler(request: Request, exc: BusinessLogicException):
        return handler.handle_base_exception(exc, request)
    
    @app.exception_handler(ExternalServiceException)
    async def external_service_exception_handler(request: Request, exc: ExternalServiceException):
        return handler.handle_base_exception(exc, request)
    
    @app.exception_handler(DataAccessException)
    async def data_access_exception_handler(request: Request, exc: DataAccessException):
        return handler.handle_base_exception(exc, request)
    
    @app.exception_handler(ValidationException)
    async def validation_exception_handler(request: Request, exc: ValidationException):
        return handler.handle_base_exception(exc, request)
    
    @app.exception_handler(RequestValidationError)
    async def request_validation_exception_handler(request: Request, exc: RequestValidationError):
        return handler.handle_validation_exception(exc, request)
    
    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception):
        return handler.handle_generic_exception(exc, request)
    
    logger.info("全局异常处理器已设置")
