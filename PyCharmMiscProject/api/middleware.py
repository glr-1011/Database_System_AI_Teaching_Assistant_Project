from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from domain.exceptions.base_exceptions import (
    BusinessLogicException, ExternalServiceException, 
    DataAccessException, ValidationException
)
import logging
import json
from datetime import datetime

# 配置日志
logger = logging.getLogger(__name__)


class APIResponse:
    """统一API响应格式（支持UTF-8编码）"""
    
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
    
    @staticmethod
    def create_json_response(content, status_code=200):
        """创建JSON响应，确保使用UTF-8编码"""
        return JSONResponse(
            status_code=status_code,
            content=content,
            headers={"Content-Type": "application/json; charset=utf-8"}
        )


def setup_exception_handlers(app: FastAPI, debug: bool = False):
    """设置全局异常处理器（确保UTF-8编码）"""
    
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        """处理请求验证错误"""
        errors = []
        for error in exc.errors():
            field = ".".join(str(loc) for loc in error.get("loc", []))
            msg = error.get("msg", "验证错误")
            errors.append(f"{field}: {msg}")
        
        error_message = "; ".join(errors)
        logger.warning(f"请求验证错误: {error_message}")
        
        return JSONResponse(
            status_code=422,
            content=APIResponse.error(422, f"请求参数错误: {error_message}"),
            headers={"Content-Type": "application/json; charset=utf-8"}
        )
    
    @app.exception_handler(ValidationException)
    async def validation_exception_handler(request: Request, exc: ValidationException):
        """处理业务验证错误"""
        logger.warning(f"业务验证错误: {exc.message}")
        return JSONResponse(
            status_code=exc.code,
            content=APIResponse.error(exc.code, exc.message),
            headers={"Content-Type": "application/json; charset=utf-8"}
        )
    
    @app.exception_handler(BusinessLogicException)
    async def business_logic_exception_handler(request: Request, exc: BusinessLogicException):
        """处理业务逻辑错误"""
        logger.error(f"业务逻辑错误: {exc.message}")
        return JSONResponse(
            status_code=exc.code,
            content=APIResponse.error(exc.code, exc.message),
            headers={"Content-Type": "application/json; charset=utf-8"}
        )
    
    @app.exception_handler(ExternalServiceException)
    async def external_service_exception_handler(request: Request, exc: ExternalServiceException):
        """处理外部服务错误"""
        logger.error(f"外部服务错误: {exc.message}")
        return JSONResponse(
            status_code=exc.code,
            content=APIResponse.error(exc.code, exc.message),
            headers={"Content-Type": "application/json; charset=utf-8"}
        )
    
    @app.exception_handler(DataAccessException)
    async def data_access_exception_handler(request: Request, exc: DataAccessException):
        """处理数据访问错误"""
        logger.error(f"数据访问错误: {exc.message}")
        return JSONResponse(
            status_code=exc.code,
            content=APIResponse.error(exc.code, exc.message),
            headers={"Content-Type": "application/json; charset=utf-8"}
        )
    
    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        """处理通用错误"""
        error_message = str(exc) if debug else "服务器内部错误"
        logger.error(f"通用错误: {str(exc)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, error_message),
            headers={"Content-Type": "application/json; charset=utf-8"}
        )
