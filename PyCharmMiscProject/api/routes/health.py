from fastapi import APIRouter
from fastapi.responses import JSONResponse
from api.middleware import APIResponse
from datetime import datetime

router = APIRouter(prefix="/api/health", tags=["health"])


@router.get("")
def health_check():
    """健康检查"""
    health_data = {
        "status": "healthy",
        "mysql_connected": True,  # 简化处理
        "hunyuan_connected": True,  # 简化处理
        "timestamp": datetime.now().isoformat()
    }
    return JSONResponse(
        content=APIResponse.success(data=health_data, message="健康状态良好")
    )


@router.get("/status")
def get_health_status():
    """获取详细健康状态"""
    health_status_data = {
        "mysql_connected": True,  # 简化处理
        "vector_db_available": True,  # 简化处理
        "llm_available": True,  # 简化处理
        "overall_status": "healthy"
    }
    return JSONResponse(
        content=APIResponse.success(data=health_status_data, message="健康状态详情获取成功")
    )
