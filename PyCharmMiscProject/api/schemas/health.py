from pydantic import BaseModel
from typing import Dict, Any


class HealthResponse(BaseModel):
    """健康检查响应模型"""
    status: str = "healthy"
    mysql_connected: bool
    hunyuan_connected: bool
    timestamp: str


class HealthStatus(BaseModel):
    """健康状态模型"""
    mysql_connected: bool
    vector_db_available: bool
    llm_available: bool
    overall_status: str
