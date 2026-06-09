from pydantic import BaseModel
from typing import Dict, Any


class StatisticsResponse(BaseModel):
    """统计信息响应模型"""
    total_questions: int
    total_students: int
    total_documents: int
    total_chunks: int
    timestamp: str


class StatisticsDetail(BaseModel):
    """统计详情模型"""
    name: str
    value: int
    description: str
