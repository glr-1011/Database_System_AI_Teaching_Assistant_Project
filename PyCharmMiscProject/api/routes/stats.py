from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from api.middleware import APIResponse
from datetime import datetime
from api.dependencies import get_statistics_service

router = APIRouter(prefix="/api/stats", tags=["statistics"])


@router.get("")
def get_statistics(statistics_service = Depends(get_statistics_service)):
    """获取统计信息"""
    stats = statistics_service.get_statistics()
    stats_data = {
        "total_questions": stats.get("total_questions", 0),
        "total_students": stats.get("total_students", 0),
        "total_documents": stats.get("total_documents", 0),
        "total_chunks": stats.get("total_chunks", 0),
        "timestamp": datetime.now().isoformat()
    }
    return JSONResponse(
        content=APIResponse.success(data=stats_data, message="统计信息获取成功")
    )


@router.get("/details")
def get_statistics_details(statistics_service = Depends(get_statistics_service)):
    """获取统计详情"""
    stats = statistics_service.get_statistics()
    details = [
        {
            "name": "total_questions",
            "value": stats.get("total_questions", 0),
            "description": "总问题数"
        },
        {
            "name": "total_students",
            "value": stats.get("total_students", 0),
            "description": "总学生数"
        },
        {
            "name": "total_documents",
            "value": stats.get("total_documents", 0),
            "description": "总文档数"
        },
        {
            "name": "total_chunks",
            "value": stats.get("total_chunks", 0),
            "description": "总文本块数"
        }
    ]
    return JSONResponse(
        content=APIResponse.success(data=details, message="统计详情获取成功")
    )
