from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import JSONResponse
from typing import List, Dict, Any
import logging

from domain.repositories.sql_practice_history_repository import SQLPracticeHistoryRepository
from api.dependencies import get_sql_practice_history_repository
from api.middleware import APIResponse

router = APIRouter(prefix="/api/sql-history", tags=["sql-history"])
logger = logging.getLogger(__name__)


@router.get("/student/{student_id}")
def get_sql_practice_history(
    student_id: str,
    page: int = 1,
    page_size: int = 20,
    repository: SQLPracticeHistoryRepository = Depends(get_sql_practice_history_repository)
):
    """获取学生的SQL练习历史记录（支持分页）"""
    try:
        if not repository:
            return JSONResponse(
                content=APIResponse.success(data=[], message="SQL练习历史记录功能未启用"),
                media_type="application/json; charset=utf-8"
            )
        
        history = repository.get_by_student_id(student_id, page=page, page_size=page_size)
        history_list = [item.to_dict() for item in history]
        
        return JSONResponse(
            content=APIResponse.success(data=history_list, message="获取SQL练习历史成功"),
            media_type="application/json; charset=utf-8"
        )
    except Exception as e:
        logger.error(f"获取SQL练习历史失败: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"获取SQL练习历史失败: {str(e)}"),
            media_type="application/json; charset=utf-8"
        )


@router.get("/{history_id}")
def get_sql_practice_history_by_id(
    history_id: int,
    repository: SQLPracticeHistoryRepository = Depends(get_sql_practice_history_repository)
):
    """根据ID获取单条SQL练习历史记录"""
    try:
        if not repository:
            raise HTTPException(status_code=503, detail="SQL练习历史记录功能未启用")
        
        history = repository.get_by_id(history_id)
        if not history:
            return JSONResponse(
                status_code=404,
                content=APIResponse.error(404, "记录不存在"),
                media_type="application/json; charset=utf-8"
            )
        
        return JSONResponse(
            content=APIResponse.success(data=history.to_dict(), message="获取成功"),
            media_type="application/json; charset=utf-8"
        )
    except HTTPException as e:
        raise
    except Exception as e:
        logger.error(f"获取SQL练习历史记录失败: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"获取SQL练习历史记录失败: {str(e)}"),
            media_type="application/json; charset=utf-8"
        )


@router.delete("/{history_id}")
def delete_sql_practice_history(
    history_id: int,
    repository: SQLPracticeHistoryRepository = Depends(get_sql_practice_history_repository)
):
    """删除单条SQL练习历史记录"""
    try:
        if not repository:
            raise HTTPException(status_code=503, detail="SQL练习历史记录功能未启用")
        
        success = repository.delete_by_id(history_id)
        if success:
            return JSONResponse(
                content=APIResponse.success(data=None, message="删除成功"),
                media_type="application/json; charset=utf-8"
            )
        else:
            return JSONResponse(
                status_code=404,
                content=APIResponse.error(404, "记录不存在"),
                media_type="application/json; charset=utf-8"
            )
    except HTTPException as e:
        raise
    except Exception as e:
        logger.error(f"删除SQL练习历史记录失败: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"删除SQL练习历史记录失败: {str(e)}"),
            media_type="application/json; charset=utf-8"
        )


@router.delete("/student/{student_id}")
def delete_all_sql_practice_history(
    student_id: str,
    repository: SQLPracticeHistoryRepository = Depends(get_sql_practice_history_repository)
):
    """删除学生的所有SQL练习历史记录"""
    try:
        if not repository:
            raise HTTPException(status_code=503, detail="SQL练习历史记录功能未启用")
        
        deleted_count = repository.delete_by_student_id(student_id)
        
        return JSONResponse(
            content=APIResponse.success(
                data={"deleted_count": deleted_count},
                message=f"成功删除 {deleted_count} 条记录"
            ),
            media_type="application/json; charset=utf-8"
        )
    except HTTPException as e:
        raise
    except Exception as e:
        logger.error(f"删除学生SQL练习历史失败: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"删除学生SQL练习历史失败: {str(e)}"),
            media_type="application/json; charset=utf-8"
        )