from fastapi import APIRouter, HTTPException, Depends, Form
from fastapi.responses import JSONResponse
from typing import List, Dict, Any, Optional
import logging
import json

from domain.entities.favorite import FavoriteEntity
from domain.repositories.favorite_repository import FavoriteRepository
from api.dependencies import get_favorite_repository
from api.middleware import APIResponse

router = APIRouter(prefix="/api/favorites", tags=["favorites"])
logger = logging.getLogger(__name__)


@router.post("/add")
def add_favorite(
    student_id: str = Form(...),
    content_type: str = Form(...),
    content_id: str = Form(...),
    content_title: Optional[str] = Form(None),
    content_summary: Optional[str] = Form(None),
    extra_data: Optional[str] = Form(None),
    repository: FavoriteRepository = Depends(get_favorite_repository)
):
    """添加收藏"""
    try:
        if not repository:
            raise HTTPException(status_code=503, detail="收藏功能未启用")
        
        # 检查是否已收藏
        if repository.is_favorited(student_id, content_type, content_id):
            return JSONResponse(
                content=APIResponse.success(data=None, message="已收藏"),
                media_type="application/json; charset=utf-8"
            )
        
        # 解析extra_data
        parsed_extra_data = None
        if extra_data:
            try:
                parsed_extra_data = json.loads(extra_data)
            except json.JSONDecodeError:
                parsed_extra_data = None
        
        # 创建收藏实体
        favorite = FavoriteEntity(
            student_id=student_id,
            content_type=content_type,
            content_id=content_id,
            content_title=content_title or "",
            content_summary=content_summary or "",
            extra_data=parsed_extra_data
        )
        
        saved_favorite = repository.save(favorite)
        
        return JSONResponse(
            content=APIResponse.success(data=saved_favorite.to_dict(), message="收藏成功"),
            media_type="application/json; charset=utf-8"
        )
    except HTTPException as e:
        raise
    except Exception as e:
        logger.error(f"添加收藏失败: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"添加收藏失败: {str(e)}"),
            media_type="application/json; charset=utf-8"
        )


@router.delete("/remove")
def remove_favorite(
    student_id: str,
    content_type: str,
    content_id: str,
    repository: FavoriteRepository = Depends(get_favorite_repository)
):
    """取消收藏"""
    try:
        if not repository:
            raise HTTPException(status_code=503, detail="收藏功能未启用")
        
        success = repository.delete_by_content(student_id, content_type, content_id)
        
        if success:
            return JSONResponse(
                content=APIResponse.success(data=None, message="取消收藏成功"),
                media_type="application/json; charset=utf-8"
            )
        else:
            return JSONResponse(
                status_code=404,
                content=APIResponse.error(404, "收藏记录不存在"),
                media_type="application/json; charset=utf-8"
            )
    except HTTPException as e:
        raise
    except Exception as e:
        logger.error(f"取消收藏失败: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"取消收藏失败: {str(e)}"),
            media_type="application/json; charset=utf-8"
        )


@router.get("/student/{student_id}")
def get_student_favorites(
    student_id: str,
    content_type: Optional[str] = None,
    page: int = 1,
    page_size: int = 20,
    repository: FavoriteRepository = Depends(get_favorite_repository)
):
    """获取学生的收藏列表"""
    try:
        if not repository:
            return JSONResponse(
                content=APIResponse.success(data=[], message="收藏功能未启用"),
                media_type="application/json; charset=utf-8"
            )
        
        if content_type:
            favorites = repository.get_by_type(student_id, content_type, page, page_size)
        else:
            favorites = repository.get_by_student_id(student_id, page, page_size)
        
        favorites_list = [item.to_dict() for item in favorites]
        
        return JSONResponse(
            content=APIResponse.success(data=favorites_list, message="获取收藏列表成功"),
            media_type="application/json; charset=utf-8"
        )
    except Exception as e:
        logger.error(f"获取收藏列表失败: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"获取收藏列表失败: {str(e)}"),
            media_type="application/json; charset=utf-8"
        )


@router.get("/check")
def check_favorite(
    student_id: str,
    content_type: str,
    content_id: str,
    repository: FavoriteRepository = Depends(get_favorite_repository)
):
    """检查是否已收藏"""
    try:
        if not repository:
            return JSONResponse(
                content=APIResponse.success(data={"is_favorited": False}, message="收藏功能未启用"),
                media_type="application/json; charset=utf-8"
            )
        
        is_favorited = repository.is_favorited(student_id, content_type, content_id)
        
        return JSONResponse(
            content=APIResponse.success(data={"is_favorited": is_favorited}, message="查询成功"),
            media_type="application/json; charset=utf-8"
        )
    except Exception as e:
        logger.error(f"检查收藏状态失败: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"检查收藏状态失败: {str(e)}"),
            media_type="application/json; charset=utf-8"
        )


@router.delete("/student/{student_id}")
def clear_all_favorites(
    student_id: str,
    repository: FavoriteRepository = Depends(get_favorite_repository)
):
    """清空学生所有收藏"""
    try:
        if not repository:
            raise HTTPException(status_code=503, detail="收藏功能未启用")
        
        deleted_count = repository.delete_by_student_id(student_id)
        
        return JSONResponse(
            content=APIResponse.success(
                data={"deleted_count": deleted_count},
                message=f"成功清空 {deleted_count} 条收藏"
            ),
            media_type="application/json; charset=utf-8"
        )
    except HTTPException as e:
        raise
    except Exception as e:
        logger.error(f"清空收藏失败: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"清空收藏失败: {str(e)}"),
            media_type="application/json; charset=utf-8"
        )