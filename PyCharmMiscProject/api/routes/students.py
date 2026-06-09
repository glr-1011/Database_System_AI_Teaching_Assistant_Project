from fastapi import APIRouter, HTTPException, Depends, Query
from fastapi.responses import JSONResponse
from typing import Optional, List, Dict, Any
from pydantic import BaseModel
from datetime import datetime
from application.services.student_service import StudentService
from application.services.question_service import QuestionService
from api.dependencies import get_student_repository, get_question_service
from api.middleware import APIResponse

router = APIRouter(prefix="/api", tags=["students"])


class StudentCreateRequest(BaseModel):
    student_id: str
    name: str
    email: Optional[str] = None
    class_name: Optional[str] = None
    skill_level: Optional[str] = "beginner"
    current_chapter: Optional[int] = 1
    total_experiments_completed: Optional[int] = 0
    password: Optional[str] = None


class StudentUpdateRequest(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None
    class_name: Optional[str] = None
    skill_level: Optional[str] = None
    current_chapter: Optional[int] = None
    total_experiments_completed: Optional[int] = None


class StudentResponse(BaseModel):
    id: Optional[int] = None
    student_id: str
    name: str
    email: Optional[str] = None
    class_name: Optional[str] = None
    skill_level: Optional[str] = None
    current_chapter: Optional[int] = None
    total_experiments_completed: int = 0
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


def get_student_service():
    student_repository = get_student_repository()
    return StudentService(student_repository)


@router.get("/students/{student_id}")
def get_student(student_id: str, student_service: StudentService = Depends(get_student_service)):
    """获取学生信息（登录）"""
    try:
        student = student_service.get_student(student_id)
        if not student:
            return JSONResponse(
                status_code=404,
                content=APIResponse.error(404, "学生不存在")
            )
        return JSONResponse(
            content=APIResponse.success(data=student.to_dict(), message="获取学生信息成功")
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"获取学生信息失败: {str(e)}")
        )


# 问题相关接口
@router.get("/questions")
def get_questions(
    student_id: Optional[str] = Query(None, description="学生ID"),
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(50, ge=1, le=100, description="每页数量"),
    question_service: QuestionService = Depends(get_question_service)
):
    """获取问题列表"""
    try:
        if student_id:
            questions = question_service.get_question_history(student_id)
        else:
            questions = []
        
        data = {
            "questions": questions,
            "total": len(questions),
            "page": page,
            "page_size": page_size
        }
        return JSONResponse(
            content=APIResponse.success(data=data, message="获取问题列表成功")
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"获取问题列表失败: {str(e)}")
        )


@router.delete("/questions/{question_id}")
def delete_question(
    question_id: int,
    question_service: QuestionService = Depends(get_question_service)
):
    """删除问题"""
    try:
        success = question_service.delete_question(question_id)
        if success:
            return JSONResponse(
                content=APIResponse.success(data={"success": True}, message="删除成功")
            )
        else:
            return JSONResponse(
                status_code=404,
                content=APIResponse.error(404, "问题不存在")
            )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"删除问题失败: {str(e)}")
        )


# 历史记录相关接口
@router.get("/history/{session_id}")
def get_history(
    session_id: str,
    question_service: QuestionService = Depends(get_question_service)
):
    """获取会话历史"""
    try:
        history = question_service.get_session_history(session_id)
        return JSONResponse(
            content=APIResponse.success(data=history, message="获取历史记录成功")
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"获取历史记录失败: {str(e)}")
        )


@router.post("/students")
def create_student(request: StudentCreateRequest, student_service: StudentService = Depends(get_student_service)):
    """创建学生（注册）"""
    try:
        # 检查学生是否已存在
        existing_student = student_service.get_student(request.student_id)
        if existing_student:
            return JSONResponse(
                status_code=400,
                content=APIResponse.error(400, "学号已存在")
            )
        
        student_data = {
            "student_id": request.student_id,
            "name": request.name,
            "email": request.email,
            "class_name": request.class_name,
            "skill_level": request.skill_level or "beginner",
            "current_chapter": request.current_chapter or 1,
            "total_experiments_completed": request.total_experiments_completed or 0,
            "password": request.password
        }
        
        student = student_service.create_student(student_data)
        return JSONResponse(
            content=APIResponse.success(data=student.to_dict(), message="创建学生成功")
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"创建学生失败: {str(e)}")
        )


@router.put("/students/{student_id}")
def update_student(
    student_id: str,
    request: StudentUpdateRequest,
    student_service: StudentService = Depends(get_student_service)
):
    """更新学生信息"""
    try:
        student_data = {
            "name": request.name,
            "email": request.email,
            "class_name": request.class_name,
            "skill_level": request.skill_level,
            "current_chapter": request.current_chapter,
            "total_experiments_completed": request.total_experiments_completed
        }

        # 过滤掉None值
        student_data = {k: v for k, v in student_data.items() if v is not None}

        student = student_service.update_student(student_id, student_data)
        if not student:
            return JSONResponse(
                status_code=404,
                content=APIResponse.error(404, "学生不存在")
            )

        return JSONResponse(
            content=APIResponse.success(data=student.to_dict(), message="更新学生信息成功")
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"更新学生信息失败: {str(e)}")
        )


@router.delete("/students/{student_id}")
def delete_student(
    student_id: str,
    student_service: StudentService = Depends(get_student_service)
):
    """删除学生"""
    try:
        success = student_service.delete_student(student_id)
        if success:
            return JSONResponse(
                content=APIResponse.success(data={"success": True}, message="删除成功")
            )
        else:
            return JSONResponse(
                status_code=404,
                content=APIResponse.error(404, "学生不存在")
            )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"删除学生失败: {str(e)}")
        )
