from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import StreamingResponse, JSONResponse
from typing import List, Dict, Any, Generator
import json
import logging
from datetime import datetime

from api.schemas.question import (
    QuestionRequest, QuestionResponse, QuestionCreateRequest, 
    EntityQuestionResponse, SourceInfo, QualityMetrics,
    ChoiceQuestionRequest, ChoiceQuestionResponse,
    FillBlankQuestionRequest, FillBlankQuestionResponse,
    SQLGenerationRequest, SQLGenerationResponse,
    SQLEvaluationRequest, SQLEvaluationResponse
)
from application.services.question_service import QuestionService
from application.usecases.answer_question import AnswerQuestionUseCase
from domain.exceptions.base_exceptions import (
    BusinessLogicException, ExternalServiceException, 
    DataAccessException, ValidationException
)
from api.dependencies import get_question_service, get_rag_service
from api.middleware import APIResponse
from infrastructure.streaming import StreamingResponseGenerator, streaming_manager
from api.utils.response_utils import ResponseUtils

router = APIRouter(prefix="/api/question", tags=["question"])
logger = logging.getLogger(__name__)


@router.post("")
def answer_question(request: QuestionRequest, question_service: QuestionService = Depends(get_question_service)):
    """回答问题"""
    try:
        result = question_service.answer_question(
            student_id=request.student_id,
            question_text=request.question,
            session_id=request.session_id
        )
        
        # 处理来源信息（与离线接口保持一致）
        sources = ResponseUtils.process_sources(result.get("sources", []))
        
        # 计算质量指标
        quality_metrics = ResponseUtils.calculate_quality_metrics(
            result.get("answer", ""), sources
        )
        
        # 构建响应
        response_data = QuestionResponse(
            question_id=result.get("question_id"),
            question=result.get("question", ""),
            answer=result.get("answer", ""),
            sources=sources,
            quality_metrics=quality_metrics,
            timestamp=result.get("created_at", datetime.now().isoformat()),
            student_id=result.get("student_id", "default"),
            session_id=result.get("session_id", "default")
        )
        
        return JSONResponse(
            content=APIResponse.success(data=response_data.dict(), message="回答生成成功"),
            media_type="application/json; charset=utf-8"
        )
    except (ValidationException, BusinessLogicException, ExternalServiceException, DataAccessException):
        raise
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"回答问题失败: {str(e)}"),
            media_type="application/json; charset=utf-8"
        )


@router.post("/with-entity")
def answer_question_with_entity(request: QuestionCreateRequest, question_service: QuestionService = Depends(get_question_service)):
    """使用实体类回答问题"""
    try:
        result = question_service.answer_question(
            student_id=request.student.student_id,
            question_text=request.question.content,
            session_id=request.session_id
        )
        
        response_data = EntityQuestionResponse(
            question={
                "student_id": result["student_id"],
                "question": result["question"],
                "answer": result["answer"],
                "session_id": result["session_id"],
                "is_resolved": True,
                "created_at": result["created_at"],
                "answered_at": result.get("answered_at", result["created_at"])
            },
            student=request.student,
            sources=result.get("sources", []),
            quality_metrics={
                "answer_length": len(result["answer"]),
                "avg_relevance": sum(s.get('similarity', 0) for s in result.get("sources", [])) / len(result.get("sources", [])) if result.get("sources") else 0,
                "keyword_coverage": 0.8 if result.get("sources") else 0
            },
            timestamp=result["created_at"]
        )
        
        return JSONResponse(
            content=APIResponse.success(data=response_data.dict(), message="回答生成成功"),
            media_type="application/json; charset=utf-8"
        )
    except (ValidationException, BusinessLogicException, ExternalServiceException, DataAccessException):
        raise
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"回答问题失败: {str(e)}")
        )


@router.get("/history/{session_id}")
def get_session_history(
    session_id: str, 
    page: int = 1, 
    page_size: int = 20,
    question_service: QuestionService = Depends(get_question_service)
):
    """获取会话历史（支持分页）"""
    try:
        # 增加超时时间处理
        import time
        start_time = time.time()
        history = question_service.get_session_history(session_id, page=page, page_size=page_size)
        elapsed_time = time.time() - start_time
        logger.info(f"获取会话历史耗时: {elapsed_time:.2f}秒")
        return JSONResponse(
            content=APIResponse.success(data=history, message="获取会话历史成功")
        )
    except (ValidationException, BusinessLogicException, ExternalServiceException, DataAccessException):
        raise
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"获取会话历史失败: {str(e)}")
        )


@router.get("/student/{student_id}")
def get_student_history(
    student_id: str, 
    page: int = 1, 
    page_size: int = 20,
    question_service: QuestionService = Depends(get_question_service)
):
    """获取学生问题历史（支持分页）"""
    try:
        # 增加超时时间处理
        import time
        start_time = time.time()
        history = question_service.get_question_history(student_id, page=page, page_size=page_size)
        elapsed_time = time.time() - start_time
        logger.info(f"获取学生问题历史耗时: {elapsed_time:.2f}秒")
        return JSONResponse(
            content=APIResponse.success(data=history, message="获取学生问题历史成功")
        )
    except (ValidationException, BusinessLogicException, ExternalServiceException, DataAccessException):
        raise
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"获取学生问题历史失败: {str(e)}")
        )


@router.delete("/session/{session_id}")
def delete_session_history(session_id: str, question_service: QuestionService = Depends(get_question_service)):
    """删除会话的所有历史记录"""
    try:
        deleted_count = question_service.delete_session_history(session_id)
        return JSONResponse(
            content=APIResponse.success(data={"deleted_count": deleted_count}, message=f"成功删除 {deleted_count} 条记录")
        )
    except (ValidationException, BusinessLogicException, ExternalServiceException, DataAccessException):
        raise
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"删除会话历史失败: {str(e)}")
        )


@router.get("/{question_id}")
def get_question_detail(question_id: int, question_service: QuestionService = Depends(get_question_service)):
    """根据ID获取智能问答详情"""
    try:
        question = question_service.get_question_by_id(question_id)
        if not question:
            return JSONResponse(
                status_code=404,
                content=APIResponse.error(404, "问题记录不存在")
            )
        return JSONResponse(
            content=APIResponse.success(data=question, message="获取问题详情成功")
        )
    except (ValidationException, BusinessLogicException, ExternalServiceException, DataAccessException):
        raise
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"获取问题详情失败: {str(e)}")
        )


@router.delete("/student/{student_id}")
def delete_student_history(student_id: str, question_service: QuestionService = Depends(get_question_service)):
    """删除学生的所有历史记录"""
    try:
        deleted_count = question_service.delete_student_history(student_id)
        return JSONResponse(
            content=APIResponse.success(data={"deleted_count": deleted_count}, message=f"成功删除 {deleted_count} 条记录")
        )
    except (ValidationException, BusinessLogicException, ExternalServiceException, DataAccessException):
        raise
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"删除学生历史失败: {str(e)}")
        )


@router.delete("/{question_id}")
def delete_question(question_id: str, question_service: QuestionService = Depends(get_question_service)):
    """删除单条问题记录"""
    try:
        # 尝试将question_id转换为整数，如果失败则保持字符串类型
        try:
            question_id_int = int(question_id)
            success = question_service.delete_question(question_id_int)
        except ValueError:
            # 如果无法转换为整数，尝试用字符串ID删除
            success = question_service.delete_question_by_session_id(question_id)
        
        if success:
            return JSONResponse(
                content=APIResponse.success(data=None, message="删除成功")
            )
        else:
            return JSONResponse(
                status_code=404,
                content=APIResponse.error(404, "问题记录不存在")
            )
    except (ValidationException, BusinessLogicException, ExternalServiceException, DataAccessException):
        raise
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=APIResponse.error(500, f"删除问题记录失败: {str(e)}")
        )


@router.post("/stream")
async def answer_question_stream(
    request: QuestionRequest,
    rag_service = Depends(get_rag_service)
):
    """流式回答问题
    
    使用Server-Sent Events (SSE)逐步返回回答内容，
    支持实时显示回答进度。
    
    事件类型：
    - start: 开始生成
    - content: 内容片段
    - sources: 检索来源
    - metrics: 质量指标
    - error: 错误信息
    - end: 结束生成
    """
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from domain.services.rag_service import RAGService
    
    streaming_generator = streaming_manager.create_session(
        question=request.question,
        student_id=request.student_id,
        session_id=request.session_id
    )
    
    async def event_generator():
        try:
            loop = asyncio.get_event_loop()
            
            # 立即发送开始事件
            start_event = {
                "type": "start",
                "data": {"message": "开始生成回答..."},
                "timestamp": datetime.now().isoformat()
            }
            yield f"data: {json.dumps(start_event, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0)
            
            # 优化：使用较小的超时时间，避免长时间阻塞
            async def generate_events():
                def sync_generator():
                    return list(rag_service.answer_question_stream(
                        question=request.question,
                        student_id=request.student_id,
                        streaming_generator=streaming_generator
                    ))
                return await loop.run_in_executor(None, sync_generator)
            
            # 增加超时时间到180秒
            events = await asyncio.wait_for(
                generate_events(),
                timeout=180.0
            )
            
            # 流式发送事件
            for event_dict in events:
                sse_data = f"data: {json.dumps(event_dict, ensure_ascii=False)}\n\n"
                yield sse_data
                # 增加小延迟，避免发送过快
                await asyncio.sleep(0.01)
            
            # 发送结束事件
            end_event = {
                "type": "end",
                "data": {"message": "回答生成完成"},
                "timestamp": datetime.now().isoformat()
            }
            yield f"data: {json.dumps(end_event, ensure_ascii=False)}\n\n"
            
            session_key = f"{request.session_id}_{streaming_generator.question_id}" if streaming_generator.question_id else request.session_id
            streaming_manager.complete_session(session_key)
            
        except asyncio.TimeoutError:
            error_event = {
                "type": "error",
                "data": {"error": "请求超时，请稍后重试"},
                "timestamp": datetime.now().isoformat()
            }
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
        except Exception as e:
            error_event = {
                "type": "error",
                "data": {"error": str(e)},
                "timestamp": datetime.now().isoformat()
            }
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Timeout": "300"
        }
    )


@router.post("/choice/stream")
async def answer_choice_question_stream(
    request: ChoiceQuestionRequest,
    rag_service = Depends(get_rag_service)
):
    """流式回答选择题
    
    使用Server-Sent Events (SSE)逐步返回选择题答案和解析，
    支持实时显示回答进度。
    """
    import asyncio
    from domain.services.rag_service import RAGService
    
    streaming_generator = streaming_manager.create_session(
        question=request.question,
        student_id=request.student_id,
        session_id=request.session_id
    )
    
    async def event_generator():
        try:
            loop = asyncio.get_event_loop()
            
            def sync_generator():
                return list(rag_service.answer_choice_question_stream(
                    question=request.question,
                    options=request.options,
                    student_id=request.student_id,
                    streaming_generator=streaming_generator
                ))
            
            events = await asyncio.wait_for(
                loop.run_in_executor(None, sync_generator),
                timeout=300.0
            )
            
            for event_dict in events:
                sse_data = f"data: {json.dumps(event_dict, ensure_ascii=False)}\n\n"
                yield sse_data
                await asyncio.sleep(0)
            
            session_key = f"{request.session_id}_{streaming_generator.question_id}" if streaming_generator.question_id else request.session_id
            streaming_manager.complete_session(session_key)
            
        except asyncio.TimeoutError:
            error_event = {
                "type": "error",
                "data": {"error": "请求超时，请稍后重试"},
                "timestamp": datetime.now().isoformat()
            }
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
        except Exception as e:
            error_event = {
                "type": "error",
                "data": {"error": str(e)},
                "timestamp": datetime.now().isoformat()
            }
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Timeout": "300"
        }
    )


@router.post("/fill-blank/stream")
async def answer_fill_blank_question_stream(
    request: FillBlankQuestionRequest,
    rag_service = Depends(get_rag_service)
):
    """流式回答填空题
    
    使用Server-Sent Events (SSE)逐步返回填空题答案和解析，
    支持实时显示回答进度。
    """
    import asyncio
    from domain.services.rag_service import RAGService
    
    streaming_generator = streaming_manager.create_session(
        question=request.question,
        student_id=request.student_id,
        session_id=request.session_id
    )
    
    async def event_generator():
        try:
            loop = asyncio.get_event_loop()
            
            def sync_generator():
                return list(rag_service.answer_fill_blank_question_stream(
                    question=request.question,
                    blank_count=request.blank_count,
                    student_id=request.student_id,
                    streaming_generator=streaming_generator
                ))
            
            events = await asyncio.wait_for(
                loop.run_in_executor(None, sync_generator),
                timeout=300.0
            )
            
            for event_dict in events:
                sse_data = f"data: {json.dumps(event_dict, ensure_ascii=False)}\n\n"
                yield sse_data
                await asyncio.sleep(0)
            
            session_key = f"{request.session_id}_{streaming_generator.question_id}" if streaming_generator.question_id else request.session_id
            streaming_manager.complete_session(session_key)
            
        except asyncio.TimeoutError:
            error_event = {
                "type": "error",
                "data": {"error": "请求超时，请稍后重试"},
                "timestamp": datetime.now().isoformat()
            }
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
        except Exception as e:
            error_event = {
                "type": "error",
                "data": {"error": str(e)},
                "timestamp": datetime.now().isoformat()
            }
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Timeout": "300"
        }
    )


@router.post("/sql/generate/stream")
async def generate_sql_stream(
    request: SQLGenerationRequest,
    rag_service = Depends(get_rag_service)
):
    """流式生成SQL语句
    
    使用Server-Sent Events (SSE)逐步返回SQL语句和解析，
    支持实时显示生成进度。
    """
    import asyncio
    from domain.services.rag_service import RAGService
    
    streaming_generator = streaming_manager.create_session(
        question=request.question,
        student_id=request.student_id,
        session_id=request.session_id
    )
    
    async def event_generator():
        try:
            loop = asyncio.get_event_loop()
            
            def sync_generator():
                return list(rag_service.generate_sql_stream(
                    question=request.question,
                    table_schema=request.table_schema,
                    student_id=request.student_id,
                    streaming_generator=streaming_generator
                ))
            
            events = await asyncio.wait_for(
                loop.run_in_executor(None, sync_generator),
                timeout=300.0
            )
            
            for event_dict in events:
                sse_data = f"data: {json.dumps(event_dict, ensure_ascii=False)}\n\n"
                yield sse_data
                await asyncio.sleep(0)
            
            session_key = f"{request.session_id}_{streaming_generator.question_id}" if streaming_generator.question_id else request.session_id
            streaming_manager.complete_session(session_key)
            
        except asyncio.TimeoutError:
            error_event = {
                "type": "error",
                "data": {"error": "请求超时，请稍后重试"},
                "timestamp": datetime.now().isoformat()
            }
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
        except Exception as e:
            error_event = {
                "type": "error",
                "data": {"error": str(e)},
                "timestamp": datetime.now().isoformat()
            }
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Timeout": "300"
        }
    )


@router.post("/sql/evaluate/stream")
async def evaluate_sql_stream(
    request: SQLEvaluationRequest,
    rag_service = Depends(get_rag_service)
):
    """流式评估SQL语句
    
    使用Server-Sent Events (SSE)逐步返回SQL评估结果和解析，
    支持实时显示评估进度。
    """
    import asyncio
    from domain.services.rag_service import RAGService
    
    streaming_generator = streaming_manager.create_session(
        question=request.question,
        student_id=request.student_id,
        session_id=request.session_id
    )
    
    async def event_generator():
        try:
            loop = asyncio.get_event_loop()
            
            def sync_generator():
                return list(rag_service.evaluate_sql_stream(
                    question=request.question,
                    student_sql=request.student_sql,
                    table_schema=request.table_schema,
                    student_id=request.student_id,
                    streaming_generator=streaming_generator
                ))
            
            events = await asyncio.wait_for(
                loop.run_in_executor(None, sync_generator),
                timeout=300.0
            )
            
            for event_dict in events:
                sse_data = f"data: {json.dumps(event_dict, ensure_ascii=False)}\n\n"
                yield sse_data
                await asyncio.sleep(0)
            
            session_key = f"{request.session_id}_{streaming_generator.question_id}" if streaming_generator.question_id else request.session_id
            streaming_manager.complete_session(session_key)
            
        except asyncio.TimeoutError:
            error_event = {
                "type": "error",
                "data": {"error": "请求超时，请稍后重试"},
                "timestamp": datetime.now().isoformat()
            }
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
        except Exception as e:
            error_event = {
                "type": "error",
                "data": {"error": str(e)},
                "timestamp": datetime.now().isoformat()
            }
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Timeout": "300"
        }
    )


@router.post("/offline")
async def answer_question_offline(request: QuestionRequest, question_service: QuestionService = Depends(get_question_service)):
    """离线模式回答问题 - 使用本地知识库，不调用外部AI服务"""
    # 调试：打印原始请求参数
    import sys
    print(f"[DEBUG] 原始问题: {request.question}", file=sys.stdout, flush=True)
    print(f"[DEBUG] 学生ID: {request.student_id}", file=sys.stdout, flush=True)
    print(f"[DEBUG] 会话ID: {request.session_id}", file=sys.stdout, flush=True)
    # 调试：打印请求参数的类型和编码
    print(f"[DEBUG] 问题类型: {type(request.question)}", file=sys.stdout, flush=True)
    print(f"[DEBUG] 问题编码: {request.question.encode('utf-8')}", file=sys.stdout, flush=True)
    print(f"[DEBUG] 问题repr: {repr(request.question)}", file=sys.stdout, flush=True)
    
    # 参数验证
    is_valid, error_msg = ResponseUtils.validate_request_params(
        question=request.question,
        student_id=request.student_id
    )
    if not is_valid:
        return JSONResponse(
            status_code=400,
            content=APIResponse.error(400, error_msg)
        )
    
    try:
        # 异步执行离线回答处理（增加超时时间到400秒，以支持复杂检索）
        result = await ResponseUtils.execute_async_operation(
            question_service.answer_question_offline,
            request.student_id,
            request.question,
            request.session_id,
            timeout=400.0
        )
        
        # 处理来源信息
        sources = ResponseUtils.process_sources(result.get("sources", []))
        
        # 计算质量指标
        quality_metrics = ResponseUtils.calculate_quality_metrics(
            result["answer"], sources
        )
        
        # 构建响应
        response_data = QuestionResponse(
            question_id=result.get("question_id"),
            question=result["question"],
            answer=result["answer"],
            sources=sources,
            quality_metrics=quality_metrics,
            timestamp=result["created_at"],
            student_id=result["student_id"],
            session_id=result["session_id"]
        )
        
        return JSONResponse(
            content=APIResponse.success(data=response_data.dict(), message="离线回答生成成功"),
            media_type="application/json; charset=utf-8"
        )
    except Exception as e:
        return ResponseUtils.handle_exception(e, "离线回答问题")


@router.post("/choice")
async def answer_choice_question(request: ChoiceQuestionRequest, question_service: QuestionService = Depends(get_question_service)):
    """回答选择题"""
    # 参数验证
    is_valid, error_msg = ResponseUtils.validate_request_params(
        question=request.question,
        student_id=request.student_id
    )
    if not is_valid:
        return JSONResponse(
            status_code=400,
            content=APIResponse.error(400, error_msg)
        )
    
    if not request.options or len(request.options) < 2:
        return JSONResponse(
            status_code=400,
            content=APIResponse.error(400, "选项列表不能为空且至少包含2个选项")
        )
    
    try:
        # 异步执行选择题处理
        result = await ResponseUtils.execute_async_operation(
            question_service.answer_choice_question,
            request.student_id,
            request.question,
            request.options,
            request.session_id
        )
        
        # 处理来源信息
        sources = ResponseUtils.process_sources(result.get("sources", []))
        
        # 计算质量指标
        quality_metrics = ResponseUtils.calculate_quality_metrics(
            result["explanation"], sources
        )
        
        # 构建响应
        response_data = ChoiceQuestionResponse(
            question_id=result.get("question_id"),
            question=result["question"],
            options=result["options"],
            correct_answer=result["correct_answer"],
            explanation=result["explanation"],
            sources=sources,
            quality_metrics=quality_metrics,
            timestamp=result["created_at"],
            student_id=result["student_id"],
            session_id=result["session_id"]
        )
        
        return JSONResponse(
            content=APIResponse.success(data=response_data.dict(), message="选择题回答生成成功"),
            media_type="application/json; charset=utf-8"
        )
    except Exception as e:
        return ResponseUtils.handle_exception(e, "回答选择题")


@router.post("/fill-blank")
async def answer_fill_blank_question(request: FillBlankQuestionRequest, question_service: QuestionService = Depends(get_question_service)):
    """回答填空题"""
    # 参数验证
    is_valid, error_msg = ResponseUtils.validate_request_params(
        question=request.question,
        student_id=request.student_id
    )
    if not is_valid:
        return JSONResponse(
            status_code=400,
            content=APIResponse.error(400, error_msg)
        )
    
    if request.blank_count < 1 or request.blank_count > 5:
        return JSONResponse(
            status_code=400,
            content=APIResponse.error(400, "空白数量必须在1-5之间")
        )
    
    try:
        # 异步执行填空题处理
        result = await ResponseUtils.execute_async_operation(
            question_service.answer_fill_blank_question,
            request.student_id,
            request.question,
            request.blank_count,
            request.session_id
        )
        
        # 处理来源信息
        sources = ResponseUtils.process_sources(result.get("sources", []))
        
        # 计算质量指标
        quality_metrics = ResponseUtils.calculate_quality_metrics(
            result["explanation"], sources
        )
        
        # 构建响应
        response_data = FillBlankQuestionResponse(
            question_id=result.get("question_id"),
            question=result["question"],
            answers=result["answers"],
            explanation=result["explanation"],
            sources=sources,
            quality_metrics=quality_metrics,
            timestamp=result["created_at"],
            student_id=result["student_id"],
            session_id=result["session_id"]
        )
        
        return JSONResponse(
            content=APIResponse.success(data=response_data.dict(), message="填空题回答生成成功"),
            media_type="application/json; charset=utf-8"
        )
    except Exception as e:
        return ResponseUtils.handle_exception(e, "回答填空题")


@router.post("/sql/generate")
async def generate_sql(request: SQLGenerationRequest, question_service: QuestionService = Depends(get_question_service)):
    """生成SQL语句"""
    # 参数验证
    is_valid, error_msg = ResponseUtils.validate_request_params(
        question=request.question,
        student_id=request.student_id
    )
    if not is_valid:
        return JSONResponse(
            status_code=400,
            content=APIResponse.error(400, error_msg)
        )
    
    try:
        # 异步执行SQL生成处理
        result = await ResponseUtils.execute_async_operation(
            question_service.generate_sql,
            request.student_id,
            request.question,
            request.table_schema,
            request.session_id
        )
        
        # 处理来源信息
        sources = ResponseUtils.process_sources(result.get("sources", []))
        
        # 计算质量指标
        quality_metrics = ResponseUtils.calculate_quality_metrics(
            result["explanation"], sources
        )
        
        # 构建响应
        response_data = SQLGenerationResponse(
            question_id=result.get("question_id"),
            question=result["question"],
            sql=result["sql"],
            explanation=result["explanation"],
            sources=sources,
            quality_metrics=quality_metrics,
            timestamp=result["created_at"],
            student_id=result["student_id"],
            session_id=result["session_id"]
        )
        
        return JSONResponse(
            content=APIResponse.success(data=response_data.dict(), message="SQL语句生成成功"),
            media_type="application/json; charset=utf-8"
        )
    except Exception as e:
        return ResponseUtils.handle_exception(e, "生成SQL")


@router.post("/sql/evaluate")
async def evaluate_sql(request: SQLEvaluationRequest, question_service: QuestionService = Depends(get_question_service)):
    """评估SQL语句"""
    # 参数验证
    is_valid, error_msg = ResponseUtils.validate_request_params(
        question=request.question,
        student_sql=request.student_sql,
        student_id=request.student_id
    )
    if not is_valid:
        return JSONResponse(
            status_code=400,
            content=APIResponse.error(400, error_msg)
        )
    
    try:
        # 异步执行SQL评估处理
        result = await ResponseUtils.execute_async_operation(
            question_service.evaluate_sql,
            request.student_id,
            request.question,
            request.student_sql,
            request.table_schema,
            request.session_id
        )
        
        # 处理来源信息
        sources = ResponseUtils.process_sources(result.get("sources", []))
        
        # 计算质量指标
        quality_metrics = ResponseUtils.calculate_quality_metrics(
            result["evaluation"], sources
        )
        
        # 构建响应
        response_data = SQLEvaluationResponse(
            question_id=result.get("question_id"),
            question=result["question"],
            student_sql=result["student_sql"],
            correct_sql=result["correct_sql"],
            evaluation=result["evaluation"],
            score=result["score"],
            sources=sources,
            quality_metrics=quality_metrics,
            timestamp=result["created_at"],
            student_id=result["student_id"],
            session_id=result["session_id"]
        )
        
        return JSONResponse(
            content=APIResponse.success(data=response_data.dict(), message="SQL语句评估成功"),
            media_type="application/json; charset=utf-8"
        )
    except Exception as e:
        return ResponseUtils.handle_exception(e, "评估SQL")


@router.post("/choice/offline")
async def answer_choice_question_offline(request: ChoiceQuestionRequest, question_service: QuestionService = Depends(get_question_service)):
    """离线模式回答选择题 - 使用本地知识库，不调用外部AI服务"""
    # 参数验证
    is_valid, error_msg = ResponseUtils.validate_request_params(
        question=request.question,
        student_id=request.student_id
    )
    if not is_valid:
        return JSONResponse(
            status_code=400,
            content=APIResponse.error(400, error_msg)
        )
    
    if not request.options or len(request.options) < 2:
        return JSONResponse(
            status_code=400,
            content=APIResponse.error(400, "选项列表不能为空且至少包含2个选项")
        )
    
    try:
        # 异步执行离线选择题处理（增加超时时间到180秒）
        result = await ResponseUtils.execute_async_operation(
            question_service.answer_choice_question_offline,
            request.student_id,
            request.question,
            request.options,
            request.session_id,
            timeout=180.0
        )
        
        # 处理来源信息
        sources = ResponseUtils.process_sources(result.get("sources", []))
        
        # 计算质量指标
        quality_metrics = ResponseUtils.calculate_quality_metrics(
            result.get("explanation", ""), sources
        )
        
        # 构建响应
        response_data = ChoiceQuestionResponse(
            question_id=result.get("question_id"),
            question=result["question"],
            options=result["options"],
            correct_answer=result["correct_answer"],
            explanation=result["explanation"],
            sources=sources,
            quality_metrics=quality_metrics,
            timestamp=result["created_at"],
            student_id=result["student_id"],
            session_id=result["session_id"]
        )
        
        return JSONResponse(
            content=APIResponse.success(data=response_data.dict(), message="离线选择题回答生成成功"),
            media_type="application/json; charset=utf-8"
        )
    except Exception as e:
        return ResponseUtils.handle_exception(e, "离线回答选择题")


@router.post("/fill-blank/offline")
async def answer_fill_blank_question_offline(request: FillBlankQuestionRequest, question_service: QuestionService = Depends(get_question_service)):
    """离线模式回答填空题 - 使用本地知识库，不调用外部AI服务"""
    # 参数验证
    is_valid, error_msg = ResponseUtils.validate_request_params(
        question=request.question,
        student_id=request.student_id
    )
    if not is_valid:
        return JSONResponse(
            status_code=400,
            content=APIResponse.error(400, error_msg)
        )
    
    if request.blank_count < 1 or request.blank_count > 5:
        return JSONResponse(
            status_code=400,
            content=APIResponse.error(400, "空白数量必须在1-5之间")
        )
    
    try:
        # 异步执行离线填空题处理（增加超时时间到180秒）
        result = await ResponseUtils.execute_async_operation(
            question_service.answer_fill_blank_question_offline,
            request.student_id,
            request.question,
            request.blank_count,
            request.session_id,
            timeout=180.0
        )
        
        # 处理来源信息
        sources = ResponseUtils.process_sources(result.get("sources", []))
        
        # 计算质量指标
        quality_metrics = ResponseUtils.calculate_quality_metrics(
            result.get("explanation", ""), sources
        )
        
        # 构建响应
        response_data = FillBlankQuestionResponse(
            question_id=result.get("question_id"),
            question=result["question"],
            answers=result["answers"],
            explanation=result["explanation"],
            sources=sources,
            quality_metrics=quality_metrics,
            timestamp=result["created_at"],
            student_id=result["student_id"],
            session_id=result["session_id"]
        )
        
        return JSONResponse(
            content=APIResponse.success(data=response_data.dict(), message="离线填空题回答生成成功"),
            media_type="application/json; charset=utf-8"
        )
    except Exception as e:
        return ResponseUtils.handle_exception(e, "离线回答填空题")


@router.post("/sql/generate/offline")
async def generate_sql_offline(request: SQLGenerationRequest, question_service: QuestionService = Depends(get_question_service)):
    """离线模式生成SQL语句 - 使用本地知识库，不调用外部AI服务"""
    # 参数验证
    is_valid, error_msg = ResponseUtils.validate_request_params(
        question=request.question,
        student_id=request.student_id
    )
    if not is_valid:
        return JSONResponse(
            status_code=400,
            content=APIResponse.error(400, error_msg)
        )
    
    try:
        # 异步执行离线SQL生成处理（增加超时时间到180秒）
        result = await ResponseUtils.execute_async_operation(
            question_service.generate_sql_offline,
            request.student_id,
            request.question,
            request.table_schema,
            request.session_id,
            timeout=180.0
        )
        
        # 处理来源信息
        sources = ResponseUtils.process_sources(result.get("sources", []))
        
        # 计算质量指标
        quality_metrics = ResponseUtils.calculate_quality_metrics(
            result.get("explanation", ""), sources
        )
        
        # 构建响应
        response_data = SQLGenerationResponse(
            question_id=result.get("question_id"),
            question=result["question"],
            sql=result["sql"],
            explanation=result["explanation"],
            sources=sources,
            quality_metrics=quality_metrics,
            timestamp=result["created_at"],
            student_id=result["student_id"],
            session_id=result["session_id"]
        )
        
        return JSONResponse(
            content=APIResponse.success(data=response_data.dict(), message="离线SQL语句生成成功"),
            media_type="application/json; charset=utf-8"
        )
    except Exception as e:
        return ResponseUtils.handle_exception(e, "离线生成SQL")


@router.post("/sql/evaluate/offline")
async def evaluate_sql_offline(request: SQLEvaluationRequest, question_service: QuestionService = Depends(get_question_service)):
    """离线模式评估SQL语句 - 使用本地知识库，不调用外部AI服务"""
    # 参数验证
    is_valid, error_msg = ResponseUtils.validate_request_params(
        question=request.question,
        student_sql=request.student_sql,
        student_id=request.student_id
    )
    if not is_valid:
        return JSONResponse(
            status_code=400,
            content=APIResponse.error(400, error_msg)
        )
    
    try:
        # 异步执行离线SQL评估处理（增加超时时间到180秒）
        result = await ResponseUtils.execute_async_operation(
            question_service.evaluate_sql_offline,
            request.student_id,
            request.question,
            request.student_sql,
            request.table_schema,
            request.session_id,
            timeout=180.0
        )
        
        # 处理来源信息
        sources = ResponseUtils.process_sources(result.get("sources", []))
        
        # 计算质量指标
        quality_metrics = ResponseUtils.calculate_quality_metrics(
            result.get("evaluation", ""), sources
        )
        
        # 构建响应
        response_data = SQLEvaluationResponse(
            question_id=result.get("question_id"),
            question=result["question"],
            student_sql=result["student_sql"],
            correct_sql=result["correct_sql"],
            evaluation=result["evaluation"],
            score=result["score"],
            sources=sources,
            quality_metrics=quality_metrics,
            timestamp=result["created_at"],
            student_id=result["student_id"],
            session_id=result["session_id"]
        )
        
        return JSONResponse(
            content=APIResponse.success(data=response_data.dict(), message="离线SQL语句评估成功")
        )
    except Exception as e:
        return ResponseUtils.handle_exception(e, "离线评估SQL")
