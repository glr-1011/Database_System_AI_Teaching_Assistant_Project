import os
import sys
import io

# 修复Python默认编码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 设置环境变量
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['LC_ALL'] = 'zh_CN.UTF-8'
os.environ['LANG'] = 'zh_CN.UTF-8'

from fastapi import FastAPI, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, JSONResponse
from typing import Dict, Any
from datetime import datetime
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 设置环境变量，跳过 NLTK 数据加载
os.environ['NLTK_DATA'] = ''

# 设置SentenceTransformer模型缓存路径
# 优先检查包含实际模型的目录
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
parent_dir = os.path.dirname(project_root)

# 先检查上级目录的model_cache（包含BAAI_bge-m3模型）
model_cache_path = os.path.join(parent_dir, "model_cache")
if os.path.exists(model_cache_path):
    # 检查是否包含所需模型
    bge_m3_path = os.path.join(model_cache_path, "BAAI_bge-m3")
    if os.path.exists(bge_m3_path):
        os.environ['SENTENCE_TRANSFORMERS_HOME'] = model_cache_path
        print(f"已设置SentenceTransformer缓存路径: {model_cache_path}")
    else:
        # 如果上级目录没有所需模型，检查项目根目录
        project_cache = os.path.join(project_root, "model_cache")
        if os.path.exists(project_cache):
            os.environ['SENTENCE_TRANSFORMERS_HOME'] = project_cache
            print(f"已设置SentenceTransformer缓存路径: {project_cache}")
        else:
            print(f"警告: 未找到包含BAAI_bge-m3模型的缓存目录")
else:
    # 如果上级目录没有，检查项目根目录
    project_cache = os.path.join(project_root, "model_cache")
    if os.path.exists(project_cache):
        os.environ['SENTENCE_TRANSFORMERS_HOME'] = project_cache
        print(f"已设置SentenceTransformer缓存路径: {project_cache}")
    else:
        print(f"警告: 未找到模型缓存目录")

from config.config import settings
from config.api_config import APIConfig
from api.middleware import setup_exception_handlers

# 创建FastAPI应用
app = FastAPI(
    title=APIConfig.APP_NAME,
    description="基于腾讯混元AI的数据库课程智能问答系统",
    version=APIConfig.APP_VERSION
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    **APIConfig.get_cors_config()
)

# 添加编码中间件，确保UTF-8编码
@app.middleware("http")
async def add_encoding_header(request: Request, call_next):
    # 确保响应使用UTF-8编码
    response = await call_next(request)
    # 只修改Content-Type为JSON的响应
    if "application/json" in response.headers.get("Content-Type", ""):
        response.headers["Content-Type"] = "application/json; charset=utf-8"
    return response

# 确保FastAPI使用UTF-8编码
app.encoders = {
    str: lambda v: v,
}

# 设置Python默认编码为UTF-8
import locale
import sys
# 设置标准输入输出编码
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
# 设置区域设置
try:
    locale.setlocale(locale.LC_ALL, 'en_US.UTF-8')
except:
    try:
        locale.setlocale(locale.LC_ALL, 'zh_CN.UTF-8')
    except:
        pass

# 设置全局异常处理器
setup_exception_handlers(app, debug=APIConfig.DEBUG)

# 挂载静态文件 - 使用绝对路径
api_dir = os.path.dirname(os.path.abspath(__file__))
static_dir = os.path.join(api_dir, "static")
templates_dir = os.path.join(api_dir, "templates")
courseware_dir = os.path.join(api_dir, "courseware")
# 前端目录
frontend_dir = os.path.join(os.path.dirname(api_dir), "frontend")

# 检查静态文件目录是否存在
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
else:
    print(f"警告: 静态文件目录不存在: {static_dir}")

# 检查模板目录是否存在
if os.path.exists(templates_dir):
    templates = Jinja2Templates(directory=templates_dir)
else:
    print(f"警告: 模板目录不存在: {templates_dir}")
    templates = None

# 检查课件目录是否存在
if os.path.exists(courseware_dir):
    app.mount("/courseware", StaticFiles(directory=courseware_dir), name="courseware")
else:
    print(f"警告: 课件目录不存在: {courseware_dir}")

# 检查前端目录是否存在
if os.path.exists(frontend_dir):
    app.mount("/frontend", StaticFiles(directory=frontend_dir), name="frontend")
else:
    print(f"警告: 前端目录不存在: {frontend_dir}")

# 延迟导入路由，避免循环导入
from api.routes import question, health, stats, question_item, knowledge, students, optimized_question, sql_history, favorite, question_practice_history

# 根路径
@app.get("/")
async def root():
    """根路径 - 返回API服务状态"""
    return {
        "message": "API服务正常运行",
        "name": APIConfig.APP_NAME,
        "version": APIConfig.APP_VERSION,
        "status": "healthy"
    }

# 注册路由
app.include_router(question.router)
app.include_router(health.router)
app.include_router(stats.router)
app.include_router(question_item.router)
app.include_router(knowledge.router)
app.include_router(students.router)
app.include_router(optimized_question.router)
app.include_router(sql_history.router)
app.include_router(favorite.router)
app.include_router(question_practice_history.router)

# API信息
@app.get("/api/info")
async def api_info():
    """API信息"""
    endpoints = {
        "POST /api/question": "提问",
        "GET /api/health": "健康检查",
        "GET /api/stats": "统计信息",
        "GET /api/question/history/{session_id}": "对话历史",
        "GET /api/question/student/{student_id}": "学生问题历史",
        "POST /api/question-item": "创建题目",
        "GET /api/question-item/{item_id}": "获取题目详情",
        "GET /api/question-item/student/{student_id}": "获取学生题目列表",
        "GET /api/question-item/type/{question_type}": "获取指定类型题目列表",
        "GET /api/question-item/chapter/{chapter}": "获取指定章节题目列表",
        "PUT /api/question-item/{item_id}": "更新题目",
        "DELETE /api/question-item/{item_id}": "删除题目",
        "DELETE /api/question-item/student/{student_id}": "删除学生所有题目",
        "GET /api/knowledge/graph": "获取完整知识图谱数据",
        "GET /api/knowledge/nodes": "获取所有知识点节点",
        "GET /api/knowledge/nodes/level/{level}": "根据级别获取知识点",
        "GET /api/knowledge/node/{node_id}": "获取知识点详情",
        "GET /api/knowledge/node/{node_id}/children": "获取知识点子节点",
        "GET /api/knowledge/search": "搜索知识点",
        "GET /api/knowledge/categories": "获取知识点分类",
        "POST /api/optimized_question": "优化的提问接口",
        "POST /api/question/optimized": "优化的提问接口（新路径）"
    }
    
    return {
        "message": APIConfig.APP_NAME,
        "version": APIConfig.APP_VERSION,
        "vector_db_enabled": True,
        "endpoints": endpoints
    }

# 添加优化的问题接口重定向
from api.schemas.question import QuestionRequest
from api.dependencies import get_optimized_rag_pipeline
from api.routes.optimized_question import answer_question_optimized

@app.post("/api/optimized_question")
async def redirect_optimized_question(request: QuestionRequest, pipeline = Depends(get_optimized_rag_pipeline)):
    """重定向到优化的问题接口"""
    from api.routes.optimized_question import answer_question_optimized
    return await answer_question_optimized(request, pipeline)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host=APIConfig.API_HOST,
        port=APIConfig.API_PORT,
        reload=APIConfig.DEBUG
    )
