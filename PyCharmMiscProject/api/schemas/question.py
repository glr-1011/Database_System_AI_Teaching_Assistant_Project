from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any, Union
from datetime import datetime


class QuestionRequest(BaseModel):
    """问题请求模型"""
    student_id: Optional[str] = Field(None, description="学生ID")
    question: str = Field(..., description="问题文本", min_length=1, max_length=1000)
    session_id: Optional[str] = Field("default", description="会话ID")
    top_k: Optional[int] = Field(5, description="检索文档数量", ge=1, le=10)
    retrieval_strategy: Optional[str] = Field("hybrid", description="检索策略")
    use_knowledge_base: Optional[bool] = Field(True, description="是否使用知识库")

    @validator('question')
    def validate_question(cls, v):
        if not v or not v.strip():
            raise ValueError('问题内容不能为空')
        return v.strip()


class SourceInfo(BaseModel):
    """来源信息模型"""
    source: str = Field(..., description="来源文件名")
    category: str = Field(..., description="分类")
    chapter: Optional[int] = Field(None, description="章节")
    page: Optional[int] = Field(None, description="页码")
    relevance_score: float = Field(..., description="相关度分数", ge=0.0, le=1.0)
    content: Optional[str] = Field(None, description="参考内容")
    metadata: Optional[Dict[str, Any]] = Field(None, description="元数据")
    knowledge_point: Optional[str] = Field(None, description="知识点")


class QualityMetrics(BaseModel):
    """质量指标模型"""
    answer_length: int = Field(..., description="回答长度", ge=0)
    avg_relevance: float = Field(..., description="平均相关度", ge=0.0, le=1.0)
    keyword_coverage: float = Field(..., description="关键词覆盖率", ge=0.0, le=1.0)


class QuestionResponse(BaseModel):
    """问题响应模型"""
    question_id: Optional[int] = Field(None, description="问题ID")
    question: str = Field(..., description="问题文本")
    answer: str = Field(..., description="回答文本")
    sources: List[SourceInfo] = Field(default_factory=list, description="来源列表")
    quality_metrics: Optional[QualityMetrics] = Field(None, description="质量指标")
    timestamp: str = Field(..., description="时间戳")
    student_id: str = Field(..., description="学生ID")
    session_id: str = Field(..., description="会话ID")


class QuestionCreateRequest(BaseModel):
    """创建问题请求模型"""
    student: "StudentRequest"
    question: "QuestionContent"
    session_id: Optional[str] = Field("default", description="会话ID")


class StudentRequest(BaseModel):
    """学生请求模型"""
    student_id: str = Field(..., description="学生ID")
    name: str = Field(..., description="学生姓名")
    email: Optional[str] = Field(None, description="学生邮箱")
    class_name: Optional[str] = Field(None, description="班级")
    skill_level: Optional[str] = Field(None, description="技能水平")
    current_chapter: Optional[int] = Field(None, description="当前章节")
    total_experiments_completed: int = Field(0, description="已完成实验数")


class QuestionContent(BaseModel):
    """问题内容模型"""
    content: str = Field(..., description="问题内容")


class EntityQuestionResponse(BaseModel):
    """实体问题响应模型"""
    question: "QuestionEntity"
    student: "StudentRequest"
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="来源列表")
    quality_metrics: Dict[str, Any] = Field(default_factory=dict, description="质量指标")
    timestamp: str = Field(..., description="时间戳")


class QuestionEntity(BaseModel):
    """问题实体模型"""
    student_id: str = Field(..., description="学生ID")
    question: str = Field(..., description="问题文本")
    answer: str = Field(..., description="回答文本")
    session_id: str = Field(..., description="会话ID")
    is_resolved: bool = Field(..., description="是否已解决")
    created_at: datetime = Field(..., description="创建时间")
    answered_at: datetime = Field(..., description="回答时间")


class ChoiceQuestionRequest(BaseModel):
    """选择题请求模型"""
    student_id: Optional[str] = Field(None, description="学生ID")
    question: str = Field(..., description="问题文本", min_length=1, max_length=1000)
    options: List[str] = Field(..., description="选项列表", min_items=2, max_items=10)
    session_id: Optional[str] = Field("default", description="会话ID")


class ChoiceQuestionResponse(BaseModel):
    """选择题响应模型"""
    question_id: Optional[int] = Field(None, description="问题ID")
    question: str = Field(..., description="问题文本")
    options: List[str] = Field(..., description="选项列表")
    correct_answer: str = Field(..., description="正确答案")
    explanation: str = Field(..., description="答案解析")
    sources: List[SourceInfo] = Field(default_factory=list, description="来源列表")
    quality_metrics: Optional[QualityMetrics] = Field(None, description="质量指标")
    timestamp: str = Field(..., description="时间戳")
    student_id: str = Field(..., description="学生ID")
    session_id: str = Field(..., description="会话ID")


class FillBlankQuestionRequest(BaseModel):
    """填空题请求模型"""
    student_id: Optional[str] = Field(None, description="学生ID")
    question: str = Field(..., description="问题文本", min_length=1, max_length=1000)
    blank_count: int = Field(..., description="空白数量", ge=1, le=5)
    session_id: Optional[str] = Field("default", description="会话ID")


class FillBlankQuestionResponse(BaseModel):
    """填空题响应模型"""
    question_id: Optional[int] = Field(None, description="问题ID")
    question: str = Field(..., description="问题文本")
    answers: List[str] = Field(..., description="答案列表")
    explanation: str = Field(..., description="答案解析")
    sources: List[SourceInfo] = Field(default_factory=list, description="来源列表")
    quality_metrics: Optional[QualityMetrics] = Field(None, description="质量指标")
    timestamp: str = Field(..., description="时间戳")
    student_id: str = Field(..., description="学生ID")
    session_id: str = Field(..., description="会话ID")


class SQLGenerationRequest(BaseModel):
    """SQL生成请求模型"""
    student_id: Optional[str] = Field(None, description="学生ID")
    question: str = Field(..., description="问题文本", min_length=1, max_length=1000)
    table_schema: Optional[Union[str, Dict[str, Any]]] = Field(None, description="表结构")
    session_id: Optional[str] = Field("default", description="会话ID")


class SQLGenerationResponse(BaseModel):
    """SQL生成响应模型"""
    question_id: Optional[int] = Field(None, description="问题ID")
    question: str = Field(..., description="问题文本")
    sql: str = Field(..., description="生成的SQL语句")
    explanation: str = Field(..., description="SQL解释")
    sources: List[SourceInfo] = Field(default_factory=list, description="来源列表")
    quality_metrics: Optional[QualityMetrics] = Field(None, description="质量指标")
    timestamp: str = Field(..., description="时间戳")
    student_id: str = Field(..., description="学生ID")
    session_id: str = Field(..., description="会话ID")


class SQLEvaluationRequest(BaseModel):
    """SQL评估请求模型"""
    student_id: Optional[str] = Field(None, description="学生ID")
    question: str = Field(..., description="问题文本", min_length=1, max_length=1000)
    student_sql: str = Field(..., description="学生提交的SQL语句")
    table_schema: Optional[Union[str, Dict[str, Any], List[Dict[str, Any]]]] = Field(None, description="表结构")
    session_id: Optional[str] = Field("default", description="会话ID")


class SQLEvaluationResponse(BaseModel):
    """SQL评估响应模型"""
    question_id: Optional[int] = Field(None, description="问题ID")
    question: str = Field(..., description="问题文本")
    student_sql: str = Field(..., description="学生提交的SQL语句")
    correct_sql: str = Field(..., description="正确的SQL语句")
    evaluation: str = Field(..., description="评估结果")
    score: float = Field(..., description="得分", ge=0.0, le=1.0)
    sources: List[SourceInfo] = Field(default_factory=list, description="来源列表")
    quality_metrics: Optional[QualityMetrics] = Field(None, description="质量指标")
    timestamp: str = Field(..., description="时间戳")
    student_id: str = Field(..., description="学生ID")
    session_id: str = Field(..., description="会话ID")


# 解决循环引用 - Pydantic v2需要model_rebuild
QuestionCreateRequest.model_rebuild()
EntityQuestionResponse.model_rebuild()
