from typing import Optional, List
from pydantic import BaseModel, Field
from datetime import datetime


class StudentEntity(BaseModel):
    """学生实体类"""
    
    id: Optional[int] = Field(None, description="学生数据库ID")
    student_id: str = Field(..., description="学号", min_length=1, max_length=50)
    name: str = Field(..., description="姓名", min_length=1, max_length=100)
    email: Optional[str] = Field(None, description="邮箱", max_length=100)
    class_name: Optional[str] = Field(None, description="班级", max_length=50)
    skill_level: str = Field("beginner", description="技能水平", max_length=20)
    current_chapter: int = Field(1, description="当前学习章节", ge=1)
    total_experiments_completed: int = Field(0, description="完成实验总数", ge=0)
    created_at: Optional[datetime] = Field(None, description="创建时间")
    updated_at: Optional[datetime] = Field(None, description="更新时间")
    
    class Config:
        from_attributes = True


class StudentUpdateRequest(BaseModel):
    """学生更新请求模型 - 所有字段可选"""
    
    name: Optional[str] = Field(None, description="姓名", min_length=1, max_length=100)
    email: Optional[str] = Field(None, description="邮箱", max_length=100)
    class_name: Optional[str] = Field(None, description="班级", max_length=50)
    skill_level: Optional[str] = Field(None, description="技能水平", max_length=20)
    current_chapter: Optional[int] = Field(None, description="当前学习章节", ge=1)
    total_experiments_completed: Optional[int] = Field(None, description="完成实验总数", ge=0)


class QuestionEntity(BaseModel):
    """问题实体类"""
    
    id: Optional[int] = Field(None, description="问题数据库ID")
    student_id: str = Field(..., description="学号", min_length=1, max_length=50)
    question: str = Field(..., description="问题内容", min_length=1, max_length=2000)
    answer: Optional[str] = Field(None, description="AI回答", max_length=10000)
    session_id: Optional[str] = Field(None, description="会话ID", max_length=100)
    chapter: Optional[int] = Field(None, description="相关章节", ge=1)
    is_resolved: bool = Field(False, description="是否已解决")
    created_at: Optional[datetime] = Field(None, description="提问时间")
    answered_at: Optional[datetime] = Field(None, description="回答时间")
    
    @property
    def content(self) -> str:
        """向后兼容：content 属性"""
        return self.question
    
    class Config:
        from_attributes = True


class QuestionItemEntity(BaseModel):
    """题目实体类"""
    
    id: Optional[int] = Field(None, description="题目数据库ID")
    student_id: str = Field(..., description="学号", min_length=1, max_length=50)
    question: str = Field(..., description="题目内容", min_length=1, max_length=2000)
    question_type: str = Field(..., description="题目类型", min_length=1, max_length=50)
    answer: Optional[str] = Field(None, description="解答", max_length=10000)
    chapter: Optional[int] = Field(None, description="相关章节", ge=1)
    created_at: Optional[datetime] = Field(None, description="创建时间")
    updated_at: Optional[datetime] = Field(None, description="更新时间")
    
    class Config:
        from_attributes = True


class QuestionItemCreateRequest(BaseModel):
    """创建题目请求"""
    
    student_id: str = Field(..., description="学号", min_length=1, max_length=50)
    question: str = Field(..., description="题目内容", min_length=1, max_length=2000)
    question_type: str = Field(..., description="题目类型", min_length=1, max_length=50)
    answer: Optional[str] = Field(None, description="解答", max_length=10000)
    chapter: Optional[int] = Field(None, description="相关章节", ge=1)


class QuestionItemUpdateRequest(BaseModel):
    """更新题目请求"""
    
    question: Optional[str] = Field(None, description="题目内容", min_length=1, max_length=2000)
    question_type: Optional[str] = Field(None, description="题目类型", min_length=1, max_length=50)
    answer: Optional[str] = Field(None, description="解答", max_length=10000)
    chapter: Optional[int] = Field(None, description="相关章节", ge=1)


class QuestionItemResponse(BaseModel):
    """题目响应"""
    
    question_item: QuestionItemEntity = Field(..., description="题目实体")
    timestamp: str = Field(..., description="响应时间戳")


class QuestionItemListResponse(BaseModel):
    """题目列表响应"""
    
    question_items: List[QuestionItemEntity] = Field(default_factory=list, description="题目列表")
    total: int = Field(0, description="总数")
    page: int = Field(1, description="当前页码")
    page_size: int = Field(10, description="每页数量")


class QuestionCreateRequest(BaseModel):
    """创建问题请求"""
    
    student: StudentEntity = Field(..., description="学生信息")
    question: QuestionEntity = Field(..., description="问题信息")
    session_id: Optional[str] = Field(None, description="会话ID", max_length=100)
    use_knowledge_base: bool = Field(True, description="是否使用知识库")


class QuestionResponse(BaseModel):
    """问题回答响应"""
    
    question: QuestionEntity = Field(..., description="问题实体")
    student: StudentEntity = Field(..., description="学生实体")
    sources: List[dict] = Field(default_factory=list, description="来源信息")
    quality_metrics: Optional[dict] = Field(None, description="质量评估指标")
    timestamp: str = Field(..., description="响应时间戳")


class StudentListResponse(BaseModel):
    """学生列表响应"""
    
    students: List[StudentEntity] = Field(default_factory=list, description="学生列表")
    total: int = Field(0, description="总数")
    page: int = Field(1, description="当前页码")
    page_size: int = Field(10, description="每页数量")


class QuestionListResponse(BaseModel):
    """问题列表响应"""
    
    questions: List[QuestionEntity] = Field(default_factory=list, description="问题列表")
    total: int = Field(0, description="总数")
    page: int = Field(1, description="当前页码")
    page_size: int = Field(10, description="每页数量")


class QuestionAnalyzeRequest(BaseModel):
    """题目分析请求"""
    
    question: str = Field(..., description="题目内容", min_length=1, max_length=2000)


class QuestionAnalyzeResponse(BaseModel):
    """题目分析响应"""
    
    question_type: str = Field(..., description="题目类型")
    chapter: Optional[int] = Field(None, description="相关章节")
    answer: Optional[str] = Field(None, description="参考答案")
    options: List[str] = Field(default_factory=list, description="选项列表")
    knowledge_point: str = Field("", description="知识点")
    difficulty: str = Field("medium", description="难度级别")
    timestamp: str = Field(..., description="响应时间戳")


class AnswerSubmitRequest(BaseModel):
    """答案提交请求"""
    
    question: str = Field(..., description="题目内容", min_length=1, max_length=2000)
    question_type: str = Field(..., description="题目类型", min_length=1, max_length=50)
    user_answer: str = Field(..., description="用户答案", min_length=1, max_length=5000)
    options: Optional[List[str]] = Field(default_factory=list, description="选项列表")
    reference_answer: Optional[str] = Field(None, description="分析阶段生成的参考答案")
    student_id: Optional[str] = Field("guest", description="学生ID")


class AnswerSubmitResponse(BaseModel):
    """答案提交响应"""
    
    answer: Optional[str] = Field(None, description="参考答案")
    correct_answer: Optional[str] = Field(None, description="正确答案（选择题为选项文本，填空题为JSON数组，判断题为true/false）")
    is_correct: Optional[bool] = Field(None, description="是否正确")
    evaluation: Optional[str] = Field(None, description="评估结果")
    timestamp: str = Field(..., description="响应时间戳")
    score: Optional[int] = Field(None, description="得分（0-100）")
    details: Optional[List[dict]] = Field(None, description="详细评估信息")
    blank_count: Optional[int] = Field(None, description="填空数量（填空题专用）")
    correct_text: Optional[str] = Field(None, description="判断题正确答案文本")
