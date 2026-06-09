from fastapi import APIRouter, HTTPException, Depends
from typing import List, Dict, Any
from datetime import datetime
import time
import re
import jieba

from api.entities import (
    QuestionItemEntity, QuestionItemCreateRequest, 
    QuestionItemUpdateRequest, QuestionItemResponse, 
    QuestionItemListResponse,
    QuestionAnalyzeRequest, QuestionAnalyzeResponse,
    AnswerSubmitRequest, AnswerSubmitResponse
)
from application.services.question_item_service import QuestionItemService
from application.services.question_service import QuestionService
from api.dependencies import get_question_item_service, get_rag_service, get_question_service
from core.utils.answer_evaluator import evaluate_answer
from domain.services.rag_service import RAGService

router = APIRouter(prefix="/api/question-item", tags=["question-item"])

# 数据库领域知识点分类
KNOWLEDGE_POINTS = {
    '基础概念': ['数据库', 'dbms', '数据模型', '关系模型', '概念模型', '实体', '属性', '联系'],
    'SQL': ['sql', 'select', 'insert', 'update', 'delete', '查询', '语句', '语法'],
    '查询优化': ['优化', '索引', '执行计划', '性能', '效率'],
    '索引': ['索引', 'index', 'b树', 'hash', '聚簇', 'cluster'],
    '事务': ['事务', 'transaction', 'acid', '原子性', '一致性', '隔离性', '持久性'],
    '并发控制': ['并发', '锁', 'locking', '死锁', 'deadlock', '调度'],
    '视图': ['视图', 'view', '虚拟表'],
    '完整性约束': ['约束', '主键', '外键', 'primary key', 'foreign key', '参照'],
    '关系代数': ['关系代数', '运算', '选择', '投影', '连接', '笛卡尔积'],
    '范式': ['范式', 'normal form', '1nf', '2nf', '3nf', 'bcnf', '规范化'],
    '存储过程与触发器': ['存储过程', 'procedure', '触发器', 'trigger'],
    '数据库设计': ['设计', 'er图', '概念设计', '逻辑设计', '物理设计']
}

# 章节映射
CHAPTER_KEYWORDS = {
    1: ['绪论', '引言', '概述', '简介', '数据库系统', '发展'],
    2: ['关系模型', '数据模型', '概念模型', 'er', '实体', '属性'],
    3: ['关系代数', '运算', '选择', '投影', '连接'],
    4: ['sql', '查询', '语句', '语法', 'select', 'insert', 'update', 'delete'],
    5: ['数据库设计', '设计', 'er图', '范式', '规范化'],
    6: ['完整性', '约束', '主键', '外键', '参照'],
    7: ['事务', 'acid', '并发', '锁', '调度'],
    8: ['索引', '优化', '查询优化', '执行计划'],
    9: ['视图', '存储过程', '触发器', 'procedure', 'trigger'],
    10: ['数据库安全', '安全', '权限', '加密', '访问控制']
}


def analyze_question_type(question: str) -> str:
    """分析题目类型"""
    question_lower = question.lower()
    
    # 判断题目类型（按优先级排序）
    
    # 选择题：检查选项格式
    if re.search(r'[（(][ABCD][）)]\s*[。，,、]', question):
        return 'choice'
    elif re.search(r'(?:^|\s)[ABCD][．.、)\)]\s', question):
        return 'choice'
    elif re.search(r'^选项[ABCD][：:]', question):
        return 'choice'
    elif re.search(r'下列.*说法.*正确|下列.*错误的是', question):
        return 'choice'
    elif re.search(r'[（(][甲乙丙丁][）)]\s*[。，,、]', question):
        return 'choice'
    
    # SQL题：检查SQL关键字
    sql_keywords = ['select', 'from', 'where', 'insert', 'update', 'delete', 'create', 'drop', 'alter', 'truncate', 'having', 'group by', 'order by', 'join', 'union', 'sql语句']
    if any(kw in question_lower for kw in sql_keywords):
        return 'sql'
    
    # 填空题：检查下划线模式
    if re.search(r'_{2,}', question):
        return 'fill'
    elif re.search(r'填空|填写|填入', question):
        return 'fill'
    
    # 判断题：检查判断模式
    if re.search(r'（\s*）|\(\s*\)', question):
        return 'judge'
    elif re.search(r'判断|正确|错误|对错', question):
        return 'judge'
    elif re.search(r'是否.*正确|是否.*错误', question):
        return 'judge'
    
    # 设计题
    if re.search(r'设计|画出|构造|建立|创建.*模型', question):
        return 'design'
    
    # 问答题：检查问答模式
    if re.search(r'简述|叙述|说明|解释|什么是|什么是.*？|作用是|区别是|含义是|原理是', question):
        return 'essay'
    elif re.search(r'请回答|请简述|请说明|请解释', question):
        return 'essay'
    elif re.search(r'.*\?.*|.*？.*', question):
        return 'essay'
    
    # 如果都匹配不上，检查是否是问答形式（以问号结尾）
    if question.strip().endswith('?') or question.strip().endswith('？'):
        return 'essay'
    
    return 'unknown'


def extract_options(question: str) -> List[str]:
    """提取选项（如果是选择题）"""
    options = []
    
    # 方法1：按行匹配选项（选项在不同行的情况）
    lines = question.split('\n')
    for line in lines:
        line = line.strip()
        # 匹配格式：A. xxx 或 A) xxx 或 A、xxx
        match = re.match(r'^[ABCD][．.、)]\s*(.+)$', line)
        if match:
            content = match.group(1).strip()
            if content and content not in options:
                options.append(content)
    
    # 如果方法1没有匹配到或只匹配到部分，尝试方法2（选项在同一行）
    if not options or len(options) < 2:
        # 匹配格式：A. xxx B. xxx C. xxx D. xxx
        # 使用非贪婪匹配，精确匹配每个选项
        pattern = r'[ABCD][．.、)]\s*([^。，,、\n]+?)(?=\s*[ABCD][．.、)]|\s*$|。|，|、|\s*\n)'
        try:
            matches = re.findall(pattern, question)
            for match in matches:
                content = match.strip()
                if content and content not in options:
                    options.append(content)
        except:
            pass
    
    # 如果还是没有匹配到足够的选项，尝试方法3（基于位置分割）
    if len(options) < 2:
        # 找到所有选项标记的位置
        option_markers = []
        for marker in ['A.', 'A)', 'A、', 'B.', 'B)', 'B、', 'C.', 'C)', 'C、', 'D.', 'D)', 'D、']:
            idx = question.find(marker)
            if idx != -1:
                option_markers.append((idx, marker))
        
        # 按位置排序
        option_markers.sort(key=lambda x: x[0])
        
        # 提取每个选项的内容
        for i, (idx, marker) in enumerate(option_markers):
            start = idx + len(marker)
            if i < len(option_markers) - 1:
                end = option_markers[i + 1][0]
            else:
                end = len(question)
            
            content = question[start:end].strip()
            # 去除换行和多余空格
            content = re.sub(r'\s+', ' ', content).strip()
            if content and content not in options:
                options.append(content)
    
    return options


def infer_knowledge_point(question: str) -> str:
    """推断知识点"""
    question_lower = question.lower()
    
    # 提取关键词
    keywords = set()
    
    # 英文关键词
    english_pattern = re.compile(r'[a-zA-Z]+')
    english_words = english_pattern.findall(question)
    keywords.update([w.lower() for w in english_words])
    
    # 中文分词
    try:
        chinese_words = list(jieba.cut(question))
        keywords.update([w.lower() for w in chinese_words if len(w) > 1])
    except:
        pass
    
    # 匹配知识点
    max_matches = 0
    best_kp = '基础概念'
    
    for kp, kp_keywords in KNOWLEDGE_POINTS.items():
        matches = sum(1 for kw in kp_keywords if kw.lower() in question_lower)
        if matches > max_matches:
            max_matches = matches
            best_kp = kp
    
    return best_kp


def infer_chapter(question: str) -> int:
    """推断章节"""
    question_lower = question.lower()
    
    for chapter, keywords in CHAPTER_KEYWORDS.items():
        if any(kw.lower() in question_lower for kw in keywords):
            return chapter
    
    return None


def analyze_difficulty(question: str) -> str:
    """分析难度"""
    question_len = len(question)
    
    # 根据题目长度和复杂度判断难度
    if question_len < 50:
        return 'easy'
    elif question_len < 150:
        return 'medium'
    else:
        return 'hard'


@router.post("", response_model=QuestionItemResponse)
def create_question_item(
    request: QuestionItemCreateRequest,
    question_item_service: QuestionItemService = Depends(get_question_item_service)
):
    """创建题目"""
    try:
        result = question_item_service.create_question_item(
            student_id=request.student_id,
            question=request.question,
            question_type=request.question_type,
            answer=request.answer,
            chapter=request.chapter
        )
        
        question_item = QuestionItemEntity(**result)
        
        return QuestionItemResponse(
            question_item=question_item,
            timestamp=result["created_at"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{item_id}", response_model=QuestionItemResponse)
def get_question_item(
    item_id: int,
    question_item_service: QuestionItemService = Depends(get_question_item_service)
):
    """获取题目详情"""
    try:
        result = question_item_service.get_question_item(item_id)
        if not result:
            raise HTTPException(status_code=404, detail="题目不存在")
        
        question_item = QuestionItemEntity(**result)
        
        return QuestionItemResponse(
            question_item=question_item,
            timestamp=result["created_at"]
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/student/{student_id}", response_model=QuestionItemListResponse)
def get_question_items_by_student(
    student_id: str,
    question_item_service: QuestionItemService = Depends(get_question_item_service)
):
    """获取学生的题目列表"""
    try:
        results = question_item_service.get_question_items_by_student(student_id)
        question_items = [QuestionItemEntity(**item) for item in results]
        
        return QuestionItemListResponse(
            question_items=question_items,
            total=len(question_items),
            page=1,
            page_size=len(question_items)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/type/{question_type}", response_model=QuestionItemListResponse)
def get_question_items_by_type(
    question_type: str,
    question_item_service: QuestionItemService = Depends(get_question_item_service)
):
    """获取指定类型的题目列表"""
    try:
        results = question_item_service.get_question_items_by_type(question_type)
        question_items = [QuestionItemEntity(**item) for item in results]
        
        return QuestionItemListResponse(
            question_items=question_items,
            total=len(question_items),
            page=1,
            page_size=len(question_items)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/chapter/{chapter}", response_model=QuestionItemListResponse)
def get_question_items_by_chapter(
    chapter: int,
    question_item_service: QuestionItemService = Depends(get_question_item_service)
):
    """获取指定章节的题目列表"""
    try:
        results = question_item_service.get_question_items_by_chapter(chapter)
        question_items = [QuestionItemEntity(**item) for item in results]
        
        return QuestionItemListResponse(
            question_items=question_items,
            total=len(question_items),
            page=1,
            page_size=len(question_items)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.put("/{item_id}", response_model=QuestionItemResponse)
def update_question_item(
    item_id: int,
    request: QuestionItemUpdateRequest,
    question_item_service: QuestionItemService = Depends(get_question_item_service)
):
    """更新题目"""
    try:
        update_data = request.dict(exclude_unset=True)
        result = question_item_service.update_question_item(item_id, **update_data)
        
        if not result:
            raise HTTPException(status_code=404, detail="题目不存在")
        
        question_item = QuestionItemEntity(**result)
        
        return QuestionItemResponse(
            question_item=question_item,
            timestamp=result["updated_at"]
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{item_id}")
def delete_question_item(
    item_id: int,
    question_item_service: QuestionItemService = Depends(get_question_item_service)
):
    """删除题目"""
    try:
        success = question_item_service.delete_question_item(item_id)
        if not success:
            raise HTTPException(status_code=404, detail="题目不存在")
        
        return {"message": "题目删除成功"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/student/{student_id}")
def delete_question_items_by_student(
    student_id: str,
    question_item_service: QuestionItemService = Depends(get_question_item_service)
):
    """删除学生的所有题目"""
    try:
        deleted_count = question_item_service.delete_question_items_by_student(student_id)
        return {"message": f"成功删除{deleted_count}个题目"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/analyze", response_model=QuestionAnalyzeResponse)
def analyze_question(
    request: QuestionAnalyzeRequest,
    question_service: QuestionService = Depends(get_question_service)
):
    """分析题目内容
    
    分析用户输入的题目内容，识别题目类型、章节等信息，并生成参考答案。
    
    Args:
        request: 包含题目内容的请求
        question_service: QuestionService 实例
        
    Returns:
        题目分析结果，包括类型、章节、知识点、难度和参考答案
    """
    try:
        question = request.question
        
        # 分析题目类型
        question_type = analyze_question_type(question)
        
        # 提取选项
        options = extract_options(question)
        
        # 推断知识点
        knowledge_point = infer_knowledge_point(question)
        
        # 推断章节
        chapter = infer_chapter(question)
        
        # 分析难度
        difficulty = analyze_difficulty(question)
        
        # 生成参考答案（调用QuestionService）
        answer = None
        try:
            answer_result = question_service.answer_question(student_id="practice", question_text=question)
            if answer_result and "answer" in answer_result:
                answer = answer_result["answer"]
        except Exception as e:
            print(f"[WARNING] 生成参考答案失败: {e}")
        
        return QuestionAnalyzeResponse(
            question_type=question_type,
            chapter=chapter,
            answer=answer,
            options=options,
            knowledge_point=knowledge_point,
            difficulty=difficulty,
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/submit", response_model=AnswerSubmitResponse)
def submit_answer(
    request: AnswerSubmitRequest,
    question_service: QuestionService = Depends(get_question_service)
):
    """提交答案并获取评估结果
    
    接收用户提交的答案，调用LLM直接评估用户答案的正确性。
    
    Args:
        request: 包含题目内容、类型、用户答案和选项的请求
        question_service: QuestionService 实例
        
    Returns:
        评估结果，包括参考答案、是否正确、评估意见等
    """
    try:
        question = request.question
        question_type = request.question_type
        user_answer = request.user_answer
        options = request.options or []
        student_id = request.student_id or "guest"  # 获取学生ID
        
        # 构建评估提示，让LLM直接判断用户答案是否正确
        options_text = ""
        if options:
            options_text = "\n选项：\n" + "\n".join([f"{chr(65 + i)}) {opt}" for i, opt in enumerate(options)])
        
        evaluation_prompt = f"""
请评估以下题目中用户答案的正确性：

题目：{question}
{options_text}

用户答案：{user_answer}

请按照以下JSON格式输出评估结果：
{{
    "is_correct": true或false,
    "correct_answer": "正确答案的字母或文本",
    "evaluation": "评估说明，包括正确答案的解释"
}}

注意：
1. is_correct必须是布尔值true或false
2. correct_answer应该是选项字母（如A、B、C、D）或具体答案文本
3. evaluation应该包含对正确答案的解释和对用户答案的评价
"""
        
        # 调用LLM进行评估
        try:
            evaluation_result = question_service.answer_question(
                student_id="practice", 
                question_text=evaluation_prompt
            )
            
            if not evaluation_result or "answer" not in evaluation_result:
                # 如果LLM调用失败，回退到原来的评估方法
                print("[WARNING] LLM评估失败，回退到规则评估")
                return fallback_evaluation(question, question_type, user_answer, options, question_service, student_id)
            
            llm_answer = evaluation_result["answer"].strip()
            
            # 尝试解析JSON格式的评估结果
            try:
                import json
                result_data = json.loads(llm_answer)
                
                is_correct = result_data.get("is_correct", False)
                correct_answer = result_data.get("correct_answer", "")
                evaluation_text = result_data.get("evaluation", "")
                score = 100 if is_correct else 0
                
                # 如果用户答案是字母，转换为对应的选项文本
                display_correct_answer = correct_answer
                if correct_answer and len(correct_answer) == 1 and correct_answer.upper() in ['A', 'B', 'C', 'D']:
                    idx = ord(correct_answer.upper()) - 65
                    if 0 <= idx < len(options):
                        display_correct_answer = options[idx]
                
                # 生成选项详情
                details = []
                if options:
                    user_letter = user_answer.upper() if len(user_answer) == 1 else ""
                    for idx, opt in enumerate(options):
                        option_letter = chr(65 + idx)
                        is_selected = (user_letter == option_letter) or (user_answer == opt)
                        is_correct_opt = (display_correct_answer == opt)
                        details.append({
                            'option': opt,
                            'is_selected': is_selected,
                            'is_correct': is_correct_opt,
                            'option_letter': option_letter
                        })
                
                # 保存题目练习历史记录
                try:
                    question_service.save_question_practice_history(
                        student_id=student_id,
                        question=question,
                        question_type=question_type,
                        user_answer=user_answer,
                        correct_answer=display_correct_answer,
                        is_correct=is_correct,
                        score=score,
                        evaluation=evaluation_text
                    )
                except Exception as e:
                    print(f"[WARNING] 保存题目练习历史记录失败: {e}")
                
                return AnswerSubmitResponse(
                    answer=llm_answer,
                    correct_answer=display_correct_answer,
                    is_correct=is_correct,
                    evaluation=evaluation_text,
                    timestamp=datetime.now().isoformat(),
                    score=score,
                    details=details,
                    blank_count=None,
                    correct_text=None
                )
            
            except json.JSONDecodeError:
                # 如果LLM返回的不是有效JSON，回退到原来的评估方法
                print("[WARNING] LLM返回非JSON格式，回退到规则评估")
                return fallback_evaluation(question, question_type, user_answer, options, question_service, student_id)
                
        except Exception as e:
            print(f"[WARNING] LLM评估异常: {e}")
            return fallback_evaluation(question, question_type, user_answer, options, question_service, student_id)
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def fallback_evaluation(question, question_type, user_answer, options, question_service, student_id="guest"):
    """回退评估方法：使用原有的规则评估逻辑"""
    try:
        # 生成参考答案
        answer_result = question_service.answer_question(student_id="practice", question_text=question)
        answer = answer_result.get("answer", "").strip() if answer_result else ""
        
        if not answer:
            return AnswerSubmitResponse(
                answer=None,
                correct_answer=None,
                is_correct=None,
                evaluation='参考答案还未生成，请稍候，再次点击提交或稍后重试。',
                timestamp=datetime.now().isoformat()
            )
        
        evaluation_data = evaluate_answer(
            question_type=question_type,
            user_answer=user_answer,
            reference_answer=answer,
            options=options,
            question=question
        )

        # 保存题目练习历史记录
        try:
            question_service.save_question_practice_history(
                student_id=student_id,
                question=question,
                question_type=question_type,
                user_answer=user_answer,
                correct_answer=evaluation_data.get("correct_answer"),
                is_correct=evaluation_data.get("is_correct"),
                score=evaluation_data.get("score"),
                evaluation=evaluation_data.get("evaluation")
            )
        except Exception as e:
            print(f"[WARNING] 保存题目练习历史记录失败: {e}")

        return AnswerSubmitResponse(
            answer=answer,
            correct_answer=evaluation_data.get("correct_answer"),
            is_correct=evaluation_data.get("is_correct"),
            evaluation=evaluation_data.get("evaluation"),
            timestamp=datetime.now().isoformat(),
            score=evaluation_data.get("score"),
            details=evaluation_data.get("details"),
            blank_count=evaluation_data.get("blank_count"),
            correct_text=evaluation_data.get("correct_text")
        )
    except Exception as e:
        print(f"[WARNING] 回退评估失败: {e}")
        return AnswerSubmitResponse(
            answer=None,
            correct_answer=None,
            is_correct=None,
            evaluation=f'评估失败: {str(e)}',
            timestamp=datetime.now().isoformat()
        )