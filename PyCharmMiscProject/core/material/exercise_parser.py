import re
import fitz
import json
from typing import List, Dict, Optional, Tuple


class ExerciseParser:
    """练习题解析器
    
    负责解析PDF文件中的SQL编写题，提取问题和答案
    """
    
    def __init__(self):
        """初始化解析器"""
        # 章节模式
        self.chapter_pattern = r'第\s*[一二三四五六七八九十]+\s*章'
        
        # 题目模式
        self.question_patterns = [
            r'\d+\s*[、.]\s*[^\n]+',  # 1. 问题
            r'[Qq]uestion\s*\d+[.:]?\s*[^\n]+',  # Question 1: 问题
            r'\(\d+\)\s*[^\n]+',  # (1) 问题
        ]
        
        # SQL模式
        self.sql_patterns = [
            r'SELECT.*?;',  # 基本SELECT语句
            r'INSERT.*?;',  # INSERT语句
            r'UPDATE.*?;',  # UPDATE语句
            r'DELETE.*?;',  # DELETE语句
            r'CREATE.*?;',  # CREATE语句
            r'ALTER.*?;',   # ALTER语句
        ]
        
        # 答案标记
        self.answer_markers = [
            '答案', '参考答案', '解答', '解：', '解析',
            'Answer', 'ANSWER', 'Solution', 'SOLUTION'
        ]
    
    def process_pdf(self, pdf_path: str) -> Dict:
        """处理PDF文件
        
        Args:
            pdf_path: PDF文件路径
            
        Returns:
            包含解析结果的字典
        """
        try:
            # 打开PDF文件
            doc = fitz.open(pdf_path)
            
            # 提取文本
            text = ""
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text += page.get_text()
            
            # 提取章节
            chapter = self._extract_chapter(text)
            
            # 解析练习题
            exercises = self._parse_exercises(text)
            
            return {
                'status': 'success',
                'filename': pdf_path.split('\\')[-1],
                'file_path': pdf_path,
                'chapter': chapter,
                'total_exercises': len(exercises),
                'exercises': exercises,
                'metadata': {
                    'page_count': len(doc),
                    'chapter': chapter
                }
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }
    
    def _extract_chapter(self, text: str) -> str:
        """提取章节信息
        
        Args:
            text: 文本内容
            
        Returns:
            章节信息
        """
        match = re.search(self.chapter_pattern, text)
        if match:
            return match.group(0)
        return "未知章节"
    
    def _parse_exercises(self, text: str) -> List[Dict]:
        """解析练习题
        
        Args:
            text: 文本内容
            
        Returns:
            练习题列表
        """
        exercises = []
        
        # 分割文本为问题和答案部分
        question_part, answer_part = self._split_question_answer(text)
        
        # 提取问题
        questions = self._extract_questions(question_part)
        
        # 提取答案
        answers = self._extract_answers(answer_part)
        
        # 匹配问题和答案
        exercises = self._match_questions_answers(questions, answers)
        
        return exercises
    
    def _split_question_answer(self, text: str) -> Tuple[str, str]:
        """分割问题和答案部分
        
        Args:
            text: 文本内容
            
        Returns:
            (问题部分, 答案部分)
        """
        for marker in self.answer_markers:
            index = text.find(marker)
            if index != -1:
                return text[:index], text[index:]
        return text, ""
    
    def _extract_questions(self, text: str) -> List[Dict]:
        """提取问题
        
        Args:
            text: 问题部分文本
            
        Returns:
            问题列表
        """
        questions = []
        
        # 合并所有问题模式
        combined_pattern = '|'.join(self.question_patterns)
        
        # 查找所有问题
        matches = re.finditer(combined_pattern, text, re.MULTILINE)
        
        for i, match in enumerate(matches, 1):
            question_text = match.group(0).strip()
            questions.append({
                'id': i,
                'question': question_text,
                'type': 'sql_write'
            })
        
        return questions
    
    def _extract_answers(self, text: str) -> List[str]:
        """提取答案（SQL语句）
        
        Args:
            text: 答案部分文本
            
        Returns:
            SQL语句列表
        """
        answers = []
        
        # 合并所有SQL模式
        combined_pattern = '|'.join(self.sql_patterns)
        
        # 查找所有SQL语句
        matches = re.finditer(combined_pattern, text, re.DOTALL | re.IGNORECASE)
        
        for match in matches:
            sql_text = match.group(0).strip()
            # 确保SQL语句以分号结尾
            if not sql_text.endswith(';'):
                sql_text += ';'
            answers.append(sql_text)
        
        return answers
    
    def _match_questions_answers(self, questions: List[Dict], answers: List[str]) -> List[Dict]:
        """匹配问题和答案
        
        Args:
            questions: 问题列表
            answers: 答案列表
            
        Returns:
            匹配后的练习题列表
        """
        exercises = []
        
        # 一对一匹配
        for i, question in enumerate(questions):
            if i < len(answers):
                exercises.append({
                    'id': question['id'],
                    'question': question['question'],
                    'type': question['type'],
                    'answer': answers[i],
                    'difficulty': 'medium'  # 默认难度
                })
            else:
                exercises.append({
                    'id': question['id'],
                    'question': question['question'],
                    'type': question['type'],
                    'answer': None,
                    'difficulty': 'medium'
                })
        
        # 处理多余的答案
        if len(answers) > len(questions):
            for i in range(len(questions), len(answers)):
                exercises.append({
                    'id': len(exercises) + 1,
                    'question': f'SQL练习 {len(exercises) + 1}',
                    'type': 'sql_write',
                    'answer': answers[i],
                    'difficulty': 'medium'
                })
        
        return exercises
    
    def generate_chunks(self, exercises: List[Dict], metadata: Dict) -> List[Dict]:
        """生成文本块用于向量数据库
        
        Args:
            exercises: 练习题列表
            metadata: 元数据
            
        Returns:
            文本块列表
        """
        chunks = []
        
        for exercise in exercises:
            # 为每个练习题创建一个块
            content = f"问题: {exercise['question']}\n"
            if exercise['answer']:
                content += f"答案: {exercise['answer']}\n"
            content += f"类型: {exercise['type']}\n"
            content += f"难度: {exercise['difficulty']}"
            
            chunk_metadata = {
                **metadata,
                'exercise_id': exercise['id'],
                'exercise_type': exercise['type'],
                'difficulty': exercise['difficulty'],
                'has_answer': bool(exercise['answer'])
            }
            
            chunks.append({
                'content': content,
                'metadata': chunk_metadata
            })
        
        return chunks
