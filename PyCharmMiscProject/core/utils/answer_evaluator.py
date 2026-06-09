import json
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional

TRUE_KEYWORDS = [
    '正确', '对', '是', '成立', 'yes', 'true', '正确的', '对的', 'right'
]
FALSE_KEYWORDS = [
    '错误', '错', '不', '不正确', '不成立', 'no', 'false', 'wrong'
]

CHINESE_LETTER_MAP = {
    '甲': 0,
    '乙': 1,
    '丙': 2,
    '丁': 3
}

OPTION_LETTERS = ['A', 'B', 'C', 'D']

SEPARATOR_PATTERN = re.compile(r'[；;，,、\n\r]+')


def normalize_text(text: Any) -> str:
    """标准化文本，移除特殊字符并转换为小写"""
    if text is None:
        return ''
    s = str(text).strip().lower()
    s = s.replace('\u3000', ' ')
    s = s.replace('“', '"').replace('”', '"').replace("‘", "'").replace("’", "'")
    s = re.sub(r'[。！？!\?；;：:\[\]{}()《》“”’‘]', ' ', s)
    s = re.sub(r'[^\w\s\u4e00-\u9fff]', ' ', s)
    s = re.sub(r'\s+', ' ', s)
    return s.strip()


def split_answers(text: str) -> List[str]:
    """按分隔符拆分答案文本"""
    normalized = re.sub(r'[\[\](){}]', ' ', text)
    parts = [part.strip() for part in SEPARATOR_PATTERN.split(normalized) if part.strip()]
    if not parts and normalized.strip():
        return [normalized.strip()]
    return parts


def similarity(a: str, b: str) -> float:
    """计算两个字符串的相似度"""
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _parse_user_choice(user_answer: str, options: List[str]) -> Dict[str, Any]:
    """解析用户选择的答案"""
    result = {'index': None, 'letter': None, 'option': None}
    if not user_answer:
        return result

    raw = str(user_answer).strip()
    normalized = raw.upper()

    # 直接匹配选项字母
    if normalized in OPTION_LETTERS and ord(normalized) - 65 < len(options):
        idx = ord(normalized) - 65
        return {'index': idx, 'letter': normalized, 'option': options[idx]}

    # 处理"选项A"格式
    if normalized.startswith('选项') and len(normalized) > 2:
        letter = normalized[2:3].upper()
        if letter in OPTION_LETTERS and ord(letter) - 65 < len(options):
            idx = ord(letter) - 65
            return {'index': idx, 'letter': letter, 'option': options[idx]}

    # 处理中文选项（甲、乙、丙、丁）
    if raw in CHINESE_LETTER_MAP:
        idx = CHINESE_LETTER_MAP[raw]
        if idx < len(options):
            return {'index': idx, 'letter': OPTION_LETTERS[idx], 'option': options[idx]}

    # 匹配选项文本
    for idx, option in enumerate(options):
        if normalize_text(option) == normalize_text(raw):
            return {'index': idx, 'letter': chr(65 + idx), 'option': option}

    return result


def _strip_option_prefix(option: str) -> str:
    """移除选项前缀（如 A. B. 等）"""
    if not option:
        return ''
    trimmed = option.strip()
    # 移除 A. B. C. D. 或 A) B) 等前缀
    pattern = r'^[ABCD][．.、)]\s*'
    return re.sub(pattern, '', trimmed)


def _extract_choice_reference(reference_answer: str, options: List[str]) -> Optional[str]:
    """从参考答案中提取选择题的正确选项"""
    if not reference_answer or not options:
        return None

    normalized_answer = normalize_text(reference_answer)

    # 优先查找结论部分的正确答案标记（如"结论"、"答案"、"综上所述"等）
    # 从文本末尾开始查找，因为结论通常在最后
    lines = reference_answer.split('\n')
    # 从后往前遍历，找到包含"正确"且不是"错误"的行
    for line in reversed(lines):
        # 查找明确的答案标记
        letter_match = re.search(r'(?:答案|正确答案|正确选项|选项|结论|综上所述)[：:\s]*([ABCD甲乙丙丁])', line, re.IGNORECASE)
        if letter_match:
            letter = letter_match.group(1).upper()
            if letter in OPTION_LETTERS:
                idx = ord(letter) - 65
                if 0 <= idx < len(options):
                    return options[idx]
            if letter in CHINESE_LETTER_MAP:
                idx = CHINESE_LETTER_MAP[letter]
                if 0 <= idx < len(options):
                    return options[idx]
    
    # 如果没有找到明确的字母标记，查找包含"正确"但不包含"错误"的行
    for line in reversed(lines):
        if '正确' in line and '错误' not in line:
            # 在这行中查找选项字母
            letter_match = re.search(r'([ABCD甲乙丙丁])', line, re.IGNORECASE)
            if letter_match:
                letter = letter_match.group(1).upper()
                if letter in OPTION_LETTERS:
                    idx = ord(letter) - 65
                    if 0 <= idx < len(options):
                        return options[idx]
                if letter in CHINESE_LETTER_MAP:
                    idx = CHINESE_LETTER_MAP[letter]
                    if 0 <= idx < len(options):
                        return options[idx]

    # 查找选项字母标记（全局搜索）
    letter_match = re.search(r'(?:答案|正确答案|正确选项|选项)[：:\s]*([ABCD甲乙丙丁])', reference_answer, re.IGNORECASE)
    if letter_match:
        letter = letter_match.group(1).upper()
        if letter in OPTION_LETTERS:
            idx = ord(letter) - 65
            if 0 <= idx < len(options):
                return options[idx]
        if letter in CHINESE_LETTER_MAP:
            idx = CHINESE_LETTER_MAP[letter]
            if 0 <= idx < len(options):
                return options[idx]

    # 在参考答案文本中查找选项文本（仅当选项文本在包含"正确"的上下文中）
    for idx, option in enumerate(options):
        option_text = normalize_text(_strip_option_prefix(option))
        if option_text and option_text in normalized_answer:
            # 检查该选项是否在"正确"相关的上下文中出现
            option_pattern = re.escape(_strip_option_prefix(option))
            # 查找选项前后的上下文，看是否有"正确"标记
            context_match = re.search(r'(正确.*?' + option_pattern + '|' + option_pattern + '.*?正确)', reference_answer, re.IGNORECASE | re.DOTALL)
            if context_match:
                return option
    
    # 如果以上方法都失败，尝试原始的简单匹配（作为最后的备选）
    for idx, option in enumerate(options):
        option_text = normalize_text(_strip_option_prefix(option))
        if option_text and option_text in normalized_answer:
            return option

    # 按分隔符拆分参考答案后查找
    segments = split_answers(reference_answer)
    for segment in segments:
        segment_norm = normalize_text(segment)
        if not segment_norm:
            continue

        # 在片段中查找选项字母
        letter_match = re.search(r'([ABCD甲乙丙丁])', segment, re.IGNORECASE)
        if letter_match:
            letter = letter_match.group(1).upper()
            if letter in OPTION_LETTERS:
                idx = ord(letter) - 65
                if 0 <= idx < len(options):
                    return options[idx]
            if letter in CHINESE_LETTER_MAP:
                idx = CHINESE_LETTER_MAP[letter]
                if 0 <= idx < len(options):
                    return options[idx]

        # 在片段中查找选项文本
        for option in options:
            option_text = normalize_text(_strip_option_prefix(option))
            if option_text and option_text in segment_norm:
                return option

    # 使用相似度匹配
    best_option = None
    best_score = 0.0
    for option in options:
        option_text = normalize_text(_strip_option_prefix(option))
        for segment in segments or [reference_answer]:
            score = similarity(normalized_answer, normalize_text(segment)) if segment else similarity(normalized_answer, option_text)
            if score > best_score:
                best_score = score
                best_option = option

    if best_score >= 0.25:
        return best_option
    
    return None


def _parse_boolean_reference(reference_answer: str) -> Optional[str]:
    """从参考答案中提取判断题的正确答案"""
    if not reference_answer:
        return None
    
    lower = normalize_text(reference_answer)
    
    # 先查找明确的答案标记（使用正向预查，避免匹配"正确答案"本身）
    # 匹配"答案：正确"或"答案：错误"这样的格式
    match = re.search(r'(?:答案|正确答案)[：:]\s*(true|false|正确|错误|对|错|是|不)', lower)
    if match:
        answer = match.group(1).lower()
        if answer in ['true', '正确', '对', '是']:
            return 'true'
        elif answer in ['false', '错误', '错', '不']:
            return 'false'
    
    # 匹配单独出现的答案（排除在"答案"词中出现的情况）
    # 查找以正确/错误开头且后面不是"答案"的情况
    if re.search(r'(?:^|\s)(true|正确|对|是)(?!答案)', lower):
        return 'true'
    if re.search(r'(?:^|\s)(false|错误|错)(?!答案)', lower):
        return 'false'
    
    # 统计关键词出现次数（排除"正确答案"这个词中的关键词）
    text_without_markers = re.sub(r'正确答案|答案', '', lower)
    true_count = sum(1 for kw in TRUE_KEYWORDS if kw in text_without_markers)
    false_count = sum(1 for kw in FALSE_KEYWORDS if kw in text_without_markers)
    
    if true_count > false_count:
        return 'true'
    elif false_count > true_count:
        return 'false'
    
    return None


def _parse_user_boolean(user_answer: str) -> Optional[str]:
    """解析用户提交的判断题答案"""
    if not user_answer:
        return None
    
    lower = normalize_text(user_answer)
    
    if lower in ['true', 'yes', '正确', '对', '是']:
        return 'true'
    if lower in ['false', 'no', '错误', '错', '不']:
        return 'false'
    if lower.startswith('t') and '不' not in lower:
        return 'true'
    if lower.startswith('f') or lower.startswith('错') or lower.startswith('不'):
        return 'false'
    
    return None


def _extract_fill_reference(reference_answer: str, blank_count: int) -> List[str]:
    """从参考答案中提取填空题的答案"""
    if not reference_answer:
        return []
    
    answers = []
    candidates = []
    
    # 需要排除的标签词（注意：'正确'和'错误'不在此列表中，因为它们可能是填空题的有效答案）
    exclude_words = {'答案', '正确答案', '填空', '空', '应填', '参考答案', '选项', '是', '填空答案'}
    
    # 定义更通用的分隔符模式，用于拆分多个答案
    answer_separators = re.compile(r'[；;，,、\n\r和与及]')

    # 优先从粗体文本中提取（标签词除外）
    bolds = re.findall(r'\*\*([^*]+)\*\*', reference_answer)
    for item in bolds:
        item_stripped = item.strip()
        if item_stripped:
            normalized_item = normalize_text(item_stripped)
            # 如果粗体内容整体是标签词，跳过
            if normalized_item in exclude_words:
                continue
            # 检查是否包含标签词作为前缀（如"填空答案：xxx"）
            contains_marker = False
            for marker in ['答案', '正确答案', '填空', '应填', '参考答案']:
                if item_stripped.startswith(marker):
                    contains_marker = True
                    break
            if contains_marker:
                # 如果包含标签词，尝试提取标签词后面的内容
                remaining = item_stripped
                for marker in ['答案：', '答案:', '正确答案：', '正确答案:', '填空答案：', '填空答案:', '填空：', '填空:', '应填：', '应填:', '参考答案：', '参考答案:']:
                    if marker in remaining:
                        remaining = remaining.split(marker, 1)[-1].strip()
                        break
                if remaining and remaining != item_stripped:
                    parts = [p.strip() for p in answer_separators.split(remaining) if p.strip()]
                    if parts:
                        candidates.extend(parts)
            else:
                parts = [p.strip() for p in answer_separators.split(item_stripped) if p.strip()]
                if parts:
                    candidates.extend(parts)
    
    # 从答案标记后提取（支持多个答案）
    if not candidates:
        # 使用更宽泛的模式匹配答案标记后的内容（允许标记和冒号之间有其他内容）
        answer_pattern = re.compile(r'(?:答案|正确答案|填空答案|填空|应填|参考答案|答案是|答案为)[^\n。；]*?[：:]\s*(.+)', re.IGNORECASE)
        match = answer_pattern.search(reference_answer)
        if match:
            answer_content = match.group(1)
            # 按分隔符拆分
            parts = [p.strip() for p in answer_separators.split(answer_content) if p.strip()]
            if parts:
                candidates.extend(parts)
    
    # 从列表项中提取
    if not candidates:
        list_matches = re.findall(r'(?:^|\n)\s*\d+[.、]\s*([^\n]+)', reference_answer)
        candidates.extend([item.strip() for item in list_matches if item.strip()])
    
    # 从项目符号中提取
    if not candidates:
        bullet_matches = re.findall(r'(?:^|\n)\s*[-•●○]\s*([^\n]+)', reference_answer)
        candidates.extend([item.strip() for item in bullet_matches if item.strip()])
    
    # 从括号中提取（排除标签词）
    if not candidates:
        parenthesized = re.findall(r'[(（]([^()（）]+)[)）]', reference_answer)
        for item in parenthesized:
            item_stripped = item.strip()
            if item_stripped:
                normalized_item = normalize_text(item_stripped)
                if normalized_item not in exclude_words:
                    candidates.append(item_stripped)
    
    # 最后尝试直接拆分整个文本
    if not candidates:
        candidates.extend([p.strip() for p in answer_separators.split(reference_answer) if p.strip()])
    
    # 标准化、过滤并去重
    answers = []
    for item in candidates:
        normalized = normalize_text(item)
        if normalized and normalized not in exclude_words and len(normalized) >= 1:
            answers.append(normalized)
    
    answers = list(dict.fromkeys(answers))  # 保持顺序去重
    
    # 根据期望的填空数量返回答案
    if len(answers) >= blank_count:
        return answers[:blank_count]
    if blank_count == 1 and answers:
        return answers
    if not answers:
        return [normalize_text(reference_answer)] if reference_answer.strip() and normalize_text(reference_answer) not in exclude_words else []
    
    return answers


def _match_answer(user: str, correct: str) -> bool:
    """匹配用户答案与正确答案"""
    user_norm = normalize_text(user)
    correct_norm = normalize_text(correct)
    
    if not user_norm or not correct_norm:
        return False
    
    # 完全匹配
    if user_norm == correct_norm:
        return True
    
    # 包含关系
    if user_norm in correct_norm or correct_norm in user_norm:
        return True
    
    # 相似度匹配
    score = similarity(user_norm, correct_norm)
    return score >= 0.65


def extract_fill_positions(question: str) -> Dict[str, Any]:
    """提取填空题的填空位置信息"""
    positions = []
    
    # 查找下划线模式
    underline_pattern = r'_{2,}'
    matches = list(re.finditer(underline_pattern, question))
    
    for idx, match in enumerate(matches):
        positions.append({
            'index': idx,
            'start': match.start(),
            'end': match.end(),
            'length': match.end() - match.start()
        })
    
    return {
        'count': len(positions),
        'positions': positions
    }


def escape_markdown(text: str) -> str:
    """转义Markdown特殊字符，防止渲染异常"""
    if not text:
        return text
    
    # 需要转义的Markdown特殊字符
    special_chars = {
        '\\': '\\\\',
        '*': '\\*',
        '_': '\\_',
        '`': '\\`',
        '[': '\\[',
        ']': '\\]',
        '(': '\\(',
        ')': '\\)',
        '{': '\\{',
        '}': '\\}',
        '#': '\\#',
        '+': '\\+',
        '-': '\\-',
        '.': '\\.',
        '!': '\\!'
    }
    
    for char, escaped in special_chars.items():
        text = text.replace(char, escaped)
    
    return text


def process_markdown_for_frontend(text: str) -> Dict[str, str]:
    """处理Markdown内容，为前端提供安全的渲染数据"""
    if not text:
        return {
            'original': '',
            'escaped': '',
            'plain_text': ''
        }
    
    # 移除或转义潜在危险的HTML标签
    sanitized = re.sub(r'<script[^>]*>.*?</script>', '', text, flags=re.DOTALL)
    sanitized = re.sub(r'<[^>]*>', '', sanitized)
    
    return {
        'original': text,
        'escaped': escape_markdown(text),
        'plain_text': re.sub(r'[#*_`>\-=]', ' ', sanitized).strip()
    }


def evaluate_choice_answer(user_answer: str, reference_answer: str, options: List[str]) -> Dict[str, Any]:
    """评估选择题答案"""
    parsed = _parse_user_choice(user_answer, options)
    correct_option = _extract_choice_reference(reference_answer, options)

    is_correct = False
    if parsed['option'] and correct_option:
        is_correct = normalize_text(parsed['option']) == normalize_text(correct_option)
    elif parsed['letter'] and correct_option:
        is_correct = parsed['letter'] == chr(65 + options.index(correct_option)) if correct_option in options else False

    if not correct_option:
        return {
            'correct_answer': None,
            'is_correct': None,
            'evaluation': '未能从参考答案中提取正确选项，请检查参考答案是否包含选项文本或字母。',
            'score': None,
            'details': None
        }

    details = [{
        'option': opt,
        'is_selected': normalize_text(opt) == normalize_text(parsed['option']) if parsed['option'] else False,
        'is_correct': normalize_text(opt) == normalize_text(correct_option),
        'option_letter': chr(65 + idx)
    } for idx, opt in enumerate(options)]

    score = 100 if is_correct else 0

    return {
        'correct_answer': correct_option,
        'is_correct': is_correct,
        'evaluation': f"回答{'正确' if is_correct else '错误'}。参考答案：{correct_option}.",
        'score': score,
        'details': details,
        'user_answer': parsed['option'] or user_answer
    }


def evaluate_fill_answer(user_answer: str, reference_answer: str, blank_count: int = 1) -> Dict[str, Any]:
    """评估填空题答案"""
    user_values = []
    
    if user_answer:
        try:
            parsed = json.loads(user_answer)
            if isinstance(parsed, list):
                user_values = [str(item).strip() for item in parsed if str(item).strip()]
            else:
                user_values = split_answers(str(parsed))
        except json.JSONDecodeError:
            user_values = split_answers(user_answer)

    user_values = [v for v in user_values if v]
    if not user_values and user_answer:
        user_values = [user_answer.strip()]

    reference_values = _extract_fill_reference(reference_answer or '', blank_count)
    if not reference_values and reference_answer:
        reference_values = split_answers(reference_answer)

    if not reference_values:
        return {
            'correct_answer': json.dumps([]),
            'is_correct': None,
            'evaluation': '未能从参考答案中提取填空答案，请参考提供答案后自行判断。',
            'score': None,
            'details': None
        }

    if not user_values:
        return {
            'correct_answer': json.dumps(reference_values),
            'is_correct': False,
            'evaluation': '未提交填空答案。',
            'score': 0,
            'details': None
        }

    # 评估每个填空
    details = []
    correct_count = 0
    
    for idx, user_item in enumerate(user_values):
        correct_item = reference_values[idx] if idx < len(reference_values) else reference_values[-1]
        is_correct = _match_answer(user_item, correct_item)
        
        if is_correct:
            correct_count += 1
        
        details.append({
            'blank_index': idx,
            'user_answer': user_item,
            'correct_answer': correct_item,
            'is_correct': is_correct
        })

    # 补充未作答的填空
    for idx in range(len(user_values), len(reference_values)):
        details.append({
            'blank_index': idx,
            'user_answer': '',
            'correct_answer': reference_values[idx],
            'is_correct': False
        })

    is_fully_correct = correct_count == len(reference_values)
    score = int((correct_count / len(reference_values)) * 100)

    evaluation = (
        f"回答正确！已正确填写 {correct_count}/{len(reference_values)} 项。" if is_fully_correct else
        f"回答不完全正确。已正确填写 {correct_count}/{len(reference_values)} 项。正确答案：{', '.join(reference_values)}"
    )

    return {
        'correct_answer': json.dumps(reference_values),
        'is_correct': is_fully_correct,
        'evaluation': evaluation,
        'score': score,
        'details': details,
        'blank_count': len(reference_values)
    }


def evaluate_judge_answer(user_answer: str, reference_answer: str) -> Dict[str, Any]:
    """评估判断题答案"""
    correct = _parse_boolean_reference(reference_answer or '')
    user_value = _parse_user_boolean(user_answer)

    if not correct:
        return {
            'correct_answer': None,
            'is_correct': None,
            'evaluation': '未能从参考答案中提取判断题正确结果，请参考答案后自行判断。',
            'score': None,
            'details': None
        }
    
    if not user_value:
        return {
            'correct_answer': correct,
            'is_correct': None,
            'evaluation': '未能识别用户提交的判断结果，请选择“正确”或“错误”。',
            'score': None,
            'details': None
        }

    is_correct = user_value == correct
    correct_text = '正确' if correct == 'true' else '错误'
    score = 100 if is_correct else 0

    evaluation = (
        f"回答正确！参考答案为：{correct_text}." if is_correct else
        f"回答错误。正确答案是：{correct_text}."
    )

    return {
        'correct_answer': correct,
        'is_correct': is_correct,
        'evaluation': evaluation,
        'score': score,
        'details': [{
            'user_answer': user_value,
            'correct_answer': correct,
            'is_correct': is_correct
        }],
        'correct_text': correct_text
    }


def evaluate_answer(question_type: str, user_answer: str, reference_answer: str, 
                    options: Optional[List[str]] = None, question: Optional[str] = None) -> Dict[str, Any]:
    """统一的答案评估入口"""
    result = {}
    
    if question_type == 'choice' and options:
        result = evaluate_choice_answer(user_answer, reference_answer or '', options)
    elif question_type == 'fill':
        blank_count = 1
        if question:
            fill_info = extract_fill_positions(question)
            blank_count = fill_info['count'] or 1
        result = evaluate_fill_answer(user_answer, reference_answer or '', blank_count)
    elif question_type == 'judge':
        result = evaluate_judge_answer(user_answer, reference_answer or '')
    else:
        result = {
            'correct_answer': None,
            'is_correct': None,
            'evaluation': '该题型暂不支持自动判分，请参考参考答案自行判断。',
            'score': None,
            'details': None
        }
    
    # 添加Markdown处理后的参考答案
    if reference_answer:
        result['processed_reference'] = process_markdown_for_frontend(reference_answer)
    
    return result