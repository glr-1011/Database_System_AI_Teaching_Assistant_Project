import re
from typing import List, Dict, Any


def clean_text(text: str) -> str:
    """清理文本
    
    Args:
        text: 原始文本
    
    Returns:
        清理后的文本
    """
    # 确保文本是UTF-8编码
    if isinstance(text, bytes):
        text = text.decode('utf-8', errors='ignore')
    
    # 移除多余的空白字符
    text = re.sub(r'\s+', ' ', text)
    # 移除首尾空白
    text = text.strip()
    return text


def split_text(text: str, max_length: int = 500) -> List[str]:
    """分割文本为指定长度的片段
    
    Args:
        text: 原始文本
        max_length: 最大片段长度
    
    Returns:
        文本片段列表
    """
    chunks = []
    current_chunk = ""
    
    sentences = re.split(r'[。！？.!?]', text)
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        
        if len(current_chunk) + len(sentence) + 1 <= max_length:
            current_chunk += sentence + "。"
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = sentence + "。"
    
    if current_chunk:
        chunks.append(current_chunk)
    
    return chunks


def extract_keywords(text: str, top_n: int = 10) -> List[str]:
    """提取关键词
    
    Args:
        text: 文本
        top_n: 提取的关键词数量
    
    Returns:
        关键词列表
    """
    # 简单的关键词提取实现
    # 实际项目中可以使用更复杂的算法，如TF-IDF或TextRank
    words = re.findall(r'\b\w+\b', text)
    word_count = {}
    for word in words:
        if len(word) > 1:
            word_count[word] = word_count.get(word, 0) + 1
    
    sorted_words = sorted(word_count.items(), key=lambda x: x[1], reverse=True)
    return [word for word, _ in sorted_words[:top_n]]


def format_response(answer: str, sources: List[Dict[str, Any]]) -> str:
    """格式化响应
    
    Args:
        answer: 回答文本
        sources: 来源列表
    
    Returns:
        格式化后的响应
    """
    formatted_answer = answer
    
    if sources:
        source_info = "\n\n---\n\n**参考来源：**\n"
        source_pages = {}
        
        for source in sources:
            metadata = source.get('metadata', {})
            source_name = metadata.get('source', '未知')
            chapter = metadata.get('chapter', '未知')
            page = metadata.get('page', '未知')
            
            key = (source_name, chapter)
            if key not in source_pages:
                source_pages[key] = {
                    'source_name': source_name,
                    'chapter': chapter,
                    'pages': []
                }
            if page != '未知' and page not in source_pages[key]['pages']:
                source_pages[key]['pages'].append(page)
        
        for key, info in source_pages.items():
            chapter = info['chapter']
            source_name = info['source_name']
            pages = info['pages']
            
            if pages:
                pages = sorted(pages)
                if len(pages) == 1:
                    page_str = f"第{pages[0]}页"
                elif len(pages) <= 5:
                    page_str = "第" + "、".join(str(p) for p in pages) + "页"
                else:
                    page_str = f"第{pages[0]}-{pages[-1]}页"
            else:
                page_str = ""
            
            if page_str:
                source_info += f"- {source_name}（第{chapter}章，{page_str}）\n"
            else:
                source_info += f"- {source_name}（第{chapter}章）\n"
        
        formatted_answer += source_info
    
    return formatted_answer
