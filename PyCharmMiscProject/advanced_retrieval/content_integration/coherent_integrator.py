from typing import List, Dict, Optional, Any
import re
from collections import defaultdict
import numpy as np

try:
    import jieba
    import jieba.posseg as pseg
    JIEBA_AVAILABLE = True
except ImportError:
    JIEBA_AVAILABLE = False
    print("提示: 安装 jieba 可启用中文分词功能: pip install jieba")


class ContentIntegrator:
    """内容整合器 - 改进版
    
    功能：
    1. 提高整合内容的逻辑连贯性
    2. 确保句子间的语序通顺
    3. 智能的内容整合算法
    4. 上下文感知的内容排序
    """
    
    def __init__(self):
        """初始化内容整合器"""
        self.transition_words = {
            'conjunction': ['并且', '而且', '同时', '此外', '另外', '再者', '而且', '同时', '此外', '另外', '再者'],
            'contrast': ['然而', '但是', '不过', '相反', '反之', '然而', '但是', '不过', '相反', '反之'],
            'causal': ['因此', '所以', '因而', '从而', '于是', '因此', '所以', '因而', '从而', '于是'],
            'sequential': ['首先', '其次', '然后', '最后', '接着', '随后', '首先', '其次', '然后', '最后', '接着', '随后'],
            'explanatory': ['例如', '比如', '举例来说', '具体来说', '例如', '比如', '举例来说', '具体来说']
        }
        
        self.sentence_patterns = {
            'definition': r'^(是|指|定义为|是一种|称为|意思是)',
            'example': r'^(例如|比如|举例|如：|例如：)',
            'explanation': r'^(因为|由于|原因在于|原理是)',
            'conclusion': r'^(总之|综上|因此|所以|总的来说)'
        }
    
    def integrate_content(self, 
                      question: str,
                      results: List[Dict[str, Any]],
                      max_length: int = 2000) -> str:
        """智能整合内容
        
        Args:
            question: 原始问题
            results: 检索结果列表
            max_length: 最大回答长度
            
        Returns:
            整合后的内容
        """
        if not results:
            return "抱歉，没有找到相关内容。"
        
        question_lower = question.lower()
        
        # 1. 相关性过滤
        filtered_blocks = self._filter_by_relevance(question, results)
        
        # 2. 按章节和页码排序
        filtered_blocks.sort(key=lambda x: (-x['score'], x['chapter'], x['page']))
        
        # 3. 内容分组和层次结构
        grouped_blocks = self._group_content_by_hierarchy(filtered_blocks)
        
        # 4. 构建整合内容
        integrated_content = self._build_coherent_content(question, grouped_blocks, max_length)
        
        return integrated_content
    
    def _filter_by_relevance(self, question: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """按相关性过滤内容
        
        Args:
            question: 原始问题
            results: 检索结果列表
            
        Returns:
            过滤后的内容块列表
        """
        question_lower = question.lower()
        
        # 提取问题关键词
        question_keywords = self._extract_question_keywords(question)
        
        filtered_blocks = []
        for result in results:
            content = result.get('content', '').lower()
            metadata = result.get('metadata', {})
            score = result.get('score', 0.0)
            
            # 计算内容相关性
            relevance_score = score
            
            # 基于关键词匹配增强相关性
            if question_keywords:
                keyword_matches = sum(1 for keyword in question_keywords if keyword in content)
                relevance_score += keyword_matches * 0.1
            
            # 基于元数据增强相关性
            if 'keywords' in metadata:
                meta_keywords = metadata['keywords']
                meta_matches = sum(1 for keyword in question_keywords if keyword in meta_keywords)
                relevance_score += meta_matches * 0.15
            
            # 过滤低相关性内容
            if relevance_score >= 0.3:  # 相关性阈值
                content_block = {
                    'content': result.get('content', ''),
                    'metadata': metadata,
                    'score': relevance_score,
                    'chapter': metadata.get('chapter', '未知'),
                    'page': metadata.get('page', '未知')
                }
                filtered_blocks.append(content_block)
        
        return filtered_blocks
    
    def _extract_question_keywords(self, question: str) -> List[str]:
        """提取问题关键词
        
        Args:
            question: 原始问题
            
        Returns:
            关键词列表
        """
        # 数据库领域关键词库
        db_keywords = [
            '数据库', 'database', 'DBMS', 'SQL', '关系', 'relation',
            '表', 'table', '索引', 'index', '查询', 'query',
            '事务', 'transaction', 'ACID', '范式', 'normal form',
            '主键', 'primary key', '外键', 'foreign key',
            '视图', 'view', '触发器', 'trigger', '存储过程', 'stored procedure',
            '并发', 'concurrency', '锁', 'lock', '死锁', 'deadlock',
            '恢复', 'recovery', '备份', 'backup', '日志', 'log',
            '规范化', 'normalization', '函数依赖', 'functional dependency',
            'B树', 'B-tree', '哈希', 'hash', '聚簇', 'cluster',
            '完整性', 'integrity', '约束', 'constraint',
            '实体', 'entity', '属性', 'attribute', '联系', 'relationship',
            'E-R', 'ER', '模式', 'schema', '实例', 'instance',
            'SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER',
            'JOIN', 'INNER', 'OUTER', 'LEFT', 'RIGHT', 'GROUP BY', 'ORDER BY',
            'WHERE', 'HAVING', 'DISTINCT', 'UNION', 'INTERSECT', 'EXCEPT'
        ]
        
        question_lower = question.lower()
        found_keywords = []
        
        for keyword in db_keywords:
            if keyword.lower() in question_lower:
                found_keywords.append(keyword.lower())
        
        # 添加通用疑问词
        question_words = ['什么', '为什么', '如何', '怎样', '区别', '比较', '定义']
        for word in question_words:
            if word in question:
                found_keywords.append(word)
        
        return list(set(found_keywords))
    
    def _group_content_by_hierarchy(self, content_blocks: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """按层次结构分组内容
        
        Args:
            content_blocks: 内容块列表
            
        Returns:
            分层分组的内容
        """
        # 按章节分组
        chapter_groups = {}
        for block in content_blocks:
            chapter = block['chapter']
            if chapter not in chapter_groups:
                chapter_groups[chapter] = []
            chapter_groups[chapter].append(block)
        
        # 对每个章节内的内容按页码排序
        for chapter, blocks in chapter_groups.items():
            chapter_groups[chapter].sort(key=lambda x: (x['page'], x['score']))
        
        return chapter_groups
    
    def _build_coherent_content(self,
                               question: str,
                               grouped_blocks: Dict[str, List[Dict[str, Any]]],
                               max_length: int) -> str:
        """构建连贯的内容
        
        Args:
            question: 原始问题
            grouped_blocks: 按层次结构分组的内容块
            max_length: 最大长度
            
        Returns:
            整合后的内容
        """
        question_lower = question.lower()
        
        # 检测问题类型
        is_definition_query = any(kw in question_lower for kw in ['什么是', '是什么', '定义', 'what is', 'define'])
        is_comparison_query = any(kw in question_lower for kw in ['区别', '不同', '比较', '对比', 'difference', 'compare'])
        is_explanation_query = any(kw in question_lower for kw in ['为什么', '如何', '怎样', 'why', 'how', 'explain'])
        
        # 扁平化内容块列表（用于传统方法）
        flat_blocks = []
        for chapter, blocks in grouped_blocks.items():
            flat_blocks.extend(blocks)
        
        # 根据问题类型选择构建方法
        if is_comparison_query:
            return self._build_comparison_content(question, flat_blocks, max_length)
        elif is_definition_query:
            return self._build_definition_content(question, flat_blocks, max_length)
        elif is_explanation_query:
            return self._build_explanation_content(question, flat_blocks, max_length)
        else:
            return self._build_hierarchical_content(question, grouped_blocks, max_length)
    
    def _build_hierarchical_content(self,
                                   question: str,
                                   grouped_blocks: Dict[str, List[Dict[str, Any]]],
                                   max_length: int) -> str:
        """构建层次化内容
        
        Args:
            question: 原始问题
            grouped_blocks: 按章节分组的内容块
            max_length: 最大长度
            
        Returns:
            层次化整合后的内容
        """
        integrated_parts = []
        current_length = 0
        
        # 按章节顺序处理
        sorted_chapters = sorted(grouped_blocks.keys())
        
        for i, chapter in enumerate(sorted_chapters):
            if current_length >= max_length:
                break
            
            blocks = grouped_blocks[chapter]
            if not blocks:
                continue
            
            # 添加章节标题
            chapter_title = f"\n## 第{chapter}章" if isinstance(chapter, int) else f"\n## {chapter}"
            if current_length + len(chapter_title) <= max_length:
                integrated_parts.append(chapter_title)
                current_length += len(chapter_title)
            
            # 处理该章节的内容块
            for j, block in enumerate(blocks):
                if current_length >= max_length:
                    break
                
                content = self._clean_content(block['content'])
                page_info = block.get('page', '未知')
                
                # 添加页码信息
                if page_info != '未知' and isinstance(page_info, int):
                    page_marker = f"\n### 第{page_info}页"
                    if current_length + len(page_marker) <= max_length:
                        integrated_parts.append(page_marker)
                        current_length += len(page_marker)
                
                # 添加内容
                if current_length + len(content) > max_length:
                    content = content[:max_length - current_length - 10] + "..."
                
                integrated_parts.append(content)
                current_length += len(content)
                
                # 添加过渡
                if j < len(blocks) - 1 and current_length < max_length:
                    transition = self.transition_words['conjunction'][0]
                    transition_text = f"\n{transition}，"
                    if current_length + len(transition_text) <= max_length:
                        integrated_parts.append(transition_text)
                        current_length += len(transition_text)
            
            # 章节间过渡
            if i < len(sorted_chapters) - 1 and current_length < max_length:
                chapter_transition = self.transition_words['sequential'][0]
                transition_text = f"\n\n{chapter_transition}，"
                if current_length + len(transition_text) <= max_length:
                    integrated_parts.append(transition_text)
                    current_length += len(transition_text)
        
        # 确保连贯性
        return self._ensure_coherence(''.join(integrated_parts))
    
    def _build_definition_content(self,
                               question: str,
                               content_blocks: List[Dict[str, Any]],
                               max_length: int) -> str:
        """构建定义类问题的回答"""
        integrated_parts = []
        current_length = 0
        
        main_definition = None
        for block in content_blocks:
            content = block['content']
            if self._is_definition_sentence(content):
                main_definition = block
                break
        
        if main_definition:
            definition_content = self._clean_content(main_definition['content'])
            integrated_parts.append(definition_content)
            current_length += len(definition_content)
        
        for block in content_blocks:
            if current_length >= max_length:
                break
            
            if block == main_definition:
                continue
            
            content = self._clean_content(block['content'])
            
            if current_length + len(content) > max_length:
                content = content[:max_length - current_length - 10] + "..."
            
            if self._is_example_sentence(content):
                if integrated_parts and not integrated_parts[-1].strip().endswith('。'):
                    integrated_parts[-1] = integrated_parts[-1].rstrip() + '。'
                integrated_parts.append(f"例如：{content}")
            elif self._is_explanation_sentence(content):
                if integrated_parts and not integrated_parts[-1].strip().endswith('。'):
                    integrated_parts[-1] = integrated_parts[-1].rstrip() + '。'
                integrated_parts.append(f"具体来说，{content}")
            else:
                if integrated_parts and not integrated_parts[-1].strip().endswith('。'):
                    integrated_parts[-1] = integrated_parts[-1].rstrip() + '。'
                integrated_parts.append(content)
            
            current_length += len(content)
        
        return self._ensure_coherence(''.join(integrated_parts))
    
    def _build_comparison_content(self,
                                question: str,
                                content_blocks: List[Dict[str, Any]],
                                max_length: int) -> str:
        """构建对比类问题的回答"""
        integrated_parts = []
        current_length = 0
        
        concept_groups = self._group_by_concept(question, content_blocks)
        
        for i, (concept, blocks) in enumerate(concept_groups.items()):
            if current_length >= max_length:
                break
            
            if i > 0:
                integrated_parts.append("\n\n")
            
            integrated_parts.append(f"**{concept}**：")
            
            for block in blocks[:2]:
                if current_length >= max_length:
                    break
                
                content = self._clean_content(block['content'])
                
                if current_length + len(content) > max_length:
                    content = content[:max_length - current_length - 10] + "..."
                
                integrated_parts.append(content)
                current_length += len(content)
            
            if i < len(concept_groups) - 1:
                integrated_parts.append("\n\n")
        
        return self._ensure_coherence(''.join(integrated_parts))
    
    def _build_explanation_content(self,
                                 question: str,
                                 content_blocks: List[Dict[str, Any]],
                                 max_length: int) -> str:
        """构建解释类问题的回答"""
        integrated_parts = []
        current_length = 0
        
        transition_words = self.transition_words['causal']
        
        for i, block in enumerate(content_blocks):
            if current_length >= max_length:
                break
            
            content = self._clean_content(block['content'])
            
            if current_length + len(content) > max_length:
                content = content[:max_length - current_length - 10] + "..."
            
            if i == 0:
                integrated_parts.append(content)
            else:
                transition = transition_words[i % len(transition_words)]
                integrated_parts.append(f"{transition}，{content}")
            
            current_length += len(content)
        
        return self._ensure_coherence(''.join(integrated_parts))
    
    def _build_general_content(self,
                              question: str,
                              content_blocks: List[Dict[str, Any]],
                              max_length: int) -> str:
        """构建通用类问题的回答"""
        integrated_parts = []
        current_length = 0
        
        for i, block in enumerate(content_blocks):
            if current_length >= max_length:
                break
            
            content = self._clean_content(block['content'])
            
            if current_length + len(content) > max_length:
                content = content[:max_length - current_length - 10] + "..."
            
            if i == 0:
                integrated_parts.append(content)
            else:
                if self._should_add_transition(integrated_parts[-1], content):
                    transition = self._select_transition_word(integrated_parts[-1], content)
                    integrated_parts.append(f"{transition}，{content}")
                else:
                    integrated_parts.append(content)
            
            current_length += len(content)
        
        return self._ensure_coherence(''.join(integrated_parts))
    
    def _ensure_coherence(self, text: str) -> str:
        """确保文本的连贯性"""
        sentences = re.split(r'([。！？；\n])', text)
        
        coherent_sentences = []
        for i in range(0, len(sentences), 2):
            if i + 1 < len(sentences):
                sentence = sentences[i] + sentences[i + 1]
            else:
                sentence = sentences[i]
            
            sentence = sentence.strip()
            if not sentence:
                continue
            
            sentence = self._fix_sentence_structure(sentence)
            coherent_sentences.append(sentence)
        
        coherent_text = ''.join(coherent_sentences)
        
        coherent_text = self._add_proper_transitions(coherent_text)
        
        return coherent_text
    
    def _fix_sentence_structure(self, sentence: str) -> str:
        """修复句子结构"""
        sentence = sentence.strip()
        
        if not sentence:
            return sentence
        
        if not sentence[0].isupper() and not sentence[0].isdigit():
            if JIEBA_AVAILABLE:
                words = list(pseg.cut(sentence))
                if words and words[0].flag.startswith('n'):
                    sentence = sentence[0].upper() + sentence[1:]
        
        if not sentence.endswith(('。', '！', '？', '；', '，', '、', '：', '；')):
            if sentence.endswith(('的', '是', '指', '为')):
                sentence += '。'
            elif len(sentence) > 10:
                sentence += '。'
        
        return sentence
    
    def _add_proper_transitions(self, text: str) -> str:
        """添加适当的过渡词"""
        sentences = re.split(r'([。！？])', text)
        
        improved_sentences = []
        for i in range(0, len(sentences), 2):
            if i + 1 < len(sentences):
                sentence = sentences[i] + sentences[i + 1]
            else:
                sentence = sentences[i]
            
            sentence = sentence.strip()
            if not sentence:
                continue
            
            if i > 0 and i // 2 < len(sentences) // 2:
                prev_sentence = improved_sentences[-1] if improved_sentences else ""
                transition = self._select_transition_word(prev_sentence, sentence)
                if transition and not sentence.startswith(transition):
                    sentence = f"{transition}，{sentence}"
            
            improved_sentences.append(sentence)
        
        return ''.join(improved_sentences)
    
    def _select_transition_word(self, prev_sentence: str, current_sentence: str) -> Optional[str]:
        """选择合适的过渡词"""
        if not prev_sentence or not current_sentence:
            return None
        
        prev_lower = prev_sentence.lower()
        current_lower = current_sentence.lower()
        
        if any(word in current_lower for word in ['但是', '然而', '不过']):
            return None
        
        if any(word in prev_lower for word in ['因此', '所以', '因而']):
            return None
        
        if any(word in current_lower for word in ['例如', '比如', '举例']):
            return self.transition_words['explanatory'][0]
        
        if any(word in prev_lower for word in ['首先', '其次']):
            idx = self.transition_words['sequential'].index('其次')
            return self.transition_words['sequential'][min(idx + 1, len(self.transition_words['sequential']) - 1)]
        
        if len(current_sentence) > 50 and len(prev_sentence) > 50:
            return self.transition_words['conjunction'][0]
        
        return None
    
    def _should_add_transition(self, prev_sentence: str, current_sentence: str) -> bool:
        """判断是否需要添加过渡词"""
        if not prev_sentence or not current_sentence:
            return False
        
        prev_lower = prev_sentence.lower()
        current_lower = current_sentence.lower()
        
        if any(word in current_lower for word in ['因此', '所以', '因而', '从而', '于是']):
            return False
        
        if any(word in prev_lower for word in ['首先', '其次', '然后', '最后']):
            return False
        
        if prev_sentence.endswith(('。', '！', '？')):
            return True
        
        return False
    
    def _is_definition_sentence(self, sentence: str) -> bool:
        """判断是否为定义句"""
        sentence_lower = sentence.lower()
        definition_patterns = ['是', '指', '定义为', '是一种', '称为', '意思是', 'means', 'refers to', 'defined as']
        return any(pattern in sentence_lower for pattern in definition_patterns)
    
    def _is_example_sentence(self, sentence: str) -> bool:
        """判断是否为例子句"""
        sentence_lower = sentence.lower()
        example_patterns = ['例如', '比如', '举例', '如：', '例如：', 'for example', 'e.g.', 'such as']
        return any(pattern in sentence_lower for pattern in example_patterns)
    
    def _is_explanation_sentence(self, sentence: str) -> bool:
        """判断是否为解释句"""
        sentence_lower = sentence.lower()
        explanation_patterns = ['因为', '由于', '原因在于', '原理是', 'because', 'due to', 'reason is']
        return any(pattern in sentence_lower for pattern in explanation_patterns)
    
    def _group_by_concept(self, 
                         question: str,
                         content_blocks: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """按概念分组内容块"""
        question_lower = question.lower()
        
        concept_keywords = {
            '规范化': ['规范化', '范式', 'normalization', 'normal form', '1nf', '2nf', '3nf', 'bcnf'],
            '主键': ['主键', 'primary key', 'primarykey', '唯一标识'],
            '外键': ['外键', 'foreign key', 'foreignkey', '参照'],
            '视图': ['视图', 'view', '虚拟表'],
            '索引': ['索引', 'index', '查询优化', 'b树', 'b-tree', '哈希', 'hash'],
            '事务': ['事务', 'transaction', 'acid', '原子性', '一致性', '隔离性', '持久性'],
            '隔离级别': ['隔离级别', 'isolation level', 'isolation'],
            '死锁': ['死锁', 'deadlock'],
            '锁': ['锁', 'lock', '并发控制'],
            '完整性': ['完整性', 'integrity', '约束', 'constraint'],
            '连接': ['连接', 'join', '内连接', '外连接', 'left join', 'right join']
        }
        
        detected_concepts = []
        for concept, keywords in concept_keywords.items():
            for keyword in keywords:
                if keyword in question_lower:
                    detected_concepts.append(concept)
                    break
        
        if not detected_concepts:
            return {'通用内容': content_blocks}
        
        concept_groups = {concept: [] for concept in detected_concepts}
        concept_groups['其他'] = []
        
        for block in content_blocks:
            content_lower = block['content'].lower()
            matched = False
            
            for concept in detected_concepts:
                keywords = concept_keywords[concept]
                if any(keyword in content_lower for keyword in keywords):
                    concept_groups[concept].append(block)
                    matched = True
                    break
            
            if not matched:
                concept_groups['其他'].append(block)
        
        return concept_groups
    
    def _clean_content(self, content: str) -> str:
        """清理内容"""
        content = content.strip()
        
        content = re.sub(r'\s+', ' ', content)
        
        header_footer_patterns = [
            r'北京交通大学',
            r'软件学院',
            r'王方石',
            r'教授',
            r'E-mail',
            r'@bjtu\.edu',
            r'第\s*\d+\s*页',
            r'Page\s*\d+',
            r'^\d+$',
            r'^\s*\d+\s*$',
            r'^\s*-\s*$',
            r'^\s*_\s*$',
            r'^\s*\.\s*$'
        ]
        
        lines = content.split('\n')
        cleaned_lines = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            is_header_footer = False
            for pattern in header_footer_patterns:
                if re.search(pattern, line, re.IGNORECASE):
                    is_header_footer = True
                    break
            
            if not is_header_footer:
                cleaned_lines.append(line)
        
        return ' '.join(cleaned_lines)
    
    def extract_key_points(self, content: str, max_points: int = 5) -> List[str]:
        """提取关键点"""
        if JIEBA_AVAILABLE:
            sentences = re.split(r'([。！？])', content)
            key_points = []
            
            for i in range(0, len(sentences), 2):
                if i + 1 < len(sentences):
                    sentence = sentences[i] + sentences[i + 1]
                else:
                    sentence = sentences[i]
                
                sentence = sentence.strip()
                if not sentence:
                    continue
                
                words = pseg.cut(sentence)
                important_words = [word for word, flag in words 
                               if flag.startswith(('n', 'v', 'a')) and len(word) > 1]
                
                if len(important_words) >= 2:
                    key_points.append(sentence)
                    if len(key_points) >= max_points:
                        break
            
            return key_points
        else:
            sentences = re.split(r'([。！？])', content)
            key_points = []
            
            for i in range(0, len(sentences), 2):
                if i + 1 < len(sentences):
                    sentence = sentences[i] + sentences[i + 1]
                else:
                    sentence = sentences[i]
                
                sentence = sentence.strip()
                if len(sentence) > 20:
                    key_points.append(sentence)
                    if len(key_points) >= max_points:
                        break
            
            return key_points