from typing import List, Dict, Optional, Any
import os
import re
from pathlib import Path
import json
import glob


class DocumentProcessor:
    """文档处理类
    
    负责处理多模态教学资源：
    - 文本分块
    - 元数据提取
    - 文档解析
    - 内容增强
    """
    def __init__(self, chunk_size: int = 300, chunk_overlap: int = 30):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.technical_keywords = [
            'JOIN', 'TRANSACTION', 'INDEX', 'NORMALIZATION', '3NF', 'BCNF',
            'PRIMARY KEY', 'FOREIGN KEY', 'TRIGGER', 'STORED PROCEDURE',
            'ACID', 'MVCC', 'DEADLOCK', 'ROLLBACK', 'COMMIT',
            '主键', '外键', '触发器', '存储过程', '范式', '死锁',
            '事务隔离', '索引优化', '查询优化', 'ER图', '关系模型'
        ]
    
    def load_text_file(self, file_path: str) -> str:
        """加载文本文件
        
        Args:
            file_path: 文件路径
        
        Returns:
            文件内容
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def split_text_into_chunks(self, text: str, 
                              metadata: Optional[Dict] = None,
                              use_dynamic_chunking: bool = True,
                              page_number: Optional[int] = None) -> List[Dict]:
        """将文本分割成块
        
        Args:
            text: 输入文本
            metadata: 文档元数据
            use_dynamic_chunking: 是否使用动态分块（根据内容语义调整块大小）
            page_number: 页码信息
        
        Returns:
            文本块列表，包含内容和元数据
        """
        if metadata is None:
            metadata = {}
        
        # 保存页码信息到元数据中
        if page_number is not None:
            metadata['page'] = page_number
            metadata['page_number'] = page_number
        
        if use_dynamic_chunking:
            chunks = self._dynamic_chunking(text, metadata)
        else:
            chunks = self._fixed_chunking(text, metadata)
        
        # 添加chunk_index字段和关键词
        for i, chunk in enumerate(chunks):
            chunk['metadata']['chunk_index'] = i
            chunk['metadata']['total_chunks'] = len(chunks)
            # 确保页码信息被保留
            if page_number is not None:
                chunk['metadata']['page'] = page_number
                chunk['metadata']['page_number'] = page_number
            # 提取关键词
            keywords = self.extract_keywords(chunk['content'])
            chunk['metadata']['keywords'] = keywords
            # 生成文本概括
            summary = self._generate_summary(chunk['content'])
            chunk['metadata']['summary'] = summary
        
        return chunks
    
    def _fixed_chunking(self, text: str, metadata: Dict) -> List[Dict]:
        """固定大小分块"""
        sentences = self._split_into_sentences(text)
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            if current_length + sentence_length > self.chunk_size and current_chunk:
                chunks.append({
                    'content': ''.join(current_chunk).strip(),
                    'metadata': metadata.copy()
                })
                
                overlap_sentences = self._get_overlap_sentences(current_chunk)
                current_chunk = overlap_sentences
                current_length = sum(len(s) for s in overlap_sentences)
            
            current_chunk.append(sentence)
            current_length += sentence_length
        
        if current_chunk:
            chunks.append({
                'content': ''.join(current_chunk).strip(),
                'metadata': metadata.copy()
            })
        
        return chunks
    
    def _dynamic_chunking(self, text: str, metadata: Dict) -> List[Dict]:
        """动态分块：根据内容语义调整块大小
        
        改进点：
        1. 检测段落边界（空行、缩进变化等）
        2. 检测主题变化（关键词出现频率变化）
        3. 在合适的位置切分（如章节标题、列表项等）
        4. 块大小在200-500之间动态调整
        """
        sentences = self._split_into_sentences(text)
        chunks = []
        current_chunk = []
        current_length = 0
        chunk_min_size = 100
        chunk_max_size = 250
        
        for i, sentence in enumerate(sentences):
            sentence_length = len(sentence)
            sentence_stripped = sentence.strip()
            
            # 检测是否是章节标题或重要标记
            is_section_header = self._is_section_header(sentence_stripped)
            is_list_item = self._is_list_item(sentence_stripped)
            is_code_or_example = self._is_code_or_example(sentence_stripped)
            
            # 检测主题变化（当前句子是否引入了新的技术关键词）
            has_new_keywords = self._has_new_technical_keywords(sentence_stripped, current_chunk)
            
            # 动态调整块大小
            if is_code_or_example:
                # 代码或示例：允许更大的块
                current_max_size = chunk_max_size * 1.5
            elif is_section_header:
                # 章节标题：较小的块
                current_max_size = chunk_min_size
            else:
                # 普通文本：中等块
                current_max_size = (chunk_min_size + chunk_max_size) / 2
            
            # 决定是否切分
            should_split = False
            
            # 条件1：超过最大块大小
            if current_length + sentence_length > current_max_size and current_length >= chunk_min_size:
                should_split = True
            
            # 条件2：遇到章节标题且当前块已有足够内容
            if is_section_header and current_length >= chunk_min_size:
                should_split = True
            
            # 条件3：检测到主题变化且当前块已有足够内容
            if has_new_keywords and current_length >= chunk_min_size:
                should_split = True
            
            # 条件4：列表项之间的自然分隔
            if is_list_item and current_length >= chunk_min_size:
                # 检查是否是新的列表开始（前面有多个列表项）
                if self._is_new_list_start(sentence_stripped, current_chunk):
                    should_split = True
            
            if should_split and current_chunk:
                chunks.append({
                    'content': ''.join(current_chunk).strip(),
                    'metadata': metadata.copy()
                })
                
                # 计算重叠
                overlap_sentences = self._get_overlap_sentences_dynamic(current_chunk, sentence)
                current_chunk = overlap_sentences
                current_length = sum(len(s) for s in overlap_sentences)
            
            current_chunk.append(sentence)
            current_length += sentence_length
        
        if current_chunk:
            chunks.append({
                'content': ''.join(current_chunk).strip(),
                'metadata': metadata.copy()
            })
        
        return chunks
    
    def _is_section_header(self, sentence: str) -> bool:
        """检测是否是章节标题"""
        if not sentence:
            return False

    def get_sql_files_from_directory(self, directory: str) -> List[str]:
        """获取目录中的所有SQL文件
        
        Args:
            directory: 目录路径
        
        Returns:
            SQL文件路径列表
        """
        sql_files = glob.glob(os.path.join(directory, "**/*.sql"), recursive=True)
        return sorted(sql_files)
    
    def process_sql_file(self, sql_path: str, course_name: str = "数据库系统") -> Dict[str, Any]:
        """处理SQL文件，提取SQL语句和注释
        
        Args:
            sql_path: SQL文件路径
            course_name: 课程名称
        
        Returns:
            处理结果，包含chunks和metadata
        """
        try:
            with open(sql_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            return {
                'status': 'error',
                'filename': os.path.basename(sql_path),
                'file_path': sql_path,
                'error': str(e),
                'chunks': []
            }
        
        filename = os.path.basename(sql_path)
        chapter_match = re.search(r'第(\d+)章[_-](.+)', filename)
        chapter = chapter_match.group(1) if chapter_match else "未知"
        chapter_title = chapter_match.group(2).replace('.sql', '') if chapter_match else filename
        
        is_exercise = '课后练习' in filename or '练习' in filename
        content_type = 'exercise' if is_exercise else 'basic'
        
        chunks = []
        
        lines = content.split('\n')
        current_sql = []
        current_comment = []
        in_multiline_comment = False
        line_num = 0
        
        for line in lines:
            line_num += 1
            stripped = line.strip()
            
            if not stripped or stripped.startswith('--'):
                continue
            
            if '/*' in stripped:
                in_multiline_comment = True
                comment_part = stripped.split('/*')[1] if '*/' not in stripped else stripped.split('/*')[1].split('*/')[0]
                current_comment.append(comment_part)
                if '*/' in stripped:
                    in_multiline_comment = False
                continue
            
            if '*/' in stripped and in_multiline_comment:
                comment_part = stripped.split('*/')[0]
                current_comment.append(comment_part)
                in_multiline_comment = False
                continue
            
            if in_multiline_comment:
                current_comment.append(stripped)
                continue
            
            if 'SELECT' in stripped.upper() or 'INSERT' in stripped.upper() or \
               'UPDATE' in stripped.upper() or 'DELETE' in stripped.upper() or \
               'CREATE' in stripped.upper() or 'ALTER' in stripped.upper() or \
               'DROP' in stripped.upper() or 'SHOW' in stripped.upper() or \
               'USE' in stripped.upper() or 'DESCRIBE' in stripped.upper():
                
                if current_sql:
                    full_sql = ' '.join(current_sql)
                    comment_text = ' '.join(current_comment)
                    
                    chunk_content = f"【SQL语句】\n{full_sql}\n"
                    if comment_text:
                        chunk_content += f"\n【说明】\n{comment_text}"
                    
                    chapter_num_int = int(chapter) if chapter.isdigit() else 0
                    chunk = {
                        'content': chunk_content,
                        'metadata': {
                            'chapter': chapter_num_int,
                            'chapter_title': chapter_title,
                            'content_type': content_type,
                            'source_type': 'sql_example',
                            'course_name': course_name,
                            'line_number': line_num,
                            'sql_type': self._detect_sql_type(full_sql)
                        }
                    }
                    chunks.append(chunk)
                    
                    current_sql = []
                    current_comment = []
                
                current_sql.append(stripped)
            else:
                if current_sql:
                    current_sql.append(stripped)
                elif stripped and not stripped.startswith('#'):
                    current_comment.append(stripped)
        
        if current_sql:
            full_sql = ' '.join(current_sql)
            comment_text = ' '.join(current_comment)
            
            chunk_content = f"【SQL语句】\n{full_sql}\n"
            if comment_text:
                chunk_content += f"\n【说明】\n{comment_text}"
            
            chapter_num_int = int(chapter) if chapter.isdigit() else 0
            chunk = {
                'content': chunk_content,
                'metadata': {
                    'chapter': chapter_num_int,
                    'chapter_title': chapter_title,
                    'content_type': content_type,
                    'source_type': 'sql_example',
                    'course_name': course_name,
                    'line_number': line_num,
                    'sql_type': self._detect_sql_type(full_sql)
                }
            }
            chunks.append(chunk)
        
        chapter_num_int = int(chapter) if chapter.isdigit() else 0
        metadata = {
            'filename': filename,
            'file_path': sql_path,
            'chapter': chapter_num_int,
            'chapter_title': chapter_title,
            'content_type': content_type,
            'source_type': 'sql_example',
            'course_name': course_name,
            'total_chunks': len(chunks)
        }
        
        return {
            'status': 'success',
            'filename': filename,
            'file_path': sql_path,
            'chunks': chunks,
            'metadata': metadata
        }
    
    def _detect_sql_type(self, sql: str) -> str:
        """检测SQL语句类型"""
        sql_upper = sql.upper().strip()
        
        if sql_upper.startswith('SELECT'):
            return 'SELECT'
        elif sql_upper.startswith('INSERT'):
            return 'INSERT'
        elif sql_upper.startswith('UPDATE'):
            return 'UPDATE'
        elif sql_upper.startswith('DELETE'):
            return 'DELETE'
        elif sql_upper.startswith('CREATE TABLE'):
            return 'CREATE_TABLE'
        elif sql_upper.startswith('CREATE INDEX'):
            return 'CREATE_INDEX'
        elif sql_upper.startswith('ALTER'):
            return 'ALTER'
        elif sql_upper.startswith('DROP'):
            return 'DROP'
        elif sql_upper.startswith('SHOW'):
            return 'SHOW'
        elif sql_upper.startswith('DESCRIBE') or sql_upper.startswith('DESC'):
            return 'DESCRIBE'
        elif sql_upper.startswith('USE'):
            return 'USE'
        else:
            return 'OTHER'

        
        # 常见章节标题模式
        patterns = [
            r'^第[一二三四五六七八九十百千\d]+[章节篇]',
            r'^Chapter\s*\d+',
            r'^\d+\.\s*[^\s]',  # "1. 标题"
            r'^[一二三四五六七八九十]+、',  # "一、标题"
            r'^#+\s+',  # Markdown标题
            r'^[A-Z]+[A-Z\s]*:',  # "INTRODUCTION:", "SUMMARY:"
        ]
        
        for pattern in patterns:
            if re.match(pattern, sentence, re.IGNORECASE):
                return True
        
        return False
    
    def _is_list_item(self, sentence: str) -> bool:
        """检测是否是列表项"""
        if not sentence:
            return False
        
        patterns = [
            r'^\s*[-•·]\s+',  # "- item" 或 "• item"
            r'^\s*\d+[.)]\s+',  # "1. item" 或 "1) item"
            r'^\s*[a-z][.)]\s+',  # "a. item"
        ]
        
        for pattern in patterns:
            if re.match(pattern, sentence):
                return True
        
        return False
    
    def _is_code_or_example(self, sentence: str) -> bool:
        """检测是否是代码或示例"""
        if not sentence:
            return False
        
        # 检测SQL关键字
        sql_keywords = ['SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'ALTER', 'DROP', 
                       'FROM', 'WHERE', 'JOIN', 'GROUP BY', 'ORDER BY']
        
        for keyword in sql_keywords:
            if keyword in sentence.upper():
                return True
        
        # 检测代码标记
        if '```' in sentence or '```sql' in sentence or '```python' in sentence:
            return True
        
        return False
    
    def _has_new_technical_keywords(self, sentence: str, current_chunk: List[str]) -> bool:
        """检测当前句子是否引入了新的技术关键词"""
        if not sentence or not current_chunk:
            return False
        
        # 获取当前块中的关键词
        current_text = ''.join(current_chunk).lower()
        current_keywords = set()
        
        for keyword in self.technical_keywords:
            if keyword.lower() in current_text:
                current_keywords.add(keyword.lower())
        
        # 检查新句子中的关键词
        sentence_lower = sentence.lower()
        new_keywords = []
        
        for keyword in self.technical_keywords:
            if keyword.lower() in sentence_lower and keyword.lower() not in current_keywords:
                new_keywords.append(keyword.lower())
        
        # 如果有多个新关键词，可能是主题变化
        return len(new_keywords) >= 2
    
    def _is_new_list_start(self, sentence: str, current_chunk: List[str]) -> bool:
        """检测是否是新的列表开始"""
        if not current_chunk:
            return False
        
        # 检查最后几个句子是否是列表项
        list_count = 0
        for s in reversed(current_chunk[-5:]):
            if self._is_list_item(s.strip()):
                list_count += 1
            else:
                break
        
        # 如果前面有多个列表项，且当前也是列表项，可能是新列表
        return list_count >= 3
    
    def _get_overlap_sentences_dynamic(self, current_chunk: List[str], next_sentence: str) -> List[str]:
        """动态获取重叠句子（考虑语义边界）"""
        overlap_sentences = []
        overlap_length = 0
        target_overlap = min(self.chunk_overlap, 100)
        
        # 从后往前添加句子，直到达到目标重叠长度
        for sentence in reversed(current_chunk):
            sentence_stripped = sentence.strip()
            
            # 如果遇到章节标题，停止重叠（标题不应该在块中间）
            if self._is_section_header(sentence_stripped):
                break
            
            # 如果是列表项且已经有一些重叠，停止重叠
            if self._is_list_item(sentence_stripped) and overlap_length > 0:
                break
            
            if overlap_length + len(sentence) <= target_overlap:
                overlap_sentences.insert(0, sentence)
                overlap_length += len(sentence)
            else:
                break
        
        return overlap_sentences
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """将文本分割成句子"""
        sentence_endings = r'[。！？.!?]'
        sentences = re.split(f'({sentence_endings})', text)
        
        result = []
        for i in range(0, len(sentences) - 1, 2):
            if i + 1 < len(sentences):
                result.append(sentences[i] + sentences[i + 1])
            else:
                result.append(sentences[i])
        
        return [s.strip() for s in result if s.strip()]
    
    def _get_overlap_sentences(self, sentences: List[str]) -> List[str]:
        """获取重叠句子用于保持上下文"""
        overlap_length = 0
        overlap_sentences = []
        
        for sentence in reversed(sentences):
            if overlap_length + len(sentence) <= self.chunk_overlap:
                overlap_sentences.insert(0, sentence)
                overlap_length += len(sentence)
            else:
                break
        
        return overlap_sentences
    
    def enhance_technical_terms(self, chunks: List[Dict]) -> List[Dict]:
        """增强技术术语表达
        
        Args:
            chunks: 文本块列表
        
        Returns:
            增强后的文本块列表
        """
        enhanced_chunks = []
        for chunk in chunks:
            content = chunk['content']
            enhanced_content = content
            
            for keyword in self.technical_keywords:
                enhanced_content = enhanced_content.replace(
                    keyword, f'[TECH]{keyword}[/TECH]'
                )
                enhanced_content = enhanced_content.replace(
                    keyword.lower(), f'[TECH]{keyword.lower()}[/TECH]'
                )
            
            enhanced_chunks.append({
                'content': enhanced_content,
                'metadata': chunk['metadata']
            })
        
        return enhanced_chunks
    
    def extract_keywords(self, text: str, max_keywords: int = 5, context: Optional[str] = None) -> List[str]:
        """从文本中提取关键词（改进版）
        
        改进点：
        1. 结合上下文推断知识点
        2. 根据内容主题自动关联相关知识点
        3. 使用多层次关键词提取策略
        4. 支持中英文混合文本
        
        Args:
            text: 输入文本
            max_keywords: 最大关键词数量
            context: 上下文文本（用于辅助推断知识点）
        
        Returns:
            关键词列表（字符串数组，代表知识点）
        """
        import re
        from collections import Counter
        
        # 数据库领域知识点分类体系
        knowledge_points = {
            # 基础概念
            '基础概念': ['数据库', 'database', 'DBMS', '数据管理', '数据存储', '关系数据库', 'SQL', '结构化查询语言'],
            # 数据模型
            '数据模型': ['关系', 'relation', '表', 'table', '实体', 'entity', '属性', 'attribute', '联系', 'relationship', 'E-R', 'ER', '模式', 'schema', '实例', 'instance'],
            # SQL语言
            'SQL语言': ['SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER', 'JOIN', 'INNER', 'OUTER', 'LEFT', 'RIGHT', 'GROUP BY', 'ORDER BY', 'WHERE', 'HAVING', 'DISTINCT', 'UNION', 'INTERSECT', 'EXCEPT', 'FROM', 'AS', 'ON', 'AND', 'OR', 'NOT', 'IN', 'LIKE', 'BETWEEN', 'query', '查询'],
            # 事务管理
            '事务管理': ['事务', 'transaction', 'ACID', '原子性', 'atomicity', '一致性', 'consistency', '隔离性', 'isolation', '持久性', 'durability', '回滚', 'rollback', '提交', 'commit'],
            # 完整性约束
            '完整性约束': ['主键', 'primary key', '外键', 'foreign key', '约束', 'constraint', '完整性', 'integrity', '唯一键', 'unique', '检查约束', 'check'],
            # 索引
            '索引': ['索引', 'index', 'B树', 'B-tree', 'B+树', '哈希', 'hash', '聚簇', 'cluster', '查询优化', '性能优化'],
            # 视图
            '视图': ['视图', 'view', '虚拟表', '物化视图'],
            # 存储过程与触发器
            '存储过程与触发器': ['存储过程', 'stored procedure', '触发器', 'trigger', '函数', 'function', '游标', 'cursor'],
            # 并发控制
            '并发控制': ['并发', 'concurrency', '锁', 'lock', '死锁', 'deadlock', '隔离级别', 'locking', '并发控制'],
            # 恢复与备份
            '恢复与备份': ['恢复', 'recovery', '备份', 'backup', '日志', 'log', '事务日志', '故障恢复'],
            # 数据库设计
            '数据库设计': ['范式', 'normal form', '规范化', 'normalization', '1NF', '2NF', '3NF', 'BCNF', '函数依赖', 'functional dependency', '多值依赖', '数据冗余'],
            # 查询优化
            '查询优化': ['查询优化', 'query optimization', '执行计划', 'optimizer', '索引优化', '性能调优'],
            # 安全性
            '安全性': ['权限', 'privilege', '授权', 'grant', '撤销', 'revoke', '用户', 'user', '角色', 'role', '安全', 'security'],
            # 数据仓库
            '数据仓库': ['数据仓库', 'data warehouse', 'OLAP', '多维分析', '数据集市', 'data mart']
        }
        
        content_lower = text.lower()
        combined_text = text.lower()
        
        # 如果有上下文，合并上下文进行分析
        if context:
            combined_text = (text + " " + context).lower()
        
        # 步骤1: 提取明确匹配的关键词
        found_keywords = []
        keyword_scores = {}
        
        for category, keywords in knowledge_points.items():
            for keyword in keywords:
                keyword_lower = keyword.lower()
                # 精确匹配
                if keyword_lower in content_lower:
                    # 根据关键词长度和类别重要性计算分数
                    score = len(keyword) / 10.0
                    if category in ['SQL语言', '事务管理', '完整性约束']:
                        score *= 1.2  # 重要类别加分
                    keyword_scores[keyword] = score
        
        # 步骤2: 基于上下文推断知识点
        inferred_knowledge_points = set()
        
        # 根据内容特征推断知识点
        # 包含ACID、事务、回滚等 -> 事务管理
        transaction_indicators = ['acid', '事务', 'transaction', '回滚', 'rollback', '提交', 'commit', '原子性', '一致性', '隔离性', '持久性']
        if any(indicator in combined_text for indicator in transaction_indicators):
            inferred_knowledge_points.add('事务管理')
        
        # 包含SELECT、INSERT、UPDATE、DELETE等 -> SQL语言
        sql_indicators = ['select', 'insert', 'update', 'delete', 'join', 'from', 'where', 'group by', 'order by']
        if any(indicator in combined_text for indicator in sql_indicators):
            inferred_knowledge_points.add('SQL语言')
        
        # 包含主键、外键、约束等 -> 完整性约束
        constraint_indicators = ['主键', '外键', '约束', 'primary', 'foreign', 'unique', 'check']
        if any(indicator in combined_text for indicator in constraint_indicators):
            inferred_knowledge_points.add('完整性约束')
        
        # 包含索引、B树、优化等 -> 索引
        index_indicators = ['索引', 'index', 'b树', 'b-tree', 'hash', '聚簇', '查询优化']
        if any(indicator in combined_text for indicator in index_indicators):
            inferred_knowledge_points.add('索引')
        
        # 包含视图 -> 视图
        if '视图' in content_lower or 'view' in content_lower:
            inferred_knowledge_points.add('视图')
        
        # 包含范式、规范化、函数依赖等 -> 数据库设计
        design_indicators = ['范式', 'normal', '规范化', '依赖', 'nf', 'bcnf', '冗余']
        if any(indicator in combined_text for indicator in design_indicators):
            inferred_knowledge_points.add('数据库设计')
        
        # 包含并发、锁、死锁等 -> 并发控制
        concurrency_indicators = ['并发', '锁', 'deadlock', '死锁', 'concurrency', 'locking']
        if any(indicator in combined_text for indicator in concurrency_indicators):
            inferred_knowledge_points.add('并发控制')
        
        # 包含存储过程、触发器等 -> 存储过程与触发器
        procedure_indicators = ['存储过程', 'procedure', '触发器', 'trigger', '函数']
        if any(indicator in combined_text for indicator in procedure_indicators):
            inferred_knowledge_points.add('存储过程与触发器')
        
        # 包含恢复、备份、日志等 -> 恢复与备份
        recovery_indicators = ['恢复', 'recovery', '备份', 'backup', '日志', 'log']
        if any(indicator in combined_text for indicator in recovery_indicators):
            inferred_knowledge_points.add('恢复与备份')
        
        # 步骤3: 将推断的知识点转换为关键词
        for knowledge_point in inferred_knowledge_points:
            # 为每个推断的知识点选择代表性关键词
            representative_keywords = {
                '基础概念': '数据库',
                '数据模型': '关系',
                'SQL语言': 'SQL',
                '事务管理': '事务',
                '完整性约束': '主键',
                '索引': '索引',
                '视图': '视图',
                '存储过程与触发器': '存储过程',
                '并发控制': '并发',
                '恢复与备份': '恢复',
                '数据库设计': '范式',
                '查询优化': '查询优化',
                '安全性': '权限',
                '数据仓库': '数据仓库'
            }
            if knowledge_point in representative_keywords:
                keyword = representative_keywords[knowledge_point]
                if keyword not in keyword_scores:
                    keyword_scores[keyword] = 0.8  # 推断的知识点给予较高分数
        
        # 步骤4: 基于文本主题推断
        # 分析文本中最常出现的技术术语
        text_words = re.findall(r'[a-zA-Z\u4e00-\u9fff]+', text)
        tech_word_counts = Counter()
        for word in text_words:
            for category, keywords in knowledge_points.items():
                if word.lower() in [kw.lower() for kw in keywords]:
                    tech_word_counts[word] += 1
        
        # 添加高频技术术语
        for word, count in tech_word_counts.most_common(max_keywords):
            if word not in keyword_scores:
                keyword_scores[word] = count / len(text_words)
        
        # 步骤5: 排序并选择top关键词
        sorted_keywords = sorted(keyword_scores.keys(), key=lambda k: keyword_scores[k], reverse=True)
        
        # 确保返回的是知识点相关的关键词，过滤掉无关词汇
        filtered_keywords = []
        for kw in sorted_keywords:
            # 检查是否属于某个知识点类别
            is_knowledge_point = False
            for category, keywords in knowledge_points.items():
                if kw.lower() in [k.lower() for k in keywords]:
                    is_knowledge_point = True
                    break
            if is_knowledge_point:
                filtered_keywords.append(kw)
                if len(filtered_keywords) >= max_keywords:
                    break
        
        # 如果过滤后结果太少，补充一些基础关键词
        if len(filtered_keywords) < max_keywords:
            base_keywords = ['数据库', 'SQL', '事务', '索引', '查询']
            for kw in base_keywords:
                if kw not in filtered_keywords:
                    filtered_keywords.append(kw)
                    if len(filtered_keywords) >= max_keywords:
                        break
        
        return filtered_keywords
    
    def _generate_summary(self, text: str, max_length: int = 100) -> str:
        """生成文本概括
        
        Args:
            text: 输入文本
            max_length: 最大概括长度
        
        Returns:
            文本概括
        """
        # 清理文本
        cleaned_text = self.clean_text(text)
        
        # 过滤乱码和无意义内容
        cleaned_text = re.sub(r'[\x00-\x1f\x7f-\xff]', '', cleaned_text)  # 移除控制字符和乱码
        cleaned_text = re.sub(r'[a-zA-Z]+:', '', cleaned_text)  # 移除类似 "Zhang:" 的内容
        cleaned_text = re.sub(r'[\'"`]+', '', cleaned_text)  # 移除引号
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text)  # 合并空格
        cleaned_text = cleaned_text.strip()
        
        # 如果文本很短，直接返回
        if len(cleaned_text) <= max_length:
            return cleaned_text
        
        # 提取第一句话作为概括
        sentences = self._split_into_sentences(cleaned_text)
        
        if sentences:
            # 尝试找到第一个有意义的句子
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) >= 15:  # 至少15个字符
                    # 截断到最大长度
                    if len(sentence) > max_length:
                        # 在最后一个完整词处截断
                        truncated = sentence[:max_length]
                        last_space = truncated.rfind(' ')
                        if last_space > max_length * 0.8:  # 如果最后一个空格位置合理
                            return truncated[:last_space] + '...'
                        return truncated + '...'
                    return sentence
        
        # 如果没有找到合适的句子，返回前max_length个字符
        return cleaned_text[:max_length] + '...'
    
    def extract_metadata_from_filename(self, file_path: str) -> Dict[str, Any]:
        """从文件名提取元数据
        
        Args:
            file_path: 文件路径
        
        Returns:
            元数据字典
        """
        filename = Path(file_path).name
        metadata = {
            'source': filename,
            'file_path': file_path,
            'file_type': Path(file_path).suffix.lower()
        }
        
        # 确定文档类型和类别
        if '课件' in filename or 'slide' in filename.lower():
            metadata['type'] = 'courseware'
            metadata['category'] = '课件'
            # 设置source_type用于检索优化
            if any(ch in filename for ch in ['中文', 'Chinese', '学生版']):
                metadata['source_type'] = 'chinese_courseware'
            else:
                metadata['source_type'] = 'english_courseware'
        elif '习题' in filename or 'exercise' in filename.lower():
            metadata['type'] = 'exercise'
            metadata['category'] = '习题'
            metadata['source_type'] = 'exercise'
        elif '实验' in filename or 'lab' in filename.lower():
            metadata['type'] = 'experiment'
            metadata['category'] = '实验'
            metadata['source_type'] = 'experiment'
        elif '问答' in filename or 'qa' in filename.lower():
            metadata['type'] = 'qa'
            metadata['category'] = '问答'
            metadata['source_type'] = 'qa'
        elif '视频' in filename or 'video' in filename.lower():
            metadata['type'] = 'video'
            metadata['category'] = '视频'
            metadata['source_type'] = 'video'
        elif 'SQL' in filename or 'sql' in filename.lower():
            metadata['type'] = 'sql_example'
            metadata['category'] = 'SQL示例'
            metadata['source_type'] = 'sql_example'
        else:
            metadata['type'] = 'document'
            metadata['category'] = '文档'
            # 默认根据文件名判断是否为课件
            if 'Chapter' in filename or 'chapter' in filename.lower() or '章' in filename:
                if any(ch in filename for ch in ['中文', 'Chinese', '学生版']):
                    metadata['source_type'] = 'chinese_courseware'
                else:
                    metadata['source_type'] = 'english_courseware'
            else:
                metadata['source_type'] = 'other'
        
        # 提取章节信息（改进：支持更多文件名格式）
        chapter_match = re.search(r'第(\d+)章|Chapter[\s+_]*(\d+)|Ch(\d+)', filename, re.IGNORECASE)
        if chapter_match:
            chapter_num = chapter_match.group(1) or chapter_match.group(2) or chapter_match.group(3)
            metadata['chapter'] = int(chapter_num)
        else:
            metadata['chapter'] = 0  # 使用0表示未知章节，保持整数类型一致性
        
        # 初始化其他关键字段
        metadata['page'] = '未知'
        metadata['keywords'] = []
        
        return metadata
    
    def process_directory(self, directory: str, 
                         file_extensions: Optional[List[str]] = None) -> List[Dict]:
        """处理目录中的所有文件
        
        Args:
            directory: 目录路径
            file_extensions: 要处理的文件扩展名列表
        
        Returns:
            所有文本块列表
        """
        if file_extensions is None:
            file_extensions = ['.txt', '.md', '.py', '.sql', '.json']
        
        all_chunks = []
        
        for root, dirs, files in os.walk(directory):
            for file in files:
                file_path = os.path.join(root, file)
                file_ext = Path(file).suffix.lower()
                
                if file_ext in file_extensions:
                    try:
                        metadata = self.extract_metadata_from_filename(file_path)
                        
                        if file_ext == '.json':
                            chunks = self._process_json_file(file_path, metadata)
                        else:
                            content = self.load_text_file(file_path)
                            chunks = self.split_text_into_chunks(content, metadata)
                        
                        all_chunks.extend(chunks)
                    except Exception as e:
                        print(f"处理文件 {file_path} 时出错: {e}")
        
        return all_chunks
    
    def _process_json_file(self, file_path: str, 
                          base_metadata: Dict) -> List[Dict]:
        """处理JSON格式文件
        
        Args:
            file_path: JSON文件路径
            base_metadata: 基础元数据
        
        Returns:
            文本块列表
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        chunks = []
        
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    content = item.get('content', item.get('text', str(item)))
                    metadata = base_metadata.copy()
                    metadata.update(item.get('metadata', {}))
                    chunks.append({
                        'content': content,
                        'metadata': metadata
                    })
                else:
                    chunks.append({
                        'content': str(item),
                        'metadata': base_metadata.copy()
                    })
        elif isinstance(data, dict):
            content = data.get('content', data.get('text', json.dumps(data, ensure_ascii=False)))
            metadata = base_metadata.copy()
            metadata.update(data.get('metadata', {}))
            chunks.append({
                'content': content,
                'metadata': metadata
            })
        
        return chunks
    
    def clean_text(self, text: str) -> str:
        """清理文本
        
        Args:
            text: 输入文本
        
        Returns:
            清理后的文本
        """
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        return text
    
    def add_chunk_metadata(self, chunks: List[Dict], 
                          additional_metadata: Dict[str, Any]) -> List[Dict]:
        """为所有文本块添加额外的元数据
        
        Args:
            chunks: 文本块列表
            additional_metadata: 要添加的元数据
        
        Returns:
            更新后的文本块列表
        """
        for chunk in chunks:
            chunk['metadata'].update(additional_metadata)
        return chunks
    
    def merge_chunks_by_similarity(self, chunks: List[Dict], 
                                  similarity_threshold: float = 0.8) -> List[Dict]:
        """根据相似度合并文本块
        
        Args:
            chunks: 文本块列表
            similarity_threshold: 相似度阈值
        
        Returns:
            合并后的文本块列表
        """
        if not chunks:
            return chunks
        
        merged_chunks = [chunks[0]]
        
        for chunk in chunks[1:]:
            last_chunk = merged_chunks[-1]
            similarity = self._calculate_text_similarity(
                last_chunk['content'], 
                chunk['content']
            )
            
            if similarity > similarity_threshold:
                last_chunk['content'] += ' ' + chunk['content']
                last_chunk['metadata'].update(chunk['metadata'])
            else:
                merged_chunks.append(chunk)
        
        return merged_chunks
    
    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """计算两个文本的相似度（简单的词重叠方法）"""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        return intersection / union if union > 0 else 0.0
    
    def get_pdf_files_from_directory(self, directory: str) -> List[str]:
        """获取目录中的所有PDF文件
        
        Args:
            directory: 目录路径
        
        Returns:
            PDF文件路径列表
        """
        pdf_files = glob.glob(os.path.join(directory, "**/*.pdf"), recursive=True)
        return sorted(pdf_files)
    
    def split_text_into_chunks_with_page_info(self, text: str, 
                                              page_number: int,
                                              metadata: Optional[Dict] = None) -> List[Dict]:
        """将文本分割成块，并保存页码信息
        
        Args:
            text: 输入文本
            page_number: 页码
            metadata: 文档元数据
        
        Returns:
            文本块列表，包含内容和元数据
        """
        if metadata is None:
            metadata = {}
        
        sentences = self._split_into_sentences(text)
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            if current_length + sentence_length > self.chunk_size and current_chunk:
                chunk = {
                    'content': ''.join(current_chunk).strip(),
                    'metadata': metadata.copy()
                }
                chunk['metadata']['page_number'] = page_number
                chunk['metadata']['page'] = page_number  # 同时设置page字段
                chunk['metadata']['chunk_index'] = len(chunks)  # 添加chunk_index
                chunk['metadata']['total_chunks'] = len(sentences)  # 添加total_chunks
                chunks.append(chunk)
                
                overlap_sentences = self._get_overlap_sentences(current_chunk)
                current_chunk = overlap_sentences
                current_length = sum(len(s) for s in overlap_sentences)
            
            current_chunk.append(sentence)
            current_length += sentence_length
        
        if current_chunk:
            chunk = {
                'content': ''.join(current_chunk).strip(),
                'metadata': metadata.copy()
            }
            chunk['metadata']['page_number'] = page_number
            chunk['metadata']['page'] = page_number  # 同时设置page字段
            chunk['metadata']['chunk_index'] = len(chunks)  # 添加chunk_index
            chunk['metadata']['total_chunks'] = len(sentences)  # 添加total_chunks
            chunks.append(chunk)
        
        return chunks
    
    def _clean_page_header_footer(self, text: str) -> str:
        """清理页眉页脚内容（改进版：去除乱码）
        
        改进点：
        1. 去除乱码字符
        2. 保留有效的中文、英文、数字和常见标点
        3. 去除不可打印字符
        """
        # 1. 先去除不可打印字符和乱码
        text = self._remove_garbled_characters(text)
        
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            is_header_footer = False
            
            header_footer_patterns = [
                r'北京交通大学',
                r'软件学院',
                r'王方石',
                r'教授',
                r'E-mail',
                r'@bjtu\.edu',
                r'第\s*\d+\s*页',
                r'Page\s*\d+',
                r'第\d+章',
                r'Chapter\s*\d+',
                r'^\d+$',
                r'^\s*\d+\s*$',
                r'^\s*-\s*$',
                r'^\s*_\s*$',
                r'^\s*\.\s*$',
                r'^\s*\d+\s*/\s*\d+\s*$',
                r'^\s*\d+\s*-\s*\d+\s*$',
            ]
                
            for pattern in header_footer_patterns:
                if re.search(pattern, line, re.IGNORECASE):
                    is_header_footer = True
                    break
            
            if not is_header_footer:
                cleaned_lines.append(line)
        
        cleaned_text = '\n'.join(cleaned_lines)
        
        cleaned_text = re.sub(r'\n{3,}', '\n\n', cleaned_text)
        
        return cleaned_text.strip()
    
    def _remove_garbled_characters(self, text: str) -> str:
        """去除乱码字符
        
        Args:
            text: 原始文本
        
        Returns:
            清理后的文本
        """
        if not text:
            return text
        
        # 1. 去除控制字符（除了换行、回车、制表符）
        text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
        
        # 2. 保留有效的字符范围：
        # - 中文汉字：\u4e00-\u9fff
        # - 英文大小写：a-zA-Z
        # - 数字：0-9
        # - 常见标点符号：，。！？、；：""''（）【】《》<>
        # - 空格、换行、制表符
        valid_chars_pattern = r'[^\u4e00-\u9fff a-zA-Z0-9，。！？、；：""''（）【】《》<>\.\?!,:;""''()\[\]{}_\-+\n\t]'
        text = re.sub(valid_chars_pattern, '', text)
        
        # 3. 去除连续的空格
        text = re.sub(r'[ \t]+', ' ', text)
        
        # 4. 去除连续的换行
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        return text.strip()
    
    def process_pdf(self, pdf_path: str, course_name: str, use_dynamic_chunking: bool = True) -> Dict[str, Any]:
        """处理PDF文件
        
        改进点：
        1. 使用pdfplumber替代pypdf，获得更好的文本提取
        2. 改进页眉页脚检测
        3. 保留文本布局信息（如表格、列表）
        4. 支持动态分块
        
        Args:
            pdf_path: PDF文件路径
            course_name: 课程名称
            use_dynamic_chunking: 是否使用动态分块
        
        Returns:
            处理结果字典
        """
        try:
            text_content = []
            metadata = self.extract_metadata_from_filename(pdf_path)
            metadata['course'] = course_name
            metadata['upload_time'] = str(os.path.getmtime(pdf_path))
            
            # 优先使用pdfplumber（更好的文本提取）
            try:
                import pdfplumber
                with pdfplumber.open(pdf_path) as pdf:
                    metadata['total_pages'] = len(pdf.pages)
                    
                    for page_num, page in enumerate(pdf.pages):
                        page_text = page.extract_text()
                        if page_text and page_text.strip():
                            cleaned_text = self._clean_page_header_footer(page_text)
                            if cleaned_text.strip():
                                text_content.append({
                                    'page': page_num + 1,
                                    'text': cleaned_text
                                })
            except ImportError:
                # 回退到pypdf
                import pypdf
                with open(pdf_path, 'rb') as file:
                    pdf_reader = pypdf.PdfReader(file)
                    metadata['total_pages'] = len(pdf_reader.pages)
                    
                    for page_num, page in enumerate(pdf_reader.pages):
                        page_text = page.extract_text()
                        if page_text.strip():
                            cleaned_text = self._clean_page_header_footer(page_text)
                            if cleaned_text.strip():
                                text_content.append({
                                    'page': page_num + 1,
                                    'text': cleaned_text
                                })
            
            # 改进：跨页合并相关内容
            merged_content = self._merge_related_pages(text_content)
            
            all_chunks = []
            for page_info in merged_content:
                if use_dynamic_chunking:
                    page_chunks = self.split_text_into_chunks(
                        page_info['text'],
                        metadata.copy(),
                        use_dynamic_chunking=True,
                        page_number=page_info['page']
                    )
                else:
                    page_chunks = self.split_text_into_chunks_with_page_info(
                        page_info['text'],
                        page_info['page'],
                        metadata
                    )
                
                all_chunks.extend(page_chunks)
            
            return {
                'filename': os.path.basename(pdf_path),
                'file_path': pdf_path,
                'chunks': all_chunks,
                'metadata': metadata,
                'total_chunks': len(all_chunks),
                'status': 'success'
            }
            
        except ImportError:
            raise ImportError("pypdf或pdfplumber库未安装，请使用: pip install pypdf pdfplumber")
        except Exception as e:
            raise Exception(f"处理PDF文件失败: {str(e)}")
    
    def _merge_related_pages(self, text_content: List[Dict]) -> List[Dict]:
        """合并相关的页面内容
        
        改进点：
        1. 检测跨页的连续内容（如长表格、长段落）
        2. 避免在句子中间切分
       
        
        Args:
            text_content: 原始页面内容列表
        
        Returns:
            合并后的页面内容列表
        """
        if not text_content:
            return text_content
        
        merged = [text_content[0]]
        
        for i in range(1, len(text_content)):
            current_page = text_content[i]
            last_page = merged[-1]
            
            # 检查是否应该合并
            should_merge = self._should_merge_pages(last_page['text'], current_page['text'])
            
            if should_merge:
                # 合并内容
                merged[-1]['text'] += '\n\n' + current_page['text']
            else:
                # 不合并，添加新页面
                merged.append(current_page)
        
        return merged
    
    def _should_merge_pages(self, prev_text: str, curr_text: str) -> bool:
        """判断两个页面是否应该合并"""
        # 如果前一页内容很短（可能是标题页），不合并
        if len(prev_text) < 200:
            return False
        
        # 如果当前页以章节标题开始，不合并
        if self._is_section_header(curr_text.strip().split('\n')[0]):
            return False
        
        # 检查前一页是否以不完整的句子结尾
        prev_lines = prev_text.strip().split('\n')
        if prev_lines:
            last_line = prev_lines[-1].strip()
            # 如果最后一行很短且不以句号结尾，可能是跨页的句子
            if len(last_line) < 100 and not last_line.endswith(('.', '。', '!', '！', '?', '？')):
                return True
        
        return False
