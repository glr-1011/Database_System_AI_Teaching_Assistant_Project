"""
SQL评估优化模块

针对SQL评估接口的性能优化，包括：
1. SQL语法验证和预处理
2. 优化的评估算法
3. 专用缓存机制
4. 批量处理支持
"""

import re
import hashlib
import json
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class SQLEvaluator:
    """优化的SQL评估器"""
    
    def __init__(self):
        """初始化SQL评估器"""
        # SQL关键字和语法模式
        self.sql_keywords = {
            'SELECT', 'FROM', 'WHERE', 'GROUP', 'BY', 'HAVING', 'ORDER', 'BY',
            'INSERT', 'INTO', 'VALUES', 'UPDATE', 'SET', 'DELETE', 'FROM',
            'CREATE', 'TABLE', 'INDEX', 'VIEW', 'TRIGGER', 'PROCEDURE',
            'ALTER', 'DROP', 'JOIN', 'LEFT', 'RIGHT', 'INNER', 'OUTER',
            'ON', 'AND', 'OR', 'NOT', 'IN', 'LIKE', 'BETWEEN', 'IS', 'NULL',
            'DISTINCT', 'COUNT', 'SUM', 'AVG', 'MAX', 'MIN', 'AS', 'LIMIT'
        }
        
        # SQL语法模式
        self.sql_patterns = {
            'select': re.compile(r'^\s*SELECT\s+.+\s+FROM\s+', re.IGNORECASE),
            'insert': re.compile(r'^\s*INSERT\s+INTO\s+', re.IGNORECASE),
            'update': re.compile(r'^\s*UPDATE\s+.+\s+SET\s+', re.IGNORECASE),
            'delete': re.compile(r'^\s*DELETE\s+FROM\s+', re.IGNORECASE),
            'create': re.compile(r'^\s*CREATE\s+(TABLE|INDEX|VIEW|TRIGGER|PROCEDURE)\s+', re.IGNORECASE),
        }
        
        # 常见SQL错误模式
        self.error_patterns = {
            'missing_semicolon': re.compile(r';\s*$'),
            'missing_from': re.compile(r'SELECT\s+.+?(?!FROM)', re.IGNORECASE),
            'missing_where': re.compile(r'DELETE\s+FROM\s+\w+\s*$', re.IGNORECASE),
            'invalid_syntax': re.compile(r'[^\w\s\*\(\)\.,;=<>=!\'\"_-]'),
        }
        
        # 缓存存储
        self.evaluation_cache = {}
        self.cache_size = 1000
        
    def _generate_cache_key(self, question: str, sql: str, schema: Optional[Dict] = None) -> str:
        """生成缓存键"""
        # 标准化SQL语句
        normalized_sql = self._normalize_sql(sql)
        
        # 创建哈希键
        key_data = f"{question}:{normalized_sql}:{json.dumps(schema, sort_keys=True) if schema else ''}"
        return hashlib.md5(key_data.encode('utf-8')).hexdigest()
    
    def _normalize_sql(self, sql: str) -> str:
        """标准化SQL语句"""
        # 转换为大写
        normalized = sql.upper()
        # 移除多余空格
        normalized = re.sub(r'\s+', ' ', normalized)
        # 移除注释
        normalized = re.sub(r'--.*?\n', '', normalized)
        normalized = re.sub(r'/\*.*?\*/', '', normalized)
        return normalized.strip()
    
    def _validate_sql_syntax(self, sql: str) -> Tuple[bool, List[str]]:
        """验证SQL语法"""
        errors = []
        warnings = []
        
        # 检查基本语法
        sql_upper = sql.upper().strip()
        
        # 检查是否是有效的SQL语句
        is_valid = False
        for pattern_name, pattern in self.sql_patterns.items():
            if pattern.match(sql_upper):
                is_valid = True
                break
        
        if not is_valid:
            errors.append("无法识别的SQL语句类型")
        
        # 检查常见错误
        if not self.error_patterns['missing_semicolon'].search(sql):
            # SQL语句可以没有分号，这不是错误
            pass
        
        # 检查括号匹配
        if sql.count('(') != sql.count(')'):
            errors.append("括号不匹配")
        
        # 检查引号匹配
        single_quotes = sql.count("'")
        if single_quotes % 2 != 0:
            errors.append("单引号不匹配")
        
        double_quotes = sql.count('"')
        if double_quotes % 2 != 0:
            errors.append("双引号不匹配")
        
        # 检查DELETE语句是否有WHERE子句
        if 'DELETE' in sql_upper and 'WHERE' not in sql_upper:
            warnings.append("DELETE语句缺少WHERE子句，可能导致全表删除")
        
        # 检查UPDATE语句是否有WHERE子句
        if 'UPDATE' in sql_upper and 'SET' in sql_upper and 'WHERE' not in sql_upper:
            warnings.append("UPDATE语句缺少WHERE子句，可能导致全表更新")
        
        # 检查SELECT语句是否有FROM子句
        if 'SELECT' in sql_upper and 'FROM' not in sql_upper:
            errors.append("SELECT语句缺少FROM子句")
        
        # 检查INSERT语句是否有VALUES子句
        if 'INSERT' in sql_upper and 'INTO' in sql_upper and 'VALUES' not in sql_upper:
            errors.append("INSERT语句缺少VALUES子句")
        
        # 检查UPDATE语句是否有SET子句
        if 'UPDATE' in sql_upper and 'SET' not in sql_upper:
            errors.append("UPDATE语句缺少SET子句")
        
        return len(errors) == 0, errors, warnings
    
    def _extract_sql_components(self, sql: str) -> Dict[str, Any]:
        """提取SQL组件"""
        components = {
            'type': None,
            'tables': [],
            'columns': [],
            'conditions': [],
            'joins': [],
            'aggregations': []
        }
        
        sql_upper = sql.upper()
        
        # 确定SQL类型
        for pattern_name, pattern in self.sql_patterns.items():
            if pattern.match(sql_upper):
                components['type'] = pattern_name
                break
        
        # 提取表名
        from_pattern = re.compile(r'FROM\s+(\w+)', re.IGNORECASE)
        from_matches = from_pattern.findall(sql)
        components['tables'] = from_matches
        
        # 提取列名
        if components['type'] == 'select':
            select_pattern = re.compile(r'SELECT\s+(.+?)\s+FROM', re.IGNORECASE)
            select_match = select_pattern.search(sql)
            if select_match:
                columns_str = select_match.group(1)
                if columns_str.strip() != '*':
                    columns = [col.strip() for col in columns_str.split(',')]
                    components['columns'] = columns
        elif components['type'] == 'insert':
            # 提取INSERT语句的表名
            insert_pattern = re.compile(r'INSERT\s+INTO\s+(\w+)', re.IGNORECASE)
            insert_match = insert_pattern.search(sql)
            if insert_match:
                components['tables'] = [insert_match.group(1)]
            # 提取INSERT语句的列名
            columns_pattern = re.compile(r'\((.+?)\)\s+VALUES', re.IGNORECASE)
            columns_match = columns_pattern.search(sql)
            if columns_match:
                columns_str = columns_match.group(1)
                columns = [col.strip() for col in columns_str.split(',')]
                components['columns'] = columns
        elif components['type'] == 'update':
            # 提取UPDATE语句的表名
            update_pattern = re.compile(r'UPDATE\s+(\w+)', re.IGNORECASE)
            update_match = update_pattern.search(sql)
            if update_match:
                components['tables'] = [update_match.group(1)]
            # 提取UPDATE语句的列名
            set_pattern = re.compile(r'SET\s+(.+?)(?:\s+WHERE|$)', re.IGNORECASE)
            set_match = set_pattern.search(sql)
            if set_match:
                set_str = set_match.group(1)
                columns = [col.split('=')[0].strip() for col in set_str.split(',')]
                components['columns'] = columns
        
        # 提取条件
        where_pattern = re.compile(r'WHERE\s+(.+?)(?:\s+GROUP\s+BY|\s+ORDER\s+BY|\s+LIMIT|$)', re.IGNORECASE)
        where_match = where_pattern.search(sql)
        if where_match:
            conditions_str = where_match.group(1)
            conditions = [cond.strip() for cond in conditions_str.split('AND')]
            components['conditions'] = conditions
        
        # 提取聚合函数
        agg_pattern = re.compile(r'(COUNT|SUM|AVG|MAX|MIN)\s*\(\s*[\w*]+\s*\)', re.IGNORECASE)
        agg_matches = agg_pattern.findall(sql)
        components['aggregations'] = agg_matches
        
        return components
    
    def _compare_sql_structure(self, student_sql: str, correct_sql: str) -> float:
        """比较SQL结构相似度"""
        student_components = self._extract_sql_components(student_sql)
        correct_components = self._extract_sql_components(correct_sql)
        
        similarity_score = 0.0
        total_checks = 0
        
        # 比较SQL类型
        if student_components['type'] == correct_components['type']:
            similarity_score += 0.3
        total_checks += 1
        
        # 比较表名
        student_tables = set(student_components['tables'])
        correct_tables = set(correct_components['tables'])
        if student_tables and correct_tables:
            table_similarity = len(student_tables & correct_tables) / len(student_tables | correct_tables)
            similarity_score += table_similarity * 0.3
        total_checks += 1
        
        # 比较列名
        student_columns = set(student_components['columns'])
        correct_columns = set(correct_components['columns'])
        if student_columns and correct_columns:
            column_similarity = len(student_columns & correct_columns) / len(student_columns | correct_columns)
            similarity_score += column_similarity * 0.2
        total_checks += 1
        
        # 比较聚合函数
        student_aggs = set(student_components['aggregations'])
        correct_aggs = set(correct_components['aggregations'])
        if student_aggs and correct_aggs:
            agg_similarity = len(student_aggs & correct_aggs) / len(student_aggs | correct_aggs)
            similarity_score += agg_similarity * 0.2
        total_checks += 1
        
        return similarity_score
    
    def _quick_evaluate(self, question: str, student_sql: str, schema: Optional[Dict] = None) -> Optional[Dict[str, Any]]:
        """快速评估（基于规则，优化版）
        
        实现更智能的规则评估：
        1. 语法验证和结构分析
        2. 基于问题类型的关键词匹配
        3. SQL组件完整性检查
        4. 语义相似度评分
        """
        # 验证SQL语法
        is_valid, errors, warnings = self._validate_sql_syntax(student_sql)
        
        if not is_valid:
            return {
                'score': 0.0,
                'evaluation': f"SQL语法错误：{', '.join(errors)}",
                'correct_sql': "-- 请修正语法错误后重试",
                'is_quick': True
            }
        
        # 提取SQL组件
        sql_components = self._extract_sql_components(student_sql)
        question_lower = question.lower()
        student_sql_lower = student_sql.lower()
        
        # 初始化评分维度
        scores = {
            'syntax': 0.0,      # 语法正确性
            'structure': 0.0,   # 结构完整性
            'semantics': 0.0,   # 语义匹配度
            'keywords': 0.0     # 关键词匹配
        }
        
        # 1. 语法评分（基础分）
        scores['syntax'] = 1.0  # 已通过语法验证
        
        # 2. 结构完整性评分（优化版）
        structure_score = 0.0
        sql_type = sql_components.get('type', '')
        
        if sql_type == 'select':
            # SELECT语句检查
            if 'select' in student_sql_lower and 'from' in student_sql_lower:
                structure_score = 0.8  # 提高基础分
            if sql_components.get('columns'):
                structure_score += 0.1
            if sql_components.get('conditions'):
                structure_score += 0.05
            if sql_components.get('aggregations'):
                structure_score += 0.05
        elif sql_type == 'insert':
            # INSERT语句检查
            if 'insert' in student_sql_lower and 'into' in student_sql_lower:
                structure_score = 0.8  # 提高基础分
            if 'values' in student_sql_lower:
                structure_score += 0.2
            # 基础分
            if structure_score < 0.8 and 'insert' in student_sql_lower:
                structure_score = 0.8
        elif sql_type == 'update':
            # UPDATE语句检查
            if 'update' in student_sql_lower:
                structure_score = 0.5  # 降低基础分
            if 'set' in student_sql_lower:
                structure_score += 0.2
            if 'where' in student_sql_lower:
                structure_score += 0.3  # 增加WHERE子句的权重
            # 基础分
            if structure_score < 0.5 and 'update' in student_sql_lower:
                structure_score = 0.5
            # 如果没有WHERE子句，降低评分但不是直接0分
            if 'update' in student_sql_lower and 'set' in student_sql_lower and 'where' not in student_sql_lower:
                structure_score = 0.4  # 给予合理的惩罚
        elif sql_type == 'delete':
            # DELETE语句检查
            if 'delete' in student_sql_lower:
                structure_score = 0.5  # 降低基础分
            if 'where' in student_sql_lower:  # DELETE应该有WHERE
                structure_score += 0.5  # 增加WHERE子句的权重
            # 基础分
            if structure_score < 0.5 and 'delete' in student_sql_lower:
                structure_score = 0.5
            # 如果没有WHERE子句，降低评分但不是直接0分
            if 'delete' in student_sql_lower and 'where' not in student_sql_lower:
                structure_score = 0.3  # 给予合理的惩罚
        elif sql_type == 'create':
            # CREATE语句检查
            if 'create' in student_sql_lower:
                structure_score += 0.6
            if 'table' in student_sql_lower or 'index' in student_sql_lower:
                structure_score += 0.4
            # 基础分
            if structure_score < 0.5 and 'create' in student_sql_lower:
                structure_score = 0.5
        
        scores['structure'] = min(1.0, structure_score)
        
        # 3. 语义匹配度评分（优化版）
        # 分析问题类型和SQL操作是否匹配
        semantic_score = 0.0
        
        # 问题类型与SQL类型匹配
        question_type_indicators = {
            'select': ['查询', '查找', '检索', 'select', '显示', '列出', '获取', '找出', '统计'],
            'insert': ['插入', '添加', '新增', 'insert', '添加数据', '录入'],
            'update': ['更新', '修改', '更改', 'update', '修改数据', '调整'],
            'delete': ['删除', '移除', 'delete', '删除数据', '清除'],
            'create': ['创建', '新建', 'create', '建立', '定义', '生成']
        }
        
        # 检查SQL类型是否与问题类型匹配
        type_matched = False
        expected_sql_type = None
        
        # 先确定问题期望的SQL类型
        for sql_type_key, indicators in question_type_indicators.items():
            if any(indicator in question_lower for indicator in indicators):
                expected_sql_type = sql_type_key
                break
        
        # 然后检查学生SQL类型是否匹配
        if expected_sql_type:
            if sql_type == expected_sql_type:
                semantic_score += 0.6  # 提高基础匹配分数
                type_matched = True
            else:
                # SQL类型与问题类型不匹配，给予更低评分
                semantic_score = 0.05  # 进一步降低评分
                # 对于严重的类型不匹配，直接降低最终评分
                scores['semantics'] = 0.05
                scores['keywords'] = 0.05
        else:
            # 如果无法确定问题类型，检查SQL类型是否合理
            if sql_type:
                semantic_score = 0.3  # 给予中等基础分
        
        # 检查查询列与问题要求是否匹配
        if sql_type == 'select':
            # 提取问题中的列名
            question_columns = []
            # 简单的列名匹配
            column_patterns = [
                r'姓名|名字',
                r'年龄|岁数',
                r'性别|性别',
                r'成绩|分数',
                r'课程|课程名',
                r'班级|班',
                r'ID|id|编号|序号'
            ]
            
            for pattern in column_patterns:
                if re.search(pattern, question):
                    question_columns.append(pattern)
            
            # 检查SQL中的列是否包含问题中提到的列
            if question_columns:
                sql_columns = sql_components.get('columns', [])
                matched_columns = 0
                has_asterisk = any('*' in col for col in sql_columns)
                
                if has_asterisk:
                    # 使用*时，认为匹配了所有列
                    matched_columns = len(question_columns)
                else:
                    for col in sql_columns:
                        col_lower = col.lower()
                        if 'name' in col_lower and any(p in ['姓名', '名字'] for p in question_columns):
                            matched_columns += 1
                        elif 'age' in col_lower and any(p in ['年龄', '岁数'] for p in question_columns):
                            matched_columns += 1
                        elif 'gender' in col_lower and any(p in ['性别'] for p in question_columns):
                            matched_columns += 1
                        elif 'score' in col_lower and any(p in ['成绩', '分数'] for p in question_columns):
                            matched_columns += 1
                        elif 'course' in col_lower and any(p in ['课程', '课程名'] for p in question_columns):
                            matched_columns += 1
                        elif 'class' in col_lower and any(p in ['班级', '班'] for p in question_columns):
                            matched_columns += 1
                        elif 'id' in col_lower and any(p in ['ID', 'id', '编号', '序号'] for p in question_columns):
                            matched_columns += 1
                
                # 根据匹配的列数调整评分
                if matched_columns == 0:
                    semantic_score *= 0.5  # 没有匹配的列，大幅降低评分
                elif matched_columns < len(question_columns):
                    semantic_score *= 0.7  # 部分匹配，降低评分
        
        # 检查统计类问题
        if '统计' in question_lower or '总数' in question_lower or '数量' in question_lower:
            if sql_type == 'select':
                aggregations = sql_components.get('aggregations', [])
                has_count = any('count' in agg.lower() for agg in aggregations)
                if not has_count:
                    # 统计类问题没有使用聚合函数，降低评分
                    semantic_score *= 0.5
                    scores['keywords'] *= 0.5
        
        # 检查WHERE子句
        if sql_type in ['update', 'delete']:
            if 'where' not in student_sql_lower:
                # 缺少WHERE子句，降低评分
                structure_score *= 0.5
                semantic_score *= 0.5
        
        # 检查表名和列名是否在问题中提及
        tables = sql_components.get('tables', [])
        columns = sql_components.get('columns', [])
        
        # 表名映射（中文到英文）
        table_mappings = {
            'student': ['学生', '学生表', '学生信息'],
            'course': ['课程', '课程表', '课程信息'],
            'score': ['成绩', '成绩表', '分数'],
            'teacher': ['老师', '教师', '教师表']
        }
        
        # 列名映射（中文到英文）
        column_mappings = {
            'name': ['姓名', '名字'],
            'age': ['年龄', '岁数'],
            'id': ['ID', 'id', '编号', '序号'],
            'score': ['成绩', '分数'],
            'course_id': ['课程ID', '课程id', '课程编号'],
            'student_id': ['学生ID', '学生id', '学生编号']
        }
        
        for table in tables:
            # 直接匹配
            if table.lower() in question_lower:
                semantic_score += 0.2
            # 中文映射匹配
            elif table in table_mappings:
                if any(chinese_name in question for chinese_name in table_mappings[table]):
                    semantic_score += 0.2
        
        for col in columns:
            col_clean = col.replace('*', '').strip()
            if col_clean:
                # 直接匹配
                if col_clean.lower() in question_lower:
                    semantic_score += 0.2
                # 中文映射匹配
                elif col_clean in column_mappings:
                    if any(chinese_name in question for chinese_name in column_mappings[col_clean]):
                        semantic_score += 0.2
        
        scores['semantics'] = min(1.0, semantic_score)
        
        # 4. 关键词匹配评分（优化版）
        keyword_score = 0.0
        
        # 定义问题相关的SQL关键词
        keyword_mappings = {
            'where': ['条件', '筛选', '过滤', 'where', '满足', '大于', '小于', '等于', '超过', '低于'],
            'group by': ['分组', '分类', 'group', '统计', '每', '各'],
            'order by': ['排序', '顺序', 'order', '排列', '按'],
            'join': ['连接', '关联', 'join', '联合', '合并'],
            'having': ['分组条件', 'having', '筛选组'],
            'distinct': ['去重', '唯一', 'distinct', '不同', '不重复'],
            'count': ['计数', '统计数量', 'count', '多少', '数量', '个数'],
            'sum': ['求和', '总和', 'sum', '总计', '合计'],
            'avg': ['平均', '平均值', 'avg', '均值', '平均数'],
            'max': ['最大', '最大值', 'max', '最高', '最多'],
            'min': ['最小', '最小值', 'min', '最低', '最少']
        }
        
        for sql_keyword, question_keywords in keyword_mappings.items():
            if sql_keyword in student_sql_lower:
                # 检查问题中是否暗示需要这个关键词
                if any(qkw in question_lower for qkw in question_keywords):
                    keyword_score += 0.3  # 提高匹配分数
        
        # 如果SQL中包含WHERE且问题中有条件描述，给予额外加分
        if 'where' in student_sql_lower:
            condition_keywords = ['大于', '小于', '等于', '超过', '低于', '条件', '筛选', '满足']
            if any(kw in question_lower for kw in condition_keywords):
                keyword_score += 0.2
        
        scores['keywords'] = min(1.0, keyword_score)
        
        # 计算综合得分（调整权重）
        weights = {
            'syntax': 0.20,
            'structure': 0.25,
            'semantics': 0.40,  # 进一步增加语义匹配度的权重
            'keywords': 0.15
        }
        
        # 对于SQL类型不匹配的情况，直接降低最终评分
        if expected_sql_type and sql_type != expected_sql_type:
            final_score = 0.3  # 给予较低的基础分
        else:
            final_score = sum(scores[k] * weights[k] for k in scores)
            final_score = min(1.0, max(0.0, final_score))
        
        # 生成评估说明
        evaluation_parts = ["基于规则的快速评估："]
        
        if final_score >= 0.9:
            evaluation_parts.append("SQL语句非常完善，语法正确，结构完整，语义匹配度高。")
        elif final_score >= 0.7:
            evaluation_parts.append("SQL语句基本正确，但仍有改进空间。")
        elif final_score >= 0.5:
            evaluation_parts.append("SQL语句存在一些问题，建议检查语法和逻辑。")
        else:
            evaluation_parts.append("SQL语句需要大幅改进，请重新理解问题要求。")
        
        # 添加警告信息
        if warnings:
            evaluation_parts.append(f"警告：{'；'.join(warnings)}")
        
        # 添加具体建议
        suggestions = []
        if scores['structure'] < 0.7:
            suggestions.append("检查SQL语句结构是否完整")
        if scores['semantics'] < 0.5:
            suggestions.append("确认SQL操作与问题要求是否匹配")
        if scores['keywords'] < 0.5:
            suggestions.append("检查是否遗漏了必要的SQL关键字")
        
        if suggestions:
            evaluation_parts.append(f"建议：{'；'.join(suggestions)}")
        
        return {
            'score': final_score,
            'evaluation': ' '.join(evaluation_parts),
            'correct_sql': student_sql,  # 快速评估中假设学生SQL是正确的
            'is_quick': True,
            'detail_scores': scores,  # 返回详细评分
            'warnings': warnings
        }
    
    def evaluate_sql(self, question: str, student_sql: str, 
                    table_schema: Optional[Dict] = None, 
                    rag_service=None,
                    use_quick_eval: bool = True) -> Dict[str, Any]:
        """评估SQL语句（优化版本）
        
        Args:
            question: 问题文本
            student_sql: 学生提交的SQL语句
            table_schema: 表结构
            rag_service: RAG服务（用于深度评估）
            use_quick_eval: 是否使用快速评估（默认True）
            
        Returns:
            包含评估结果、得分、正确SQL等信息的字典
        """
        try:
            # 生成缓存键
            cache_key = self._generate_cache_key(question, student_sql, table_schema)
            
            # 检查缓存
            if cache_key in self.evaluation_cache:
                logger.info(f"从缓存获取SQL评估结果")
                return self.evaluation_cache[cache_key]
            
            logger.info(f"开始评估SQL - 问题: {question[:50]}...")
            
            # 首先进行快速评估
            quick_result = None
            if use_quick_eval:
                quick_result = self._quick_evaluate(question, student_sql, table_schema)
            
            # 如果需要深度评估，使用RAG服务
            if rag_service:
                try:
                    # 构建评估提示词
                    eval_prompt = self._build_evaluation_prompt(question, student_sql, table_schema)
                    
                    # 调用RAG服务
                    rag_result = rag_service.answer_question(
                        question=eval_prompt,
                        student_id="sql_evaluator",
                        context=""
                    )
                    
                    # 解析评估结果
                    deep_result = self._parse_evaluation_result(rag_result['answer'])
                    
                    # 结合快速评估和深度评估
                    if quick_result:
                        # 加权平均：快速评估30%，深度评估70%
                        final_score = quick_result['score'] * 0.3 + deep_result['score'] * 0.7
                        deep_result['score'] = final_score
                        # 将评估文本中的分数替换为综合分数
                        final_score_percent = round(final_score * 100)
                        evaluation_text = re.sub(
                            r'得分\s*：\s*[\d.]+分', 
                            f'得分：{final_score_percent}分', 
                            deep_result['evaluation']
                        )
                        deep_result['evaluation'] = f"综合评估（快速+深度）：{evaluation_text}"
                    
                    result = {
                        'question': question,
                        'student_sql': student_sql,
                        'correct_sql': deep_result.get('correct_sql', student_sql),
                        'evaluation': deep_result['evaluation'],
                        'score': deep_result['score'],
                        'is_quick': False,
                        'timestamp': datetime.now().isoformat()
                    }
                    
                    # 缓存结果
                    self._cache_result(cache_key, result)
                    return result
                    
                except Exception as e:
                    logger.error(f"深度评估失败，使用快速评估结果: {str(e)}")
                    if quick_result:
                        result = {
                            'question': question,
                            'student_sql': student_sql,
                            'correct_sql': quick_result['correct_sql'],
                            'evaluation': quick_result['evaluation'],
                            'score': quick_result['score'],
                            'is_quick': True,
                            'timestamp': datetime.now().isoformat()
                        }
                        self._cache_result(cache_key, result)
                        return result
            
            # 如果没有RAG服务，返回快速评估结果
            if quick_result:
                result = {
                    'question': question,
                    'student_sql': student_sql,
                    'correct_sql': quick_result['correct_sql'],
                    'evaluation': quick_result['evaluation'],
                    'score': quick_result['score'],
                    'is_quick': True,
                    'timestamp': datetime.now().isoformat()
                }
                self._cache_result(cache_key, result)
                return result
            
            # 默认返回
            return {
                'question': question,
                'student_sql': student_sql,
                'correct_sql': student_sql,
                'evaluation': "无法评估SQL语句",
                'score': 0.0,
                'is_quick': False,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"SQL评估失败: {str(e)}", exc_info=True)
            return {
                'question': question,
                'student_sql': student_sql,
                'correct_sql': student_sql,
                'evaluation': f"评估失败: {str(e)}",
                'score': 0.0,
                'is_quick': False,
                'timestamp': datetime.now().isoformat()
            }
    
    def _build_evaluation_prompt(self, question: str, student_sql: str, schema: Optional[Dict]) -> str:
        """构建评估提示词"""
        schema_info = ""
        if schema:
            schema_info = f"\n表结构：{json.dumps(schema, ensure_ascii=False, indent=2)}"
        
        prompt = f"""请评估以下学生提交的SQL语句是否正确，并给出得分（0-100）和正确的SQL语句：

问题：{question}
学生SQL：{student_sql}{schema_info}

请按以下格式回答：
得分：XX分（0-100）
评估：[详细说明SQL语句的正确性、存在的问题等]
正确SQL：[如果学生SQL有误，提供正确的SQL语句；如果正确，则重复学生的SQL]"""
        
        return prompt
    
    def _parse_evaluation_result(self, answer: str) -> Dict[str, Any]:
        """解析评估结果"""
        result = {
            'score': 0.0,
            'evaluation': answer,
            'correct_sql': ''
        }
        
        lines = answer.split('\n')
        in_sql_block = False
        sql_lines = []
        
        for line in lines:
            line = line.strip()
            
            # 提取得分
            if '得分' in line or '分数' in line:
                score_match = re.search(r'[0-9.]+', line)
                if score_match:
                    try:
                        score = float(score_match.group())
                        result['score'] = min(1.0, max(0.0, score / 100.0))
                    except:
                        pass
            
            # 提取正确SQL
            elif line.startswith('正确SQL') or line.startswith('正确的SQL'):
                parts = line.split('：', 1)
                if len(parts) > 1:
                    result['correct_sql'] = parts[1].strip()
            
            # 处理代码块
            elif line.startswith('```sql') or line.startswith('```'):
                in_sql_block = True
            elif in_sql_block and line.startswith('```'):
                in_sql_block = False
                result['correct_sql'] = '\n'.join(sql_lines)
            elif in_sql_block:
                sql_lines.append(line)
        
        if not result['correct_sql']:
            result['correct_sql'] = "-- 无法生成正确SQL语句"
        
        return result
    
    def evaluate(self, question: str, student_sql: str, correct_sql: str = None, 
                 table_schema: Optional[Dict] = None) -> Dict[str, Any]:
        """简化版SQL评估接口
        
        Args:
            question: 问题文本
            student_sql: 学生提交的SQL语句
            correct_sql: 正确答案SQL（可选）
            table_schema: 表结构（可选）
            
        Returns:
            包含评估结果、得分等信息的字典
        """
        # 使用快速评估
        result = self._quick_evaluate(question, student_sql, table_schema)
        
        # 如果有正确答案，进行比较
        if correct_sql:
            structure_similarity = self._compare_sql_structure(student_sql, correct_sql)
            # 结合快速评估分数和结构相似度
            result['score'] = result['score'] * 0.7 + structure_similarity * 0.3
            result['correct_sql'] = correct_sql
        
        return {
            'question': question,
            'student_sql': student_sql,
            'correct_sql': result.get('correct_sql', correct_sql or student_sql),
            'evaluation': result['evaluation'],
            'score': result['score'],
            'is_quick': True,
            'timestamp': datetime.now().isoformat()
        }
    
    def _cache_result(self, cache_key: str, result: Dict[str, Any]):
        """缓存结果"""
        # 如果缓存已满，删除最旧的条目
        if len(self.evaluation_cache) >= self.cache_size:
            oldest_key = next(iter(self.evaluation_cache))
            del self.evaluation_cache[oldest_key]
        
        self.evaluation_cache[cache_key] = result
    
    def clear_cache(self):
        """清空缓存"""
        self.evaluation_cache.clear()
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        return {
            'cache_size': len(self.evaluation_cache),
            'max_size': self.cache_size,
            'usage_percent': len(self.evaluation_cache) / self.cache_size * 100
        }


# 全局SQL评估器实例
sql_evaluator = SQLEvaluator()