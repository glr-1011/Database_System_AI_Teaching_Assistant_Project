#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
提取材料/基础材料/练习中的SQL练习题
支持PDF和SQL文件格式
"""

import os
import re
import json
import glob
from typing import List, Dict, Optional, Any

try:
    import pdfplumber
except ImportError:
    print("请安装pdfplumber: pip install pdfplumber")
    exit(1)


# 常见表结构定义
COMMON_TABLE_STRUCTURES = {
    'employees': {
        'name': 'employees',
        'description': '员工表',
        'fields': [
            {'name': 'employee_id', 'type': 'INT', 'comment': '员工ID'},
            {'name': 'last_name', 'type': 'VARCHAR(255)', 'comment': '姓'},
            {'name': 'first_name', 'type': 'VARCHAR(255)', 'comment': '名'},
            {'name': 'email', 'type': 'VARCHAR(255)', 'comment': '邮箱'},
            {'name': 'phone_number', 'type': 'VARCHAR(20)', 'comment': '电话号码'},
            {'name': 'hire_date', 'type': 'DATE', 'comment': '雇佣日期'},
            {'name': 'job_id', 'type': 'VARCHAR(10)', 'comment': '职位ID'},
            {'name': 'salary', 'type': 'DECIMAL(8,2)', 'comment': '工资'},
            {'name': 'commission_pct', 'type': 'DECIMAL(2,2)', 'comment': '奖金比例'},
            {'name': 'manager_id', 'type': 'INT', 'comment': '经理ID'},
            {'name': 'department_id', 'type': 'INT', 'comment': '部门ID'}
        ]
    },
    'departments': {
        'name': 'departments',
        'description': '部门表',
        'fields': [
            {'name': 'department_id', 'type': 'INT', 'comment': '部门ID'},
            {'name': 'department_name', 'type': 'VARCHAR(100)', 'comment': '部门名称'},
            {'name': 'manager_id', 'type': 'INT', 'comment': '经理ID'},
            {'name': 'location_id', 'type': 'INT', 'comment': '位置ID'}
        ]
    },
    'locations': {
        'name': 'locations',
        'description': '位置表',
        'fields': [
            {'name': 'location_id', 'type': 'INT', 'comment': '位置ID'},
            {'name': 'street_address', 'type': 'VARCHAR(255)', 'comment': '街道地址'},
            {'name': 'postal_code', 'type': 'VARCHAR(20)', 'comment': '邮政编码'},
            {'name': 'city', 'type': 'VARCHAR(100)', 'comment': '城市'},
            {'name': 'state_province', 'type': 'VARCHAR(100)', 'comment': '省份/州'},
            {'name': 'country_id', 'type': 'CHAR(2)', 'comment': '国家ID'}
        ]
    },
    'jobs': {
        'name': 'jobs',
        'description': '职位表',
        'fields': [
            {'name': 'job_id', 'type': 'VARCHAR(10)', 'comment': '职位ID'},
            {'name': 'job_title', 'type': 'VARCHAR(100)', 'comment': '职位名称'},
            {'name': 'min_salary', 'type': 'INT', 'comment': '最低工资'},
            {'name': 'max_salary', 'type': 'INT', 'comment': '最高工资'}
        ]
    },
    'salaries': {
        'name': 'salaries',
        'description': '工资表',
        'fields': [
            {'name': 'employee_id', 'type': 'INT', 'comment': '员工ID'},
            {'name': 'salary', 'type': 'DECIMAL(8,2)', 'comment': '工资'},
            {'name': 'from_date', 'type': 'DATE', 'comment': '起始日期'},
            {'name': 'to_date', 'type': 'DATE', 'comment': '结束日期'}
        ]
    },
    'dept_emp': {
        'name': 'dept_emp',
        'description': '部门员工关系表',
        'fields': [
            {'name': 'employee_id', 'type': 'INT', 'comment': '员工ID'},
            {'name': 'department_id', 'type': 'INT', 'comment': '部门ID'},
            {'name': 'from_date', 'type': 'DATE', 'comment': '起始日期'},
            {'name': 'to_date', 'type': 'DATE', 'comment': '结束日期'}
        ]
    },
    'students': {
        'name': 'students',
        'description': '学生表',
        'fields': [
            {'name': 'id', 'type': 'INT', 'comment': '学生ID'},
            {'name': 'student_id', 'type': 'VARCHAR(50)', 'comment': '学号'},
            {'name': 'name', 'type': 'VARCHAR(100)', 'comment': '姓名'},
            {'name': 'age', 'type': 'INT', 'comment': '年龄'},
            {'name': 'gender', 'type': 'VARCHAR(10)', 'comment': '性别'},
            {'name': 'class_id', 'type': 'INT', 'comment': '班级ID'}
        ]
    },
    't_dept': {
        'name': 't_dept',
        'description': '部门表',
        'fields': [
            {'name': 'id', 'type': 'INT', 'comment': '部门ID'},
            {'name': 'deptName', 'type': 'VARCHAR(30)', 'comment': '部门名称'},
            {'name': 'address', 'type': 'VARCHAR(40)', 'comment': '地址'}
        ]
    },
    't_emp': {
        'name': 't_emp',
        'description': '员工表',
        'fields': [
            {'name': 'id', 'type': 'INT', 'comment': '员工ID'},
            {'name': 'name', 'type': 'VARCHAR(20)', 'comment': '姓名'},
            {'name': 'age', 'type': 'INT', 'comment': '年龄'},
            {'name': 'deptId', 'type': 'INT', 'comment': '部门ID'},
            {'name': 'empno', 'type': 'INT', 'comment': '员工编号'}
        ]
    },
    'dept': {
        'name': 'dept',
        'description': '部门表',
        'fields': [
            {'name': 'deptno', 'type': 'INT', 'comment': '部门编号(主键)'},
            {'name': 'dname', 'type': 'VARCHAR(50)', 'comment': '部门名称'},
            {'name': 'loc', 'type': 'VARCHAR(100)', 'comment': '位置'}
        ]
    },
    'emp': {
        'name': 'emp',
        'description': '员工表',
        'fields': [
            {'name': 'empno', 'type': 'INT', 'comment': '员工编号(主键)'},
            {'name': 'ename', 'type': 'VARCHAR(50)', 'comment': '员工姓名'},
            {'name': 'job', 'type': 'VARCHAR(30)', 'comment': '工作职位'},
            {'name': 'mgr', 'type': 'INT', 'comment': '管理者编号(外键)'},
            {'name': 'sal', 'type': 'DECIMAL(10,2)', 'comment': '工资'},
            {'name': 'deptno', 'type': 'INT', 'comment': '部门编号(外键)'}
        ]
    },
    'Student': {
        'name': 'Student',
        'description': '学生表',
        'fields': [
            {'name': 'SID', 'type': 'INT', 'comment': '学生ID(主键)'},
            {'name': 'Sname', 'type': 'VARCHAR(50)', 'comment': '学生姓名'},
            {'name': 'Sage', 'type': 'INT', 'comment': '年龄'},
            {'name': 'Ssex', 'type': 'VARCHAR(10)', 'comment': '性别'},
            {'name': 'Sbirth', 'type': 'DATE', 'comment': '出生日期'}
        ]
    },
    'Course': {
        'name': 'Course',
        'description': '课程表',
        'fields': [
            {'name': 'CID', 'type': 'INT', 'comment': '课程ID(主键)'},
            {'name': 'Cname', 'type': 'VARCHAR(100)', 'comment': '课程名称'},
            {'name': 'TID', 'type': 'INT', 'comment': '教师ID(外键)'}
        ]
    },
    'SC': {
        'name': 'SC',
        'description': '成绩表',
        'fields': [
            {'name': 'SID', 'type': 'INT', 'comment': '学生ID(外键)'},
            {'name': 'CID', 'type': 'INT', 'comment': '课程ID(外键)'},
            {'name': 'score', 'type': 'DECIMAL(5,2)', 'comment': '成绩'}
        ]
    },
    'Teacher': {
        'name': 'Teacher',
        'description': '教师表',
        'fields': [
            {'name': 'TID', 'type': 'INT', 'comment': '教师ID(主键)'},
            {'name': 'Tname', 'type': 'VARCHAR(50)', 'comment': '教师姓名'}
        ]
    }
}


class ExerciseExtractor:
    """练习题提取器"""
    
    def __init__(self):
        self.exercises = []
        self.exercise_id = 0
        
    def extract_from_pdf(self, pdf_path: str) -> List[Dict]:
        """从PDF文件中提取练习题"""
        exercises = []
        
        try:
            with pdfplumber.open(pdf_path) as pdf:
                full_text = ""
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        full_text += text + "\n\n"
                
                # 判断是否为综合练习格式
                if self._is_comprehensive_exercise(full_text):
                    exercises = self._parse_comprehensive_exercise(full_text, pdf_path)
                else:
                    exercises = self._parse_pdf_content(full_text, pdf_path)
        except Exception as e:
            print(f"读取PDF文件失败 {pdf_path}: {e}")
        
        return exercises
    
    def _is_comprehensive_exercise(self, text: str) -> bool:
        """判断是否为综合练习格式"""
        # 综合练习通常包含：数据表、需求、答案、测试等关键字
        keywords = ['数据表：', '需求', '答案', '综合练习', '测 试']
        return any(keyword in text for keyword in keywords)
    
    def _parse_comprehensive_exercise(self, text: str, pdf_path: str) -> List[Dict]:
        """解析综合练习格式的PDF内容"""
        exercises = []
        
        # 提取表结构定义
        table_structures = self._extract_table_structures_from_text(text)
        
        # 根据不同格式进行解析
        if '需求' in text and '答案' in text:
            # 格式：需求1...需求N...答案...#需求1...#需求N
            exercises = self._parse_requirement_answer_format(text, table_structures)
        elif '问题' in text and '答案' in text:
            # 格式：问题1...问题N...答案1...答案N
            exercises = self._parse_question_answer_format(text, table_structures)
        elif '测 试' in text:
            # 格式：测 试...1．创建表...2．查询...（综合练习3格式）
            exercises = self._parse_test_format(text, table_structures)
        elif '测试' in text:
            # 格式：测试...1．创建表...2．查询...
            exercises = self._parse_test_format(text, table_structures)
        elif self._is_combined_question_answer_format(text):
            # 格式：1、查询...; SELECT ...;（综合练习4格式）
            exercises = self._parse_combined_question_answer_format(text, table_structures)
        
        return exercises
    
    def _is_combined_question_answer_format(self, text: str) -> bool:
        """判断是否为综合练习4的格式：数字、题目;SQL语句"""
        # 检查是否存在"、"顿号格式的编号
        pattern = r'\d+、.*?;'
        return bool(re.search(pattern, text))
    
    def _extract_table_structures_from_text(self, text: str) -> Dict[str, Dict]:
        """从文本中提取表结构定义"""
        structures = {}
        
        # 模式1：数据表：\n表名:\n字段1,字段2...
        table_pattern = r'数据表：\s*\n([\s\S]*?)(?=\n问题|\n需求|\n答案|\n测|$)'
        match = re.search(table_pattern, text)
        if match:
            table_section = match.group(1).strip()
            # 按表名分割
            table_blocks = re.split(r'(\w+):\s*', table_section)
            for i in range(1, len(table_blocks), 2):
                table_name = table_blocks[i].strip()
                fields_text = table_blocks[i+1].strip() if i+1 < len(table_blocks) else ''
                if table_name and fields_text:
                    fields = self._parse_fields_from_text(fields_text)
                    if fields:
                        structures[table_name] = {
                            'name': table_name,
                            'description': f"{table_name}表",
                            'fields': fields
                        }
        
        # 模式2：数据表：\n表名(字段1,字段2...) 描述（综合练习4格式）
        if not structures:
            table_pattern2 = r'数据表：\s*\n([\s\S]*?)(?=\n问题|\n需求|\n答案|\n测|$)'
            match = re.search(table_pattern2, text)
            if match:
                table_section = match.group(1).strip()
                # 匹配格式：表名(字段1,字段2...) 描述
                table_def_pattern = r'(\w+)\(([^)]+)\)\s*([^\n]*)'
                table_matches = re.findall(table_def_pattern, table_section)
                for table_name, fields_str, description in table_matches:
                    table_name = table_name.strip()
                    if table_name:
                        # 检查是否在常见表结构中
                        if table_name in COMMON_TABLE_STRUCTURES:
                            structures[table_name] = COMMON_TABLE_STRUCTURES[table_name]
        
        # 如果文本中没有找到表定义，检查常见表名
        if not structures:
            for table_name in COMMON_TABLE_STRUCTURES.keys():
                if table_name.lower() in text.lower():
                    structures[table_name] = COMMON_TABLE_STRUCTURES[table_name]
        
        return structures
    
    def _parse_fields_from_text(self, fields_text: str) -> List[Dict]:
        """从文本中解析字段定义"""
        fields = []
        
        # 处理格式：deptno(primary key), dname, loc
        field_pattern = r'(\w+)(?:\(([^)]+)\))?'
        matches = re.findall(field_pattern, fields_text)
        for name, attrs in matches:
            field_type = 'VARCHAR(100)'
            comment = ''
            if attrs:
                if 'primary key' in attrs.lower():
                    comment = '主键'
                elif 'references' in attrs.lower():
                    comment = f'外键引用{attrs}'
                else:
                    comment = attrs
            fields.append({
                'name': name,
                'type': field_type,
                'comment': comment
            })
        
        return fields
    
    def _parse_requirement_answer_format(self, text: str, table_structures: Dict) -> List[Dict]:
        """解析需求-答案格式"""
        exercises = []
        
        # 分离需求部分和答案部分
        parts = text.split('答案')
        if len(parts) < 2:
            return exercises
        
        requirement_part = parts[0].strip()
        answer_part = parts[1].strip()
        
        # 提取需求
        requirements = {}
        # 匹配：需求N：内容（可能跨多行）
        req_pattern = r'需求(\d+)[：:]\s*([\s\S]*?)(?=\n需求\d+[：:]|\n答案|\Z)'
        matches = re.finditer(req_pattern, requirement_part)
        for match in matches:
            try:
                req_id = int(match.group(1))
                req_text = match.group(2).strip()
                req_text = self._clean_text(req_text)
                if len(req_text) >= 5:
                    requirements[req_id] = req_text
            except ValueError:
                continue
        
        # 提取答案
        answers = {}
        # 匹配：#需求N\nSQL语句（可能跨多行）
        ans_pattern = r'#?需求(\d+)\s*\n([\s\S]*?)(?=\n#?需求\d+|\n补充数据|\Z)'
        matches = re.finditer(ans_pattern, answer_part)
        for match in matches:
            try:
                ans_id = int(match.group(1))
                ans_text = match.group(2).strip()
                ans_text = self._clean_text(ans_text)
                # 过滤纯注释行
                if ans_text and not ans_text.startswith('#'):
                    # 合并多行SQL
                    ans_text = ans_text.replace('\n', ' ')
                    answers[ans_id] = ans_text
            except ValueError:
                continue
        
        # 匹配需求和答案
        for req_id, req_text in requirements.items():
            answer = answers.get(req_id, '')
            # 获取相关表
            tables = self._extract_tables_from_text(req_text, answer)
            table_info = self._get_table_structure_with_custom(tables, table_structures)
            
            exercises.append({
                'id': req_id,
                'question': req_text,
                'table': table_info,
                'answer': answer
            })
        
        return exercises
    
    def _parse_question_answer_format(self, text: str, table_structures: Dict) -> List[Dict]:
        """解析问题-答案格式（综合练习1）"""
        exercises = []
        
        # 分离问题部分和答案部分
        parts = text.split('答案')
        if len(parts) < 2:
            return exercises
        
        question_part = parts[0].strip()
        answer_part = parts[1].strip()
        
        # 提取问题（去掉"问题"标题）
        question_part = re.sub(r'^问题\s*', '', question_part)
        
        # 提取问题
        questions = {}
        # 匹配：数字. 问题内容（可能跨多行）
        q_pattern = r'(\d+)[．.]\s*([\s\S]*?)(?=\n\d+[．.]|\Z)'
        matches = re.finditer(q_pattern, question_part)
        for match in matches:
            try:
                q_id = int(match.group(1))
                q_text = match.group(2).strip()
                q_text = self._clean_text(q_text)
                if len(q_text) >= 5:
                    questions[q_id] = q_text
            except ValueError:
                continue
        
        # 提取答案
        answers = {}
        # 匹配：数字. 问题描述\nSQL语句（可能跨多行，直到下一个数字.或文件结束）
        a_pattern = r'(\d+)[．.]\s*([^\n]*?)\n([\s\S]*?)(?=\n\d+[．.]|\Z)'
        matches = re.finditer(a_pattern, answer_part)
        for match in matches:
            try:
                a_id = int(match.group(1))
                # a_text = match.group(2).strip()
                a_sql = match.group(3).strip()
                a_sql = self._clean_text(a_sql)
                # 合并多行SQL并保留分号
                a_sql = a_sql.replace('\n', ' ')
                answers[a_id] = a_sql
            except ValueError:
                continue
        
        # 匹配问题和答案
        for q_id, q_text in questions.items():
            answer = answers.get(q_id, '')
            # 获取相关表
            tables = self._extract_tables_from_text(q_text, answer)
            table_info = self._get_table_structure_with_custom(tables, table_structures)
            
            exercises.append({
                'id': q_id,
                'question': q_text,
                'table': table_info,
                'answer': answer
            })
        
        return exercises
    
    def _parse_test_format(self, text: str, table_structures: Dict) -> List[Dict]:
        """解析测试格式（综合练习3）"""
        exercises = []
        
        # 提取测试题目（去掉开头的标题部分，包括"综合练习3...测 试"）
        # 找到"测 试"之后的内容
        test_start = text.find('测 试')
        if test_start != -1:
            test_part = text[test_start + 3:]  # 跳过"测 试"
        else:
            # 如果没有找到"测 试"，尝试找"测试"
            test_start = text.find('测试')
            if test_start != -1:
                test_part = text[test_start + 2:]
            else:
                test_part = text
        
        # 匹配：数字． 题目内容（可能跨多行）
        # 综合练习3的编号使用全角句号"．"
        pattern = r'(\d+)[．.]\s*([\s\S]*?)(?=\n\d+[．.]|\Z)'
        matches = re.finditer(pattern, test_part)
        
        for match in matches:
            try:
                q_id = int(match.group(1))
                q_text = match.group(2).strip()
                q_text = self._clean_text(q_text)
                
                if len(q_text) < 5:
                    continue
                
                # 尝试从题目中提取SQL答案
                answer = self._extract_sql_from_question(q_text)
                
                # 如果没有找到SQL，尝试生成CREATE TABLE语句（针对创建表的题目）
                if not answer and '创建表' in q_text:
                    answer = self._generate_create_table(q_text)
                
                # 如果没有找到SQL，尝试生成CREATE SEQUENCE语句（针对创建序列的题目）
                if not answer and '创建序列' in q_text:
                    answer = self._generate_create_sequence(q_text)
                
                # 获取相关表
                tables = self._extract_tables_from_text(q_text, answer)
                table_info = self._get_table_structure_with_custom(tables, table_structures)
                
                exercises.append({
                    'id': q_id,
                    'question': q_text,
                    'table': table_info,
                    'answer': answer
                })
            except ValueError:
                continue
        
        return exercises
    
    def _generate_create_table(self, text: str) -> str:
        """从创建表题目中生成CREATE TABLE语句"""
        # 提取表名
        table_name_match = re.search(r'表名\s*(\w+)', text)
        if not table_name_match:
            return ''
        
        table_name = table_name_match.group(1).strip()
        
        # 提取列名
        columns_match = re.search(r'列名\s*(.+)', text)
        if not columns_match:
            return ''
        
        columns_str = columns_match.group(1).strip()
        columns = columns_str.split()
        
        # 提取数据类型
        data_type_match = re.search(r'数据类型\s*(.+)', text)
        if not data_type_match:
            return ''
        
        data_types_str = data_type_match.group(1).strip()
        data_types = data_types_str.split()
        
        # 提取长度
        length_match = re.search(r'长度\s*(.+)', text)
        lengths = []
        if length_match:
            lengths_str = length_match.group(1).strip()
            lengths = lengths_str.split()
        
        # 提取主键信息
        pk_match = re.search(r'主键\s*(.+)', text)
        pk_columns = []
        if pk_match:
            pk_info = pk_match.group(1).strip().split()
            for i, flag in enumerate(pk_info):
                if flag.lower() == 'yes' and i < len(columns):
                    pk_columns.append(columns[i])
        
        # 提取非空信息
        not_null_match = re.search(r'非空\s*(.+)', text)
        not_null_columns = []
        if not_null_match:
            nn_info = not_null_match.group(1).strip().split()
            for i, flag in enumerate(nn_info):
                if flag.lower() == 'yes' and i < len(columns):
                    not_null_columns.append(columns[i])
        
        # 构建CREATE TABLE语句
        create_parts = [f"CREATE TABLE {table_name} ("]
        for i, col in enumerate(columns):
            col_type = data_types[i] if i < len(data_types) else 'VARCHAR2(50)'
            col_len = lengths[i] if i < len(lengths) else ''
            
            if col_type.lower() == 'varchar' or col_type.lower() == 'varchar2':
                col_def = f"{col} {col_type}({col_len})" if col_len else f"{col} {col_type}(50)"
            elif col_type.lower() == 'number':
                col_def = f"{col} {col_type}({col_len})" if col_len else f"{col} {col_type}"
            elif col_type.lower() == 'date':
                col_def = f"{col} {col_type}"
            else:
                col_def = f"{col} {col_type}"
            
            if col in not_null_columns:
                col_def += ' NOT NULL'
            
            create_parts.append(f"    {col_def}")
        
        if pk_columns:
            pk_str = ', '.join(pk_columns)
            create_parts.append(f"    PRIMARY KEY ({pk_str})")
        
        create_parts.append(");")
        
        return '\n'.join(create_parts)
    
    def _generate_create_sequence(self, text: str) -> str:
        """从创建序列题目中生成CREATE SEQUENCE语句"""
        # 提取序列名
        seq_name_match = re.search(r'序列(\w+)', text)
        if not seq_name_match:
            return ''
        
        seq_name = seq_name_match.group(1).strip()
        
        # 提取起始值
        start_match = re.search(r'(\d+)\s*开始', text)
        start_value = start_match.group(1) if start_match else '1'
        
        # 构建CREATE SEQUENCE语句
        return f"CREATE SEQUENCE {seq_name} START WITH {start_value} INCREMENT BY 1 NOMAXVALUE NOCACHE;"
    
    def _extract_sql_from_question(self, text: str) -> str:
        """从题目文本中提取SQL语句"""
        # 查找INSERT、SELECT、CREATE等SQL语句
        sql_pattern = r'(INSERT\s+INTO|SELECT\s+|CREATE\s+TABLE|CREATE\s+VIEW|CREATE\s+SEQUENCE|UPDATE\s+|DELETE\s+FROM|ALTER\s+TABLE|COMMIT\s*;)[\s\S]*?(?=\n\n|\Z)'
        matches = re.findall(sql_pattern, text, re.IGNORECASE)
        if matches:
            # 找到SQL关键字，尝试提取完整语句
            sql_start = text.lower().find('insert')
            if sql_start == -1:
                sql_start = text.lower().find('select')
            if sql_start == -1:
                sql_start = text.lower().find('create')
            if sql_start == -1:
                sql_start = text.lower().find('update')
            if sql_start == -1:
                sql_start = text.lower().find('delete')
            if sql_start == -1:
                sql_start = text.lower().find('alter')
            
            if sql_start != -1:
                sql_text = text[sql_start:]
                # 找到下一个空行或结束
                lines = sql_text.split('\n')
                result_lines = []
                in_comment = False
                for line in lines:
                    # 跳过注释行但保留空行
                    stripped = line.strip()
                    if stripped.startswith('--'):
                        continue
                    if stripped.startswith('#'):
                        continue
                    if '/*' in stripped:
                        in_comment = True
                    if in_comment:
                        if '*/' in stripped:
                            in_comment = False
                        continue
                    result_lines.append(line)
                    # 如果已经有分号结尾，可能是完整语句
                    if ';' in line:
                        break
                return '\n'.join(result_lines).strip()
        return ''
    
    def _parse_combined_question_answer_format(self, text: str, table_structures: Dict) -> List[Dict]:
        """解析综合练习4格式：1、查询...; SELECT ...;"""
        exercises = []
        
        # 首先清理文本，处理跨行的题目
        lines = text.split('\n')
        cleaned_lines = []
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            # 如果以数字、开头，且不以分号或句号结尾，说明题目可能跨行
            if re.match(r'^\d+、', line) and not line.endswith(';') and not line.endswith('；'):
                j = i + 1
                while j < len(lines):
                    next_line = lines[j].strip()
                    if next_line.endswith(';') or next_line.endswith('；') or re.match(r'^\d+、', next_line):
                        break
                    line += ' ' + next_line
                    j += 1
                cleaned_lines.append(line)
                i = j
            else:
                cleaned_lines.append(line)
                i += 1
        
        text = '\n'.join(cleaned_lines)
        
        # 模式：数字、题目内容; SQL语句（可能跨多行）
        # 支持全角分号和半角分号
        # 匹配：数字、题目; SQL...;（下一个数字、之前结束）
        pattern = r'(\d+)、([^;；]+)[;；]\s*((?:SELECT|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|select|insert|update|delete|create|alter|drop)[\s\S]*?)(?=\n\d+、|\Z)'
        
        matches = re.finditer(pattern, text)
        
        for match in matches:
            try:
                q_id = int(match.group(1))
                q_text = match.group(2).strip()
                q_answer = match.group(3).strip()
                
                q_text = self._clean_text(q_text)
                q_answer = self._clean_text(q_answer)
                
                # 清理答案中的换行和多余空格，去掉末尾的#方法二等注释
                q_answer = re.sub(r'\s+', ' ', q_answer).strip()
                q_answer = re.sub(r'#方法二.*$', '', q_answer).strip()
                q_answer = re.sub(r';\s*$', ';', q_answer)
                
                if len(q_text) < 5:
                    continue
                
                # 获取相关表
                tables = self._extract_tables_from_text(q_text, q_answer)
                table_info = self._get_table_structure_with_custom(tables, table_structures)
                
                exercises.append({
                    'id': q_id,
                    'question': q_text,
                    'table': table_info,
                    'answer': q_answer
                })
            except (ValueError, IndexError) as e:
                continue
        
        return exercises
    
    def _parse_pdf_content(self, text: str, pdf_path: str) -> List[Dict]:
        """解析普通PDF内容，提取题目和答案"""
        exercises = []
        
        # 清理文本中的多余空白
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # 方法1：尝试按【题目】和【答案】分割
        if '【题目】' in text and '【答案】' in text:
            parts = text.split('【答案】')
            if len(parts) >= 2:
                questions_part = parts[0].replace('【题目】', '').strip()
                answers_part = parts[1].strip()
                
                questions_map = self._extract_questions(questions_part)
                answers_map = self._extract_answers(answers_part)
                exercises = self._match_questions_with_answers(questions_map, answers_map)
        
        # 如果方法1没有提取到题目，尝试方法2：直接匹配
        if not exercises:
            exercises = self._parse_mixed_content(text)
        
        return exercises
    
    def _extract_questions(self, text: str) -> Dict[int, str]:
        """提取题目，支持多种编号格式"""
        questions = {}
        
        question_pattern = r'(\d+)\.\s*([\s\S]*?)(?=\n\d+\.|$|\n{2,})'
        matches = re.finditer(question_pattern, text)
        
        for match in matches:
            try:
                q_id = int(match.group(1))
                q_text = match.group(2).strip()
                
                q_text = self._clean_text(q_text)
                
                if len(q_text) >= 8:
                    questions[q_id] = q_text
            except ValueError:
                continue
        
        return questions
    
    def _extract_answers(self, text: str) -> Dict[int, str]:
        """提取答案，支持大题多小题格式"""
        answers = {}
        
        answer_pattern = r'(\d+)\.\s*([^\n]*?)\n((?:SELECT|INSERT|UPDATE|DELETE|DESCRIBE|SHOW|CREATE|DROP|ALTER|USE|select|insert|update|delete|describe|show|create|drop|alter|use).*?;)'
        matches = re.finditer(answer_pattern, text, re.MULTILINE)
        
        for match in matches:
            try:
                q_id = int(match.group(1))
                q_text = match.group(2).strip()
                q_answer = match.group(3).strip()
                
                q_answer = self._clean_text(q_answer)
                
                if ';' in q_answer:
                    parts = q_answer.split(';')
                    q_answer = parts[0] + ';'
                
                answers[q_id] = {
                    'text': q_text if q_text else None,
                    'answer': q_answer
                }
            except ValueError:
                continue
        
        subquestion_pattern = r'(\d+)\.\s*([^\n]+?)\n((?:\d+\.\s*[^\n]+\n)*)([\s\S]*?)(?=\n\d+\.|$)'
        sub_matches = re.finditer(subquestion_pattern, text)
        
        for match in sub_matches:
            try:
                main_q_id = int(match.group(1))
                main_q_text = match.group(2).strip()
                sub_questions = match.group(3).strip()
                main_answer = match.group(4).strip()
                
                if sub_questions:
                    sub_pattern = r'(\d+)\.\s*([^\n]+)'
                    sub_matches = re.findall(sub_pattern, sub_questions)
                    
                    for sub_idx, (sub_id_str, sub_text) in enumerate(sub_matches):
                        try:
                            sub_id = int(sub_id_str)
                            full_id = main_q_id * 100 + sub_id
                            full_text = f"{main_q_text} {sub_text}"
                            full_text = self._clean_text(full_text)
                            
                            sub_answer = self._extract_sub_answer(main_answer, sub_idx)
                            
                            if sub_answer and len(full_text) >= 8:
                                answers[full_id] = {
                                    'text': full_text,
                                    'answer': sub_answer
                                }
                        except ValueError:
                            continue
                else:
                    if main_q_id not in answers:
                        main_answer = self._clean_text(main_answer)
                        answers[main_q_id] = {
                            'text': main_q_text,
                            'answer': main_answer
                        }
            except ValueError:
                continue
        
        return answers
    
    def _extract_sub_answer(self, answer_text: str, sub_idx: int) -> str:
        """从答案文本中提取第N个子题的答案"""
        statements = answer_text.split(';')
        statements = [s.strip() + ';' for s in statements if s.strip()]
        
        if sub_idx < len(statements):
            return statements[sub_idx]
        
        return answer_text
    
    def _match_questions_with_answers(self, questions: Dict[int, str], answers: Dict[int, dict]) -> List[Dict]:
        """匹配题目和答案"""
        exercises = []
        
        for q_id, q_text in questions.items():
            if q_id in answers:
                answer_info = answers[q_id]
                q_answer = answer_info['answer']
                
                tables = self._extract_tables_from_text(q_text, q_answer)
                table_info = self._get_table_structure_with_custom(tables, {})
                
                exercises.append({
                    'id': q_id,
                    'question': q_text,
                    'table': table_info,
                    'answer': q_answer.replace('\n', ' ').replace('\r', '')
                })
        
        for q_id, answer_info in answers.items():
            if q_id not in questions:
                q_text = answer_info['text'] or f"SQL查询练习 {q_id}"
                q_answer = answer_info['answer']
                
                if len(q_text) >= 8:
                    tables = self._extract_tables_from_text(q_text, q_answer)
                    table_info = self._get_table_structure_with_custom(tables, {})
                    
                    exercises.append({
                        'id': q_id,
                        'question': q_text,
                        'table': table_info,
                        'answer': q_answer.replace('\n', ' ').replace('\r', '')
                    })
        
        return exercises
    
    def _parse_mixed_content(self, text: str) -> List[Dict]:
        """处理题目和答案混合在一起的情况"""
        exercises = []
        
        patterns = [
            r'(\d+)\.\s*([^\n]+?)\n((?:SELECT|INSERT|UPDATE|DELETE|DESCRIBE|SHOW|CREATE|DROP|ALTER|USE|select|insert|update|delete|describe|show|create|drop|alter|use).*?;)',
            r'#\s*(\d+)\.\s*([^\n]+?)\n((?:SELECT|INSERT|UPDATE|DELETE|DESCRIBE|SHOW|CREATE|DROP|ALTER|USE|select|insert|update|delete|describe|show|create|drop|alter|use).*?;)',
        ]
        
        processed_ids = set()
        
        for pattern in patterns:
            matches = re.finditer(pattern, text, re.DOTALL | re.MULTILINE)
            
            for match in matches:
                try:
                    q_id = int(match.group(1))
                    q_text = match.group(2).strip()
                    q_answer = match.group(3).strip()
                    
                    if q_id in processed_ids:
                        continue
                    processed_ids.add(q_id)
                    
                    q_text = self._clean_text(q_text)
                    q_answer = self._clean_text(q_answer)
                    
                    if len(q_text) >= 8:
                        tables = self._extract_tables_from_text(q_text, q_answer)
                        table_info = self._get_table_structure_with_custom(tables, {})
                        
                        exercises.append({
                            'id': q_id,
                            'question': q_text,
                            'table': table_info,
                            'answer': q_answer.replace('\n', ' ').replace('\r', '')
                        })
                except (ValueError, IndexError) as e:
                    continue
        
        return exercises
    
    def _clean_text(self, text: str) -> str:
        """清理文本中的多余字符"""
        if not text:
            return ""
        
        text = text.replace('\r', '')
        text = re.sub(r'\n+', '\n', text)
        text = re.sub(r' +', ' ', text)
        text = text.strip()
        
        return text
    
    def _extract_tables_from_text(self, question_text: str, answer_text: str) -> List[str]:
        """从题目和答案中提取涉及的表名"""
        tables = []
        all_text = (question_text + " " + answer_text).lower()
        
        for table_name in COMMON_TABLE_STRUCTURES.keys():
            if table_name.lower() in all_text:
                tables.append(table_name)
        
        from_pattern = r'(?:FROM|JOIN|from|join)\s+`?(\w+)`?'
        matches = re.findall(from_pattern, answer_text, re.IGNORECASE)
        for match in matches:
            if match.lower() in COMMON_TABLE_STRUCTURES and match.lower() not in tables:
                tables.append(match.lower())
        
        return tables
    
    def _get_table_structure_with_custom(self, table_names: List[str], custom_structures: Dict) -> Dict:
        """获取表结构信息（优先使用自定义结构）"""
        structures = {}
        for table_name in table_names:
            # 优先使用自定义结构
            if table_name in custom_structures:
                structures[table_name] = custom_structures[table_name]
            elif table_name in COMMON_TABLE_STRUCTURES:
                structures[table_name] = COMMON_TABLE_STRUCTURES[table_name]
        return structures
    
    def process_exercise_directory(self, base_dir: str) -> List[Dict]:
        """处理练习目录"""
        all_exercises = []
        
        # 处理章节练习PDF
        chapter_exercise_dir = os.path.join(base_dir, '练习', '练习', '章节练习')
        if os.path.exists(chapter_exercise_dir):
            pdf_files = glob.glob(os.path.join(chapter_exercise_dir, '*.pdf'))
            for pdf_file in sorted(pdf_files):
                print(f"处理章节练习: {os.path.basename(pdf_file)}")
                exercises = self.extract_from_pdf(pdf_file)
                for ex in exercises:
                    ex['source'] = os.path.basename(pdf_file)
                    ex['chapter'] = self._extract_chapter_from_filename(os.path.basename(pdf_file))
                all_exercises.extend(exercises)
        
        # 处理综合练习PDF
        comprehensive_dir = os.path.join(base_dir, '练习', '练习', '综合练习')
        if os.path.exists(comprehensive_dir):
            pdf_files = glob.glob(os.path.join(comprehensive_dir, '*.pdf'))
            for pdf_file in sorted(pdf_files):
                print(f"处理综合练习: {os.path.basename(pdf_file)}")
                exercises = self.extract_from_pdf(pdf_file)
                for ex in exercises:
                    ex['source'] = os.path.basename(pdf_file)
                    ex['chapter'] = '综合练习'
                all_exercises.extend(exercises)
        
        return all_exercises
    
    def _extract_chapter_from_filename(self, filename: str) -> str:
        """从文件名提取章节信息"""
        match = re.search(r'第(\d+)章', filename)
        if match:
            return f"第{match.group(1)}章"
        return '未知章节'
    
    def save_to_json(self, exercises: List[Dict], output_path: str):
        """保存到JSON文件"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        for i, ex in enumerate(exercises):
            ex['global_id'] = i + 1
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(exercises, f, ensure_ascii=False, indent=2)
        
        print(f"已保存 {len(exercises)} 道练习题到 {output_path}")


def main():
    base_dir = r'c:\Users\churi\OneDrive\Desktop\北京交通大学\大创\材料\基础材料'
    output_path = r'c:\Users\churi\OneDrive\Desktop\北京交通大学\大创\PyCharmMiscProject\frontend\data\sql_exercises.json'
    
    print("=" * 80)
    print("开始提取SQL练习题")
    print("=" * 80)
    
    extractor = ExerciseExtractor()
    
    print("\n1. 从PDF提取题目...")
    exercises = extractor.process_exercise_directory(base_dir)
    print(f"   提取到 {len(exercises)} 道题目")
    
    print("\n2. 保存到JSON文件...")
    extractor.save_to_json(exercises, output_path)
    
    print("\n3. 提取结果预览:")
    for i, ex in enumerate(exercises[:5], 1):
        print(f"\n   题目{i}: {ex['question'][:60]}...")
        print(f"   涉及表: {list(ex['table'].keys()) if ex['table'] else '无'}")
        print(f"   答案: {ex['answer'][:80]}...")
    
    print("\n" + "=" * 80)
    print("提取完成！")
    print("=" * 80)


if __name__ == '__main__':
    main()