"""
离线问答功能增强模块
包含：
1. 薄弱领域知识补充
2. 优化的SQL生成逻辑
3. 改进的向量检索算法
4. 性能优化
"""

from typing import List, Dict, Optional, Any, Tuple
import re
import time
from collections import Counter

# 补充的薄弱领域知识库
ENHANCED_KNOWLEDGE = {
    # 聚合函数详细知识
    'aggregate_functions': {
        'COUNT函数': '''COUNT函数是SQL中最常用的聚合函数之一，用于统计行数。
语法：COUNT(*) 或 COUNT(column_name) 或 COUNT(DISTINCT column_name)
用法：
- COUNT(*)：统计所有行数，包括NULL值
- COUNT(column_name)：统计该列非NULL值的行数
- COUNT(DISTINCT column_name)：统计该列去重后的非NULL值数量
示例：
- SELECT COUNT(*) FROM students; -- 统计学生总数
- SELECT COUNT(age) FROM students; -- 统计有年龄记录的学生数
- SELECT COUNT(DISTINCT class_id) FROM students; -- 统计不同班级数''',
        
        'SUM函数': '''SUM函数用于计算某列数值的总和。
语法：SUM(column_name)
用法：
- 只能用于数值类型的列
- 忽略NULL值
- 常与GROUP BY配合使用
示例：
- SELECT SUM(score) FROM scores; -- 计算总分
- SELECT student_id, SUM(score) FROM scores GROUP BY student_id; -- 计算每个学生的总分''',
        
        'AVG函数': '''AVG函数用于计算某列数值的平均值。
语法：AVG(column_name)
用法：
- 只能用于数值类型的列
- 忽略NULL值
- 返回浮点数结果
示例：
- SELECT AVG(score) FROM scores; -- 计算平均分
- SELECT class_id, AVG(score) FROM scores GROUP BY class_id; -- 计算每个班级的平均分''',
        
        'MAX函数': '''MAX函数用于获取某列的最大值。
语法：MAX(column_name)
用法：
- 可用于数值、字符串、日期等类型
- 忽略NULL值
示例：
- SELECT MAX(score) FROM scores; -- 获取最高分
- SELECT MAX(birth_date) FROM students; -- 获取最新出生日期''',
        
        'MIN函数': '''MIN函数用于获取某列的最小值。
语法：MIN(column_name)
用法：
- 可用于数值、字符串、日期等类型
- 忽略NULL值
示例：
- SELECT MIN(score) FROM scores; -- 获取最低分
- SELECT MIN(birth_date) FROM students; -- 获取最早出生日期''',
        
        '聚合函数与GROUP BY': '''聚合函数通常与GROUP BY子句配合使用，对分组后的数据进行统计。
语法：
SELECT column1, aggregate_function(column2)
FROM table_name
GROUP BY column1;
示例：
- SELECT class_id, COUNT(*) FROM students GROUP BY class_id; -- 统计每个班级的学生数
- SELECT class_id, AVG(score) FROM scores GROUP BY class_id; -- 计算每个班级的平均分
- SELECT class_id, MAX(score), MIN(score) FROM scores GROUP BY class_id; -- 计算每个班级的最高分和最低分''',
        
        'HAVING子句': '''HAVING子句用于对分组后的结果进行过滤。
语法：
SELECT column1, aggregate_function(column2)
FROM table_name
GROUP BY column1
HAVING condition;
注意：
- WHERE子句在分组前过滤行
- HAVING子句在分组后过滤组
- HAVING中可以使用聚合函数
示例：
- SELECT class_id, AVG(score) FROM scores GROUP BY class_id HAVING AVG(score) > 80; -- 筛选平均分大于80的班级
- SELECT student_id, COUNT(*) FROM scores GROUP BY student_id HAVING COUNT(*) >= 3; -- 筛选至少选修3门课的学生''',
    },
    
    # 事务详细知识
    'transaction_details': {
        '读未提交': '''读未提交（Read Uncommitted）是最低的隔离级别。
特点：
- 事务可以读取其他未提交事务修改的数据
- 可能出现脏读、不可重复读、幻读
- 并发性能最好，但数据一致性最差
使用场景：对数据一致性要求不高的场景
示例问题：统计日志数据、实时监控等''',
        
        '读已提交': '''读已提交（Read Committed）是大多数数据库的默认隔离级别。
特点：
- 事务只能读取已提交的数据
- 防止脏读，但可能出现不可重复读、幻读
- 平衡了数据一致性和并发性能
实现原理：使用锁机制或MVCC（多版本并发控制）''',
        
        '可重复读': '''可重复读（Repeatable Read）是MySQL的默认隔离级别。
特点：
- 在同一事务中多次读取同一数据，结果一致
- 防止脏读和不可重复读，但可能出现幻读
- 使用MVCC实现，性能较好
注意：InnoDB通过间隙锁（Gap Lock）在一定程度上防止幻读''',
        
        '串行化': '''串行化（Serializable）是最高的隔离级别。
特点：
- 事务串行执行，完全隔离
- 防止脏读、不可重复读、幻读
- 并发性能最差，数据一致性最好
实现方式：所有操作加排他锁，或快照隔离''',
        
        'MVCC': '''MVCC（Multi-Version Concurrency Control，多版本并发控制）是一种并发控制技术。
原理：
- 每行数据保存多个版本
- 读操作读取数据的快照版本
- 写操作创建新版本
- 通过版本号或时间戳判断可见性
优点：
- 读操作不阻塞写操作
- 写操作不阻塞读操作
- 提高并发性能
应用：MySQL InnoDB、PostgreSQL等''',
        
        '事务的COMMIT和ROLLBACK': '''事务控制语句：
COMMIT：提交事务，使所有修改永久生效
ROLLBACK：回滚事务，撤销所有未提交的修改
SAVEPOINT：设置保存点，可以回滚到指定保存点
语法：
BEGIN TRANSACTION; -- 开始事务
-- SQL操作
SAVEPOINT sp1; -- 设置保存点
-- 更多SQL操作
ROLLBACK TO sp1; -- 回滚到保存点
COMMIT; -- 提交事务''',
    },
    
    # 约束详细知识
    'constraint_details': {
        '主键约束详解': '''主键约束（PRIMARY KEY）是最重要的完整性约束。
特点：
- 唯一标识表中的每一行
- 值不能为空（NOT NULL）
- 值不能重复（UNIQUE）
- 一个表只能有一个主键
- 可以包含一个或多个列（复合主键）
创建方式：
- 列级约束：id INT PRIMARY KEY
- 表级约束：PRIMARY KEY (id) 或 PRIMARY KEY (col1, col2)
注意：主键会自动创建唯一索引''',
        
        '外键约束详解': '''外键约束（FOREIGN KEY）用于维护表之间的关系。
特点：
- 建立表与表之间的关联
- 保证参照完整性
- 可以定义级联操作
创建方式：
FOREIGN KEY (column_name) REFERENCES parent_table(parent_column)
级联操作：
- ON DELETE CASCADE：删除父表记录时自动删除子表相关记录
- ON DELETE SET NULL：删除父表记录时将子表外键设为NULL
- ON UPDATE CASCADE：更新父表主键时自动更新子表外键''',
        
        '唯一约束详解': '''唯一约束（UNIQUE）保证列值的唯一性。
特点：
- 值不能重复
- 可以包含NULL值（但只能有一个NULL）
- 一个表可以有多个唯一约束
- 会自动创建唯一索引
与主键的区别：
- 唯一约束允许NULL，主键不允许
- 一个表只能有一个主键，但可以有多个唯一约束
- 主键用于标识记录，唯一约束用于保证业务唯一性''',
        
        '检查约束详解': '''检查约束（CHECK）用于限制列的取值范围。
语法：CHECK (condition)
示例：
- age INT CHECK (age >= 0 AND age <= 150)
- gender CHAR(1) CHECK (gender IN ('M', 'F'))
- salary DECIMAL CHECK (salary > 0)
注意：
- MySQL 8.0.16之前版本不支持CHECK约束
- 可以用于多列检查：CHECK (col1 > col2)''',
        
        '非空约束详解': '''非空约束（NOT NULL）保证列必须有值。
特点：
- 插入或更新时不能为NULL
- 可以与默认值（DEFAULT）配合使用
- 主键自动包含非空约束
示例：
- name VARCHAR(100) NOT NULL
- created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP''',
        
        '默认值约束': '''默认值约束（DEFAULT）为列指定默认值。
语法：column_name datatype DEFAULT default_value
示例：
- status VARCHAR(20) DEFAULT 'active'
- created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
- is_deleted BOOLEAN DEFAULT FALSE
使用场景：
- 记录创建时间
- 设置默认状态
- 标记删除字段''',
    },
    
    # SQL生成模板
    'sql_templates': {
        '基础查询模板': '''SELECT {columns}
FROM {table}
WHERE {conditions};''',
        
        '聚合查询模板': '''SELECT {group_columns}, {aggregate_functions}
FROM {table}
GROUP BY {group_columns}
HAVING {having_conditions};''',
        
        '多表连接模板': '''SELECT {columns}
FROM {table1}
{join_type} JOIN {table2} ON {join_condition}
{join_type} JOIN {table3} ON {join_condition}
WHERE {conditions};''',
        
        '子查询模板': '''SELECT {columns}
FROM {table}
WHERE {column} {operator} (
    SELECT {subquery_columns}
    FROM {subquery_table}
    WHERE {subquery_conditions}
);''',
        
        '复杂查询模板': '''SELECT {columns}
FROM {main_table}
{join_clauses}
WHERE {where_conditions}
GROUP BY {group_columns}
HAVING {having_conditions}
ORDER BY {order_columns}
LIMIT {limit} OFFSET {offset};''',
        
        # 新增模板
        '插入模板': '''INSERT INTO {table} ({columns})
VALUES ({values});''',
        
        '更新模板': '''UPDATE {table}
SET {set_clause}
WHERE {conditions};''',
        
        '删除模板': '''DELETE FROM {table}
WHERE {conditions};''',
        
        '排序查询模板': '''SELECT {columns}
FROM {table}
ORDER BY {order_columns} {order_direction};
''',
        
        '分页查询模板': '''SELECT {columns}
FROM {table}
LIMIT {limit} OFFSET {offset};''',
        
        '模糊查询模板': '''SELECT {columns}
FROM {table}
WHERE {column} LIKE '%{keyword}%';''',
        
        '范围查询模板': '''SELECT {columns}
FROM {table}
WHERE {column} BETWEEN {start} AND {end};''',
        
        '空值查询模板': '''SELECT {columns}
FROM {table}
WHERE {column} IS {null_condition};''',
        
        '多条件查询模板': '''SELECT {columns}
FROM {table}
WHERE {condition1} {operator} {condition2} {operator} {condition3};''',
        
        '窗口函数模板': '''SELECT {columns}, 
{window_function} OVER (
    PARTITION BY {partition_columns}
    ORDER BY {order_columns}
) AS {alias}
FROM {table};''',
        
        'CTE模板': '''WITH {cte_name} AS (
    SELECT {columns}
    FROM {table}
    WHERE {conditions}
)
SELECT * FROM {cte_name};''',
    },
}


class EnhancedSQLGenerator:
    """增强的SQL生成器"""
    
    def __init__(self):
        self.sql_patterns = {
            'aggregate': [
                (r'统计|计算|多少|数量|个数', 'COUNT'),
                (r'总和|总计|合计|一共', 'SUM'),
                (r'平均|均值', 'AVG'),
                (r'最大|最高|最多', 'MAX'),
                (r'最小|最低|最少', 'MIN'),
            ],
            'group_by': [
                (r'每个|各|按.*分组|分组统计', 'GROUP BY'),
                (r'筛选|过滤分组|分组后', 'HAVING'),
            ],
            'join': [
                (r'内连接|匹配', 'INNER JOIN'),
                (r'左连接|左表所有', 'LEFT JOIN'),
                (r'右连接|右表所有', 'RIGHT JOIN'),
                (r'全连接|所有记录', 'FULL JOIN'),
            ],
            'subquery': [
                (r'比.*高|比.*大|大于.*', '>'),
                (r'比.*低|比.*小|小于.*', '<'),
                (r'在.*中|属于', 'IN'),
                (r'存在|有', 'EXISTS'),
            ],
            'insert': [
                (r'插入|添加|新增|录入', 'INSERT'),
            ],
            'update': [
                (r'更新|修改|更改', 'UPDATE'),
            ],
            'delete': [
                (r'删除|移除', 'DELETE'),
            ],
            'order_by': [
                (r'排序|按.*排序|从.*到.*', 'ORDER BY'),
            ],
            'limit': [
                (r'前.*个|前.*条|限制|只取', 'LIMIT'),
            ],
            'like': [
                (r'包含|含有|模糊|相似', 'LIKE'),
            ],
            'between': [
                (r'在.*和.*之间|介于.*和.*', 'BETWEEN'),
            ],
            'null': [
                (r'为空|为null|无值', 'IS NULL'),
                (r'不为空|不为null|有值', 'IS NOT NULL'),
            ],
        }
        
        # 列名映射（中文到英文）
        self.column_mappings = {
            '姓名': 'name',
            '年龄': 'age',
            '成绩': 'score',
            '课程': 'course',
            '班级': 'class',
            '教师': 'teacher',
            'id': 'id',
            '学生': 'student',
            '学号': 'student_id',
            '课程号': 'course_id',
            '班级号': 'class_id',
            '教师号': 'teacher_id',
        }
        
        # 表名映射（中文到英文）
        self.table_mappings = {
            '学生': 'students',
            '课程': 'courses',
            '成绩': 'scores',
            '班级': 'classes',
            '教师': 'teachers',
        }
        
        # SQL语法检查规则（使用NLP逻辑）
        self.sql_syntax_rules = {
            'select': {
                'required': ['SELECT', 'FROM'],
                'optional': ['WHERE', 'GROUP BY', 'HAVING', 'ORDER BY', 'LIMIT'],
                'order': ['SELECT', 'FROM', 'WHERE', 'GROUP BY', 'HAVING', 'ORDER BY', 'LIMIT'],
            },
            'insert': {
                'required': ['INSERT', 'INTO', 'VALUES'],
                'order': ['INSERT', 'INTO', 'VALUES'],
            },
            'update': {
                'required': ['UPDATE', 'SET'],
                'optional': ['WHERE'],
                'order': ['UPDATE', 'SET', 'WHERE'],
            },
            'delete': {
                'required': ['DELETE', 'FROM'],
                'optional': ['WHERE'],
                'order': ['DELETE', 'FROM', 'WHERE'],
            },
        }
    
    def analyze_question(self, question: str) -> Dict[str, Any]:
        """分析问题，提取SQL生成所需的信息"""
        question_lower = question.lower()
        
        analysis = {
            'sql_type': 'select',  # 默认SELECT类型
            'aggregate_function': None,
            'has_group_by': False,
            'has_having': False,
            'join_type': None,
            'has_subquery': False,
            'has_order_by': False,
            'has_limit': False,
            'has_like': False,
            'has_between': False,
            'has_null': False,
            'tables': [],
            'columns': [],
            'conditions': [],
            'values': [],
            'set_clause': [],
            'order_columns': [],
            'order_direction': 'ASC',
        }
        
        # 检测SQL类型
        for sql_type, patterns in self.sql_patterns.items():
            if sql_type in ['insert', 'update', 'delete']:
                for pattern, keyword in patterns:
                    if re.search(pattern, question):
                        analysis['sql_type'] = sql_type
                        break
                if analysis['sql_type'] != 'select':
                    break
        
        if analysis['sql_type'] == 'select':
            # 检测聚合函数
            for pattern, func in self.sql_patterns['aggregate']:
                if re.search(pattern, question):
                    analysis['aggregate_function'] = func
                    break
            
            # 检测GROUP BY
            for pattern, keyword in self.sql_patterns['group_by']:
                if re.search(pattern, question):
                    if 'HAVING' in keyword:
                        analysis['has_having'] = True
                    else:
                        analysis['has_group_by'] = True
                    break
            
            # 检测连接类型
            for pattern, join_type in self.sql_patterns['join']:
                if re.search(pattern, question):
                    analysis['join_type'] = join_type
                    break
            
            # 检测子查询
            for pattern, operator in self.sql_patterns['subquery']:
                if re.search(pattern, question):
                    analysis['has_subquery'] = True
                    break
            
            # 检测排序
            for pattern, keyword in self.sql_patterns['order_by']:
                if re.search(pattern, question):
                    analysis['has_order_by'] = True
                    # 提取排序方向
                    if '降序' in question or '从大到小' in question or '由高到低' in question:
                        analysis['order_direction'] = 'DESC'
                    break
            
            # 检测限制
            for pattern, keyword in self.sql_patterns['limit']:
                if re.search(pattern, question):
                    analysis['has_limit'] = True
                    break
            
            # 检测模糊查询
            for pattern, keyword in self.sql_patterns['like']:
                if re.search(pattern, question):
                    analysis['has_like'] = True
                    break
            
            # 检测范围查询
            for pattern, keyword in self.sql_patterns['between']:
                if re.search(pattern, question):
                    analysis['has_between'] = True
                    break
            
            # 检测空值查询
            for pattern, keyword in self.sql_patterns['null']:
                if re.search(pattern, question):
                    analysis['has_null'] = True
                    break
        
        # 提取表名
        for chinese_name, english_name in self.table_mappings.items():
            if chinese_name in question or english_name.lower() in question_lower:
                analysis['tables'].append(english_name)
        
        # 提取列名
        for chinese_name, english_name in self.column_mappings.items():
            if chinese_name in question or english_name.lower() in question_lower:
                analysis['columns'].append(english_name)
        
        # 提取条件
        # 提取数值条件
        num_patterns = [
            (r'大于|超过|高于(\d+)', '>'),
            (r'小于|低于|少于(\d+)', '<'),
            (r'等于|是(\d+)', '='),
            (r'大于等于|不少于(\d+)', '>='),
            (r'小于等于|不超过(\d+)', '<='),
        ]
        
        for pattern, operator in num_patterns:
            match = re.search(pattern, question)
            if match and match.group(1):
                value = match.group(1)
                # 尝试识别列名
                for chinese_name, english_name in self.column_mappings.items():
                    if chinese_name in question or english_name.lower() in question_lower:
                        analysis['conditions'].append(f"{english_name} {operator} {value}")
                        break
        
        # 提取字符串条件
        str_pattern = r'(.+?)["\'](.*?)["\']'
        match = re.search(str_pattern, question)
        if match:
            column_name = match.group(1).strip()
            value = match.group(2)
            # 映射列名
            for chinese_name, english_name in self.column_mappings.items():
                if chinese_name in column_name or english_name.lower() in column_name.lower():
                    analysis['conditions'].append(f"{english_name} = '{value}'")
                    break
        
        # 提取UPDATE语句的set子句
        if analysis['sql_type'] == 'update':
            set_pattern = r'将(.+?)改为(.+?)'
            match = re.search(set_pattern, question)
            if match:
                column_name = match.group(1).strip()
                value = match.group(2).strip()
                # 映射列名
                for chinese_name, english_name in self.column_mappings.items():
                    if chinese_name in column_name or english_name.lower() in column_name.lower():
                        # 检测值类型
                        if value.isdigit():
                            analysis['set_clause'].append(f"{english_name} = {value}")
                        else:
                            analysis['set_clause'].append(f"{english_name} = '{value}'")
                        break
        
        # 提取INSERT语句的值
        if analysis['sql_type'] == 'insert':
            # 尝试从问题中提取值
            value_patterns = [
                r'姓名为(.+?)，年龄为(.+)',
                r'(.+?)的年龄是(.+)',
            ]
            for pattern in value_patterns:
                match = re.search(pattern, question)
                if match:
                    values = match.groups()
                    analysis['values'] = list(values)
                    break
        
        # 提取排序列
        if analysis['has_order_by']:
            for chinese_name, english_name in self.column_mappings.items():
                if chinese_name in question or english_name.lower() in question_lower:
                    analysis['order_columns'].append(english_name)
                    break
        
        return analysis
    
    def generate_sql(self, question: str, context: Dict[str, Any] = None) -> str:
        """根据问题生成SQL语句"""
        analysis = self.analyze_question(question)
        
        # 根据分析结果生成SQL
        if analysis['sql_type'] == 'insert':
            sql = self._generate_insert_sql(analysis, question)
        elif analysis['sql_type'] == 'update':
            sql = self._generate_update_sql(analysis, question)
        elif analysis['sql_type'] == 'delete':
            sql = self._generate_delete_sql(analysis, question)
        elif analysis['aggregate_function'] and analysis['has_group_by']:
            sql = self._generate_aggregate_sql(analysis, question)
        elif analysis['join_type']:
            sql = self._generate_join_sql(analysis, question)
        elif analysis['has_subquery']:
            sql = self._generate_subquery_sql(analysis, question)
        else:
            sql = self._generate_basic_sql(analysis, question)
        
        # 检查并修正SQL语法
        syntax_check = self.check_sql_syntax(sql)
        if not syntax_check['syntax_correct']:
            sql = self._fix_sql_syntax(sql, syntax_check)
        
        return sql
    
    def _generate_aggregate_sql(self, analysis: Dict, question: str) -> str:
        """生成聚合查询SQL"""
        func = analysis['aggregate_function']
        
        # 获取表名
        table = analysis['tables'][0] if analysis['tables'] else 'table_name'
        
        # 获取分组列
        group_cols = analysis['columns'] if analysis['columns'] else ['group_column']
        group_col = group_cols[0]
        
        # 获取聚合列
        agg_cols = [col for col in analysis['columns'] if col != group_col]
        agg_col = agg_cols[0] if agg_cols else 'column_name'
        
        # 构建SELECT子句
        select_clause = f"SELECT {group_col}, {func}({agg_col})"
        
        # 构建FROM子句
        from_clause = f"FROM {table}"
        
        # 构建WHERE子句
        where_clause = ""
        if analysis['conditions']:
            where_clause = f"WHERE {' AND '.join(analysis['conditions'])}"
        
        # 构建GROUP BY子句
        group_by_clause = f"GROUP BY {group_col}"
        
        # 构建HAVING子句
        having_clause = ""
        if analysis['has_having']:
            # 尝试提取HAVING条件
            having_match = re.search(r'大于|>(\d+)', question)
            if having_match and having_match.group(1):
                threshold = having_match.group(1)
                having_clause = f"HAVING {func}({agg_col}) > {threshold}"
        
        # 构建ORDER BY子句
        order_by_clause = ""
        if analysis['has_order_by'] and analysis['order_columns']:
            order_col = analysis['order_columns'][0]
            order_by_clause = f"ORDER BY {order_col} {analysis['order_direction']}"
        
        # 组合SQL语句
        sql_parts = [select_clause, from_clause]
        if where_clause:
            sql_parts.append(where_clause)
        sql_parts.append(group_by_clause)
        if having_clause:
            sql_parts.append(having_clause)
        if order_by_clause:
            sql_parts.append(order_by_clause)
        
        sql = '\n'.join(sql_parts) + ';'
        return sql
    
    def _generate_join_sql(self, analysis: Dict, question: str) -> str:
        """生成连接查询SQL"""
        join_type = analysis['join_type']
        
        # 获取表名
        tables = analysis['tables'] if len(analysis['tables']) >= 2 else ['table1', 'table2']
        table1, table2 = tables[0], tables[1] if len(tables) > 1 else 'table2'
        
        # 获取列名
        columns = analysis['columns'] if analysis['columns'] else ['column1', 'column2']
        col1 = columns[0] if columns else 'column1'
        col2 = columns[1] if len(columns) > 1 else 'column2'
        
        # 构建JOIN条件（简单假设使用id字段连接）
        join_condition = f"{table1}.id = {table2}.id"
        
        # 构建SELECT子句
        select_clause = f"SELECT {table1}.{col1}, {table2}.{col2}"
        
        # 构建FROM子句
        from_clause = f"FROM {table1}"
        
        # 构建JOIN子句
        join_clause = f"{join_type} {table2} ON {join_condition}"
        
        # 构建WHERE子句
        where_clause = ""
        if analysis['conditions']:
            where_clause = f"WHERE {' AND '.join(analysis['conditions'])}"
        
        # 组合SQL语句
        sql_parts = [select_clause, from_clause, join_clause]
        if where_clause:
            sql_parts.append(where_clause)
        
        sql = '\n'.join(sql_parts) + ';'
        return sql
    
    def _generate_subquery_sql(self, analysis: Dict, question: str) -> str:
        """生成子查询SQL"""
        # 获取表名
        table = analysis['tables'][0] if analysis['tables'] else 'table1'
        
        # 获取列名
        columns = analysis['columns'] if analysis['columns'] else ['column1']
        col = columns[0]
        
        # 构建SQL语句
        sql = f"""SELECT {col}
FROM {table}
WHERE {col} > (
    SELECT AVG({col}) FROM {table}
);"""
        return sql
    
    def _generate_basic_sql(self, analysis: Dict, question: str) -> str:
        """生成基础查询SQL"""
        # 获取表名
        table = analysis['tables'][0] if analysis['tables'] else 'table_name'
        
        # 获取列名
        columns = analysis['columns'] if analysis['columns'] else ['column1', 'column2']
        select_cols = ', '.join(columns) if columns else '*'
        
        # 构建WHERE子句
        where_clause = ""
        if analysis['conditions']:
            where_clause = f"WHERE {' AND '.join(analysis['conditions'])}"
        
        # 构建ORDER BY子句
        order_by_clause = ""
        if analysis['has_order_by'] and analysis['order_columns']:
            order_col = analysis['order_columns'][0]
            order_by_clause = f"ORDER BY {order_col} {analysis['order_direction']}"
        
        # 构建LIMIT子句
        limit_clause = ""
        if analysis['has_limit']:
            # 尝试提取限制数量
            limit_match = re.search(r'前(\d+)个|前(\d+)条', question)
            if limit_match and limit_match.group(1):
                limit = limit_match.group(1)
                limit_clause = f"LIMIT {limit}"
            else:
                limit_clause = "LIMIT 10"
        
        # 组合SQL语句
        sql_parts = [f"SELECT {select_cols}", f"FROM {table}"]
        if where_clause:
            sql_parts.append(where_clause)
        if order_by_clause:
            sql_parts.append(order_by_clause)
        if limit_clause:
            sql_parts.append(limit_clause)
        
        sql = '\n'.join(sql_parts) + ';'
        return sql
    
    def _generate_insert_sql(self, analysis: Dict, question: str) -> str:
        """生成插入SQL"""
        # 获取表名
        table = analysis['tables'][0] if analysis['tables'] else 'table_name'
        
        # 获取列名和值
        columns = analysis['columns'] if analysis['columns'] else ['column1', 'column2', 'column3']
        values = analysis['values'] if analysis['values'] else ['value1', 'value2', 'value3']
        
        # 确保列数和值数匹配
        if len(values) < len(columns):
            values.extend(['value'] * (len(columns) - len(values)))
        elif len(values) > len(columns):
            values = values[:len(columns)]
        
        # 处理值的类型
        processed_values = []
        for value in values:
            if value.isdigit():
                processed_values.append(value)
            else:
                processed_values.append(f"'{value}'")
        
        # 构建SQL语句
        sql = f"""INSERT INTO {table} ({', '.join(columns)})
VALUES ({', '.join(processed_values)});"""
        return sql
    
    def _generate_update_sql(self, analysis: Dict, question: str) -> str:
        """生成更新SQL"""
        # 获取表名
        table = analysis['tables'][0] if analysis['tables'] else 'table_name'
        
        # 获取SET子句
        set_clause = ', '.join(analysis['set_clause']) if analysis['set_clause'] else 'column1 = value1, column2 = value2'
        
        # 获取WHERE子句
        where_clause = "WHERE " + ' AND '.join(analysis['conditions']) if analysis['conditions'] else "WHERE id = 1"
        
        # 构建SQL语句
        sql = f"""UPDATE {table}
SET {set_clause}
{where_clause};"""
        return sql
    
    def _generate_delete_sql(self, analysis: Dict, question: str) -> str:
        """生成删除SQL"""
        # 获取表名
        table = analysis['tables'][0] if analysis['tables'] else 'table_name'
        
        # 获取WHERE子句
        where_clause = "WHERE " + ' AND '.join(analysis['conditions']) if analysis['conditions'] else "WHERE id = 1"
        
        # 构建SQL语句
        sql = f"""DELETE FROM {table}
{where_clause};"""
        return sql
    
    def _fix_sql_syntax(self, sql: str, syntax_check: Dict) -> str:
        """修正SQL语法错误"""
        # 检查并添加分号
        if not sql.strip().endswith(';'):
            sql += ';'
        
        # 检查括号匹配
        open_parens = sql.count('(')
        close_parens = sql.count(')')
        if open_parens > close_parens:
            sql += ')' * (open_parens - close_parens)
        elif close_parens > open_parens:
            # 这种情况比较复杂，简单处理
            sql = sql.replace('))', ')')
        
        # 检查必需关键字
        sql_upper = sql.upper()
        sql_type = syntax_check.get('sql_type', 'select')
        rules = self.sql_syntax_rules.get(sql_type, {})
        required = rules.get('required', [])
        
        # 对于UPDATE和DELETE语句，确保有WHERE子句（如果没有，添加一个默认的）
        if sql_type in ['update', 'delete'] and 'WHERE' not in sql_upper:
            if sql_type == 'update':
                # 在SET子句后添加WHERE子句
                if 'SET' in sql_upper:
                    parts = sql.split('SET')
                    if len(parts) == 2:
                        set_part, rest = parts[1].split(';')[0], parts[1].split(';')[1:] if len(parts[1].split(';')) > 1 else []
                        sql = f"{parts[0]}SET{set_part} WHERE id = 1;{';'.join(rest)}"
            elif sql_type == 'delete':
                # 在FROM子句后添加WHERE子句
                if 'FROM' in sql_upper:
                    parts = sql.split('FROM')
                    if len(parts) == 2:
                        from_part, rest = parts[1].split(';')[0], parts[1].split(';')[1:] if len(parts[1].split(';')) > 1 else []
                        sql = f"{parts[0]}FROM{from_part} WHERE id = 1;{';'.join(rest)}"
        
        return sql
    
    def check_sql_syntax(self, sql: str) -> Dict[str, Any]:
        """使用NLP逻辑检查SQL语法
        
        Args:
            sql: SQL语句
            
        Returns:
            Dict: 语法检查结果
        """
        sql_upper = sql.upper()
        tokens = re.findall(r'\b\w+\b', sql_upper)
        
        # 识别SQL类型
        sql_type = 'select'
        if 'INSERT' in tokens:
            sql_type = 'insert'
        elif 'UPDATE' in tokens:
            sql_type = 'update'
        elif 'DELETE' in tokens:
            sql_type = 'delete'
        
        # 获取语法规则
        rules = self.sql_syntax_rules.get(sql_type, {})
        
        # 检查必需关键字
        required = rules.get('required', [])
        missing_required = [keyword for keyword in required if keyword not in tokens]
        
        # 检查语法顺序
        order = rules.get('order', [])
        token_positions = {token: i for i, token in enumerate(tokens) if token in order}
        
        # 检查顺序是否正确
        order_correct = True
        last_pos = -1
        for keyword in order:
            if keyword in token_positions:
                if token_positions[keyword] < last_pos:
                    order_correct = False
                    break
                last_pos = token_positions[keyword]
        
        # 检查基本语法结构
        syntax_correct = True
        errors = []
        
        if missing_required:
            syntax_correct = False
            errors.append(f"缺少必需关键字: {', '.join(missing_required)}")
        
        if not order_correct:
            syntax_correct = False
            errors.append(f"语法顺序错误，正确顺序应为: {' -> '.join(order)}")
        
        # 检查SELECT语句的特殊规则
        if sql_type == 'select':
            if 'GROUP BY' in tokens and 'HAVING' not in tokens:
                # 检查HAVING是否在GROUP BY之后
                if 'HAVING' in tokens:
                    if token_positions.get('HAVING', -1) < token_positions.get('GROUP BY', -1):
                        syntax_correct = False
                        errors.append("HAVING子句必须在GROUP BY之后")
        
        # 检查括号匹配
        open_parens = sql.count('(')
        close_parens = sql.count(')')
        if open_parens != close_parens:
            syntax_correct = False
            errors.append(f"括号不匹配: 有 {open_parens} 个左括号，{close_parens} 个右括号")
        
        # 检查分号
        if not sql.strip().endswith(';'):
            syntax_correct = False
            errors.append("SQL语句必须以分号结尾")
        
        return {
            'syntax_correct': syntax_correct,
            'errors': errors,
            'sql_type': sql_type,
            'missing_required': missing_required,
            'order_correct': order_correct,
        }


class EnhancedVectorRetriever:
    """增强的向量检索器"""
    
    def __init__(self, retriever):
        self.retriever = retriever
        self.concept_weights = {
            '聚合函数': ['COUNT', 'SUM', 'AVG', 'MAX', 'MIN', '聚合', '统计'],
            '事务': ['事务', 'ACID', '隔离级别', '脏读', '不可重复读', '幻读', '锁'],
            '约束': ['约束', '主键', '外键', '唯一', '检查', '非空', '默认值'],
            '规范化': ['范式', '1NF', '2NF', '3NF', 'BCNF', '规范化', '函数依赖'],
            '索引': ['索引', 'B树', '哈希', 'index'],
            '连接': ['JOIN', '连接', '内连接', '外连接', '左连接', '右连接'],
        }
    
    def extract_concepts(self, question: str) -> List[str]:
        """从问题中提取概念"""
        question_lower = question.lower()
        concepts = []
        
        for concept, keywords in self.concept_weights.items():
            for keyword in keywords:
                if keyword.lower() in question_lower:
                    concepts.append(concept)
                    break
        
        return concepts
    
    def multi_concept_search(self, question: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """多概念联合检索"""
        concepts = self.extract_concepts(question)
        
        if not concepts:
            # 单概念检索
            return self.retriever.retrieve(question, top_k=top_k)
        
        # 多概念检索
        all_results = []
        concept_queries = []
        
        # 为每个概念生成查询
        for concept in concepts:
            keywords = self.concept_weights.get(concept, [concept])
            concept_query = ' '.join(keywords)
            concept_queries.append((concept, concept_query))
        
        # 检索每个概念
        for concept, query in concept_queries:
            results = self.retriever.retrieve(query, top_k=top_k)
            for result in results:
                result['concept'] = concept
                result['concept_weight'] = 1.0 / len(concepts)
                all_results.append(result)
        
        # 去重并重新排序
        seen_content = set()
        unique_results = []
        
        for result in all_results:
            content = result.get('content', '')
            if content not in seen_content:
                seen_content.add(content)
                unique_results.append(result)
        
        # 按分数排序
        unique_results.sort(key=lambda x: x.get('score', 0), reverse=True)
        
        return unique_results[:top_k]
    
    def enhanced_search(self, question: str, top_k: int = 3, 
                       question_keywords: List[str] = None) -> List[Dict[str, Any]]:
        """增强检索 - 结合多概念检索和关键词匹配"""
        start_time = time.time()
        
        # 多概念检索
        results = self.multi_concept_search(question, top_k=top_k * 2)
        
        # 关键词匹配增强
        if question_keywords:
            for result in results:
                content = result.get('content', '').lower()
                match_count = sum(1 for kw in question_keywords if kw.lower() in content)
                keyword_boost = match_count * 0.1
                result['score'] = result.get('score', 0) + keyword_boost
                result['keyword_match'] = match_count
        
        # 重新排序
        results.sort(key=lambda x: x.get('score', 0), reverse=True)
        
        elapsed_time = time.time() - start_time
        print(f"  增强检索耗时: {elapsed_time:.4f}秒, 检索到 {len(results)} 条结果")
        
        return results[:top_k]


class PerformanceOptimizer:
    """性能优化器"""
    
    def __init__(self):
        self.cache = {}
        self.cache_max_size = 100
        self.cache_ttl = 3600  # 1小时
    
    def get_cached_result(self, key: str) -> Optional[Any]:
        """获取缓存结果"""
        if key in self.cache:
            result, timestamp = self.cache[key]
            if time.time() - timestamp < self.cache_ttl:
                return result
            else:
                del self.cache[key]
        return None
    
    def set_cached_result(self, key: str, result: Any):
        """设置缓存结果"""
        # 清理过期缓存
        self._clean_expired_cache()
        
        # 如果缓存已满，删除最早的条目
        if len(self.cache) >= self.cache_max_size:
            oldest_key = min(self.cache.keys(), key=lambda k: self.cache[k][1])
            del self.cache[oldest_key]
        
        self.cache[key] = (result, time.time())
    
    def _clean_expired_cache(self):
        """清理过期缓存"""
        current_time = time.time()
        expired_keys = [k for k, (r, t) in self.cache.items() 
                       if current_time - t > self.cache_ttl]
        for key in expired_keys:
            del self.cache[key]
    
    def generate_cache_key(self, question: str, top_k: int) -> str:
        """生成缓存键"""
        return f"{question}_{top_k}"


# 导出增强功能
def get_enhanced_knowledge() -> Dict[str, str]:
    """获取增强的知识库"""
    enhanced = {}
    for category, items in ENHANCED_KNOWLEDGE.items():
        if isinstance(items, dict):
            enhanced.update(items)
    return enhanced


def merge_with_builtin_knowledge(builtin_knowledge: Dict) -> Dict:
    """将增强知识合并到内置知识库"""
    enhanced = get_enhanced_knowledge()
    
    # 合并到database_concepts类别
    if 'database_concepts' not in builtin_knowledge:
        builtin_knowledge['database_concepts'] = {}
    
    builtin_knowledge['database_concepts'].update(enhanced)
    
    return builtin_knowledge
