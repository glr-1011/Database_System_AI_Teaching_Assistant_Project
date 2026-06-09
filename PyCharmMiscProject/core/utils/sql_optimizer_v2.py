"""
SQLOptimizer V2.0 - 增强版SQL优化器

基于MySQL教学材料构建的全面SQL优化和学习平台
支持：
- 基础SQL语法分析和优化
- MySQL 8.0新特性支持（窗口函数、CTE等）
- 高级复杂度计算和性能分析
- 知识点映射和教学集成
- 练习题生成和学习路径推荐

作者：AI Assistant
版本：2.0.0
"""

from typing import List, Dict, Optional, Any, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum
import re
import json
from datetime import datetime


class SQLType(Enum):
    """SQL语句类型枚举"""
    SELECT = "SELECT"
    INSERT = "INSERT"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    CREATE = "CREATE"
    DROP = "DROP"
    ALTER = "ALTER"
    UNKNOWN = "UNKNOWN"


class JoinType(Enum):
    """JOIN类型枚举"""
    INNER = "INNER JOIN"
    LEFT = "LEFT JOIN"
    RIGHT = "RIGHT JOIN"
    FULL = "FULL JOIN"
    CROSS = "CROSS JOIN"
    NATURAL = "NATURAL JOIN"


class SubqueryType(Enum):
    """子查询类型枚举"""
    UNCORRELATED = "不相关子查询"
    CORRELATED = "相关子查询"
    SCALAR = "标量子查询"
    ROW = "行子查询"
    TABLE = "表子查询"


@dataclass
class SQLIssue:
    """SQL问题定义"""
    type: str
    description: str
    severity: str  # 'high', 'medium', 'low'
    chapter: str  # 关联的材料章节
    line_number: Optional[int] = None
    suggestion: Optional[str] = None


@dataclass
class OptimizationSuggestion:
    """优化建议定义"""
    type: str
    description: str
    example: str
    benefit: str  # 预期收益
    chapter: str  # 关联的材料章节
    difficulty: str  # 'easy', 'medium', 'hard'


@dataclass
class KnowledgePoint:
    """知识点定义"""
    chapter: str
    section: str
    concept: str
    description: str
    material_file: str
    exercise_file: Optional[str] = None
    key_points: List[str] = field(default_factory=list)


@dataclass
class ComplexityMetrics:
    """复杂度指标"""
    base_score: int = 0
    join_weight: int = 0
    subquery_weight: int = 0
    aggregation_weight: int = 0
    window_function_weight: int = 0
    data_volume_factor: float = 1.0
    index_utilization: float = 1.0
    total_score: int = 0
    level: str = "简单"  # '简单', '中等', '复杂', '极复杂'


# ============================================================================
# 性能模式识别规则库（基于材料第04、06、08、09章）
# ============================================================================

PERFORMANCE_PATTERNS_V2 = {
    # 第03章 - 基础SELECT语句
    'select_star': {
        'pattern': r'SELECT\s+\*\s+FROM',
        'issue': '使用SELECT * 会查询所有列，增加I/O开销和网络传输',
        'severity': 'medium',
        'chapter': '第03章_基本的SELECT语句'
    },
    'missing_alias': {
        'pattern': r'SELECT\s+\w+\.\w+\s*,',
        'issue': '多表查询时建议为表和列添加别名，提高可读性',
        'severity': 'low',
        'chapter': '第03章_基本的SELECT语句'
    },
    
    # 第04章 - 运算符
    'null_comparison': {
        'pattern': r'[=<>!]+\s*NULL\b',
        'issue': '使用 = NULL 或 != NULL 比较NULL值永远返回NULL，应使用 IS NULL 或 IS NOT NULL',
        'severity': 'high',
        'chapter': '第04章_运算符'
    },
    'implicit_conversion': {
        'pattern': r'\w+\s*=\s*[\'"]\d+[\'"]',
        'issue': '字符串和数值隐式转换可能导致索引失效',
        'severity': 'medium',
        'chapter': '第04章_运算符'
    },
    'leading_wildcard': {
        'pattern': r'LIKE\s+[\'"]%[^\'"]*[\'"]',
        'issue': '前导通配符(%)会导致全表扫描，无法使用索引',
        'severity': 'high',
        'chapter': '第04章_运算符'
    },
    'not_in_null': {
        'pattern': r'NOT\s+IN\s*\(',
        'issue': 'NOT IN 子查询返回NULL时结果为空，建议使用 NOT EXISTS',
        'severity': 'high',
        'chapter': '第04章_运算符'
    },
    
    # 第05章 - 排序与分页
    'large_offset': {
        'pattern': r'LIMIT\s+\d{4,}\s*,',
        'issue': '大偏移量分页性能差，建议使用覆盖索引或延迟关联',
        'severity': 'medium',
        'chapter': '第05章_排序与分页'
    },
    'order_by_no_index': {
        'pattern': r'ORDER\s+BY\s+\w+',
        'issue': 'ORDER BY 无索引可能导致文件排序(filesort)',
        'severity': 'medium',
        'chapter': '第05章_排序与分页'
    },
    
    # 第06章 - 多表查询
    'cartesian_product': {
        'pattern': r'FROM\s+\w+\s*,\s*\w+\s*(?!.*WHERE|.*JOIN)',
        'issue': '缺少连接条件的笛卡尔积会产生大量数据，性能极差',
        'severity': 'high',
        'chapter': '第06章_多表查询'
    },
    'old_join_syntax': {
        'pattern': r'FROM\s+\w+\s*,\s*\w+\s+WHERE',
        'issue': 'SQL92的旧连接语法可读性差，建议使用SQL99的JOIN语法',
        'severity': 'low',
        'chapter': '第06章_多表查询'
    },
    'unnecessary_distinct': {
        'pattern': r'UNION\s+(?!ALL)',
        'issue': 'UNION会去重，如果确定无重复数据应使用UNION ALL提高性能',
        'severity': 'medium',
        'chapter': '第06章_多表查询'
    },
    'implicit_join': {
        'pattern': r'WHERE\s+.*=.*AND.*=',
        'issue': '多条件连接建议使用显式JOIN语法',
        'severity': 'low',
        'chapter': '第06章_多表查询'
    },
    
    # 第07章 - 单行函数
    'function_on_indexed_column': {
        'pattern': r'WHERE\s+(UPPER|LOWER|CONCAT|SUBSTR|LEFT|RIGHT)\s*\([^)]+\)\s*=',
        'issue': '对索引列使用函数会导致索引失效',
        'severity': 'high',
        'chapter': '第07章_单行函数'
    },
    
    # 第08章 - 聚合函数
    'count_star_vs_count_column': {
        'pattern': r'COUNT\s*\(\s*\w+\s*\)',
        'issue': 'COUNT(字段)不统计NULL，COUNT(*)统计所有行，根据需求选择',
        'severity': 'low',
        'chapter': '第08章_聚合函数'
    },
    'having_without_group_by': {
        'pattern': r'HAVING\s+(?!.*GROUP\s+BY)',
        'issue': 'HAVING通常应与GROUP BY一起使用',
        'severity': 'medium',
        'chapter': '第08章_聚合函数'
    },
    'group_by_no_index': {
        'pattern': r'GROUP\s+BY\s+\w+',
        'issue': 'GROUP BY无索引可能导致临时表和文件排序',
        'severity': 'medium',
        'chapter': '第08章_聚合函数'
    },
    'aggregate_in_where': {
        'pattern': r'WHERE\s+.*(?:COUNT|SUM|AVG|MAX|MIN)\s*\(',
        'issue': 'WHERE子句不能使用聚合函数，应使用HAVING',
        'severity': 'high',
        'chapter': '第08章_聚合函数'
    },
    
    # 第09章 - 子查询
    'correlated_subquery': {
        'pattern': r'WHERE\s+\w+\s*=\s*\(\s*SELECT[^)]+WHERE[^)]+\w+\s*=\s*\w+',
        'issue': '相关子查询可能性能较差，考虑使用JOIN替代',
        'severity': 'medium',
        'chapter': '第09章_子查询'
    },
    'in_with_large_subquery': {
        'pattern': r'\w+\s+IN\s*\(\s*SELECT',
        'issue': 'IN子查询数据量大时性能差，建议使用EXISTS或JOIN',
        'severity': 'medium',
        'chapter': '第09章_子查询'
    },
    'select_in_select': {
        'pattern': r'SELECT\s+.*\(\s*SELECT',
        'issue': 'SELECT子句中的子查询可能导致性能问题',
        'severity': 'medium',
        'chapter': '第09章_子查询'
    },
    'not_exists_opportunity': {
        'pattern': r'NOT\s+IN\s*\(\s*SELECT',
        'issue': 'NOT IN子查询建议使用NOT EXISTS替代，特别是有NULL值时',
        'severity': 'high',
        'chapter': '第09章_子查询'
    },
    
    # 第12章 - 数据类型
    'select_decimal_calculation': {
        'pattern': r'SELECT\s+.*\d+\.\d+.*\+.*\d+\.\d+',
        'issue': '浮点数计算可能有精度问题，建议使用DECIMAL',
        'severity': 'medium',
        'chapter': '第12章_MySQL数据类型精讲'
    },
    
    # 第13章 - 约束
    'missing_primary_key': {
        'pattern': r'CREATE\s+TABLE\s+\w+\s*\([^)]+\)(?!.*PRIMARY\s+KEY)',
        'issue': '表缺少主键约束，建议添加主键',
        'severity': 'medium',
        'chapter': '第13章_约束'
    },
    
    # 第18章 - MySQL 8.0新特性
    'window_function_opportunity': {
        'pattern': r'GROUP\s+BY.*ORDER\s+BY',
        'issue': '排名或分组排序场景可以考虑使用窗口函数',
        'severity': 'low',
        'chapter': '第18章_MySQL8.0的其它新特性'
    },
}


# ============================================================================
# 优化规则库
# ============================================================================

OPTIMIZATION_RULES_V2 = {
    # 第03章
    'select_star': {
        'issue': '使用SELECT * 会查询所有列，增加I/O开销',
        'suggestion': '只查询需要的列，避免不必要的数据传输',
        'example': 'SELECT employee_id, last_name FROM employees',
        'benefit': '减少网络传输和内存使用',
        'chapter': '第03章_基本的SELECT语句',
        'difficulty': 'easy'
    },
    
    # 第04章
    'null_comparison': {
        'issue': '错误的NULL值比较',
        'suggestion': '使用 IS NULL 或 IS NOT NULL 进行NULL值判断',
        'example': 'WHERE commission_pct IS NULL',
        'benefit': '确保正确的NULL值判断',
        'chapter': '第04章_运算符',
        'difficulty': 'easy'
    },
    'leading_wildcard': {
        'issue': '前导通配符导致全表扫描',
        'suggestion': '避免使用前导%，或使用全文索引',
        'example': "WHERE last_name LIKE 'Smith%'",
        'benefit': '可以使用索引，大幅提升查询性能',
        'chapter': '第04章_运算符',
        'difficulty': 'medium'
    },
    
    # 第05章
    'large_offset': {
        'issue': '大偏移量分页性能差',
        'suggestion': '使用覆盖索引或延迟关联优化分页',
        'example': 'SELECT * FROM table INNER JOIN (SELECT id FROM table ORDER BY id LIMIT 10000, 10) AS tmp USING(id)',
        'benefit': '分页性能提升10-100倍',
        'chapter': '第05章_排序与分页',
        'difficulty': 'hard'
    },
    
    # 第06章
    'cartesian_product': {
        'issue': '笛卡尔积导致数据爆炸',
        'suggestion': '添加连接条件或使用JOIN语法',
        'example': 'SELECT * FROM employees e JOIN departments d ON e.department_id = d.department_id',
        'benefit': '避免大量无用数据',
        'chapter': '第06章_多表查询',
        'difficulty': 'easy'
    },
    'unnecessary_distinct': {
        'issue': 'UNION去重开销大',
        'suggestion': '确定无重复时使用UNION ALL',
        'example': 'SELECT col1 FROM table1 UNION ALL SELECT col1 FROM table2',
        'benefit': '避免去重操作，提升性能',
        'chapter': '第06章_多表查询',
        'difficulty': 'easy'
    },
    
    # 第07章
    'function_on_indexed_column': {
        'issue': '函数导致索引失效',
        'suggestion': '避免对索引列使用函数，或使用函数索引(MySQL 8.0)',
        'example': 'WHERE last_name = "SMITH" 而不是 WHERE UPPER(last_name) = "SMITH"',
        'benefit': '恢复索引使用，提升查询性能',
        'chapter': '第07章_单行函数',
        'difficulty': 'medium'
    },
    
    # 第08章
    'group_by_no_index': {
        'issue': 'GROUP BY无索引',
        'suggestion': '为GROUP BY列创建索引',
        'example': 'CREATE INDEX idx_dept_id ON employees(department_id)',
        'benefit': '避免临时表和文件排序',
        'chapter': '第08章_聚合函数',
        'difficulty': 'medium'
    },
    'aggregate_in_where': {
        'issue': 'WHERE子句使用聚合函数',
        'suggestion': '使用HAVING子句过滤聚合结果',
        'example': 'GROUP BY department_id HAVING AVG(salary) > 5000',
        'benefit': '正确的SQL语法和逻辑',
        'chapter': '第08章_聚合函数',
        'difficulty': 'easy'
    },
    
    # 第09章
    'correlated_subquery': {
        'issue': '相关子查询性能差',
        'suggestion': '使用JOIN替代相关子查询',
        'example': 'SELECT e.* FROM employees e JOIN (SELECT department_id, AVG(salary) avg_sal FROM employees GROUP BY department_id) d ON e.department_id = d.department_id WHERE e.salary > d.avg_sal',
        'benefit': '通常性能提升50-200%',
        'chapter': '第09章_子查询',
        'difficulty': 'hard'
    },
    'not_exists_opportunity': {
        'issue': 'NOT IN子查询问题',
        'suggestion': '使用NOT EXISTS替代NOT IN',
        'example': 'WHERE NOT EXISTS (SELECT 1 FROM departments d WHERE e.department_id = d.department_id)',
        'benefit': '正确处理NULL值，通常性能更好',
        'chapter': '第09章_子查询',
        'difficulty': 'medium'
    },
    
    # 第12章
    'decimal_precision': {
        'issue': '浮点数精度问题',
        'suggestion': '使用DECIMAL类型存储精确数值',
        'example': 'salary DECIMAL(10,2) 而不是 salary DOUBLE',
        'benefit': '确保数值精度，避免计算误差',
        'chapter': '第12章_MySQL数据类型精讲',
        'difficulty': 'easy'
    },
    
    # 第13章
    'missing_primary_key': {
        'issue': '表缺少主键',
        'suggestion': '为表添加主键约束',
        'example': 'CREATE TABLE employees (id INT PRIMARY KEY AUTO_INCREMENT, ...)',
        'benefit': '数据完整性，聚簇索引，性能优化',
        'chapter': '第13章_约束',
        'difficulty': 'easy'
    },
    
    # 第18章
    'window_function_opportunity': {
        'issue': '可以使用窗口函数简化查询',
        'suggestion': '使用窗口函数替代自连接或子查询',
        'example': 'SELECT employee_id, salary, RANK() OVER (ORDER BY salary DESC) as rank FROM employees',
        'benefit': '代码简洁，性能通常更好',
        'chapter': '第18章_MySQL8.0的其它新特性',
        'difficulty': 'hard'
    },
}


# ============================================================================
# 知识点映射库
# ============================================================================

KNOWLEDGE_BASE_V2 = {
    'select_star': {
        'chapter': '第03章_基本的SELECT语句',
        'section': '基本的SELECT语句',
        'concept': '只查询需要的列',
        'description': '使用SELECT *会查询所有列，增加I/O开销。应该明确指定需要的列。',
        'key_points': [
            'SELECT * 会查询所有列',
            '增加网络传输和内存使用',
            '应该明确指定需要的列',
            '可以使用列别名提高可读性'
        ]
    },
    'null_comparison': {
        'chapter': '第04章_运算符',
        'section': '比较运算符',
        'concept': 'NULL值的比较',
        'description': 'NULL = NULL 永远返回NULL，应该使用 IS NULL 或 IS NOT NULL',
        'key_points': [
            'NULL不等于任何值，包括NULL本身',
            '使用 = NULL 永远返回NULL',
            '应该使用 IS NULL 或 IS NOT NULL',
            '<=> 是安全等于运算符，可以比较NULL'
        ]
    },
    'leading_wildcard': {
        'chapter': '第04章_运算符',
        'section': 'LIKE运算符',
        'concept': '模糊查询优化',
        'description': '前导通配符会导致全表扫描，无法使用索引',
        'key_points': [
            '% 代表任意多个字符',
            '_ 代表单个字符',
            '前导% 导致全表扫描',
            '应该避免前导%，或使用全文索引'
        ]
    },
    'cartesian_product': {
        'chapter': '第06章_多表查询',
        'section': '多表查询基础',
        'concept': '笛卡尔积问题',
        'description': '缺少连接条件会导致笛卡尔积，产生大量无用数据',
        'key_points': [
            'n个表查询需要至少n-1个连接条件',
            '笛卡尔积会导致数据爆炸',
            '应该使用JOIN语法',
            'SQL99 JOIN语法更清晰'
        ]
    },
    'correlated_subquery': {
        'chapter': '第09章_子查询',
        'section': '相关子查询',
        'concept': '相关子查询优化',
        'description': '相关子查询对外部查询的每一行都执行一次，性能较差',
        'key_points': [
            '相关子查询依赖外部查询',
            '每行外部查询都执行一次子查询',
            '通常可以用JOIN替代',
            'EXISTS通常是相关子查询'
        ]
    },
    'window_function_opportunity': {
        'chapter': '第18章_MySQL8.0的其它新特性',
        'section': '窗口函数',
        'concept': '窗口函数',
        'description': '窗口函数可以简化排名、累计求和等复杂查询',
        'key_points': [
            'ROW_NUMBER() 行号',
            'RANK() 排名（跳跃）',
            'DENSE_RANK() 排名（连续）',
            'OVER() 定义窗口',
            'PARTITION BY 分组',
            'ORDER BY 排序'
        ]
    },
}


class MySQL8FeaturesAnalyzer:
    """MySQL 8.0新特性分析器"""
    
    WINDOW_FUNCTIONS = [
        'ROW_NUMBER', 'RANK', 'DENSE_RANK', 'NTILE',
        'LAG', 'LEAD', 'FIRST_VALUE', 'LAST_VALUE',
        'SUM', 'AVG', 'COUNT', 'MAX', 'MIN'
    ]
    
    def __init__(self):
        self.window_function_pattern = re.compile(
            r'\b(' + '|'.join(self.WINDOW_FUNCTIONS) + r')\s*\([^)]*\)\s+OVER\s*\(',
            re.IGNORECASE
        )
        self.cte_pattern = re.compile(
            r'\bWITH\s+(?:RECURSIVE\s+)?\w+\s+AS\s*\(',
            re.IGNORECASE
        )
        self.window_clause_pattern = re.compile(
            r'WINDOW\s+\w+\s+AS\s*\(',
            re.IGNORECASE
        )
    
    def detect_window_functions(self, sql: str) -> List[Dict[str, Any]]:
        """检测窗口函数的使用"""
        matches = self.window_function_pattern.finditer(sql)
        window_funcs = []
        
        for match in matches:
            func_name = match.group(1).upper()
            window_funcs.append({
                'function': func_name,
                'position': match.start(),
                'type': self._classify_window_function(func_name)
            })
        
        return window_funcs
    
    def _classify_window_function(self, func_name: str) -> str:
        """分类窗口函数"""
        ranking_funcs = ['ROW_NUMBER', 'RANK', 'DENSE_RANK', 'NTILE']
        analytic_funcs = ['LAG', 'LEAD', 'FIRST_VALUE', 'LAST_VALUE']
        aggregate_funcs = ['SUM', 'AVG', 'COUNT', 'MAX', 'MIN']
        
        if func_name in ranking_funcs:
            return 'ranking'
        elif func_name in analytic_funcs:
            return 'analytic'
        elif func_name in aggregate_funcs:
            return 'aggregate'
        else:
            return 'unknown'
    
    def detect_cte(self, sql: str) -> List[Dict[str, Any]]:
        """检测CTE的使用"""
        matches = self.cte_pattern.finditer(sql)
        ctes = []
        
        for match in matches:
            ctes.append({
                'type': 'CTE',
                'position': match.start(),
                'is_recursive': 'RECURSIVE' in match.group(0).upper()
            })
        
        return ctes
    
    def suggest_window_function(self, sql: str) -> Optional[Dict[str, Any]]:
        """建议使用窗口函数的场景"""
        suggestions = []
        sql_upper = sql.upper()
        
        # 排名场景
        if re.search(r'GROUP\s+BY.*ORDER\s+BY.*COUNT|RANK', sql_upper):
            suggestions.append({
                'scenario': '排名',
                'suggestion': '使用 RANK() 或 DENSE_RANK() 窗口函数',
                'example': 'SELECT employee_id, salary, RANK() OVER (ORDER BY salary DESC) as rank FROM employees',
                'benefit': '代码简洁，性能更好'
            })
        
        # 累计求和
        if re.search(r'SUM.*GROUP\s+BY|累计', sql_upper):
            suggestions.append({
                'scenario': '累计求和',
                'suggestion': '使用 SUM() OVER() 窗口函数',
                'example': 'SELECT employee_id, salary, SUM(salary) OVER (ORDER BY hire_date) as cumulative FROM employees',
                'benefit': '避免自连接，性能提升'
            })
        
        # 移动平均
        if re.search(r'AVG.*GROUP\s+BY|平均', sql_upper):
            suggestions.append({
                'scenario': '移动平均',
                'suggestion': '使用 AVG() OVER() 窗口函数',
                'example': 'SELECT date, value, AVG(value) OVER (ORDER BY date ROWS 6 PRECEDING) as moving_avg FROM sales',
                'benefit': '简化计算逻辑'
            })
        
        # 行间比较
        if re.search(r'自连接|LAG|LEAD|上一行|下一行', sql_upper):
            suggestions.append({
                'scenario': '行间比较',
                'suggestion': '使用 LAG() 或 LEAD() 窗口函数',
                'example': 'SELECT date, value, LAG(value, 1) OVER (ORDER BY date) as prev_value FROM sales',
                'benefit': '替代自连接，性能更好'
            })
        
        return suggestions[0] if suggestions else None
    
    def analyze_mysql8_features(self, sql: str) -> Dict[str, Any]:
        """分析MySQL 8.0特性的使用情况"""
        return {
            'window_functions': self.detect_window_functions(sql),
            'ctes': self.detect_cte(sql),
            'suggestions': self.suggest_window_function(sql),
            'uses_common_table_expression': bool(self.cte_pattern.search(sql)),
            'uses_window_functions': bool(self.window_function_pattern.search(sql))
        }


class AdvancedComplexityCalculator:
    """高级复杂度计算器"""
    
    JOIN_WEIGHTS = {
        'INNER JOIN': 1,
        'LEFT JOIN': 2,
        'RIGHT JOIN': 2,
        'FULL JOIN': 3,
        'CROSS JOIN': 5,
        'NATURAL JOIN': 2
    }
    
    SUBQUERY_WEIGHTS = {
        'uncorrelated': 3,
        'correlated': 5,
        'scalar': 2,
        'row': 2,
        'table': 3
    }
    
    def __init__(self):
        self.mysql8_analyzer = MySQL8FeaturesAnalyzer()
    
    def calculate(self, sql: str, table_stats: Optional[Dict] = None) -> ComplexityMetrics:
        """计算SQL复杂度"""
        sql_upper = sql.upper()
        
        # 基础分数
        base_score = 0
        
        # JOIN复杂度
        join_weight = self._calculate_join_complexity(sql_upper)
        
        # 子查询复杂度
        subquery_weight = self._calculate_subquery_complexity(sql_upper)
        
        # 聚合复杂度
        aggregation_weight = self._calculate_aggregation_complexity(sql_upper)
        
        # 窗口函数复杂度
        window_function_weight = self._calculate_window_function_complexity(sql)
        
        # 数据量因子
        data_volume_factor = self._estimate_data_volume_factor(sql_upper, table_stats)
        
        # 索引利用度
        index_utilization = self._estimate_index_utilization(sql_upper)
        
        # 计算总分
        total_score = (
            base_score +
            join_weight +
            subquery_weight +
            aggregation_weight +
            window_function_weight
        ) * data_volume_factor * index_utilization
        
        # 确定复杂度级别
        level = self._determine_complexity_level(total_score)
        
        return ComplexityMetrics(
            base_score=base_score,
            join_weight=join_weight,
            subquery_weight=subquery_weight,
            aggregation_weight=aggregation_weight,
            window_function_weight=window_function_weight,
            data_volume_factor=data_volume_factor,
            index_utilization=index_utilization,
            total_score=int(total_score),
            level=level
        )
    
    def _calculate_join_complexity(self, sql: str) -> int:
        """计算JOIN复杂度"""
        weight = 0
        for join_type, join_weight in self.JOIN_WEIGHTS.items():
            count = len(re.findall(rf'\b{join_type}\b', sql, re.IGNORECASE))
            weight += count * join_weight
        return weight
    
    def _calculate_subquery_complexity(self, sql: str) -> int:
        """计算子查询复杂度"""
        # 检测相关子查询
        correlated_pattern = r'WHERE\s+\w+\s*=\s*\(\s*SELECT[^)]+WHERE[^)]+\w+\s*=\s*\w+'
        correlated_count = len(re.findall(correlated_pattern, sql, re.IGNORECASE))
        
        # 检测不相关子查询
        subquery_count = len(re.findall(r'\(\s*SELECT', sql, re.IGNORECASE))
        uncorrelated_count = subquery_count - correlated_count
        
        return correlated_count * 5 + uncorrelated_count * 3
    
    def _calculate_aggregation_complexity(self, sql: str) -> int:
        """计算聚合复杂度"""
        agg_funcs = ['COUNT', 'SUM', 'AVG', 'MAX', 'MIN', 'GROUP_CONCAT']
        weight = 0
        
        for func in agg_funcs:
            count = len(re.findall(rf'\b{func}\s*\(', sql, re.IGNORECASE))
            weight += count * 2
        
        # GROUP BY增加复杂度
        if re.search(r'\bGROUP\s+BY\b', sql, re.IGNORECASE):
            weight += 3
        
        # HAVING增加复杂度
        if re.search(r'\bHAVING\b', sql, re.IGNORECASE):
            weight += 2
        
        return weight
    
    def _calculate_window_function_complexity(self, sql: str) -> int:
        """计算窗口函数复杂度"""
        window_funcs = self.mysql8_analyzer.detect_window_functions(sql)
        return len(window_funcs) * 4
    
    def _estimate_data_volume_factor(self, sql: str, table_stats: Optional[Dict]) -> float:
        """估算数据量因子"""
        # 简化估算，实际应该基于真实表统计信息
        if table_stats:
            total_rows = table_stats.get('total_rows', 10000)
            if total_rows < 1000:
                return 0.8
            elif total_rows < 10000:
                return 1.0
            elif total_rows < 100000:
                return 1.2
            else:
                return 1.5
        return 1.0
    
    def _estimate_index_utilization(self, sql: str) -> float:
        """估算索引利用度"""
        # 检测可能导致索引失效的模式
        bad_patterns = [
            r'WHERE\s+(UPPER|LOWER|CONCAT|SUBSTR|LEFT|RIGHT)',
            r'LIKE\s+[\'"]%',
            r'\w+\s*!=\s*NULL',
        ]
        
        penalty = 0
        for pattern in bad_patterns:
            if re.search(pattern, sql, re.IGNORECASE):
                penalty += 0.2
        
        return max(0.5, 1.0 - penalty)
    
    def _determine_complexity_level(self, score: float) -> str:
        """确定复杂度级别"""
        if score <= 5:
            return "简单"
        elif score <= 15:
            return "中等"
        elif score <= 30:
            return "复杂"
        else:
            return "极复杂"


class IndexRecommender:
    """索引推荐器"""
    
    def recommend_indexes(self, sql: str, table_schema: Optional[Dict] = None) -> List[Dict[str, str]]:
        """推荐索引"""
        recommendations = []
        
        # WHERE条件索引
        where_indexes = self._analyze_where_conditions(sql)
        recommendations.extend(where_indexes)
        
        # JOIN条件索引
        join_indexes = self._analyze_join_conditions(sql)
        recommendations.extend(join_indexes)
        
        # ORDER BY索引
        order_indexes = self._analyze_order_by(sql)
        recommendations.extend(order_indexes)
        
        # GROUP BY索引
        group_indexes = self._analyze_group_by(sql)
        recommendations.extend(group_indexes)
        
        # 复合索引建议
        composite_indexes = self._suggest_composite_indexes(sql)
        recommendations.extend(composite_indexes)
        
        # 去重
        unique_recommendations = self._deduplicate_recommendations(recommendations)
        
        return unique_recommendations
    
    def _analyze_where_conditions(self, sql: str) -> List[Dict[str, str]]:
        """分析WHERE条件"""
        indexes = []
        
        # 等值条件
        eq_pattern = r'WHERE\s+(\w+)\s*=\s*[^\s,)]+'
        matches = re.findall(eq_pattern, sql, re.IGNORECASE)
        
        for column in matches:
            indexes.append({
                'column': column,
                'reason': 'WHERE等值条件',
                'sql': f'CREATE INDEX idx_{column.lower()} ON table_name({column})',
                'priority': 'high'
            })
        
        # 范围条件
        range_pattern = r'WHERE\s+(\w+)\s*(?:>|<|>=|<=|BETWEEN)'
        matches = re.findall(range_pattern, sql, re.IGNORECASE)
        
        for column in matches:
            indexes.append({
                'column': column,
                'reason': 'WHERE范围条件',
                'sql': f'CREATE INDEX idx_{column.lower()} ON table_name({column})',
                'priority': 'medium'
            })
        
        return indexes
    
    def _analyze_join_conditions(self, sql: str) -> List[Dict[str, str]]:
        """分析JOIN条件"""
        indexes = []
        
        # 提取JOIN条件
        join_pattern = r'ON\s+(\w+)\.(\w+)\s*=\s*(\w+)\.(\w+)'
        matches = re.findall(join_pattern, sql, re.IGNORECASE)
        
        for table1, col1, table2, col2 in matches:
            indexes.append({
                'column': f'{table1}.{col1}',
                'reason': 'JOIN条件',
                'sql': f'CREATE INDEX idx_{col1.lower()} ON {table1}({col1})',
                'priority': 'high'
            })
            indexes.append({
                'column': f'{table2}.{col2}',
                'reason': 'JOIN条件',
                'sql': f'CREATE INDEX idx_{col2.lower()} ON {table2}({col2})',
                'priority': 'high'
            })
        
        return indexes
    
    def _analyze_order_by(self, sql: str) -> List[Dict[str, str]]:
        """分析ORDER BY"""
        indexes = []
        
        pattern = r'ORDER\s+BY\s+(\w+)'
        matches = re.findall(pattern, sql, re.IGNORECASE)
        
        for column in matches:
            indexes.append({
                'column': column,
                'reason': 'ORDER BY排序',
                'sql': f'CREATE INDEX idx_{column.lower()} ON table_name({column})',
                'priority': 'medium'
            })
        
        return indexes
    
    def _analyze_group_by(self, sql: str) -> List[Dict[str, str]]:
        """分析GROUP BY"""
        indexes = []
        
        pattern = r'GROUP\s+BY\s+(\w+)'
        matches = re.findall(pattern, sql, re.IGNORECASE)
        
        for column in matches:
            indexes.append({
                'column': column,
                'reason': 'GROUP BY分组',
                'sql': f'CREATE INDEX idx_{column.lower()} ON table_name({column})',
                'priority': 'medium'
            })
        
        return indexes
    
    def _suggest_composite_indexes(self, sql: str) -> List[Dict[str, str]]:
        """建议复合索引"""
        indexes = []
        
        # WHERE + ORDER BY 场景
        where_cols = re.findall(r'WHERE\s+(\w+)\s*=', sql, re.IGNORECASE)
        order_cols = re.findall(r'ORDER\s+BY\s+(\w+)', sql, re.IGNORECASE)
        
        if where_cols and order_cols:
            composite_cols = where_cols[:2] + order_cols[:1]
            if len(composite_cols) > 1:
                indexes.append({
                    'column': ', '.join(composite_cols),
                    'reason': 'WHERE + ORDER BY复合索引',
                    'sql': f"CREATE INDEX idx_composite ON table_name({', '.join(composite_cols)})",
                    'priority': 'high'
                })
        
        return indexes
    
    def _deduplicate_recommendations(self, recommendations: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """去重推荐"""
        seen = set()
        unique = []
        
        for rec in recommendations:
            key = rec['column']
            if key not in seen:
                seen.add(key)
                unique.append(rec)
        
        return unique


class SQLRewriter:
    """SQL重写器"""
    
    def rewrite(self, sql: str, issues: List[SQLIssue]) -> Dict[str, Any]:
        """重写SQL"""
        rewritten_sql = sql
        rewrites = []
        
        for issue in issues:
            if issue.type == 'select_star':
                result = self._rewrite_select_star(rewritten_sql)
                if result:
                    rewritten_sql = result['sql']
                    rewrites.append(result)
            
            elif issue.type == 'correlated_subquery':
                result = self._rewrite_correlated_subquery(rewritten_sql)
                if result:
                    rewritten_sql = result['sql']
                    rewrites.append(result)
            
            elif issue.type == 'in_with_large_subquery':
                result = self._rewrite_in_to_exists(rewritten_sql)
                if result:
                    rewritten_sql = result['sql']
                    rewrites.append(result)
            
            elif issue.type == 'not_in_null':
                result = self._rewrite_not_in_to_not_exists(rewritten_sql)
                if result:
                    rewritten_sql = result['sql']
                    rewrites.append(result)
            
            elif issue.type == 'unnecessary_distinct':
                result = self._rewrite_union_to_union_all(rewritten_sql)
                if result:
                    rewritten_sql = result['sql']
                    rewrites.append(result)
        
        return {
            'original_sql': sql,
            'rewritten_sql': rewritten_sql,
            'rewrites': rewrites,
            'improvement': len(rewrites) > 0
        }
    
    def _rewrite_select_star(self, sql: str) -> Optional[Dict[str, Any]]:
        """重写SELECT *"""
        # 简化示例，实际应该分析表结构
        if re.search(r'SELECT\s+\*', sql, re.IGNORECASE):
            # 这里应该根据表结构替换为具体列
            return {
                'type': 'select_star',
                'description': '将SELECT *替换为具体列',
                'original': 'SELECT *',
                'rewritten': 'SELECT col1, col2, col3',
                'sql': re.sub(r'SELECT\s+\*', 'SELECT col1, col2, col3', sql, flags=re.IGNORECASE)
            }
        return None
    
    def _rewrite_correlated_subquery(self, sql: str) -> Optional[Dict[str, Any]]:
        """重写相关子查询为JOIN"""
        # 简化示例
        pattern = r'WHERE\s+(\w+)\s*=\s*\(\s*SELECT[^)]+\)'
        if re.search(pattern, sql, re.IGNORECASE):
            return {
                'type': 'correlated_subquery',
                'description': '将相关子查询转换为JOIN',
                'original': '子查询',
                'rewritten': 'JOIN',
                'sql': sql  # 实际应该构建JOIN语句
            }
        return None
    
    def _rewrite_in_to_exists(self, sql: str) -> Optional[Dict[str, Any]]:
        """重写IN为EXISTS"""
        pattern = r'(\w+)\s+IN\s*\(\s*SELECT'
        match = re.search(pattern, sql, re.IGNORECASE)
        if match:
            return {
                'type': 'in_to_exists',
                'description': '将IN子查询转换为EXISTS',
                'original': f'{match.group(1)} IN (SELECT ...)',
                'rewritten': f'EXISTS (SELECT 1 FROM ... WHERE ... = {match.group(1)})',
                'sql': sql  # 实际应该构建EXISTS语句
            }
        return None
    
    def _rewrite_not_in_to_not_exists(self, sql: str) -> Optional[Dict[str, Any]]:
        """重写NOT IN为NOT EXISTS"""
        pattern = r'NOT\s+IN\s*\('
        if re.search(pattern, sql, re.IGNORECASE):
            return {
                'type': 'not_in_to_not_exists',
                'description': '将NOT IN转换为NOT EXISTS',
                'original': 'NOT IN',
                'rewritten': 'NOT EXISTS',
                'sql': sql  # 实际应该构建NOT EXISTS语句
            }
        return None
    
    def _rewrite_union_to_union_all(self, sql: str) -> Optional[Dict[str, Any]]:
        """重写UNION为UNION ALL"""
        pattern = r'\bUNION\b(?!\s+ALL)'
        if re.search(pattern, sql, re.IGNORECASE):
            return {
                'type': 'union_to_union_all',
                'description': '将UNION转换为UNION ALL',
                'original': 'UNION',
                'rewritten': 'UNION ALL',
                'sql': re.sub(pattern, 'UNION ALL', sql, flags=re.IGNORECASE)
            }
        return None


class KnowledgeMapper:
    """知识点映射器"""
    
    def __init__(self):
        self.knowledge_base = KNOWLEDGE_BASE_V2
    
    def map_issue_to_knowledge(self, issue_type: str) -> Optional[KnowledgePoint]:
        """将问题映射到知识点"""
        if issue_type in self.knowledge_base:
            data = self.knowledge_base[issue_type]
            return KnowledgePoint(
                chapter=data['chapter'],
                section=data['section'],
                concept=data['concept'],
                description=data['description'],
                material_file=data['chapter'] + '.sql',
                exercise_file=data['chapter'] + '的课后练习.sql',
                key_points=data.get('key_points', [])
            )
        return None
    
    def get_related_chapters(self, issue_types: List[str]) -> List[str]:
        """获取相关问题关联的章节"""
        chapters = set()
        for issue_type in issue_types:
            if issue_type in self.knowledge_base:
                chapters.add(self.knowledge_base[issue_type]['chapter'])
        return sorted(list(chapters))
    
    def generate_learning_path(self, issue_types: List[str]) -> List[Dict[str, Any]]:
        """生成学习路径"""
        path = []
        
        # 基础阶段
        basic_chapters = ['第03章_基本的SELECT语句', '第04章_运算符', '第05章_排序与分页']
        
        # 进阶阶段
        intermediate_chapters = ['第06章_多表查询', '第07章_单行函数', '第08章_聚合函数', '第09章_子查询']
        
        # 高级阶段
        advanced_chapters = ['第12章_MySQL数据类型精讲', '第13章_约束', '第14章_视图(View)']
        
        # 专家阶段
        expert_chapters = ['第15章_存储过程与存储函数', '第16章_变量、流程控制与游标', '第18章_MySQL8.0的其它新特性']
        
        related_chapters = self.get_related_chapters(issue_types)
        
        for chapter in related_chapters:
            if chapter in basic_chapters:
                level = '基础'
            elif chapter in intermediate_chapters:
                level = '进阶'
            elif chapter in advanced_chapters:
                level = '高级'
            else:
                level = '专家'
            
            path.append({
                'chapter': chapter,
                'level': level,
                'priority': 'high' if chapter in related_chapters else 'medium'
            })
        
        return sorted(path, key=lambda x: (x['level'], x['chapter']))


class LearningAssistant:
    """学习助手"""
    
    def __init__(self):
        self.knowledge_mapper = KnowledgeMapper()
    
    def generate_exercise(self, topic: str, difficulty: str = 'medium') -> Dict[str, Any]:
        """生成练习题"""
        exercises = {
            'select_star': {
                'easy': {
                    'question': '查询employees表中所有员工的姓名和工资',
                    'hint': '使用SELECT指定具体列，不要使用*',
                    'answer': 'SELECT last_name, salary FROM employees'
                },
                'medium': {
                    'question': '查询employees表中员工姓名、部门名称和工资，使用多表连接',
                    'hint': '使用JOIN连接employees和departments表',
                    'answer': 'SELECT e.last_name, d.department_name, e.salary FROM employees e JOIN departments d ON e.department_id = d.department_id'
                }
            },
            'correlated_subquery': {
                'easy': {
                    'question': '查询工资高于本部门平均工资的员工',
                    'hint': '可以使用相关子查询或JOIN',
                    'answer': 'SELECT last_name, salary, department_id FROM employees e WHERE salary > (SELECT AVG(salary) FROM employees WHERE department_id = e.department_id)'
                },
                'medium': {
                    'question': '将上述相关子查询改写为JOIN',
                    'hint': '使用子查询计算部门平均工资，然后JOIN',
                    'answer': 'SELECT e.last_name, e.salary, e.department_id FROM employees e JOIN (SELECT department_id, AVG(salary) avg_sal FROM employees GROUP BY department_id) d ON e.department_id = d.department_id WHERE e.salary > d.avg_sal'
                }
            }
        }
        
        if topic in exercises and difficulty in exercises[topic]:
            return exercises[topic][difficulty]
        
        return {
            'question': f'请编写一个关于{topic}的SQL查询',
            'hint': '参考相关章节内容',
            'answer': '请参考标准答案'
        }
    
    def provide_learning_resources(self, issue_types: List[str]) -> List[Dict[str, Any]]:
        """提供学习资源"""
        resources = []
        
        for issue_type in issue_types:
            knowledge = self.knowledge_mapper.map_issue_to_knowledge(issue_type)
            if knowledge:
                resources.append({
                    'issue_type': issue_type,
                    'chapter': knowledge.chapter,
                    'concept': knowledge.concept,
                    'description': knowledge.description,
                    'key_points': knowledge.key_points,
                    'material_file': knowledge.material_file,
                    'exercise_file': knowledge.exercise_file
                })
        
        return resources


class SQLOptimizerV2:
    """SQL优化器V2.0 - 增强版"""
    
    def __init__(self, use_ml_model: bool = True):
        # 核心组件
        self.mysql8_analyzer = MySQL8FeaturesAnalyzer()
        self.complexity_calculator = AdvancedComplexityCalculator()
        self.index_recommender = IndexRecommender()
        self.sql_rewriter = SQLRewriter()
        self.knowledge_mapper = KnowledgeMapper()
        self.learning_assistant = LearningAssistant()
        
        # 性能模式和规则
        self.performance_patterns = PERFORMANCE_PATTERNS_V2
        self.optimization_rules = OPTIMIZATION_RULES_V2
        
        # LightGBM模型
        self.use_ml_model = use_ml_model
        self.lgbm_model = None
        
        if use_ml_model:
            try:
                from core.ml.sql_lgbm_trainer import SQLOptimizerLightGBM
                self.lgbm_model = SQLOptimizerLightGBM()
                self.lgbm_model.load_models()
                if self.lgbm_model.is_models_loaded():
                    print("✓ LightGBM模型已加载")
                else:
                    print("⚠ LightGBM模型未训练，将使用规则分析")
            except ImportError as e:
                print(f"⚠ LightGBM模块不可用: {e}")
                self.use_ml_model = False
    
    def analyze_sql(self, sql: str, table_stats: Optional[Dict] = None) -> Dict[str, Any]:
        """分析SQL语句"""
        sql_stripped = sql.strip()
        sql_upper = sql_stripped.upper()
        
        # 基础分析
        analysis = {
            'original_sql': sql_stripped,
            'sql_type': self._detect_sql_type(sql_upper),
            'issues': [],
            'suggestions': [],
            'complexity': {},
            'tables': self._extract_tables(sql_upper),
            'columns': self._extract_columns(sql_upper),
            'mysql8_features': {},
            'index_suggestions': [],
            'knowledge_points': [],
            'learning_path': []
        }
        
        # 性能模式检测
        issues = self._detect_issues(sql_stripped)
        analysis['issues'] = issues
        
        # 生成优化建议
        suggestions = self._generate_suggestions(issues)
        analysis['suggestions'] = suggestions
        
        # 复杂度计算
        complexity = self.complexity_calculator.calculate(sql_stripped, table_stats)
        analysis['complexity'] = {
            'base_score': complexity.base_score,
            'join_weight': complexity.join_weight,
            'subquery_weight': complexity.subquery_weight,
            'aggregation_weight': complexity.aggregation_weight,
            'window_function_weight': complexity.window_function_weight,
            'data_volume_factor': complexity.data_volume_factor,
            'index_utilization': complexity.index_utilization,
            'total_score': complexity.total_score,
            'level': complexity.level
        }
        
        # MySQL 8.0特性分析
        analysis['mysql8_features'] = self.mysql8_analyzer.analyze_mysql8_features(sql_stripped)
        
        # 索引建议
        analysis['index_suggestions'] = self.index_recommender.recommend_indexes(sql_stripped)
        
        # 知识点映射
        issue_types = [issue.type for issue in issues]
        analysis['knowledge_points'] = self._get_knowledge_points(issue_types)
        
        # 学习路径
        analysis['learning_path'] = self.knowledge_mapper.generate_learning_path(issue_types)
        
        # LightGBM模型分析
        if self.use_ml_model and self.lgbm_model and self.lgbm_model.is_models_loaded():
            try:
                ml_complexity = self.lgbm_model.predict_complexity(sql_stripped)
                ml_issues = self.lgbm_model.predict_issues(sql_stripped)
                
                analysis['ml_analysis'] = {
                    'model_complexity_score': ml_complexity.get('complexity_score', 0),
                    'model_complexity_level': ml_complexity.get('complexity_level', '未知'),
                    'model_predicted_issues': ml_issues,
                    'model_used': True
                }
                
                if ml_complexity.get('complexity_level') in ['较复杂', '极复杂']:
                    analysis['complexity']['ml_warning'] = 'ML模型检测到此SQL可能较复杂，建议优化'
            except Exception as e:
                analysis['ml_analysis'] = {
                    'model_used': False,
                    'error': str(e)
                }
        
        return analysis
    
    def _detect_issues(self, sql: str) -> List[SQLIssue]:
        """检测SQL问题"""
        issues = []
        
        for pattern_name, pattern_info in self.performance_patterns.items():
            if re.search(pattern_info['pattern'], sql, re.IGNORECASE):
                issues.append(SQLIssue(
                    type=pattern_name,
                    description=pattern_info['issue'],
                    severity=pattern_info['severity'],
                    chapter=pattern_info['chapter'],
                    suggestion=self.optimization_rules.get(pattern_name, {}).get('suggestion')
                ))
        
        return issues
    
    def _generate_suggestions(self, issues: List[SQLIssue]) -> List[OptimizationSuggestion]:
        """生成优化建议"""
        suggestions = []
        
        for issue in issues:
            if issue.type in self.optimization_rules:
                rule = self.optimization_rules[issue.type]
                suggestions.append(OptimizationSuggestion(
                    type=issue.type,
                    description=rule['suggestion'],
                    example=rule['example'],
                    benefit=rule['benefit'],
                    chapter=rule['chapter'],
                    difficulty=rule['difficulty']
                ))
        
        return suggestions
    
    def _detect_sql_type(self, sql: str) -> str:
        """检测SQL语句类型"""
        for sql_type in SQLType:
            if sql.startswith(sql_type.value):
                return sql_type.value
        return SQLType.UNKNOWN.value
    
    def _extract_tables(self, sql: str) -> List[str]:
        """提取SQL中的表名"""
        tables = []
        
        # FROM子句
        from_pattern = r'\bFROM\s+(\w+)'
        tables.extend(re.findall(from_pattern, sql, re.IGNORECASE))
        
        # JOIN子句
        join_pattern = r'\bJOIN\s+(\w+)'
        tables.extend(re.findall(join_pattern, sql, re.IGNORECASE))
        
        return list(set(tables))
    
    def _extract_columns(self, sql: str) -> List[str]:
        """提取SQL中的列名"""
        columns = []
        
        # SELECT子句
        select_pattern = r'SELECT\s+(.*?)\s+FROM'
        match = re.search(select_pattern, sql, re.IGNORECASE | re.DOTALL)
        
        if match:
            select_clause = match.group(1)
            if '*' not in select_clause:
                # 简单提取列名（实际应该更复杂的解析）
                col_pattern = r'\b(\w+)\b'
                potential_cols = re.findall(col_pattern, select_clause)
                columns = [c for c in potential_cols if c.upper() not in ['AS', 'DISTINCT']]
        
        return columns
    
    def _get_knowledge_points(self, issue_types: List[str]) -> List[Dict[str, Any]]:
        """获取知识点"""
        points = []
        
        for issue_type in issue_types:
            knowledge = self.knowledge_mapper.map_issue_to_knowledge(issue_type)
            if knowledge:
                points.append({
                    'issue_type': issue_type,
                    'chapter': knowledge.chapter,
                    'section': knowledge.section,
                    'concept': knowledge.concept,
                    'description': knowledge.description,
                    'key_points': knowledge.key_points
                })
        
        return points
    
    def generate_optimization_plan(self, sql: str, table_stats: Optional[Dict] = None) -> Dict[str, Any]:
        """生成完整的优化方案"""
        analysis = self.analyze_sql(sql, table_stats)
        
        # SQL重写 - issues是SQLIssue对象列表
        rewrite_result = self.sql_rewriter.rewrite(sql, analysis['issues'])
        
        plan = {
            'original_sql': sql,
            'analysis': analysis,
            'rewritten_sql': rewrite_result['rewritten_sql'],
            'rewrites': rewrite_result['rewrites'],
            'estimated_improvement': self._estimate_improvement(analysis),
            'learning_resources': self.learning_assistant.provide_learning_resources(
                [i.type for i in analysis['issues']]
            ),
            'recommended_exercises': self._generate_exercises(analysis['issues'])
        }
        
        return plan
    
    def _estimate_improvement(self, analysis: Dict[str, Any]) -> str:
        """估算优化效果"""
        issue_count = len(analysis['issues'])
        complexity_level = analysis['complexity'].get('level', '简单')
        
        if issue_count == 0:
            return "无需优化"
        elif complexity_level == '极复杂' and issue_count >= 3:
            return "显著提升（50-200%）"
        elif complexity_level in ['复杂', '极复杂'] or issue_count >= 2:
            return "中等提升（20-50%）"
        else:
            return "轻微提升（5-20%）"
    
    def _generate_exercises(self, issues: List[SQLIssue]) -> List[Dict[str, Any]]:
        """生成推荐练习题"""
        exercises = []
        
        for issue in issues[:3]:  # 最多3个练习
            exercise = self.learning_assistant.generate_exercise(
                issue.type, 
                difficulty='medium'
            )
            exercises.append({
                'topic': issue.type,
                'difficulty': 'medium',
                **exercise
            })
        
        return exercises
    
    def validate_syntax(self, sql: str) -> Dict[str, Any]:
        """验证SQL语法"""
        validation = {
            'is_valid': True,
            'errors': [],
            'warnings': []
        }
        
        sql_upper = sql.strip().upper()
        
        if not sql_upper:
            validation['is_valid'] = False
            validation['errors'].append('SQL语句为空')
            return validation
        
        # 检查SQL类型
        valid_starts = ['SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER', 'WITH']
        if not any(sql_upper.startswith(keyword) for keyword in valid_starts):
            validation['is_valid'] = False
            validation['errors'].append('未知的SQL语句类型')
        
        # SELECT语句检查
        if sql_upper.startswith('SELECT'):
            if 'FROM' not in sql_upper:
                validation['is_valid'] = False
                validation['errors'].append('SELECT语句缺少FROM子句')
        
        # INSERT语句检查
        if sql_upper.startswith('INSERT'):
            if 'INTO' not in sql_upper:
                validation['is_valid'] = False
                validation['errors'].append('INSERT语句缺少INTO子句')
        
        # UPDATE语句检查
        if sql_upper.startswith('UPDATE'):
            if 'SET' not in sql_upper:
                validation['is_valid'] = False
                validation['errors'].append('UPDATE语句缺少SET子句')
        
        # 警告
        if re.search(r'SELECT\s+\*', sql, re.IGNORECASE):
            validation['warnings'].append('使用SELECT *可能影响性能')
        
        return validation
    
    def compare_performance(self, original_sql: str, optimized_sql: str) -> Dict[str, Any]:
        """比较性能"""
        original_analysis = self.analyze_sql(original_sql)
        optimized_analysis = self.analyze_sql(optimized_sql)
        
        return {
            'original_complexity': original_analysis['complexity']['total_score'],
            'optimized_complexity': optimized_analysis['complexity']['total_score'],
            'original_issues': len(original_analysis['issues']),
            'optimized_issues': len(optimized_analysis['issues']),
            'complexity_reduction': (
                original_analysis['complexity']['total_score'] - 
                optimized_analysis['complexity']['total_score']
            ),
            'improvement': '显著' if len(optimized_analysis['issues']) < len(original_analysis['issues']) else '轻微'
        }


# 保持向后兼容
SQLOptimizer = SQLOptimizerV2


if __name__ == '__main__':
    # 测试代码
    optimizer = SQLOptimizerV2()
    
    # 测试SQL
    test_sqls = [
        "SELECT * FROM employees WHERE department_id = 10",
        "SELECT e.last_name, d.department_name FROM employees e, departments d WHERE e.department_id = d.department_id",
        "SELECT * FROM employees WHERE salary > (SELECT AVG(salary) FROM employees WHERE department_id = employees.department_id)",
        "SELECT employee_id, salary, RANK() OVER (ORDER BY salary DESC) as rank FROM employees",
    ]
    
    for sql in test_sqls:
        print("=" * 80)
        print(f"SQL: {sql}")
        print("-" * 80)
        
        result = optimizer.analyze_sql(sql)
        
        print(f"SQL类型: {result['sql_type']}")
        print(f"复杂度: {result['complexity']['level']} (总分: {result['complexity']['total_score']})")
        print(f"问题数: {len(result['issues'])}")
        
        if result['issues']:
            print("\n检测到的问题:")
            for issue in result['issues']:
                print(f"  - [{issue['severity']}] {issue['description']}")
        
        if result['suggestions']:
            print("\n优化建议:")
            for suggestion in result['suggestions']:
                print(f"  - {suggestion['description']}")
                print(f"    示例: {suggestion['example']}")
        
        if result['mysql8_features'].get('uses_window_functions'):
            print("\n使用了窗口函数")
        
        if result['index_suggestions']:
            print("\n索引建议:")
            for idx in result['index_suggestions'][:3]:
                print(f"  - {idx['reason']}: {idx['sql']}")
        
        print()
