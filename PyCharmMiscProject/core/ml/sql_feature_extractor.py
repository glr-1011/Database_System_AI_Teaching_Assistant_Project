import re
import os
import sys
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class SQLFeature:
    """SQL特征数据类"""
    sql_text: str
    sql_type: str
    select_count: int
    from_count: int
    where_count: int
    join_count: int
    subquery_count: int
    group_by_count: int
    order_by_count: int
    having_count: int
    limit_count: int
    union_count: int
    distinct_count: int
    avg_function_count: int
    count_function_count: int
    sum_function_count: int
    max_function_count: int
    min_function_count: int
    case_when_count: int
    in_count: int
    not_in_count: int
    exists_count: int
    not_exists_count: int
    like_count: int
    is_null_count: int
    between_count: int
    and_count: int
    or_count: int
    table_count: int
    column_count: int
    avg_clause_length: int
    has_order_by_index: bool
    has_group_by_index: bool
    has_subquery: bool
    has_aggregate: bool
    has_window_function: bool
    chapter: str
    is_exercise: bool


class SQLFeatureExtractor:
    """SQL特征提取器
    
    从SQL语句中提取特征，用于训练LightGBM模型
    """
    
    def __init__(self):
        self.sql_keywords = [
            'SELECT', 'FROM', 'WHERE', 'JOIN', 'LEFT', 'RIGHT', 'INNER', 'OUTER',
            'FULL', 'CROSS', 'NATURAL', 'ON', 'AND', 'OR', 'NOT', 'IN', 'EXISTS',
            'BETWEEN', 'LIKE', 'IS', 'NULL', 'AS', 'ORDER', 'BY', 'GROUP',
            'HAVING', 'LIMIT', 'OFFSET', 'UNION', 'ALL', 'DISTINCT', 'CASE', 'WHEN',
            'THEN', 'ELSE', 'END', 'OVER', 'PARTITION', 'ROW_NUMBER', 'RANK',
            'DENSE_RANK', 'LAG', 'LEAD', 'FIRST_VALUE', 'LAST_VALUE'
        ]
        
        self.aggregate_functions = [
            'COUNT', 'SUM', 'AVG', 'MAX', 'MIN', 'GROUP_CONCAT', 'JSON_AGG'
        ]
        
        self.window_functions = [
            'ROW_NUMBER', 'RANK', 'DENSE_RANK', 'NTILE', 'LAG', 'LEAD',
            'FIRST_VALUE', 'LAST_VALUE', 'NTH_VALUE', 'CUME_DIST', 'PERCENT_RANK'
        ]
    
    def extract(self, sql_text: str, chapter: str = "", is_exercise: bool = False) -> SQLFeature:
        """提取SQL语句的特征
        
        Args:
            sql_text: SQL语句文本
            chapter: 所属章节
            is_exercise: 是否是练习题
        
        Returns:
            SQLFeature对象
        """
        sql_upper = sql_text.upper()
        
        return SQLFeature(
            sql_text=sql_text,
            sql_type=self._detect_sql_type(sql_text),
            select_count=len(re.findall(r'\bSELECT\b', sql_upper)),
            from_count=len(re.findall(r'\bFROM\b', sql_upper)),
            where_count=len(re.findall(r'\bWHERE\b', sql_upper)),
            join_count=len(re.findall(r'\bJOIN\b', sql_upper)),
            subquery_count=len(re.findall(r'\bSELECT\b.*\bFROM\b.*\(', sql_upper, re.DOTALL)),
            group_by_count=len(re.findall(r'\bGROUP\s+BY\b', sql_upper)),
            order_by_count=len(re.findall(r'\bORDER\s+BY\b', sql_upper)),
            having_count=len(re.findall(r'\bHAVING\b', sql_upper)),
            limit_count=len(re.findall(r'\bLIMIT\b', sql_upper)),
            union_count=len(re.findall(r'\bUNION\b', sql_upper)),
            distinct_count=len(re.findall(r'\bDISTINCT\b', sql_upper)),
            avg_function_count=len(re.findall(r'\bAVG\s*\(', sql_upper)),
            count_function_count=len(re.findall(r'\bCOUNT\s*\(', sql_upper)),
            sum_function_count=len(re.findall(r'\bSUM\s*\(', sql_upper)),
            max_function_count=len(re.findall(r'\bMAX\s*\(', sql_upper)),
            min_function_count=len(re.findall(r'\bMIN\s*\(', sql_upper)),
            case_when_count=len(re.findall(r'\bCASE\s+WHEN\b', sql_upper)),
            in_count=len(re.findall(r'\bIN\s*\(', sql_upper)),
            not_in_count=len(re.findall(r'\bNOT\s+IN\s*\(', sql_upper)),
            exists_count=len(re.findall(r'\bEXISTS\s*\(', sql_upper)),
            not_exists_count=len(re.findall(r'\bNOT\s+EXISTS\s*\(', sql_upper)),
            like_count=len(re.findall(r'\bLIKE\s*[\'"]', sql_upper)),
            is_null_count=len(re.findall(r'\bIS\s+NULL\b', sql_upper)),
            between_count=len(re.findall(r'\bBETWEEN\b', sql_upper)),
            and_count=len(re.findall(r'\bAND\b', sql_upper)),
            or_count=len(re.findall(r'\bOR\b', sql_upper)),
            table_count=self._count_tables(sql_text),
            column_count=self._count_columns(sql_text),
            avg_clause_length=len(sql_text) // max(1, self._count_clauses(sql_upper)),
            has_order_by_index=self._has_index_in_order_by(sql_text),
            has_group_by_index=self._has_index_in_group_by(sql_text),
            has_subquery=bool(re.search(r'\(.*SELECT.*FROM', sql_upper, re.DOTALL)),
            has_aggregate=any(func in sql_upper for func in self.aggregate_functions),
            has_window_function=any(func in sql_upper for func in self.window_functions),
            chapter=chapter,
            is_exercise=is_exercise
        )
    
    def extract_as_dict(self, sql_text: str, chapter: str = "", is_exercise: bool = False) -> Dict[str, Any]:
        """提取特征并返回字典格式
        
        Args:
            sql_text: SQL语句文本
            chapter: 所属章节
            is_exercise: 是否是练习题
        
        Returns:
            特征字典
        """
        feature = self.extract(sql_text, chapter, is_exercise)
        
        return {
            'sql_text': feature.sql_text,
            'sql_type': feature.sql_type,
            'select_count': feature.select_count,
            'from_count': feature.from_count,
            'where_count': feature.where_count,
            'join_count': feature.join_count,
            'subquery_count': feature.subquery_count,
            'group_by_count': feature.group_by_count,
            'order_by_count': feature.order_by_count,
            'having_count': feature.having_count,
            'limit_count': feature.limit_count,
            'union_count': feature.union_count,
            'distinct_count': feature.distinct_count,
            'avg_function_count': feature.avg_function_count,
            'count_function_count': feature.count_function_count,
            'sum_function_count': feature.sum_function_count,
            'max_function_count': feature.max_function_count,
            'min_function_count': feature.min_function_count,
            'case_when_count': feature.case_when_count,
            'in_count': feature.in_count,
            'not_in_count': feature.not_in_count,
            'exists_count': feature.exists_count,
            'not_exists_count': feature.not_exists_count,
            'like_count': feature.like_count,
            'is_null_count': feature.is_null_count,
            'between_count': feature.between_count,
            'and_count': feature.and_count,
            'or_count': feature.or_count,
            'table_count': feature.table_count,
            'column_count': feature.column_count,
            'avg_clause_length': feature.avg_clause_length,
            'has_order_by_index': int(feature.has_order_by_index),
            'has_group_by_index': int(feature.has_group_by_index),
            'has_subquery': int(feature.has_subquery),
            'has_aggregate': int(feature.has_aggregate),
            'has_window_function': int(feature.has_window_function),
            'chapter': feature.chapter,
            'is_exercise': int(feature.is_exercise)
        }
    
    def _detect_sql_type(self, sql: str) -> str:
        """检测SQL类型"""
        sql_upper = sql.upper().strip()
        
        type_mapping = {
            'SELECT': 0, 'INSERT': 1, 'UPDATE': 2, 'DELETE': 3,
            'CREATE TABLE': 4, 'CREATE INDEX': 5, 'ALTER': 6, 'DROP': 7,
            'SHOW': 8, 'DESCRIBE': 9, 'USE': 10, 'OTHER': 11
        }
        
        for sql_type, idx in type_mapping.items():
            if sql_upper.startswith(sql_type):
                return str(idx)
        return '11'
    
    def _count_tables(self, sql: str) -> int:
        """估算表的数量"""
        tables = re.findall(r'\bFROM\s+(\w+)', sql, re.IGNORECASE)
        tables.extend(re.findall(r'\bJOIN\s+(\w+)', sql, re.IGNORECASE))
        return len(set(tables))
    
    def _count_columns(self, sql: str) -> int:
        """估算列的数量"""
        select_match = re.search(r'SELECT\s+(.+?)\s+FROM', sql, re.IGNORECASE | re.DOTALL)
        if select_match:
            cols = select_match.group(1).split(',')
            return len([c for c in cols if c.strip() and c.strip() != '*'])
        return 0
    
    def _count_clauses(self, sql_upper: str) -> int:
        """计算包含的子句数量"""
        clauses = ['SELECT', 'FROM', 'WHERE', 'JOIN', 'GROUP BY', 'ORDER BY', 'HAVING', 'LIMIT']
        return sum(1 for clause in clauses if clause in sql_upper)
    
    def _has_index_in_order_by(self, sql: str) -> bool:
        """检查ORDER BY是否可能使用索引"""
        order_by_match = re.search(r'ORDER\s+BY\s+(\w+)', sql, re.IGNORECASE)
        return bool(order_by_match)
    
    def _has_index_in_group_by(self, sql: str) -> bool:
        """检查GROUP BY是否可能使用索引"""
        group_by_match = re.search(r'GROUP\s+BY\s+(\w+)', sql, re.IGNORECASE)
        return bool(group_by_match)


def extract_features_from_chunks(chunks: List[Dict]) -> List[Dict]:
    """从向量数据库的chunks中提取特征
    
    Args:
        chunks: 向量数据库中的SQL块列表
    
    Returns:
        特征列表
    """
    extractor = SQLFeatureExtractor()
    features = []
    
    for chunk in chunks:
        sql_text = chunk.get('content', '')
        
        match = re.search(r'【SQL语句】\s*(.+?)(?:\n|$)', sql_text, re.DOTALL)
        if match:
            sql_code = match.group(1).strip()
        else:
            sql_code = sql_text
        
        metadata = chunk.get('metadata', {})
        chapter = metadata.get('chapter', '')
        is_exercise = metadata.get('content_type') == 'exercise'
        
        feature_dict = extractor.extract_as_dict(sql_code, chapter, is_exercise)
        feature_dict['metadata'] = metadata
        features.append(feature_dict)
    
    return features


def load_training_data_from_files(sql_dir: str = r"c:\Users\churi\OneDrive\Desktop\北京交通大学\大创\材料\基础材料\代码\代码") -> List[Dict]:
    """直接从SQL文件加载训练数据
    
    Args:
        sql_dir: SQL文件目录
    
    Returns:
        训练数据列表
    """
    from core.document.document_processor import DocumentProcessor
    
    processor = DocumentProcessor()
    
    if not os.path.exists(sql_dir):
        print(f"SQL目录不存在: {sql_dir}")
        return []
    
    sql_files = processor.get_sql_files_from_directory(sql_dir)
    print(f"找到 {len(sql_files)} 个SQL文件")
    
    training_data = []
    
    for sql_file in sql_files:
        try:
            result = processor.process_sql_file(sql_file, "数据库系统")
            
            if result['status'] == 'success':
                for chunk in result['chunks']:
                    sql_text = chunk.get('content', '')
                    
                    match = re.search(r'【SQL语句】\s*(.+?)(?:\n|$)', sql_text, re.DOTALL)
                    if match:
                        sql_code = match.group(1).strip()
                    else:
                        sql_code = sql_text
                    
                    if not sql_code or len(sql_code) < 10:
                        continue
                    
                    metadata = chunk.get('metadata', {})
                    chapter = metadata.get('chapter', '')
                    is_exercise = metadata.get('content_type') == 'exercise'
                    
                    extractor = SQLFeatureExtractor()
                    feature_dict = extractor.extract_as_dict(sql_code, chapter, is_exercise)
                    feature_dict['metadata'] = metadata
                    training_data.append(feature_dict)
                    
        except Exception as e:
            print(f"处理文件失败 {sql_file}: {e}")
    
    print(f"加载了 {len(training_data)} 条训练数据")
    return training_data


def load_training_data_from_db(db_path: str = "./unified_db", 
                               collection_name: str = "database_course_multilang") -> List[Dict]:
    """从向量数据库加载训练数据（备用方案）
    
    Args:
        db_path: 数据库路径
        collection_name: 集合名称
    
    Returns:
        训练数据列表
    """
    return load_training_data_from_files()


if __name__ == "__main__":
    extractor = SQLFeatureExtractor()
    
    test_sql = """
    SELECT employee_id, last_name, salary * 12 * (1 + IFNULL(commission_pct,0)) AS annual_salary
    FROM employees
    WHERE salary > 12000
    ORDER BY annual_salary DESC
    """
    
    features = extractor.extract(test_sql, chapter="第03章", is_exercise=True)
    
    print("SQL特征提取测试:")
    print(f"SQL类型: {features.sql_type}")
    print(f"JOIN数量: {features.join_count}")
    print(f"子查询数量: {features.subquery_count}")
    print(f"聚合函数: {features.has_aggregate}")
    print(f"是否使用索引: {features.has_order_by_index}")
    
    print("\n特征字典:")
    feature_dict = extractor.extract_as_dict(test_sql, chapter="第03章", is_exercise=True)
    for k, v in feature_dict.items():
        if k != 'sql_text':
            print(f"  {k}: {v}")
