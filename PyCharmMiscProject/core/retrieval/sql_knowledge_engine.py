import os
import re
import sqlite3
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
import json


@dataclass
class SQLKnowledge:
    """SQL知识数据类"""
    sql_pattern: str          # SQL模式
    description: str          # 描述
    category: str             # 类别
    difficulty: str           # 难度
    keywords: List[str]       # 关键词
    structure: Dict[str, Any] # 结构信息
    examples: List[str]       # 示例


class SQLKnowledgeEngine:
    """SQL知识引擎
    
    基于SQL知识本身进行SQL匹配、评估和编写
    """
    
    def __init__(self, knowledge_base_path: Optional[str] = None):
        """初始化SQL知识引擎
        
        Args:
            knowledge_base_path: 知识 base 路径
        """
        self.knowledge_base = []
        self._load_knowledge_base(knowledge_base_path)
        self._build_indexes()
    
    def _load_knowledge_base(self, knowledge_base_path: Optional[str]):
        """加载SQL知识 base
        
        Args:
            knowledge_base_path: 知识 base 路径
        """
        # 默认知识 base
        default_knowledge = [
            SQLKnowledge(
                sql_pattern="SELECT * FROM table",
                description="查询表中所有数据",
                category="基础查询",
                difficulty="简单",
                keywords=["查询", "所有", "SELECT", "*"],
                structure={"type": "SELECT", "clauses": ["SELECT", "FROM"]},
                examples=["SELECT * FROM employees;", "SELECT * FROM students;"]
            ),
            SQLKnowledge(
                sql_pattern="SELECT column1, column2 FROM table",
                description="查询指定列",
                category="基础查询",
                difficulty="简单",
                keywords=["查询", "指定列", "SELECT", "列名"],
                structure={"type": "SELECT", "clauses": ["SELECT", "FROM"]},
                examples=["SELECT name, age FROM employees;", "SELECT id, score FROM students;"]
            ),
            SQLKnowledge(
                sql_pattern="SELECT * FROM table WHERE condition",
                description="带条件查询",
                category="条件查询",
                difficulty="中等",
                keywords=["查询", "条件", "WHERE", "筛选"],
                structure={"type": "SELECT", "clauses": ["SELECT", "FROM", "WHERE"]},
                examples=["SELECT * FROM employees WHERE age > 30;", "SELECT * FROM students WHERE score >= 60;"]
            ),
            SQLKnowledge(
                sql_pattern="SELECT * FROM table ORDER BY column",
                description="排序查询",
                category="排序查询",
                difficulty="中等",
                keywords=["查询", "排序", "ORDER BY", "顺序"],
                structure={"type": "SELECT", "clauses": ["SELECT", "FROM", "ORDER BY"]},
                examples=["SELECT * FROM employees ORDER BY salary DESC;", "SELECT * FROM students ORDER BY score ASC;"]
            ),
            SQLKnowledge(
                sql_pattern="SELECT column, COUNT(*) FROM table GROUP BY column",
                description="分组查询",
                category="分组查询",
                difficulty="中等",
                keywords=["查询", "分组", "GROUP BY", "聚合"],
                structure={"type": "SELECT", "clauses": ["SELECT", "FROM", "GROUP BY"]},
                examples=["SELECT department, COUNT(*) FROM employees GROUP BY department;", "SELECT grade, AVG(score) FROM students GROUP BY grade;"]
            ),
            SQLKnowledge(
                sql_pattern="SELECT * FROM table1 JOIN table2 ON table1.column = table2.column",
                description="表连接查询",
                category="连接查询",
                difficulty="困难",
                keywords=["查询", "连接", "JOIN", "关联"],
                structure={"type": "SELECT", "clauses": ["SELECT", "FROM", "JOIN", "ON"]},
                examples=["SELECT e.name, d.department_name FROM employees e JOIN departments d ON e.department_id = d.id;"]
            ),
            SQLKnowledge(
                sql_pattern="INSERT INTO table (column1, column2) VALUES (value1, value2)",
                description="插入数据",
                category="数据操作",
                difficulty="简单",
                keywords=["插入", "添加", "INSERT", "VALUES"],
                structure={"type": "INSERT", "clauses": ["INSERT INTO", "VALUES"]},
                examples=["INSERT INTO employees (name, age) VALUES ('张三', 25);", "INSERT INTO students (id, name) VALUES (101, '李四');"]
            ),
            SQLKnowledge(
                sql_pattern="UPDATE table SET column1 = value1 WHERE condition",
                description="更新数据",
                category="数据操作",
                difficulty="中等",
                keywords=["更新", "修改", "UPDATE", "SET"],
                structure={"type": "UPDATE", "clauses": ["UPDATE", "SET", "WHERE"]},
                examples=["UPDATE employees SET salary = 5000 WHERE id = 1;", "UPDATE students SET score = 90 WHERE name = '李四';"]
            ),
            SQLKnowledge(
                sql_pattern="DELETE FROM table WHERE condition",
                description="删除数据",
                category="数据操作",
                difficulty="中等",
                keywords=["删除", "DELETE", "WHERE"],
                structure={"type": "DELETE", "clauses": ["DELETE FROM", "WHERE"]},
                examples=["DELETE FROM employees WHERE id = 1;", "DELETE FROM students WHERE score < 60;"]
            ),
            SQLKnowledge(
                sql_pattern="CREATE TABLE table (column1 type, column2 type)",
                description="创建表",
                category="表操作",
                difficulty="中等",
                keywords=["创建", "表", "CREATE TABLE"],
                structure={"type": "CREATE", "clauses": ["CREATE TABLE", "列定义"]},
                examples=["CREATE TABLE employees (id INT PRIMARY KEY, name VARCHAR(50));", "CREATE TABLE students (id INT, score FLOAT);"]
            )
        ]
        
        self.knowledge_base.extend(default_knowledge)
        
        # 尝试加载外部知识 base
        if knowledge_base_path and os.path.exists(knowledge_base_path):
            try:
                with open(knowledge_base_path, 'r', encoding='utf-8') as f:
                    external_knowledge = json.load(f)
                    for item in external_knowledge:
                        knowledge = SQLKnowledge(
                            sql_pattern=item.get('sql_pattern', ''),
                            description=item.get('description', ''),
                            category=item.get('category', ''),
                            difficulty=item.get('difficulty', ''),
                            keywords=item.get('keywords', []),
                            structure=item.get('structure', {}),
                            examples=item.get('examples', [])
                        )
                        self.knowledge_base.append(knowledge)
                print(f"成功加载外部知识 base: {knowledge_base_path}")
            except Exception as e:
                print(f"加载外部知识 base 失败: {str(e)}")
    
    def _build_indexes(self):
        """构建索引以提高查询效率"""
        # 构建关键词索引
        self.keyword_index = {}
        for idx, knowledge in enumerate(self.knowledge_base):
            for keyword in knowledge.keywords:
                if keyword not in self.keyword_index:
                    self.keyword_index[keyword] = []
                self.keyword_index[keyword].append(idx)
        
        # 构建类型索引
        self.type_index = {}
        for idx, knowledge in enumerate(self.knowledge_base):
            sql_type = knowledge.structure.get('type', 'OTHER')
            if sql_type not in self.type_index:
                self.type_index[sql_type] = []
            self.type_index[sql_type].append(idx)
    
    def match_sql(self, query: str) -> List[Dict[str, Any]]:
        """基于SQL知识匹配查询
        
        Args:
            query: 用户查询
            
        Returns:
            匹配的SQL知识列表
        """
        query_lower = query.lower()
        matched_knowledge = []
        
        # 直接遍历所有知识进行匹配，不依赖关键词索引
        for idx, knowledge in enumerate(self.knowledge_base):
            score = self._calculate_match_score(query_lower, knowledge)
            # 降低阈值以提高匹配率
            matched_knowledge.append({
                'knowledge': knowledge,
                'score': score
            })
        
        # 去重并排序
        unique_knowledge = {}
        for item in matched_knowledge:
            knowledge = item['knowledge']
            key = knowledge.sql_pattern
            if key not in unique_knowledge or item['score'] > unique_knowledge[key]['score']:
                unique_knowledge[key] = item
        
        sorted_results = sorted(unique_knowledge.values(), key=lambda x: x['score'], reverse=True)
        
        # 转换为返回格式
        results = []
        for item in sorted_results[:10]:  # 取前10个
            knowledge = item['knowledge']
            results.append({
                'content': f"SQL模式: {knowledge.sql_pattern}\n描述: {knowledge.description}\n类别: {knowledge.category}\n难度: {knowledge.difficulty}",
                'metadata': {
                    'category': knowledge.category,
                    'difficulty': knowledge.difficulty,
                    'structure': knowledge.structure
                },
                'score': item['score'],
                'source': 'sql_knowledge',
                'type': 'sql_knowledge'
            })
        
        return results
    
    def evaluate_sql(self, sql_text: str) -> Dict[str, Any]:
        """评估SQL语句
        
        Args:
            sql_text: SQL语句
            
        Returns:
            评估结果
        """
        sql_lower = sql_text.lower()
        
        # 检测SQL类型
        sql_type = self._detect_sql_type(sql_text)
        
        # 检查语法结构
        structure_valid = self._check_sql_structure(sql_text)
        
        # 分析复杂度
        complexity = self._analyze_complexity(sql_text)
        
        # 查找相关知识
        related_knowledge = self._find_related_knowledge(sql_text)
        
        return {
            'sql_type': sql_type,
            'structure_valid': structure_valid,
            'complexity': complexity,
            'related_knowledge': related_knowledge,
            'evaluation': self._generate_evaluation(structure_valid, complexity)
        }
    
    def generate_sql(self, query: str) -> List[Dict[str, Any]]:
        """生成SQL语句
        
        Args:
            query: 用户查询
            
        Returns:
            生成的SQL语句列表
        """
        # 匹配相关知识
        matched_knowledge = self.match_sql(query)
        
        generated_sql = []
        for item in matched_knowledge:
            # 从metadata中提取knowledge
            metadata = item.get('metadata', {})
            structure = metadata.get('structure', {})
            
            # 直接遍历知识库查找匹配的知识
            for knowledge in self.knowledge_base:
                if knowledge.structure == structure:
                    # 基于知识生成SQL示例
                    for example in knowledge.examples:
                        generated_sql.append({
                            'sql': example,
                            'score': item['score'],
                            'description': knowledge.description,
                            'category': knowledge.category
                        })
                    break
        
        # 如果没有生成结果，使用默认SQL示例
        if not generated_sql:
            # 添加一些默认的SQL示例
            default_sql = [
                {'sql': 'SELECT * FROM employees;', 'score': 0.5, 'description': '查询所有员工信息', 'category': '基础查询'},
                {'sql': 'INSERT INTO employees (name, age) VALUES (\'张三\', 25);', 'score': 0.5, 'description': '插入新员工', 'category': '数据操作'},
                {'sql': 'UPDATE employees SET salary = 5000 WHERE id = 1;', 'score': 0.5, 'description': '更新员工工资', 'category': '数据操作'},
                {'sql': 'DELETE FROM employees WHERE id = 1;', 'score': 0.5, 'description': '删除员工', 'category': '数据操作'}
            ]
            generated_sql.extend(default_sql)
        
        # 去重并排序
        unique_sql = {}
        for item in generated_sql:
            key = item['sql']
            if key not in unique_sql or item['score'] > unique_sql[key]['score']:
                unique_sql[key] = item
        
        return sorted(unique_sql.values(), key=lambda x: x['score'], reverse=True)
    
    def _extract_keywords(self, text: str) -> List[str]:
        """提取关键词"""
        # 基础关键词提取
        keywords = []
        
        # SQL关键词
        sql_keywords = ['select', 'insert', 'update', 'delete', 'create', 'alter', 'drop',
                      'from', 'where', 'join', 'group by', 'order by', 'having',
                      'inner join', 'left join', 'right join', 'full join',
                      '子查询', '嵌套查询', '聚合函数', '视图', '索引', '存储过程']
        
        for keyword in sql_keywords:
            if keyword in text:
                keywords.append(keyword)
        
        # 操作关键词
        action_keywords = ['查询', '检索', '统计', '计算', '排序', '分组', '过滤',
                          '插入', '添加', '更新', '修改', '删除', '创建', '设计']
        
        for keyword in action_keywords:
            if keyword in text:
                keywords.append(keyword)
        
        return list(set(keywords))
    
    def _calculate_match_score(self, query: str, knowledge: SQLKnowledge) -> float:
        """计算匹配分数"""
        score = 0.0
        
        # 关键词匹配
        keyword_score = 0
        for keyword in knowledge.keywords:
            if keyword.lower() in query:
                keyword_score += 1
        if knowledge.keywords:
            score += 0.4 * (keyword_score / len(knowledge.keywords))
        
        # 描述匹配
        description_score = self._calculate_similarity(query, knowledge.description.lower())
        score += 0.3 * description_score
        
        # 类别匹配
        category_score = self._calculate_similarity(query, knowledge.category.lower())
        score += 0.3 * category_score
        
        return min(1.0, score)
    
    def _calculate_similarity(self, str1: str, str2: str) -> float:
        """计算字符串相似度"""
        set1 = set(str1.split())
        set2 = set(str2.split())
        
        if not set1 and not set2:
            return 1.0
        if not set1 or not set2:
            return 0.0
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        return intersection / union if union > 0 else 0.0
    
    def _detect_sql_type(self, sql: str) -> str:
        """检测SQL类型"""
        sql_upper = sql.upper().strip()
        
        if sql_upper.startswith('SELECT'):
            return 'SELECT'
        elif sql_upper.startswith('INSERT'):
            return 'INSERT'
        elif sql_upper.startswith('UPDATE'):
            return 'UPDATE'
        elif sql_upper.startswith('DELETE'):
            return 'DELETE'
        elif sql_upper.startswith('CREATE'):
            return 'CREATE'
        elif sql_upper.startswith('ALTER'):
            return 'ALTER'
        elif sql_upper.startswith('DROP'):
            return 'DROP'
        else:
            return 'OTHER'
    
    def _check_sql_structure(self, sql: str) -> bool:
        """检查SQL结构"""
        sql_upper = sql.upper()
        
        # 基础结构检查
        if sql_upper.startswith('SELECT'):
            # 检查是否有FROM子句和表名
            if 'FROM' not in sql_upper:
                return False
            # 检查FROM后面是否有表名
            from_index = sql_upper.find('FROM')
            if from_index + 4 >= len(sql_upper) or sql_upper[from_index + 4:].strip() == '':
                return False
            return True
        elif sql_upper.startswith('INSERT'):
            return 'INTO' in sql_upper and 'VALUES' in sql_upper
        elif sql_upper.startswith('UPDATE'):
            return 'SET' in sql_upper
        elif sql_upper.startswith('DELETE'):
            return 'FROM' in sql_upper
        elif sql_upper.startswith('CREATE TABLE'):
            return '(' in sql_upper and ')' in sql_upper
        
        return False
    
    def _analyze_complexity(self, sql: str) -> str:
        """分析SQL复杂度"""
        complexity_score = 0
        
        # 检查WHERE子句
        if 'WHERE' in sql.upper():
            complexity_score += 1
        
        # 检查JOIN
        if 'JOIN' in sql.upper():
            complexity_score += 2
        
        # 检查子查询
        if 'SELECT' in sql.upper() and '(' in sql and ')' in sql:
            complexity_score += 2
        
        # 检查聚合函数
        aggregate_functions = ['COUNT', 'SUM', 'AVG', 'MAX', 'MIN']
        for func in aggregate_functions:
            if func in sql.upper():
                complexity_score += 1
        
        # 检查GROUP BY
        if 'GROUP BY' in sql.upper():
            complexity_score += 1
        
        # 检查ORDER BY
        if 'ORDER BY' in sql.upper():
            complexity_score += 1
        
        if complexity_score == 0:
            return '简单'
        elif complexity_score <= 2:
            return '中等'
        else:
            return '困难'
    
    def _find_related_knowledge(self, sql: str) -> List[str]:
        """查找相关知识"""
        related = []
        sql_upper = sql.upper()
        
        for knowledge in self.knowledge_base:
            pattern_upper = knowledge.sql_pattern.upper()
            # 检查结构匹配
            if knowledge.structure.get('type') == self._detect_sql_type(sql):
                related.append(knowledge.description)
        
        return related
    
    def _generate_evaluation(self, structure_valid: bool, complexity: str) -> str:
        """生成评估结果"""
        if not structure_valid:
            return "SQL结构可能存在问题，请检查语法"
        
        if complexity == '简单':
            return "SQL语句结构正确，复杂度较低"
        elif complexity == '中等':
            return "SQL语句结构正确，复杂度适中"
        else:
            return "SQL语句结构正确，复杂度较高"


if __name__ == "__main__":
    # 测试SQL知识引擎
    engine = SQLKnowledgeEngine()
    
    # 测试匹配
    query = "如何查询员工信息"
    matches = engine.match_sql(query)
    print(f"查询: {query}")
    print("匹配结果:")
    for i, match in enumerate(matches, 1):
        print(f"\n{i}. 分数: {match['score']:.4f}")
        print(f"   内容: {match['content']}")
    
    # 测试评估
    test_sql = "SELECT * FROM employees WHERE age > 30"
    evaluation = engine.evaluate_sql(test_sql)
    print(f"\nSQL评估:\n{test_sql}")
    print(f"类型: {evaluation['sql_type']}")
    print(f"结构有效: {evaluation['structure_valid']}")
    print(f"复杂度: {evaluation['complexity']}")
    print(f"评估: {evaluation['evaluation']}")
    
    # 测试生成
    generate_results = engine.generate_sql("如何插入数据")
    print(f"\nSQL生成:\n查询: 如何插入数据")
    for i, result in enumerate(generate_results, 1):
        print(f"\n{i}. 分数: {result['score']:.4f}")
        print(f"   SQL: {result['sql']}")
        print(f"   描述: {result['description']}")