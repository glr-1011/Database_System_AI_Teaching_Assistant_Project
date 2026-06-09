"""
SQL优化器集成模块

集成SQLOptimizerV2与数据库、教学系统
提供完整的SQL优化和学习体验

功能：
1. 数据库连接和查询
2. SQL示例检索
3. 学习进度跟踪
4. 个性化推荐
5. 教学资源关联

作者：AI Assistant
版本：1.0.0
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass
import json
import mysql.connector
from mysql.connector import Error
from datetime import datetime

from core.utils.sql_optimizer_v2 import SQLOptimizerV2, SQLIssue, OptimizationSuggestion


@dataclass
class OptimizationResult:
    """优化结果数据结构"""
    success: bool
    original_sql: str
    optimized_sql: Optional[str]
    analysis: Dict[str, Any]
    improvements: List[str]
    related_examples: List[Dict[str, Any]]
    learning_resources: List[Dict[str, Any]]
    recommended_exercises: List[Dict[str, Any]]
    error_message: Optional[str] = None


class SQLOptimizerIntegration:
    """SQL优化器集成类"""
    
    def __init__(self, db_config: Optional[Dict[str, Any]] = None):
        """
        初始化集成模块
        
        Args:
            db_config: 数据库配置，如果为None则使用默认配置
        """
        self.optimizer = SQLOptimizerV2()
        self.db_config = db_config or self._get_default_db_config()
        self.connection = None
        self._connect_db()
    
    def _get_default_db_config(self) -> Dict[str, Any]:
        """获取默认数据库配置"""
        return {
            'host': 'localhost',
            'port': 3306,
            'user': 'root',
            'password': '123456',
            'database': 'sql_examples',
            'charset': 'utf8mb4'
        }
    
    def _connect_db(self):
        """连接数据库"""
        try:
            self.connection = mysql.connector.connect(**self.db_config)
        except Error as e:
            print(f"数据库连接警告: {e}")
            self.connection = None
    
    def _ensure_connection(self):
        """确保数据库连接"""
        if not self.connection or not self.connection.is_connected():
            self._connect_db()
    
    def optimize_sql(self, sql: str, user_id: Optional[str] = None) -> OptimizationResult:
        """
        优化SQL语句
        
        Args:
            sql: 要优化的SQL语句
            user_id: 用户ID（用于学习进度跟踪）
        
        Returns:
            OptimizationResult: 优化结果
        """
        try:
            # 1. 执行SQL分析
            analysis = self.optimizer.analyze_sql(sql)
            
            # 2. 生成优化方案
            optimization_plan = self.optimizer.generate_optimization_plan(sql)
            
            # 3. 获取相关示例
            related_examples = self._get_related_examples(analysis['issues'])
            
            # 4. 获取学习资源
            learning_resources = self._get_learning_resources(analysis['issues'])
            
            # 5. 生成练习题
            recommended_exercises = self._get_recommended_exercises(
                analysis['issues'], 
                user_id
            )
            
            # 6. 记录学习进度
            if user_id:
                self._record_learning_progress(user_id, analysis)
            
            # 7. 构建改进列表
            improvements = []
            if optimization_plan['rewrites']:
                for rewrite in optimization_plan['rewrites']:
                    improvements.append(f"{rewrite['description']}: {rewrite['rewritten']}")
            
            return OptimizationResult(
                success=True,
                original_sql=sql,
                optimized_sql=optimization_plan.get('rewritten_sql'),
                analysis=analysis,
                improvements=improvements,
                related_examples=related_examples,
                learning_resources=learning_resources,
                recommended_exercises=recommended_exercises
            )
            
        except Exception as e:
            return OptimizationResult(
                success=False,
                original_sql=sql,
                optimized_sql=None,
                analysis={},
                improvements=[],
                related_examples=[],
                learning_resources=[],
                recommended_exercises=[],
                error_message=str(e)
            )
    
    def _get_related_examples(self, issues: List[Dict[str, Any]], limit: int = 5) -> List[Dict[str, Any]]:
        """获取相关的SQL示例"""
        self._ensure_connection()
        
        if not self.connection:
            return []
        
        # 提取知识点标签
        tags = set()
        for issue in issues:
            issue_type = issue.get('type', '')
            # 映射issue类型到知识点
            tag_mapping = {
                'select_star': 'SELECT',
                'null_comparison': 'WHERE',
                'leading_wildcard': 'WHERE',
                'cartesian_product': 'JOIN',
                'correlated_subquery': '子查询',
                'window_function_opportunity': '窗口函数'
            }
            if issue_type in tag_mapping:
                tags.add(tag_mapping[issue_type])
        
        if not tags:
            return []
        
        try:
            cursor = self.connection.cursor(dictionary=True)
            
            # 构建查询
            tag_conditions = ' OR '.join([f"JSON_CONTAINS(knowledge_tags, '\"{tag}\"')" for tag in tags])
            
            query = f"""
                SELECT 
                    id,
                    chapter,
                    sql_content,
                    sql_description,
                    complexity_level,
                    difficulty_level
                FROM sql_examples
                WHERE ({tag_conditions})
                AND is_valid = TRUE
                ORDER BY complexity_score ASC
                LIMIT %s
            """
            
            cursor.execute(query, (limit,))
            examples = cursor.fetchall()
            cursor.close()
            
            return examples
            
        except Error as e:
            print(f"获取相关示例失败: {e}")
            return []
    
    def _get_learning_resources(self, issues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """获取学习资源"""
        self._ensure_connection()
        
        if not self.connection:
            return []
        
        # 提取章节
        chapters = set()
        for issue in issues:
            chapter = issue.get('chapter', '')
            if chapter:
                chapters.add(chapter)
        
        if not chapters:
            return []
        
        try:
            cursor = self.connection.cursor(dictionary=True)
            
            # 查询知识点
            format_strings = ','.join(['%s'] * len(chapters))
            query = f"""
                SELECT 
                    id,
                    chapter,
                    concept,
                    description,
                    key_points,
                    difficulty_level,
                    view_count
                FROM sql_knowledge_points
                WHERE chapter IN ({format_strings})
                AND is_active = TRUE
                ORDER BY difficulty_level, id
            """
            
            cursor.execute(query, tuple(chapters))
            resources = cursor.fetchall()
            cursor.close()
            
            # 解析JSON字段
            for resource in resources:
                if resource.get('key_points'):
                    try:
                        resource['key_points'] = json.loads(resource['key_points'])
                    except:
                        resource['key_points'] = []
            
            return resources
            
        except Error as e:
            print(f"获取学习资源失败: {e}")
            return []
    
    def _get_recommended_exercises(self, issues: List[Dict[str, Any]], user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """获取推荐练习题"""
        self._ensure_connection()
        
        if not self.connection:
            return []
        
        # 提取章节
        chapters = set()
        for issue in issues:
            chapter = issue.get('chapter', '')
            if chapter:
                chapters.add(chapter)
        
        if not chapters:
            return []
        
        try:
            cursor = self.connection.cursor(dictionary=True)
            
            # 查询练习题
            format_strings = ','.join(['%s'] * len(chapters))
            query = f"""
                SELECT 
                    id,
                    chapter,
                    exercise_number,
                    title,
                    question,
                    hint,
                    difficulty_level,
                    success_rate
                FROM sql_exercises
                WHERE chapter IN ({format_strings})
                AND is_active = TRUE
                ORDER BY 
                    CASE difficulty_level
                        WHEN 'easy' THEN 1
                        WHEN 'medium' THEN 2
                        WHEN 'hard' THEN 3
                    END,
                    RAND()
                LIMIT 3
            """
            
            cursor.execute(query, tuple(chapters))
            exercises = cursor.fetchall()
            cursor.close()
            
            return exercises
            
        except Error as e:
            print(f"获取练习题失败: {e}")
            return []
    
    def _record_learning_progress(self, user_id: str, analysis: Dict[str, Any]):
        """记录学习进度"""
        self._ensure_connection()
        
        if not self.connection:
            return
        
        try:
            cursor = self.connection.cursor()
            
            # 获取学习路径中的章节
            learning_path = analysis.get('learning_path', [])
            
            for path_item in learning_path[:3]:  # 记录前3个章节
                chapter = path_item.get('chapter', '')
                if not chapter:
                    continue
                
                # 检查是否已有记录
                check_query = """
                    SELECT id FROM learning_progress
                    WHERE user_id = %s AND chapter = %s
                """
                cursor.execute(check_query, (user_id, chapter))
                existing = cursor.fetchone()
                
                if existing:
                    # 更新记录
                    update_query = """
                        UPDATE learning_progress
                        SET last_accessed_at = NOW(),
                            study_time_minutes = study_time_minutes + 5
                        WHERE id = %s
                    """
                    cursor.execute(update_query, (existing[0],))
                else:
                    # 插入新记录
                    insert_query = """
                        INSERT INTO learning_progress (
                            user_id, chapter, status, started_at, last_accessed_at
                        ) VALUES (%s, %s, 'in_progress', NOW(), NOW())
                    """
                    cursor.execute(insert_query, (user_id, chapter))
            
            self.connection.commit()
            cursor.close()
            
        except Error as e:
            print(f"记录学习进度失败: {e}")
    
    def get_learning_statistics(self, user_id: str) -> Dict[str, Any]:
        """获取学习统计"""
        self._ensure_connection()
        
        if not self.connection:
            return {}
        
        try:
            cursor = self.connection.cursor(dictionary=True)
            
            # 总体统计
            stats_query = """
                SELECT 
                    COUNT(*) as total_chapters,
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) as completed_chapters,
                    SUM(CASE WHEN status = 'mastered' THEN 1 ELSE 0 END) as mastered_chapters,
                    SUM(study_time_minutes) as total_study_time,
                    SUM(attempt_count) as total_attempts,
                    SUM(success_count) as total_successes
                FROM learning_progress
                WHERE user_id = %s
            """
            
            cursor.execute(stats_query, (user_id,))
            stats = cursor.fetchone()
            
            # 章节分布
            chapter_query = """
                SELECT 
                    chapter,
                    status,
                    completion_percentage,
                    study_time_minutes
                FROM learning_progress
                WHERE user_id = %s
                ORDER BY last_accessed_at DESC
                LIMIT 10
            """
            
            cursor.execute(chapter_query, (user_id,))
            recent_chapters = cursor.fetchall()
            
            cursor.close()
            
            return {
                'overall': stats,
                'recent_chapters': recent_chapters
            }
            
        except Error as e:
            print(f"获取学习统计失败: {e}")
            return {}
    
    def get_chapter_content(self, chapter_name: str) -> Dict[str, Any]:
        """获取章节内容"""
        self._ensure_connection()
        
        if not self.connection:
            return {}
        
        try:
            cursor = self.connection.cursor(dictionary=True)
            
            # 知识点
            kp_query = """
                SELECT 
                    id,
                    concept,
                    description,
                    key_points,
                    difficulty_level
                FROM sql_knowledge_points
                WHERE chapter = %s
                AND is_active = TRUE
                ORDER BY id
            """
            
            cursor.execute(kp_query, (chapter_name,))
            knowledge_points = cursor.fetchall()
            
            # 解析JSON
            for kp in knowledge_points:
                if kp.get('key_points'):
                    try:
                        kp['key_points'] = json.loads(kp['key_points'])
                    except:
                        kp['key_points'] = []
            
            # 示例
            example_query = """
                SELECT 
                    id,
                    sql_content,
                    sql_description,
                    complexity_level,
                    difficulty_level
                FROM sql_examples
                WHERE chapter = %s
                AND is_valid = TRUE
                ORDER BY complexity_score
                LIMIT 10
            """
            
            cursor.execute(example_query, (chapter_name,))
            examples = cursor.fetchall()
            
            # 练习题
            exercise_query = """
                SELECT 
                    id,
                    exercise_number,
                    title,
                    question,
                    difficulty_level
                FROM sql_exercises
                WHERE chapter = %s
                AND is_active = TRUE
                ORDER BY exercise_number
                LIMIT 5
            """
            
            cursor.execute(exercise_query, (chapter_name,))
            exercises = cursor.fetchall()
            
            cursor.close()
            
            return {
                'chapter': chapter_name,
                'knowledge_points': knowledge_points,
                'examples': examples,
                'exercises': exercises
            }
            
        except Error as e:
            print(f"获取章节内容失败: {e}")
            return {}
    
    def search_examples(self, keyword: str, limit: int = 10) -> List[Dict[str, Any]]:
        """搜索SQL示例"""
        self._ensure_connection()
        
        if not self.connection:
            return []
        
        try:
            cursor = self.connection.cursor(dictionary=True)
            
            query = """
                SELECT 
                    id,
                    chapter,
                    sql_content,
                    sql_description,
                    knowledge_point,
                    complexity_level
                FROM sql_examples
                WHERE (
                    sql_content LIKE %s
                    OR sql_description LIKE %s
                    OR knowledge_point LIKE %s
                )
                AND is_valid = TRUE
                LIMIT %s
            """
            
            like_pattern = f"%{keyword}%"
            cursor.execute(query, (like_pattern, like_pattern, like_pattern, limit))
            results = cursor.fetchall()
            cursor.close()
            
            return results
            
        except Error as e:
            print(f"搜索失败: {e}")
            return []
    
    def submit_exercise_answer(self, user_id: str, exercise_id: int, 
                               user_answer: str, is_correct: bool) -> Dict[str, Any]:
        """提交练习题答案"""
        self._ensure_connection()
        
        if not self.connection:
            return {'success': False, 'message': '数据库未连接'}
        
        try:
            cursor = self.connection.cursor()
            
            # 更新练习统计
            update_query = """
                UPDATE sql_exercises
                SET attempt_count = attempt_count + 1,
                    success_count = success_count + %s
                WHERE id = %s
            """
            cursor.execute(update_query, (1 if is_correct else 0, exercise_id))
            
            # 更新学习进度
            progress_query = """
                INSERT INTO learning_progress (
                    user_id, exercise_id, attempt_count, success_count, last_accessed_at
                ) VALUES (%s, %s, 1, %s, NOW())
                ON DUPLICATE KEY UPDATE
                    attempt_count = attempt_count + 1,
                    success_count = success_count + %s,
                    last_accessed_at = NOW()
            """
            cursor.execute(progress_query, (user_id, exercise_id, 
                                           1 if is_correct else 0,
                                           1 if is_correct else 0))
            
            self.connection.commit()
            cursor.close()
            
            return {
                'success': True,
                'is_correct': is_correct,
                'message': '答案已提交'
            }
            
        except Error as e:
            return {
                'success': False,
                'message': f'提交失败: {e}'
            }
    
    def close(self):
        """关闭连接"""
        if self.connection and self.connection.is_connected():
            self.connection.close()


# 便捷函数
def optimize_sql(sql: str, user_id: Optional[str] = None) -> OptimizationResult:
    """
    便捷函数：优化SQL
    
    Args:
        sql: SQL语句
        user_id: 用户ID
    
    Returns:
        OptimizationResult: 优化结果
    """
    integration = SQLOptimizerIntegration()
    try:
        result = integration.optimize_sql(sql, user_id)
        return result
    finally:
        integration.close()


def get_learning_path(user_id: str) -> List[Dict[str, Any]]:
    """
    便捷函数：获取学习路径
    
    Args:
        user_id: 用户ID
    
    Returns:
        List[Dict]: 学习路径
    """
    integration = SQLOptimizerIntegration()
    try:
        stats = integration.get_learning_statistics(user_id)
        return stats.get('recent_chapters', [])
    finally:
        integration.close()


if __name__ == '__main__':
    # 测试代码
    print("=" * 80)
    print("SQL优化器集成测试")
    print("=" * 80)
    
    integration = SQLOptimizerIntegration()
    
    # 测试SQL优化
    test_sqls = [
        "SELECT * FROM employees WHERE department_id = 10",
        "SELECT e.*, d.department_name FROM employees e, departments d WHERE e.department_id = d.department_id",
        "SELECT * FROM employees WHERE salary > (SELECT AVG(salary) FROM employees WHERE department_id = employees.department_id)",
    ]
    
    for sql in test_sqls:
        print(f"\n测试SQL: {sql[:60]}...")
        print("-" * 80)
        
        result = integration.optimize_sql(sql, user_id="test_user")
        
        if result.success:
            print(f"✓ 分析成功")
            print(f"  复杂度: {result.analysis.get('complexity', {}).get('level', '未知')}")
            print(f"  问题数: {len(result.analysis.get('issues', []))}")
            
            if result.improvements:
                print(f"  改进建议:")
                for imp in result.improvements[:3]:
                    print(f"    - {imp}")
            
            if result.related_examples:
                print(f"  相关示例: {len(result.related_examples)}个")
            
            if result.recommended_exercises:
                print(f"  推荐练习: {len(result.recommended_exercises)}个")
        else:
            print(f"✗ 分析失败: {result.error_message}")
    
    # 测试搜索
    print("\n" + "=" * 80)
    print("测试搜索功能")
    print("=" * 80)
    
    search_results = integration.search_examples("JOIN", limit=3)
    print(f"搜索 'JOIN' 找到 {len(search_results)} 个结果")
    for result in search_results:
        print(f"  - {result['chapter']}: {result['sql_description'][:50]}...")
    
    integration.close()
    
    print("\n" + "=" * 80)
    print("测试完成！")
    print("=" * 80)
