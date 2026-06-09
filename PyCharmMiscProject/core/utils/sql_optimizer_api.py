"""
SQL优化器API接口

提供RESTful风格的API接口，方便前端和其他模块调用

功能：
1. SQL分析和优化
2. 学习资源获取
3. 练习题管理
4. 学习进度跟踪

作者：AI Assistant
版本：1.0.0
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from typing import Dict, Any, Optional, List
from dataclasses import asdict
import json

from core.utils.sql_optimizer_integration import SQLOptimizerIntegration, optimize_sql
from core.utils.sql_optimizer_v2 import SQLOptimizerV2
from core.retrieval.hybrid_retriever import HybridRetriever
from core.material.material_manager import MaterialManager


class SQLOptimizerAPI:
    """SQL优化器API类"""
    
    def __init__(self):
        self.integration = SQLOptimizerIntegration()
        self.optimizer = SQLOptimizerV2()
        self.retriever = HybridRetriever()
        self.material_manager = MaterialManager()
    
    # ==================== SQL分析和优化 ====================
    
    def analyze_sql(self, sql: str, user_id: Optional[str] = None) -> Dict[str, Any]:
        """
        分析SQL语句
        
        Args:
            sql: SQL语句
            user_id: 用户ID（可选）
        
        Returns:
            Dict: 分析结果
        """
        try:
            result = self.integration.optimize_sql(sql, user_id)
            
            if result.success:
                # 使用混合检索获取相关资源
                hybrid_results = self.retriever.retrieve(sql, top_k=5)
                
                # 提取混合检索结果
                hybrid_resources = []
                for item in hybrid_results['results']:
                    hybrid_resources.append({
                        'content': item['content'],
                        'type': item['type'],
                        'source': item['source'],
                        'score': item['score']
                    })
                
                return {
                    'success': True,
                    'data': {
                        'original_sql': result.original_sql,
                        'optimized_sql': result.optimized_sql,
                        'analysis': result.analysis,
                        'improvements': result.improvements,
                        'related_examples': result.related_examples,
                        'learning_resources': result.learning_resources,
                        'recommended_exercises': result.recommended_exercises,
                        'hybrid_resources': hybrid_resources  # 新增混合检索结果
                    }
                }
            else:
                return {
                    'success': False,
                    'error': result.error_message
                }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def quick_analyze(self, sql: str) -> Dict[str, Any]:
        """
        快速分析SQL（不查询数据库）
        
        Args:
            sql: SQL语句
        
        Returns:
            Dict: 快速分析结果
        """
        try:
            analysis = self.optimizer.analyze_sql(sql)
            
            return {
                'success': True,
                'data': {
                    'sql_type': analysis.get('sql_type'),
                    'complexity': analysis.get('complexity'),
                    'issues': [
                        {
                            'type': issue['type'],
                            'description': issue['description'],
                            'severity': issue['severity'],
                            'chapter': issue['chapter']
                        }
                        for issue in analysis.get('issues', [])
                    ],
                    'suggestions': [
                        {
                            'type': sug['type'],
                            'description': sug['description'],
                            'example': sug['example'],
                            'benefit': sug['benefit']
                        }
                        for sug in analysis.get('suggestions', [])
                    ],
                    'index_suggestions': analysis.get('index_suggestions', []),
                    'knowledge_points': analysis.get('knowledge_points', []),
                    'learning_path': analysis.get('learning_path', [])
                }
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def validate_sql(self, sql: str) -> Dict[str, Any]:
        """
        验证SQL语法
        
        Args:
            sql: SQL语句
        
        Returns:
            Dict: 验证结果
        """
        try:
            validation = self.optimizer.validate_syntax(sql)
            
            return {
                'success': True,
                'data': validation
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def compare_sql(self, original_sql: str, optimized_sql: str) -> Dict[str, Any]:
        """
        比较两个SQL的性能
        
        Args:
            original_sql: 原始SQL
            optimized_sql: 优化后的SQL
        
        Returns:
            Dict: 比较结果
        """
        try:
            comparison = self.optimizer.compare_performance(original_sql, optimized_sql)
            
            return {
                'success': True,
                'data': comparison
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    # ==================== 学习资源 ====================
    
    def get_chapter_list(self) -> Dict[str, Any]:
        """
        获取章节列表
        
        Returns:
            Dict: 章节列表
        """
        chapters = [
            {
                'id': 'ch03',
                'name': '第03章_基本的SELECT语句',
                'title': '基本的SELECT语句',
                'difficulty': 'basic',
                'topics': ['SELECT基础', '列别名', '去重', '空值处理']
            },
            {
                'id': 'ch04',
                'name': '第04章_运算符',
                'title': '运算符',
                'difficulty': 'basic',
                'topics': ['算术运算符', '比较运算符', '逻辑运算符', '模糊查询']
            },
            {
                'id': 'ch05',
                'name': '第05章_排序与分页',
                'title': '排序与分页',
                'difficulty': 'basic',
                'topics': ['ORDER BY', 'LIMIT', '分页优化']
            },
            {
                'id': 'ch06',
                'name': '第06章_多表查询',
                'title': '多表查询',
                'difficulty': 'intermediate',
                'topics': ['JOIN', '笛卡尔积', 'UNION', '自连接']
            },
            {
                'id': 'ch07',
                'name': '第07章_单行函数',
                'title': '单行函数',
                'difficulty': 'intermediate',
                'topics': ['字符串函数', '数值函数', '日期函数', '流程控制']
            },
            {
                'id': 'ch08',
                'name': '第08章_聚合函数',
                'title': '聚合函数',
                'difficulty': 'intermediate',
                'topics': ['COUNT', 'SUM', 'AVG', 'GROUP BY', 'HAVING']
            },
            {
                'id': 'ch09',
                'name': '第09章_子查询',
                'title': '子查询',
                'difficulty': 'advanced',
                'topics': ['单行子查询', '多行子查询', '相关子查询', 'EXISTS']
            },
            {
                'id': 'ch12',
                'name': '第12章_MySQL数据类型精讲',
                'title': 'MySQL数据类型精讲',
                'difficulty': 'intermediate',
                'topics': ['数值类型', '字符串类型', '日期类型', 'JSON类型']
            },
            {
                'id': 'ch13',
                'name': '第13章_约束',
                'title': '约束',
                'difficulty': 'intermediate',
                'topics': ['主键', '外键', '唯一约束', '检查约束', '索引']
            },
            {
                'id': 'ch14',
                'name': '第14章_视图(View)',
                'title': '视图',
                'difficulty': 'advanced',
                'topics': ['创建视图', '更新视图', '视图优化']
            },
            {
                'id': 'ch15',
                'name': '第15章_存储过程与存储函数',
                'title': '存储过程与存储函数',
                'difficulty': 'advanced',
                'topics': ['存储过程', '存储函数', '参数传递', '流程控制']
            },
            {
                'id': 'ch16',
                'name': '第16章_变量、流程控制与游标',
                'title': '变量、流程控制与游标',
                'difficulty': 'expert',
                'topics': ['变量', '条件判断', '循环', '游标']
            },
            {
                'id': 'ch18',
                'name': '第18章_MySQL8.0的其它新特性',
                'title': 'MySQL 8.0新特性',
                'difficulty': 'expert',
                'topics': ['窗口函数', 'CTE', '降序索引', 'JSON增强']
            }
        ]
        
        return {
            'success': True,
            'data': {
                'chapters': chapters,
                'total': len(chapters)
            }
        }
    
    def get_chapter_content(self, chapter_name: str) -> Dict[str, Any]:
        """
        获取章节内容
        
        Args:
            chapter_name: 章节名称
        
        Returns:
            Dict: 章节内容
        """
        try:
            content = self.integration.get_chapter_content(chapter_name)
            
            return {
                'success': True,
                'data': content
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def get_knowledge_point(self, knowledge_point_id: int) -> Dict[str, Any]:
        """
        获取知识点详情
        
        Args:
            knowledge_point_id: 知识点ID
        
        Returns:
            Dict: 知识点详情
        """
        # 这里应该查询数据库
        # 简化实现
        return {
            'success': True,
            'data': {
                'id': knowledge_point_id,
                'message': '知识点详情功能待实现'
            }
        }
    
    def search_examples(self, keyword: str, limit: int = 10) -> Dict[str, Any]:
        """
        搜索SQL示例
        
        Args:
            keyword: 搜索关键词
            limit: 返回数量限制
        
        Returns:
            Dict: 搜索结果
        """
        try:
            # 使用混合检索器搜索
            hybrid_results = self.retriever.retrieve(keyword, top_k=limit)
            
            # 提取SQL相关的结果
            sql_results = []
            for item in hybrid_results['results']:
                if 'sql' in item['type'] or 'exercise' in item['type']:
                    sql_results.append({
                        'content': item['content'],
                        'type': item['type'],
                        'source': item['source'],
                        'score': item['score'],
                        'metadata': item.get('metadata', {})
                    })
            
            # 如果混合检索没有结果，使用原有方法
            if not sql_results:
                results = self.integration.search_examples(keyword, limit)
                return {
                    'success': True,
                    'data': {
                        'keyword': keyword,
                        'results': results,
                        'total': len(results)
                    }
                }
            
            return {
                'success': True,
                'data': {
                    'keyword': keyword,
                    'results': sql_results,
                    'total': len(sql_results),
                    'hybrid_search': True
                }
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    # ==================== 练习题 ====================
    
    def get_exercises(self, chapter: Optional[str] = None, 
                     difficulty: Optional[str] = None,
                     limit: int = 10) -> Dict[str, Any]:
        """
        获取练习题
        
        Args:
            chapter: 章节名称（可选）
            difficulty: 难度级别（可选）
            limit: 返回数量限制
        
        Returns:
            Dict: 练习题列表
        """
        try:
            # 使用材料管理器获取练习题
            exercises = self.material_manager.get_exercises(
                chapter=chapter,
                limit=limit
            )
            
            # 过滤难度
            if difficulty:
                exercises = [ex for ex in exercises if ex['difficulty'] == difficulty]
            
            # 格式化结果
            formatted_exercises = []
            for exercise in exercises:
                formatted_exercises.append({
                    'id': exercise['id'],
                    'chapter': exercise['chapter'],
                    'type': exercise['exercise_type'],
                    'question': exercise['question_text'],
                    'difficulty': exercise['difficulty'],
                    'source_file': exercise['source_file']
                })
            
            return {
                'success': True,
                'data': {
                    'exercises': formatted_exercises,
                    'total': len(formatted_exercises),
                    'filters': {
                        'chapter': chapter,
                        'difficulty': difficulty
                    }
                }
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def get_exercise_detail(self, exercise_id: int) -> Dict[str, Any]:
        """
        获取练习题详情
        
        Args:
            exercise_id: 练习题ID
        
        Returns:
            Dict: 练习题详情
        """
        try:
            # 获取所有练习题并查找指定ID的练习
            exercises = self.material_manager.get_exercises(limit=1000)
            exercise = None
            
            for ex in exercises:
                if ex['id'] == exercise_id:
                    exercise = ex
                    break
            
            if not exercise:
                return {
                    'success': False,
                    'error': '练习题不存在'
                }
            
            return {
                'success': True,
                'data': {
                    'id': exercise['id'],
                    'chapter': exercise['chapter'],
                    'type': exercise['exercise_type'],
                    'question': exercise['question_text'],
                    'answer': exercise['answer'],
                    'solution_sql': exercise['solution_sql'],
                    'hints': exercise['hints'],
                    'difficulty': exercise['difficulty'],
                    'knowledge_points': exercise['knowledge_points'],
                    'source_file': exercise['source_file'],
                    'created_at': exercise['created_at']
                }
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def submit_answer(self, user_id: str, exercise_id: int, 
                     answer: str) -> Dict[str, Any]:
        """
        提交练习题答案
        
        Args:
            user_id: 用户ID
            exercise_id: 练习题ID
            answer: 用户答案
        
        Returns:
            Dict: 提交结果
        """
        # 这里应该验证答案并记录
        # 简化实现
        return {
            'success': True,
            'data': {
                'exercise_id': exercise_id,
                'is_correct': True,  # 应该实际验证
                'message': '答案已提交'
            }
        }
    
    # ==================== 学习进度 ====================
    
    def get_learning_statistics(self, user_id: str) -> Dict[str, Any]:
        """
        获取学习统计
        
        Args:
            user_id: 用户ID
        
        Returns:
            Dict: 学习统计
        """
        try:
            stats = self.integration.get_learning_statistics(user_id)
            
            return {
                'success': True,
                'data': stats
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def get_learning_path(self, user_id: str) -> Dict[str, Any]:
        """
        获取学习路径
        
        Args:
            user_id: 用户ID
        
        Returns:
            Dict: 学习路径
        """
        try:
            stats = self.integration.get_learning_statistics(user_id)
            recent_chapters = stats.get('recent_chapters', [])
            
            return {
                'success': True,
                'data': {
                    'current_progress': recent_chapters[:3] if recent_chapters else [],
                    'recommended_next': self._recommend_next_chapters(recent_chapters),
                    'overall_stats': stats.get('overall', {})
                }
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _recommend_next_chapters(self, recent_chapters: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """推荐下一个学习的章节"""
        # 简化实现，基于最近学习的章节推荐
        chapter_order = [
            '第03章_基本的SELECT语句',
            '第04章_运算符',
            '第05章_排序与分页',
            '第06章_多表查询',
            '第07章_单行函数',
            '第08章_聚合函数',
            '第09章_子查询',
            '第12章_MySQL数据类型精讲',
            '第13章_约束',
            '第14章_视图(View)',
            '第15章_存储过程与存储函数',
            '第16章_变量、流程控制与游标',
            '第18章_MySQL8.0的其它新特性'
        ]
        
        if not recent_chapters:
            return [{'chapter': chapter_order[0], 'reason': '从基础开始'}]
        
        # 找到最近学习的章节索引
        recent_chapter_names = [ch.get('chapter', '') for ch in recent_chapters]
        last_chapter = recent_chapter_names[0] if recent_chapter_names else ''
        
        try:
            last_index = chapter_order.index(last_chapter)
            next_index = last_index + 1
            
            if next_index < len(chapter_order):
                return [{
                    'chapter': chapter_order[next_index],
                    'reason': '继续学习下一个章节'
                }]
        except ValueError:
            pass
        
        return []
    
    def update_learning_progress(self, user_id: str, chapter: str, 
                                progress: float) -> Dict[str, Any]:
        """
        更新学习进度
        
        Args:
            user_id: 用户ID
            chapter: 章节名称
            progress: 进度百分比
        
        Returns:
            Dict: 更新结果
        """
        # 这里应该更新数据库
        return {
            'success': True,
            'data': {
                'user_id': user_id,
                'chapter': chapter,
                'progress': progress,
                'message': '进度已更新'
            }
        }
    
    # ==================== 工具方法 ====================
    
    def get_performance_patterns(self) -> Dict[str, Any]:
        """
        获取性能模式列表
        
        Returns:
            Dict: 性能模式列表
        """
        from core.utils.sql_optimizer_v2 import PERFORMANCE_PATTERNS_V2
        
        patterns = []
        for pattern_name, pattern_info in PERFORMANCE_PATTERNS_V2.items():
            patterns.append({
                'name': pattern_name,
                'issue': pattern_info['issue'],
                'severity': pattern_info['severity'],
                'chapter': pattern_info['chapter']
            })
        
        return {
            'success': True,
            'data': {
                'patterns': patterns,
                'total': len(patterns)
            }
        }
    
    def get_optimization_rules(self) -> Dict[str, Any]:
        """
        获取优化规则列表
        
        Returns:
            Dict: 优化规则列表
        """
        from core.utils.sql_optimizer_v2 import OPTIMIZATION_RULES_V2
        
        rules = []
        for rule_name, rule_info in OPTIMIZATION_RULES_V2.items():
            rules.append({
                'name': rule_name,
                'issue': rule_info['issue'],
                'suggestion': rule_info['suggestion'],
                'benefit': rule_info['benefit'],
                'difficulty': rule_info['difficulty'],
                'chapter': rule_info['chapter']
            })
        
        return {
            'success': True,
            'data': {
                'rules': rules,
                'total': len(rules)
            }
        }
    
    def get_material_statistics(self) -> Dict[str, Any]:
        """
        获取材料统计信息
        
        Returns:
            Dict: 材料统计信息
        """
        try:
            stats = self.material_manager.get_statistics()
            return stats
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def close(self):
        """关闭资源"""
        if hasattr(self.integration, 'close'):
            self.integration.close()


# 全局API实例
_api_instance = None


def get_api() -> SQLOptimizerAPI:
    """获取API实例（单例模式）"""
    global _api_instance
    if _api_instance is None:
        _api_instance = SQLOptimizerAPI()
    return _api_instance


# 便捷函数
def api_analyze_sql(sql: str, user_id: Optional[str] = None) -> Dict[str, Any]:
    """API: 分析SQL"""
    api = get_api()
    return api.analyze_sql(sql, user_id)


def api_quick_analyze(sql: str) -> Dict[str, Any]:
    """API: 快速分析SQL"""
    api = get_api()
    return api.quick_analyze(sql)


def api_validate_sql(sql: str) -> Dict[str, Any]:
    """API: 验证SQL"""
    api = get_api()
    return api.validate_sql(sql)


def api_get_chapter_list() -> Dict[str, Any]:
    """API: 获取章节列表"""
    api = get_api()
    return api.get_chapter_list()


def api_search_examples(keyword: str, limit: int = 10) -> Dict[str, Any]:
    """API: 搜索示例"""
    api = get_api()
    return api.search_examples(keyword, limit)


def api_get_material_statistics() -> Dict[str, Any]:
    """API: 获取材料统计信息"""
    api = get_api()
    return api.get_material_statistics()


if __name__ == '__main__':
    # 测试API
    print("=" * 80)
    print("SQL优化器API测试")
    print("=" * 80)
    
    api = SQLOptimizerAPI()
    
    # 测试SQL分析
    print("\n1. 测试SQL分析")
    print("-" * 80)
    
    test_sql = "SELECT * FROM employees WHERE department_id = 10"
    result = api.quick_analyze(test_sql)
    
    if result['success']:
        print(f"✓ SQL分析成功")
        data = result['data']
        print(f"  SQL类型: {data['sql_type']}")
        print(f"  复杂度: {data['complexity']['level']} (分数: {data['complexity']['total_score']})")
        print(f"  问题数: {len(data['issues'])}")
        print(f"  建议数: {len(data['suggestions'])}")
        
        if data['issues']:
            print(f"\n  检测到的问题:")
            for issue in data['issues'][:3]:
                print(f"    - [{issue['severity']}] {issue['description']}")
    else:
        print(f"✗ 分析失败: {result.get('error')}")
    
    # 测试章节列表
    print("\n2. 测试章节列表")
    print("-" * 80)
    
    result = api.get_chapter_list()
    if result['success']:
        chapters = result['data']['chapters']
        print(f"✓ 获取到 {len(chapters)} 个章节")
        print(f"  前3个章节:")
        for ch in chapters[:3]:
            print(f"    - {ch['name']}: {', '.join(ch['topics'][:2])}...")
    
    # 测试性能模式
    print("\n3. 测试性能模式")
    print("-" * 80)
    
    result = api.get_performance_patterns()
    if result['success']:
        patterns = result['data']['patterns']
        print(f"✓ 共有 {len(patterns)} 个性能模式")
        print(f"  高严重级别模式数: {sum(1 for p in patterns if p['severity'] == 'high')}")
    
    # 测试优化规则
    print("\n4. 测试优化规则")
    print("-" * 80)
    
    result = api.get_optimization_rules()
    if result['success']:
        rules = result['data']['rules']
        print(f"✓ 共有 {len(rules)} 个优化规则")
        print(f"  简单难度规则数: {sum(1 for r in rules if r['difficulty'] == 'easy')}")
        print(f"  困难难度规则数: {sum(1 for r in rules if r['difficulty'] == 'hard')}")
    
    api.close()
    
    print("\n" + "=" * 80)
    print("API测试完成！")
    print("=" * 80)
