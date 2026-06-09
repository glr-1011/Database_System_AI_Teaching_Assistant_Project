from typing import Dict, List, Optional
from core.material.exercise_importer import ExerciseImporter
from core.database.structured_db import StructuredDBManager
from core.retrieval.hybrid_retriever import HybridRetriever


class MaterialManager:
    """材料管理器
    
    后端材料管理模块，提供：
    1. 材料导入API
    2. 材料查询API
    3. 材料统计API
    """
    
    def __init__(self):
        """初始化材料管理器"""
        self.importer = ExerciseImporter()
        self.structured_db = StructuredDBManager()
        self.retriever = HybridRetriever()
    
    def import_exercises(self, directory: str) -> Dict:
        """导入练习题
        
        Args:
            directory: 练习题目录
            
        Returns:
            导入结果
        """
        return self.importer.import_exercise_directory(directory)
    
    def import_sql_examples(self, directory: str) -> Dict:
        """导入SQL示例
        
        Args:
            directory: SQL文件目录
            
        Returns:
            导入结果
        """
        return self.importer.import_sql_examples(directory)
    
    def search_materials(self, query: str, top_k: int = 5) -> Dict:
        """搜索材料
        
        Args:
            query: 搜索关键词
            top_k: 返回结果数量
            
        Returns:
            搜索结果
        """
        return self.retriever.retrieve(query, top_k=top_k)
    
    def get_exercises(self, chapter: Optional[str] = None,
                     exercise_type: Optional[str] = None,
                     limit: int = 100) -> List[Dict]:
        """获取练习题
        
        Args:
            chapter: 章节
            exercise_type: 练习题类型
            limit: 限制数量
            
        Returns:
            练习题列表
        """
        return self.structured_db.get_exercises(
            chapter=chapter,
            exercise_type=exercise_type,
            limit=limit
        )
    
    def get_sql_examples(self, chapter: Optional[str] = None,
                        category: Optional[str] = None,
                        limit: int = 100) -> List[Dict]:
        """获取SQL示例
        
        Args:
            chapter: 章节
            category: 类别
            limit: 限制数量
            
        Returns:
            SQL示例列表
        """
        return self.structured_db.get_sql_examples(
            chapter=chapter,
            category=category,
            limit=limit
        )
    
    def get_statistics(self) -> Dict:
        """获取材料统计信息
        
        Returns:
            统计信息
        """
        try:
            # 获取练习题统计
            exercises = self.structured_db.get_exercises(limit=1000)
            exercise_count = len(exercises)
            exercise_by_type = {}
            exercise_by_chapter = {}
            
            for exercise in exercises:
                # 按类型统计
                exercise_type = exercise['exercise_type']
                exercise_by_type[exercise_type] = exercise_by_type.get(exercise_type, 0) + 1
                
                # 按章节统计
                chapter = exercise['chapter']
                exercise_by_chapter[chapter] = exercise_by_chapter.get(chapter, 0) + 1
            
            # 获取SQL示例统计
            sql_examples = self.structured_db.get_sql_examples(limit=1000)
            sql_example_count = len(sql_examples)
            sql_by_category = {}
            sql_by_chapter = {}
            
            for example in sql_examples:
                # 按类别统计
                category = example['category']
                sql_by_category[category] = sql_by_category.get(category, 0) + 1
                
                # 按章节统计
                chapter = example['chapter']
                sql_by_chapter[chapter] = sql_by_chapter.get(chapter, 0) + 1
            
            return {
                'status': 'success',
                'statistics': {
                    'total_exercises': exercise_count,
                    'exercises_by_type': exercise_by_type,
                    'exercises_by_chapter': exercise_by_chapter,
                    'total_sql_examples': sql_example_count,
                    'sql_examples_by_category': sql_by_category,
                    'sql_examples_by_chapter': sql_by_chapter
                }
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }
    
    def add_exercise(self, chapter: str, exercise_type: str, question_text: str,
                    answer: Optional[str] = None, solution_sql: Optional[str] = None,
                    hints: Optional[str] = None, difficulty: str = 'medium',
                    knowledge_points: Optional[Dict] = None, source_file: Optional[str] = None) -> Dict:
        """添加练习题
        
        Args:
            chapter: 章节
            exercise_type: 练习题类型
            question_text: 问题文本
            answer: 答案
            solution_sql: 解决方案SQL
            hints: 提示
            difficulty: 难度
            knowledge_points: 知识点
            source_file: 源文件
            
        Returns:
            添加结果
        """
        try:
            exercise_id = self.structured_db.add_exercise(
                chapter=chapter,
                exercise_type=exercise_type,
                question_text=question_text,
                answer=answer,
                solution_sql=solution_sql,
                hints=hints,
                difficulty=difficulty,
                knowledge_points=knowledge_points,
                source_file=source_file
            )
            
            return {
                'status': 'success',
                'exercise_id': exercise_id
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }
    
    def add_sql_example(self, chapter: str, category: str, sql_text: str,
                       description: Optional[str] = None, difficulty: Optional[str] = None,
                       tags: Optional[List[str]] = None, source_file: Optional[str] = None) -> Dict:
        """添加SQL示例
        
        Args:
            chapter: 章节
            category: 类别
            sql_text: SQL文本
            description: 描述
            difficulty: 难度
            tags: 标签
            source_file: 源文件
            
        Returns:
            添加结果
        """
        try:
            example_id = self.structured_db.add_sql_example(
                chapter=chapter,
                category=category,
                sql_text=sql_text,
                description=description,
                difficulty=difficulty,
                tags=tags,
                source_file=source_file
            )
            
            return {
                'status': 'success',
                'example_id': example_id
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }


if __name__ == "__main__":
    # 测试代码
    manager = MaterialManager()
    
    # 测试获取统计信息
    stats = manager.get_statistics()
    print("材料统计信息:")
    print(stats)
    
    # 测试搜索
    search_result = manager.search_materials("查询员工信息", top_k=3)
    print("\n搜索结果:")
    print(f"查询: {search_result['query']}")
    print(f"执行时间: {search_result['execution_time']:.4f}秒")
    print(f"总候选数: {search_result['total_candidates']}")
    
    for i, item in enumerate(search_result['results'], 1):
        print(f"\n{i}. 分数: {item['score']:.4f}")
        print(f"   来源: {item['source']}")
        print(f"   类型: {item['type']}")
        print(f"   内容: {item['content'][:150]}...")
