# 材料管理模块
"""
材料管理模块，负责处理：
1. 练习题解析和导入
2. 材料管理和查询
3. 与数据库的交互
"""

from .exercise_parser import ExerciseParser
from .exercise_importer import ExerciseImporter
from .material_manager import MaterialManager

__all__ = [
    'ExerciseParser',
    'ExerciseImporter',
    'MaterialManager'
]
