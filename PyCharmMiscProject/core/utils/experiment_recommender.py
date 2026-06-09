from typing import List, Dict, Optional, Any
import json
from datetime import datetime


class ExperimentRecommender:
    """实验推荐模块类
    
    提供：
    - 基于学习进度的实验推荐
    - 基于知识掌握情况的个性化推荐
    - 实验难度匹配
    - 实验资源管理
    """
    
    def __init__(self):
        self.experiment_database = self._init_experiment_database()
        self.student_progress = {}
        self.knowledge_mastery = {}
    
    def _init_experiment_database(self) -> Dict[str, Any]:
        """初始化实验数据库"""
        return {
            'experiments': {
                'exp_001': {
                    'id': 'exp_001',
                    'title': '数据库基本操作实验',
                    'description': '学习数据库的创建、表的定义、数据的插入、查询、更新和删除操作',
                    'category': '基础操作',
                    'difficulty': '入门',
                    'prerequisites': [],
                    'knowledge_points': ['数据库创建', '表定义', 'CRUD操作'],
                    'estimated_time': 60,
                    'chapter': 1,
                    'skills': ['SQL基础', 'DDL', 'DML']
                },
                'exp_002': {
                    'id': 'exp_002',
                    'title': 'SQL查询进阶实验',
                    'description': '掌握复杂查询、多表连接、子查询、聚合函数等高级查询技术',
                    'category': '查询技术',
                    'difficulty': '中级',
                    'prerequisites': ['exp_001'],
                    'knowledge_points': ['多表连接', '子查询', '聚合函数', '分组查询'],
                    'estimated_time': 90,
                    'chapter': 2,
                    'skills': ['JOIN', '子查询', 'GROUP BY', '聚合函数']
                },
                'exp_003': {
                    'id': 'exp_003',
                    'title': '索引与性能优化实验',
                    'description': '学习索引的创建、使用和优化，理解索引对查询性能的影响',
                    'category': '性能优化',
                    'difficulty': '中级',
                    'prerequisites': ['exp_002'],
                    'knowledge_points': ['索引创建', '索引类型', '查询优化', '执行计划'],
                    'estimated_time': 120,
                    'chapter': 3,
                    'skills': ['索引', 'EXPLAIN', '性能调优']
                },
                'exp_004': {
                    'id': 'exp_004',
                    'title': '事务与并发控制实验',
                    'description': '理解事务的ACID特性，学习事务的隔离级别和并发控制机制',
                    'category': '事务管理',
                    'difficulty': '高级',
                    'prerequisites': ['exp_002'],
                    'knowledge_points': ['事务', 'ACID', '隔离级别', '锁机制', '并发控制'],
                    'estimated_time': 120,
                    'chapter': 4,
                    'skills': ['事务管理', '锁', 'MVCC', '死锁处理']
                },
                'exp_005': {
                    'id': 'exp_005',
                    'title': '数据库设计实验',
                    'description': '学习ER图设计、范式理论、数据库规范化设计方法',
                    'category': '数据库设计',
                    'difficulty': '中级',
                    'prerequisites': ['exp_001'],
                    'knowledge_points': ['ER图', '范式理论', '1NF', '2NF', '3NF', 'BCNF'],
                    'estimated_time': 150,
                    'chapter': 5,
                    'skills': ['ER设计', '范式', '数据库规范化']
                },
                'exp_006': {
                    'id': 'exp_006',
                    'title': '存储过程与触发器实验',
                    'description': '学习存储过程、函数、触发器的编写和使用',
                    'category': '高级编程',
                    'difficulty': '高级',
                    'prerequisites': ['exp_002', 'exp_004'],
                    'knowledge_points': ['存储过程', '函数', '触发器', '游标'],
                    'estimated_time': 120,
                    'chapter': 6,
                    'skills': ['存储过程', '触发器', '游标']
                },
                'exp_007': {
                    'id': 'exp_007',
                    'title': '数据库备份与恢复实验',
                    'description': '学习数据库的备份策略、备份方法和恢复技术',
                    'category': '运维管理',
                    'difficulty': '中级',
                    'prerequisites': ['exp_001'],
                    'knowledge_points': ['备份', '恢复', '日志', '灾难恢复'],
                    'estimated_time': 90,
                    'chapter': 7,
                    'skills': ['备份', '恢复', '日志管理']
                },
                'exp_008': {
                    'id': 'exp_008',
                    'title': '数据库安全与权限管理实验',
                    'description': '学习用户管理、权限控制、角色管理等数据库安全机制',
                    'category': '安全管理',
                    'difficulty': '中级',
                    'prerequisites': ['exp_001'],
                    'knowledge_points': ['用户管理', '权限控制', '角色', '视图权限'],
                    'estimated_time': 90,
                    'chapter': 8,
                    'skills': ['GRANT', 'REVOKE', '角色管理']
                }
            }
        }
    
    def recommend_experiments(self, student_id: str,
                             top_n: int = 3) -> List[Dict[str, Any]]:
        """为学生推荐实验
        
        Args:
            student_id: 学生ID
            top_n: 推荐实验数量
        
        Returns:
            推荐的实验列表
        """
        if student_id not in self.student_progress:
            self._init_student_progress(student_id)
        
        progress = self.student_progress[student_id]
        completed_experiments = progress.get('completed_experiments', [])
        current_chapter = progress.get('current_chapter', 1)
        skill_level = progress.get('skill_level', 'beginner')
        
        recommendations = []
        
        for exp_id, experiment in self.experiment_database['experiments'].items():
            if exp_id in completed_experiments:
                continue
            
            score = self._calculate_recommendation_score(
                experiment,
                completed_experiments,
                current_chapter,
                skill_level
            )
            
            if score > 0:
                recommendations.append({
                    'experiment': experiment,
                    'score': score,
                    'reason': self._get_recommendation_reason(experiment, score)
                })
        
        recommendations.sort(key=lambda x: x['score'], reverse=True)
        
        return recommendations[:top_n]
    
    def _calculate_recommendation_score(self, experiment: Dict[str, Any],
                                        completed_experiments: List[str],
                                        current_chapter: int,
                                        skill_level: str) -> float:
        """计算推荐分数"""
        score = 0.0
        
        prerequisites = experiment.get('prerequisites', [])
        if all(pre in completed_experiments for pre in prerequisites):
            score += 50.0
        
        exp_chapter = experiment.get('chapter', 1)
        if exp_chapter == current_chapter:
            score += 30.0
        elif exp_chapter == current_chapter + 1:
            score += 20.0
        elif exp_chapter <= current_chapter:
            score += 10.0
        
        difficulty = experiment.get('difficulty', '入门')
        if skill_level == 'beginner' and difficulty == '入门':
            score += 20.0
        elif skill_level == 'intermediate' and difficulty in ['入门', '中级']:
            score += 20.0
        elif skill_level == 'advanced' and difficulty in ['中级', '高级']:
            score += 20.0
        
        return score
    
    def _get_recommendation_reason(self, experiment: Dict[str, Any],
                                    score: float) -> str:
        """获取推荐原因"""
        reasons = []
        
        if score >= 80:
            reasons.append('强烈推荐：完全符合当前学习进度')
        elif score >= 60:
            reasons.append('推荐：适合当前学习阶段')
        elif score >= 40:
            reasons.append('可以尝试：有一定挑战性')
        
        difficulty = experiment.get('difficulty', '入门')
        reasons.append(f'难度等级：{difficulty}')
        
        chapter = experiment.get('chapter', 1)
        reasons.append(f'对应章节：第{chapter}章')
        
        return '；'.join(reasons)
    
    def _init_student_progress(self, student_id: str):
        """初始化学生进度"""
        self.student_progress[student_id] = {
            'student_id': student_id,
            'completed_experiments': [],
            'current_chapter': 1,
            'skill_level': 'beginner',
            'total_experiments_completed': 0,
            'last_updated': datetime.now().isoformat()
        }
    
    def update_student_progress(self, student_id: str,
                                experiment_id: str,
                                performance: Dict[str, Any]):
        """更新学生进度
        
        Args:
            student_id: 学生ID
            experiment_id: 实验ID
            performance: 实验表现数据
        """
        if student_id not in self.student_progress:
            self._init_student_progress(student_id)
        
        progress = self.student_progress[student_id]
        
        if experiment_id not in progress['completed_experiments']:
            progress['completed_experiments'].append(experiment_id)
            progress['total_experiments_completed'] += 1
        
        experiment = self.experiment_database['experiments'].get(experiment_id)
        if experiment:
            exp_chapter = experiment.get('chapter', 1)
            if exp_chapter > progress['current_chapter']:
                progress['current_chapter'] = exp_chapter
        
        self._update_skill_level(student_id, performance)
        
        progress['last_updated'] = datetime.now().isoformat()
    
    def _update_skill_level(self, student_id: str, performance: Dict[str, Any]):
        """更新学生技能水平"""
        progress = self.student_progress[student_id]
        completed_count = progress['total_experiments_completed']
        
        if completed_count >= 6:
            progress['skill_level'] = 'advanced'
        elif completed_count >= 3:
            progress['skill_level'] = 'intermediate'
        else:
            progress['skill_level'] = 'beginner'
    
    def get_experiment_by_id(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """根据ID获取实验
        
        Args:
            experiment_id: 实验ID
        
        Returns:
            实验信息
        """
        return self.experiment_database['experiments'].get(experiment_id)
    
    def get_experiments_by_category(self, category: str) -> List[Dict[str, Any]]:
        """按类别获取实验
        
        Args:
            category: 实验类别
        
        Returns:
            实验列表
        """
        return [
            exp for exp in self.experiment_database['experiments'].values()
            if exp.get('category') == category
        ]
    
    def get_experiments_by_difficulty(self, difficulty: str) -> List[Dict[str, Any]]:
        """按难度获取实验
        
        Args:
            difficulty: 难度级别
        
        Returns:
            实验列表
        """
        return [
            exp for exp in self.experiment_database['experiments'].values()
            if exp.get('difficulty') == difficulty
        ]
    
    def get_experiments_by_chapter(self, chapter: int) -> List[Dict[str, Any]]:
        """按章节获取实验
        
        Args:
            chapter: 章节号
        
        Returns:
            实验列表
        """
        return [
            exp for exp in self.experiment_database['experiments'].values()
            if exp.get('chapter') == chapter
        ]
    
    def get_student_progress(self, student_id: str) -> Dict[str, Any]:
        """获取学生进度
        
        Args:
            student_id: 学生ID
        
        Returns:
            学生进度信息
        """
        if student_id not in self.student_progress:
            self._init_student_progress(student_id)
        
        progress = self.student_progress[student_id].copy()
        
        total_experiments = len(self.experiment_database['experiments'])
        completed_count = progress['total_experiments_completed']
        progress['completion_rate'] = completed_count / total_experiments if total_experiments > 0 else 0
        
        return progress
    
    def get_learning_path(self, student_id: str) -> List[Dict[str, Any]]:
        """获取学习路径
        
        Args:
            student_id: 学生ID
        
        Returns:
            学习路径（按推荐顺序排列的实验）
        """
        all_recommendations = self.recommend_experiments(student_id, top_n=100)
        
        learning_path = []
        for item in all_recommendations:
            experiment = item['experiment']
            learning_path.append({
                'experiment_id': experiment['id'],
                'title': experiment['title'],
                'difficulty': experiment['difficulty'],
                'chapter': experiment['chapter'],
                'estimated_time': experiment['estimated_time'],
                'recommendation_score': item['score']
            })
        
        return learning_path
    
    def analyze_knowledge_gaps(self, student_id: str) -> Dict[str, Any]:
        """分析知识缺口
        
        Args:
            student_id: 学生ID
        
        Returns:
            知识缺口分析结果
        """
        if student_id not in self.student_progress:
            self._init_student_progress(student_id)
        
        progress = self.student_progress[student_id]
        completed_experiments = progress['completed_experiments']
        
        all_knowledge_points = set()
        mastered_knowledge_points = set()
        
        for exp_id, experiment in self.experiment_database['experiments'].items():
            knowledge_points = experiment.get('knowledge_points', [])
            all_knowledge_points.update(knowledge_points)
            
            if exp_id in completed_experiments:
                mastered_knowledge_points.update(knowledge_points)
        
        knowledge_gaps = all_knowledge_points - mastered_knowledge_points
        
        return {
            'total_knowledge_points': len(all_knowledge_points),
            'mastered_knowledge_points': len(mastered_knowledge_points),
            'knowledge_gaps': list(knowledge_gaps),
            'mastery_rate': len(mastered_knowledge_points) / len(all_knowledge_points) if all_knowledge_points else 0
        }
    
    def add_custom_experiment(self, experiment: Dict[str, Any]) -> bool:
        """添加自定义实验
        
        Args:
            experiment: 实验信息
        
        Returns:
            是否成功
        """
        exp_id = experiment.get('id')
        
        if not exp_id:
            return False
        
        if exp_id in self.experiment_database['experiments']:
            return False
        
        required_fields = ['id', 'title', 'description', 'category', 'difficulty']
        for field in required_fields:
            if field not in experiment:
                return False
        
        self.experiment_database['experiments'][exp_id] = experiment
        
        return True
    
    def get_experiment_statistics(self) -> Dict[str, Any]:
        """获取实验统计信息"""
        experiments = self.experiment_database['experiments']
        
        stats = {
            'total_experiments': len(experiments),
            'by_category': {},
            'by_difficulty': {},
            'by_chapter': {}
        }
        
        for exp in experiments.values():
            category = exp.get('category', '未知')
            stats['by_category'][category] = stats['by_category'].get(category, 0) + 1
            
            difficulty = exp.get('difficulty', '未知')
            stats['by_difficulty'][difficulty] = stats['by_difficulty'].get(difficulty, 0) + 1
            
            chapter = exp.get('chapter', 0)
            stats['by_chapter'][chapter] = stats['by_chapter'].get(chapter, 0) + 1
        
        return stats
