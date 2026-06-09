import time
import logging
from typing import Dict, Any, List
from functools import wraps

logger = logging.getLogger(__name__)


class PerformanceAnalyzer:
    """性能分析器
    
    用于记录和分析各模块的处理时间，确保各模块处理时间在5秒以内。
    """
    
    def __init__(self):
        self.records = {}
        self.module_times = {}
    
    def start(self, module_name: str):
        """开始记录模块处理时间
        
        Args:
            module_name: 模块名称
        """
        if module_name not in self.records:
            self.records[module_name] = []
        
        start_time = time.time()
        self.records[module_name].append({
            'start_time': start_time,
            'end_time': None,
            'duration': None
        })
        
        logger.debug(f"开始计时: {module_name}")
    
    def end(self, module_name: str) -> float:
        """结束记录模块处理时间
        
        Args:
            module_name: 模块名称
            
        Returns:
            处理时间（秒）
        """
        if module_name not in self.records or not self.records[module_name]:
            logger.warning(f"模块 {module_name} 没有开始记录")
            return 0.0
        
        record = self.records[module_name][-1]
        if record['end_time'] is not None:
            logger.warning(f"模块 {module_name} 已经结束记录")
            return record['duration']
        
        end_time = time.time()
        duration = end_time - record['start_time']
        
        record['end_time'] = end_time
        record['duration'] = duration
        
        # 记录模块的平均处理时间
        if module_name not in self.module_times:
            self.module_times[module_name] = []
        self.module_times[module_name].append(duration)
        
        logger.debug(f"结束计时: {module_name} - 耗时: {duration:.3f}秒")
        
        # 检查处理时间是否超过5秒
        if duration > 5.0:
            logger.warning(f"模块 {module_name} 处理时间过长: {duration:.3f}秒，超过5秒阈值")
        
        return duration
    
    def get_average_time(self, module_name: str) -> float:
        """获取模块的平均处理时间
        
        Args:
            module_name: 模块名称
            
        Returns:
            平均处理时间（秒）
        """
        if module_name not in self.module_times or not self.module_times[module_name]:
            return 0.0
        
        return sum(self.module_times[module_name]) / len(self.module_times[module_name])
    
    def get_max_time(self, module_name: str) -> float:
        """获取模块的最大处理时间
        
        Args:
            module_name: 模块名称
            
        Returns:
            最大处理时间（秒）
        """
        if module_name not in self.module_times or not self.module_times[module_name]:
            return 0.0
        
        return max(self.module_times[module_name])
    
    def get_min_time(self, module_name: str) -> float:
        """获取模块的最小处理时间
        
        Args:
            module_name: 模块名称
            
        Returns:
            最小处理时间（秒）
        """
        if module_name not in self.module_times or not self.module_times[module_name]:
            return 0.0
        
        return min(self.module_times[module_name])
    
    def generate_report(self) -> Dict[str, Any]:
        """生成性能分析报告
        
        Returns:
            性能分析报告字典
        """
        report = {
            'modules': {},
            'summary': {
                'total_modules': len(self.module_times),
                'modules_over_5s': 0
            }
        }
        
        for module_name, times in self.module_times.items():
            avg_time = self.get_average_time(module_name)
            max_time = self.get_max_time(module_name)
            min_time = self.get_min_time(module_name)
            
            report['modules'][module_name] = {
                'average_time': avg_time,
                'max_time': max_time,
                'min_time': min_time,
                'count': len(times),
                'over_5s': max_time > 5.0
            }
            
            if max_time > 5.0:
                report['summary']['modules_over_5s'] += 1
        
        return report
    
    def reset(self):
        """重置性能分析器"""
        self.records = {}
        self.module_times = {}


def performance_monitor(module_name: str):
    """性能监控装饰器
    
    Args:
        module_name: 模块名称
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            analyzer = PerformanceAnalyzer()
            analyzer.start(module_name)
            
            try:
                result = func(*args, **kwargs)
            finally:
                analyzer.end(module_name)
            
            return result
        return wrapper
    return decorator


# 全局性能分析器实例
_global_analyzer = PerformanceAnalyzer()


def get_performance_analyzer() -> PerformanceAnalyzer:
    """获取全局性能分析器实例
    
    Returns:
        全局性能分析器实例
    """
    return _global_analyzer


def start_monitoring(module_name: str):
    """开始监控模块性能
    
    Args:
        module_name: 模块名称
    """
    _global_analyzer.start(module_name)


def end_monitoring(module_name: str) -> float:
    """结束监控模块性能
    
    Args:
        module_name: 模块名称
        
    Returns:
        处理时间（秒）
    """
    return _global_analyzer.end(module_name)


def generate_performance_report() -> Dict[str, Any]:
    """生成性能分析报告
    
    Returns:
        性能分析报告字典
    """
    return _global_analyzer.generate_report()


def reset_performance_monitor():
    """重置性能监控"""
    _global_analyzer.reset()
