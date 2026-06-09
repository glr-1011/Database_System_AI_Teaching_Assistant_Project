"""
性能监控模块

提供系统性能监控和统计功能，包括：
1. 内存使用监控
2. 响应时间统计
3. 接口性能分析
4. 缓存命中率统计
"""

import time
import psutil
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime
from collections import defaultdict
import threading

logger = logging.getLogger(__name__)


class PerformanceMonitor:
    """性能监控器
    
    监控系统性能指标，包括内存使用、响应时间等
    """
    
    def __init__(self):
        """初始化性能监控器"""
        self.metrics = {
            'memory_usage': [],
            'response_times': defaultdict(list),
            'api_calls': defaultdict(int),
            'cache_stats': defaultdict(dict),
            'errors': defaultdict(int)
        }
        self.lock = threading.Lock()
        self.start_time = time.time()
    
    def record_memory_usage(self):
        """记录内存使用情况"""
        try:
            process = psutil.Process()
            memory_info = process.memory_info()
            
            memory_data = {
                'timestamp': datetime.now().isoformat(),
                'rss_mb': memory_info.rss / 1024 / 1024,  # 常驻内存
                'vms_mb': memory_info.vms / 1024 / 1024,  # 虚拟内存
                'percent': process.memory_percent()
            }
            
            with self.lock:
                self.metrics['memory_usage'].append(memory_data)
                
                # 只保留最近100条记录
                if len(self.metrics['memory_usage']) > 100:
                    self.metrics['memory_usage'] = self.metrics['memory_usage'][-100:]
            
        except Exception as e:
            logger.error(f"记录内存使用失败: {e}")
    
    def record_response_time(self, endpoint: str, response_time: float, success: bool = True):
        """记录响应时间
        
        Args:
            endpoint: API端点
            response_time: 响应时间（秒）
            success: 是否成功
        """
        with self.lock:
            self.metrics['response_times'][endpoint].append({
                'timestamp': datetime.now().isoformat(),
                'response_time': response_time,
                'success': success
            })
            self.metrics['api_calls'][endpoint] += 1
            
            if not success:
                self.metrics['errors'][endpoint] += 1
            
            # 只保留最近100条记录
            if len(self.metrics['response_times'][endpoint]) > 100:
                self.metrics['response_times'][endpoint] = self.metrics['response_times'][endpoint][-100:]
    
    def record_cache_stats(self, cache_name: str, hits: int, misses: int):
        """记录缓存统计
        
        Args:
            cache_name: 缓存名称
            hits: 命中次数
            misses: 未命中次数
        """
        with self.lock:
            self.metrics['cache_stats'][cache_name] = {
                'hits': hits,
                'misses': misses,
                'hit_rate': hits / (hits + misses) if (hits + misses) > 0 else 0.0,
                'timestamp': datetime.now().isoformat()
            }
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """获取内存统计信息
        
        Returns:
            内存统计字典
        """
        with self.lock:
            if not self.metrics['memory_usage']:
                return {}
            
            recent = self.metrics['memory_usage'][-10:]  # 最近10条
            avg_rss = sum(m['rss_mb'] for m in recent) / len(recent)
            max_rss = max(m['rss_mb'] for m in recent)
            min_rss = min(m['rss_mb'] for m in recent)
            
            return {
                'current_rss_mb': recent[-1]['rss_mb'] if recent else 0,
                'current_percent': recent[-1]['percent'] if recent else 0,
                'avg_rss_mb': avg_rss,
                'max_rss_mb': max_rss,
                'min_rss_mb': min_rss,
                'sample_count': len(recent)
            }
    
    def get_response_time_stats(self, endpoint: Optional[str] = None) -> Dict[str, Any]:
        """获取响应时间统计
        
        Args:
            endpoint: API端点（可选），如果不指定则返回所有端点的统计
            
        Returns:
            响应时间统计字典
        """
        with self.lock:
            if endpoint:
                times = self.metrics['response_times'].get(endpoint, [])
            else:
                # 所有端点的响应时间
                times = []
                for endpoint_times in self.metrics['response_times'].values():
                    times.extend(endpoint_times)
            
            if not times:
                return {}
            
            response_times = [t['response_time'] for t in times]
            success_count = sum(1 for t in times if t['success'])
            
            return {
                'endpoint': endpoint,
                'total_calls': len(times),
                'success_count': success_count,
                'success_rate': success_count / len(times) if times else 0.0,
                'avg_response_time': sum(response_times) / len(response_times),
                'min_response_time': min(response_times),
                'max_response_time': max(response_times),
                'p50_response_time': sorted(response_times)[len(response_times) // 2],
                'p95_response_time': sorted(response_times)[int(len(response_times) * 0.95)] if len(response_times) > 0 else 0,
                'p99_response_time': sorted(response_times)[int(len(response_times) * 0.99)] if len(response_times) > 0 else 0
            }
    
    def get_cache_stats(self, cache_name: Optional[str] = None) -> Dict[str, Any]:
        """获取缓存统计
        
        Args:
            cache_name: 缓存名称（可选）
            
        Returns:
            缓存统计字典
        """
        with self.lock:
            if cache_name:
                return self.metrics['cache_stats'].get(cache_name, {})
            else:
                return dict(self.metrics['cache_stats'])
    
    def get_error_stats(self) -> Dict[str, Any]:
        """获取错误统计
        
        Returns:
            错误统计字典
        """
        with self.lock:
            total_errors = sum(self.metrics['errors'].values())
            total_calls = sum(self.metrics['api_calls'].values())
            
            return {
                'total_errors': total_errors,
                'total_calls': total_calls,
                'error_rate': total_errors / total_calls if total_calls > 0 else 0.0,
                'errors_by_endpoint': dict(self.metrics['errors'])
            }
    
    def get_summary(self) -> Dict[str, Any]:
        """获取性能摘要
        
        Returns:
            性能摘要字典
        """
        uptime = time.time() - self.start_time
        
        return {
            'uptime_seconds': uptime,
            'uptime_formatted': f"{uptime // 3600}h {(uptime % 3600) // 60}m {uptime % 60}s",
            'memory_stats': self.get_memory_stats(),
            'response_time_stats': self.get_response_time_stats(),
            'cache_stats': self.get_cache_stats(),
            'error_stats': self.get_error_stats(),
            'timestamp': datetime.now().isoformat()
        }
    
    def print_summary(self):
        """打印性能摘要"""
        summary = self.get_summary()
        
        print("\n" + "=" * 80)
        print("性能监控摘要")
        print("=" * 80)
        print(f"运行时间: {summary['uptime_formatted']}")
        print(f"记录时间: {summary['timestamp']}")
        
        print("\n内存使用:")
        mem_stats = summary['memory_stats']
        if mem_stats:
            print(f"  当前内存: {mem_stats['current_rss_mb']:.2f} MB ({mem_stats['current_percent']:.1f}%)")
            print(f"  平均内存: {mem_stats['avg_rss_mb']:.2f} MB")
            print(f"  最大内存: {mem_stats['max_rss_mb']:.2f} MB")
            print(f"  最小内存: {mem_stats['min_rss_mb']:.2f} MB")
        
        print("\n响应时间统计:")
        rt_stats = summary['response_time_stats']
        if rt_stats:
            print(f"  总调用次数: {rt_stats['total_calls']}")
            print(f"  成功率: {rt_stats['success_rate'] * 100:.1f}%")
            print(f"  平均响应时间: {rt_stats['avg_response_time']:.2f}s")
            print(f"  最小响应时间: {rt_stats['min_response_time']:.2f}s")
            print(f"  最大响应时间: {rt_stats['max_response_time']:.2f}s")
            print(f"  P50响应时间: {rt_stats['p50_response_time']:.2f}s")
            print(f"  P95响应时间: {rt_stats['p95_response_time']:.2f}s")
            print(f"  P99响应时间: {rt_stats['p99_response_time']:.2f}s")
        
        print("\n缓存统计:")
        cache_stats = summary['cache_stats']
        for cache_name, stats in cache_stats.items():
            print(f"  {cache_name}:")
            print(f"    命中率: {stats['hit_rate'] * 100:.1f}%")
            print(f"    命中: {stats['hits']}")
            print(f"    未命中: {stats['misses']}")
        
        print("\n错误统计:")
        err_stats = summary['error_stats']
        print(f"  总错误数: {err_stats['total_errors']}")
        print(f"  错误率: {err_stats['error_rate'] * 100:.1f}%")
        if err_stats['errors_by_endpoint']:
            print(f"  各端点错误:")
            for endpoint, count in err_stats['errors_by_endpoint'].items():
                print(f"    {endpoint}: {count}")
        
        print("=" * 80 + "\n")
    
    def export_metrics(self, filepath: str):
        """导出指标到文件
        
        Args:
            filepath: 文件路径
        """
        import json
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.metrics, f, ensure_ascii=False, indent=2)
        
        logger.info(f"性能指标已导出到: {filepath}")
    
    def clear_metrics(self):
        """清除所有指标"""
        with self.lock:
            self.metrics['memory_usage'] = []
            self.metrics['response_times'] = defaultdict(list)
            self.metrics['api_calls'] = defaultdict(int)
            self.metrics['cache_stats'] = defaultdict(dict)
            self.metrics['errors'] = defaultdict(int)
        
        logger.info("性能指标已清除")


# 全局性能监控器实例
performance_monitor = PerformanceMonitor()


def record_api_call(endpoint: str, response_time: float, success: bool = True):
    """记录API调用
    
    Args:
        endpoint: API端点
        response_time: 响应时间（秒）
        success: 是否成功
    """
    performance_monitor.record_response_time(endpoint, response_time, success)


def record_memory_usage():
    """记录内存使用"""
    performance_monitor.record_memory_usage()


def get_performance_summary() -> Dict[str, Any]:
    """获取性能摘要
    
    Returns:
        性能摘要字典
    """
    return performance_monitor.get_summary()


def print_performance_summary():
    """打印性能摘要"""
    performance_monitor.print_summary()
