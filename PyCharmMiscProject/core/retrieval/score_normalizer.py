"""
分数归一化模块

提供多种归一化方法，用于融合不同检索方式的分数。
支持Min-Max、Z-Score、Sigmoid、Percentile等归一化方法。
"""

import numpy as np
from typing import List, Dict, Optional, Callable
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class NormalizationMethod(Enum):
    """归一化方法枚举"""
    MIN_MAX = "min_max"           # Min-Max归一化
    Z_SCORE = "z_score"           # Z-Score归一化
    SIGMOID = "sigmoid"           # Sigmoid归一化
    PERCENTILE = "percentile"     # 百分位数归一化
    SOFTMAX = "softmax"           # Softmax归一化
    ROBUST = "robust"             # 鲁棒归一化（使用中位数和IQR）


class ScoreNormalizer:
    """分数归一化器
    
    提供多种归一化方法，支持自适应选择和历史数据学习。
    
    Attributes:
        method: 归一化方法
        history_scores: 历史分数记录
        adaptive: 是否使用自适应归一化
    """
    
    def __init__(self, method: NormalizationMethod = NormalizationMethod.SIGMOID,
                 adaptive: bool = True, history_window: int = 100):
        """初始化归一化器
        
        Args:
            method: 归一化方法
            adaptive: 是否使用自适应归一化
            history_window: 历史分数窗口大小
        """
        self.method = method
        self.adaptive = adaptive
        self.history_window = history_window
        self.history_scores: List[float] = []
        self._stats_cache = {}
    
    def normalize(self, scores: List[float], method: Optional[NormalizationMethod] = None) -> List[float]:
        """归一化分数列表
        
        Args:
            scores: 原始分数列表
            method: 指定的归一化方法，None表示使用默认方法
            
        Returns:
            归一化后的分数列表
        """
        if not scores:
            return []
        
        if len(scores) == 1:
            return [1.0]
        
        method = method or self.method
        
        # 更新历史记录
        if self.adaptive:
            self._update_history(scores)
        
        # 根据方法选择归一化函数
        normalizers = {
            NormalizationMethod.MIN_MAX: self._min_max_normalize,
            NormalizationMethod.Z_SCORE: self._z_score_normalize,
            NormalizationMethod.SIGMOID: self._sigmoid_normalize,
            NormalizationMethod.PERCENTILE: self._percentile_normalize,
            NormalizationMethod.SOFTMAX: self._softmax_normalize,
            NormalizationMethod.ROBUST: self._robust_normalize
        }
        
        normalizer = normalizers.get(method, self._sigmoid_normalize)
        return normalizer(scores)
    
    def _min_max_normalize(self, scores: List[float]) -> List[float]:
        """Min-Max归一化到[0, 1]
        
        公式: (x - min) / (max - min)
        
        Args:
            scores: 原始分数
            
        Returns:
            归一化后的分数
        """
        scores_array = np.array(scores)
        min_score = np.min(scores_array)
        max_score = np.max(scores_array)
        
        if max_score == min_score:
            return [1.0] * len(scores)
        
        normalized = (scores_array - min_score) / (max_score - min_score)
        return normalized.tolist()
    
    def _z_score_normalize(self, scores: List[float]) -> List[float]:
        """Z-Score归一化
        
        公式: (x - mean) / std
        然后将结果映射到[0, 1]区间
        
        Args:
            scores: 原始分数
            
        Returns:
            归一化后的分数
        """
        scores_array = np.array(scores)
        mean = np.mean(scores_array)
        std = np.std(scores_array)
        
        if std == 0:
            return [0.5] * len(scores)
        
        # Z-Score标准化
        z_scores = (scores_array - mean) / std
        
        # 映射到[0, 1]区间（使用sigmoid-like映射）
        normalized = 1 / (1 + np.exp(-z_scores))
        
        return normalized.tolist()
    
    def _sigmoid_normalize(self, scores: List[float]) -> List[float]:
        """Sigmoid归一化
        
        使用sigmoid函数将分数压缩到(0, 1)区间
        公式: 1 / (1 + exp(-k * (x - midpoint)))
        
        Args:
            scores: 原始分数
            
        Returns:
            归一化后的分数
        """
        scores_array = np.array(scores)
        
        # 计算中点和缩放因子
        if self.adaptive and self.history_scores:
            midpoint = np.median(self.history_scores)
            # 根据历史数据的分布调整k值
            std = np.std(self.history_scores)
            k = 1.0 / (std + 0.1)  # 避免除以0
        else:
            midpoint = np.median(scores_array)
            k = 4.0  # 默认缩放因子
        
        # Sigmoid变换
        normalized = 1 / (1 + np.exp(-k * (scores_array - midpoint)))
        
        return normalized.tolist()
    
    def _percentile_normalize(self, scores: List[float]) -> List[float]:
        """百分位数归一化
        
        将分数转换为其在数据集中的百分位排名
        
        Args:
            scores: 原始分数
            
        Returns:
            归一化后的分数
        """
        scores_array = np.array(scores)
        
        # 计算每个分数的百分位排名
        normalized = []
        for score in scores:
            percentile = np.mean(scores_array <= score)
            normalized.append(percentile)
        
        return normalized
    
    def _softmax_normalize(self, scores: List[float]) -> List[float]:
        """Softmax归一化
        
        公式: exp(x) / sum(exp(x))
        
        Args:
            scores: 原始分数
            
        Returns:
            归一化后的分数
        """
        scores_array = np.array(scores)
        
        # 减去最大值以提高数值稳定性
        exp_scores = np.exp(scores_array - np.max(scores_array))
        normalized = exp_scores / np.sum(exp_scores)
        
        return normalized.tolist()
    
    def _robust_normalize(self, scores: List[float]) -> List[float]:
        """鲁棒归一化（使用中位数和IQR）
        
        对异常值更鲁棒的归一化方法
        公式: (x - median) / IQR
        
        Args:
            scores: 原始分数
            
        Returns:
            归一化后的分数
        """
        scores_array = np.array(scores)
        
        median = np.median(scores_array)
        q1 = np.percentile(scores_array, 25)
        q3 = np.percentile(scores_array, 75)
        iqr = q3 - q1
        
        if iqr == 0:
            return [0.5] * len(scores)
        
        # 鲁棒标准化
        robust_scores = (scores_array - median) / iqr
        
        # 映射到[0, 1]区间
        normalized = 1 / (1 + np.exp(-robust_scores))
        
        return normalized.tolist()
    
    def _update_history(self, scores: List[float]):
        """更新历史分数记录
        
        Args:
            scores: 新的分数列表
        """
        self.history_scores.extend(scores)
        
        # 保持窗口大小
        if len(self.history_scores) > self.history_window:
            self.history_scores = self.history_scores[-self.history_window:]
    
    def get_statistics(self) -> Dict[str, float]:
        """获取历史分数统计信息
        
        Returns:
            统计信息字典
        """
        if not self.history_scores:
            return {}
        
        scores_array = np.array(self.history_scores)
        return {
            'mean': float(np.mean(scores_array)),
            'median': float(np.median(scores_array)),
            'std': float(np.std(scores_array)),
            'min': float(np.min(scores_array)),
            'max': float(np.max(scores_array)),
            'q1': float(np.percentile(scores_array, 25)),
            'q3': float(np.percentile(scores_array, 75))
        }
    
    def recommend_method(self, scores: List[float]) -> NormalizationMethod:
        """推荐最适合的归一化方法
        
        根据分数分布特征推荐最佳归一化方法
        
        Args:
            scores: 分数列表
            
        Returns:
            推荐的归一化方法
        """
        scores_array = np.array(scores)
        
        # 计算分布特征
        mean = np.mean(scores_array)
        std = np.std(scores_array)
        skewness = np.mean((scores_array - mean) ** 3) / (std ** 3 + 1e-10)
        
        # 检测异常值
        q1 = np.percentile(scores_array, 25)
        q3 = np.percentile(scores_array, 75)
        iqr = q3 - q1
        outliers = np.sum((scores_array < q1 - 1.5 * iqr) | (scores_array > q3 + 1.5 * iqr))
        outlier_ratio = outliers / len(scores)
        
        # 根据特征推荐方法
        if outlier_ratio > 0.1:
            # 有较多异常值，使用鲁棒归一化
            return NormalizationMethod.ROBUST
        elif abs(skewness) > 1.0:
            # 分布偏斜，使用Sigmoid
            return NormalizationMethod.SIGMOID
        elif std < 0.1:
            # 方差很小，使用百分位数
            return NormalizationMethod.PERCENTILE
        else:
            # 默认使用Sigmoid
            return NormalizationMethod.SIGMOID


class MultiSourceNormalizer:
    """多源归一化器
    
    为不同检索源维护独立的归一化器，支持自适应归一化。
    """
    
    def __init__(self, sources: List[str], method: NormalizationMethod = NormalizationMethod.SIGMOID):
        """初始化多源归一化器
        
        Args:
            sources: 检索源名称列表
            method: 默认归一化方法
        """
        self.sources = sources
        self.method = method
        self.normalizers: Dict[str, ScoreNormalizer] = {
            source: ScoreNormalizer(method=method, adaptive=True)
            for source in sources
        }
    
    def normalize_source(self, source: str, scores: List[float]) -> List[float]:
        """归一化指定源的分数
        
        Args:
            source: 检索源名称
            scores: 原始分数
            
        Returns:
            归一化后的分数
        """
        if source not in self.normalizers:
            # 为未知源创建新的归一化器
            self.normalizers[source] = ScoreNormalizer(method=self.method, adaptive=True)
        
        return self.normalizers[source].normalize(scores)
    
    def normalize_all(self, source_scores: Dict[str, List[float]]) -> Dict[str, List[float]]:
        """归一化所有源的分数
        
        Args:
            source_scores: 各源的分数字典 {source: [scores]}
            
        Returns:
            归一化后的分数字典
        """
        normalized = {}
        for source, scores in source_scores.items():
            normalized[source] = self.normalize_source(source, scores)
        return normalized
    
    def get_source_statistics(self, source: str) -> Dict[str, float]:
        """获取指定源的统计信息
        
        Args:
            source: 检索源名称
            
        Returns:
            统计信息字典
        """
        if source in self.normalizers:
            return self.normalizers[source].get_statistics()
        return {}


class AdaptiveNormalizer:
    """自适应归一化器
    
    根据数据分布自动选择最佳归一化方法。
    """
    
    def __init__(self, history_window: int = 100):
        """初始化自适应归一化器
        
        Args:
            history_window: 历史分数窗口大小
        """
        self.history_window = history_window
        self.history_scores: List[float] = []
        self.current_method = NormalizationMethod.SIGMOID
        self.method_stats = {}
    
    def normalize(self, scores: List[float]) -> List[float]:
        """自适应归一化
        
        根据数据特征自动选择最佳归一化方法
        
        Args:
            scores: 原始分数
            
        Returns:
            归一化后的分数
        """
        if not scores:
            return []
        
        if len(scores) == 1:
            return [1.0]
        
        # 更新历史记录
        self._update_history(scores)
        
        # 分析数据特征
        scores_array = np.array(scores)
        mean = np.mean(scores_array)
        std = np.std(scores_array)
        min_val = np.min(scores_array)
        max_val = np.max(scores_array)
        
        # 检测异常值
        q1 = np.percentile(scores_array, 25)
        q3 = np.percentile(scores_array, 75)
        iqr = q3 - q1
        outliers = np.sum((scores_array < q1 - 1.5 * iqr) | (scores_array > q3 + 1.5 * iqr))
        outlier_ratio = outliers / len(scores)
        
        # 计算偏度
        if std > 0:
            skewness = np.mean((scores_array - mean) ** 3) / (std ** 3)
        else:
            skewness = 0
        
        # 选择最佳归一化方法
        if outlier_ratio > 0.15:
            # 有较多异常值，使用鲁棒归一化
            self.current_method = NormalizationMethod.ROBUST
        elif abs(skewness) > 1.5:
            # 分布偏斜，使用Sigmoid
            self.current_method = NormalizationMethod.SIGMOID
        elif std < 0.05:
            # 方差很小，使用Min-Max
            self.current_method = NormalizationMethod.MIN_MAX
        elif len(scores) > 10 and outlier_ratio < 0.05:
            # 数据量大且无异常值，使用Z-Score
            self.current_method = NormalizationMethod.Z_SCORE
        else:
            # 默认使用Sigmoid
            self.current_method = NormalizationMethod.SIGMOID
        
        # 执行归一化
        normalizer = ScoreNormalizer(method=self.current_method, adaptive=False)
        normalized = normalizer.normalize(scores)
        
        # 记录统计信息
        self.method_stats = {
            'method': self.current_method.value,
            'mean': float(mean),
            'std': float(std),
            'min': float(min_val),
            'max': float(max_val),
            'outlier_ratio': float(outlier_ratio),
            'skewness': float(skewness)
        }
        
        return normalized
    
    def _update_history(self, scores: List[float]):
        """更新历史分数记录"""
        self.history_scores.extend(scores)
        if len(self.history_scores) > self.history_window:
            self.history_scores = self.history_scores[-self.history_window:]
    
    def get_statistics(self) -> Dict[str, any]:
        """获取统计信息"""
        return self.method_stats
    
    def get_current_method(self) -> NormalizationMethod:
        """获取当前使用的归一化方法"""
        return self.current_method


class MultiSourceAdaptiveNormalizer:
    """多源自适应归一化器
    
    为不同检索源维护独立的自适应归一化器。
    """
    
    def __init__(self, sources: List[str]):
        """初始化多源自适应归一化器
        
        Args:
            sources: 检索源名称列表
        """
        self.sources = sources
        self.normalizers: Dict[str, AdaptiveNormalizer] = {
            source: AdaptiveNormalizer()
            for source in sources
        }
    
    def normalize_source(self, source: str, scores: List[float]) -> List[float]:
        """归一化指定源的分数
        
        Args:
            source: 检索源名称
            scores: 原始分数
            
        Returns:
            归一化后的分数
        """
        if source not in self.normalizers:
            # 为未知源创建新的归一化器
            self.normalizers[source] = AdaptiveNormalizer()
        
        return self.normalizers[source].normalize(scores)
    
    def normalize_all(self, source_scores: Dict[str, List[float]]) -> Dict[str, List[float]]:
        """归一化所有源的分数
        
        Args:
            source_scores: 各源的分数字典 {source: [scores]}
            
        Returns:
            归一化后的分数字典
        """
        normalized = {}
        for source, scores in source_scores.items():
            if scores:  # 只处理非空分数
                normalized[source] = self.normalize_source(source, scores)
            else:
                normalized[source] = []
        return normalized
    
    def get_source_statistics(self, source: str) -> Dict[str, any]:
        """获取指定源的统计信息
        
        Args:
            source: 检索源名称
            
        Returns:
            统计信息字典
        """
        if source in self.normalizers:
            return self.normalizers[source].get_statistics()
        return {}
    
    def get_source_method(self, source: str) -> str:
        """获取指定源使用的归一化方法
        
        Args:
            source: 检索源名称
            
        Returns:
            归一化方法名称
        """
        if source in self.normalizers:
            return self.normalizers[source].get_current_method().value
        return "unknown"


# 便捷函数
def normalize_scores(scores: List[float], method: str = "sigmoid") -> List[float]:
    """便捷归一化函数
    
    Args:
        scores: 原始分数
        method: 归一化方法名称
        
    Returns:
        归一化后的分数
    """
    method_map = {
        "min_max": NormalizationMethod.MIN_MAX,
        "z_score": NormalizationMethod.Z_SCORE,
        "sigmoid": NormalizationMethod.SIGMOID,
        "percentile": NormalizationMethod.PERCENTILE,
        "softmax": NormalizationMethod.SOFTMAX,
        "robust": NormalizationMethod.ROBUST
    }
    
    norm_method = method_map.get(method, NormalizationMethod.SIGMOID)
    normalizer = ScoreNormalizer(method=norm_method)
    return normalizer.normalize(scores)


if __name__ == "__main__":
    # 测试代码
    print("=" * 80)
    print("分数归一化模块测试")
    print("=" * 80)
    
    # 测试数据
    test_scores = [0.3, 0.5, 0.7, 0.9, 0.95, 0.2, 0.85, 0.6, 0.4, 0.75]
    print(f"原始分数: {test_scores}")
    print()
    
    # 测试各种归一化方法
    methods = [
        NormalizationMethod.MIN_MAX,
        NormalizationMethod.Z_SCORE,
        NormalizationMethod.SIGMOID,
        NormalizationMethod.PERCENTILE,
        NormalizationMethod.SOFTMAX,
        NormalizationMethod.ROBUST
    ]
    
    for method in methods:
        normalizer = ScoreNormalizer(method=method)
        normalized = normalizer.normalize(test_scores)
        print(f"{method.value:15s}: {[round(x, 4) for x in normalized]}")
    
    # 测试自适应归一化
    print("\n" + "=" * 80)
    print("自适应归一化测试")
    print("=" * 80)
    
    adaptive_normalizer = ScoreNormalizer(method=NormalizationMethod.SIGMOID, adaptive=True)
    
    # 模拟多次查询
    for i in range(3):
        scores = [0.3 + i * 0.1, 0.5 + i * 0.05, 0.7 + i * 0.08]
        normalized = adaptive_normalizer.normalize(scores)
        stats = adaptive_normalizer.get_statistics()
        print(f"\n第{i+1}次查询:")
        print(f"  原始分数: {scores}")
        print(f"  归一化后: {[round(x, 4) for x in normalized]}")
        print(f"  历史统计: mean={stats.get('mean', 0):.4f}, std={stats.get('std', 0):.4f}")
    
    # 测试推荐方法
    print("\n" + "=" * 80)
    print("方法推荐测试")
    print("=" * 80)
    
    test_cases = [
        ([0.1, 0.2, 0.3, 0.9, 0.95], "有异常值"),
        ([0.1, 0.2, 0.3, 0.4, 0.5], "均匀分布"),
        ([0.5, 0.51, 0.49, 0.52, 0.48], "方差很小")
    ]
    
    normalizer = ScoreNormalizer()
    for scores, description in test_cases:
        recommended = normalizer.recommend_method(scores)
        print(f"{description}: 推荐 {recommended.value}")
    
    print("\n" + "=" * 80)
    print("测试完成")
    print("=" * 80)
