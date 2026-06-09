from typing import List, Dict, Optional, Any
import numpy as np
import time

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("提示: 安装 faiss-cpu 或 faiss-gpu 可启用FAISS加速: pip install faiss-cpu")


class FAISSCompressor:
    """FAISS索引压缩器
    
    功能：
    1. IVF（倒排文件索引）压缩
    2. PQ（乘积量化）压缩
    3. 自动选择最优压缩策略
    4. 性能评估和对比
    """
    
    def __init__(self, dimension: int):
        """初始化压缩器
        
        Args:
            dimension: 向量维度
        """
        self.dimension = dimension
        self.compression_stats = {}
    
    def compress_ivf(self, 
                   vectors: np.ndarray,
                   nlist: int = 100,
                   quantizer_type: str = "flat") -> Dict[str, Any]:
        """使用IVF（倒排文件索引）压缩
        
        Args:
            vectors: 原始向量数组
            nlist: 聚类中心数量
            quantizer_type: 量化器类型 (flat, pq)
            
        Returns:
            压缩结果和统计信息
        """
        if not FAISS_AVAILABLE:
            raise RuntimeError("FAISS不可用")
        
        print(f"开始IVF压缩，聚类中心数: {nlist}")
        start_time = time.time()
        
        n_vectors = vectors.shape[0]
        
        if n_vectors < nlist:
            print(f"警告: 向量数量({n_vectors})少于聚类中心数({nlist})，自动调整")
            nlist = max(10, n_vectors // 10)
        
        if quantizer_type == "flat":
            quantizer = faiss.IndexFlatIP(self.dimension)
            index = faiss.IndexIVFFlat(quantizer, self.dimension, nlist)
        elif quantizer_type == "pq":
            quantizer = faiss.IndexFlatIP(self.dimension)
            nbits = min(8, self.dimension // 4)
            index = faiss.IndexIVFPQ(quantizer, self.dimension, nlist, nbits)
        else:
            raise ValueError(f"不支持的量化器类型: {quantizer_type}")
        
        index.train(vectors)
        index.add(vectors)
        
        compress_time = time.time() - start_time
        
        original_size = vectors.nbytes
        compressed_size = self._estimate_index_size(index)
        compression_ratio = original_size / compressed_size if compressed_size > 0 else 1.0
        
        stats = {
            'method': 'ivf',
            'quantizer_type': quantizer_type,
            'nlist': nlist,
            'n_vectors': n_vectors,
            'original_size_mb': original_size / (1024 * 1024),
            'compressed_size_mb': compressed_size / (1024 * 1024),
            'compression_ratio': compression_ratio,
            'compress_time': compress_time,
            'index': index
        }
        
        print(f"✅ IVF压缩完成: 压缩比 {compression_ratio:.2f}x, 耗时 {compress_time:.2f}s")
        
        return stats
    
    def compress_pq(self, 
                   vectors: np.ndarray,
                   nbits: int = 8,
                   nlist: Optional[int] = None) -> Dict[str, Any]:
        """使用PQ（乘积量化）压缩
        
        Args:
            vectors: 原始向量数组
            nbits: 每个子向量的位数
            nlist: 可选的IVF聚类中心数
            
        Returns:
            压缩结果和统计信息
        """
        if not FAISS_AVAILABLE:
            raise RuntimeError("FAISS不可用")
        
        print(f"开始PQ压缩，位数: {nbits}")
        start_time = time.time()
        
        n_vectors = vectors.shape[0]
        
        if nlist is not None and n_vectors >= nlist:
            quantizer = faiss.IndexFlatIP(self.dimension)
            index = faiss.IndexIVFPQ(quantizer, self.dimension, nlist, nbits)
            index.train(vectors)
        else:
            index = faiss.IndexPQ(self.dimension, nbits)
            index.train(vectors)
        
        index.add(vectors)
        
        compress_time = time.time() - start_time
        
        original_size = vectors.nbytes
        compressed_size = self._estimate_index_size(index)
        compression_ratio = original_size / compressed_size if compressed_size > 0 else 1.0
        
        stats = {
            'method': 'pq',
            'nbits': nbits,
            'nlist': nlist,
            'n_vectors': n_vectors,
            'original_size_mb': original_size / (1024 * 1024),
            'compressed_size_mb': compressed_size / (1024 * 1024),
            'compression_ratio': compression_ratio,
            'compress_time': compress_time,
            'index': index
        }
        
        print(f"✅ PQ压缩完成: 压缩比 {compression_ratio:.2f}x, 耗时 {compress_time:.2f}s")
        
        return stats
    
    def compress_opq(self, 
                   vectors: np.ndarray,
                   nbits: int = 8,
                   M: int = 16) -> Dict[str, Any]:
        """使用OPQ（优化的乘积量化）压缩
        
        Args:
            vectors: 原始向量数组
            nbits: 每个子向量的位数
            M: 子向量数量
            
        Returns:
            压缩结果和统计信息
        """
        if not FAISS_AVAILABLE:
            raise RuntimeError("FAISS不可用")
        
        print(f"开始OPQ压缩，位数: {nbits}, 子向量数: {M}")
        start_time = time.time()
        
        n_vectors = vectors.shape[0]
        
        M = min(M, self.dimension)
        
        index = faiss.IndexOPQ(self.dimension, M, nbits)
        index.train(vectors)
        index.add(vectors)
        
        compress_time = time.time() - start_time
        
        original_size = vectors.nbytes
        compressed_size = self._estimate_index_size(index)
        compression_ratio = original_size / compressed_size if compressed_size > 0 else 1.0
        
        stats = {
            'method': 'opq',
            'nbits': nbits,
            'M': M,
            'n_vectors': n_vectors,
            'original_size_mb': original_size / (1024 * 1024),
            'compressed_size_mb': compressed_size / (1024 * 1024),
            'compression_ratio': compression_ratio,
            'compress_time': compress_time,
            'index': index
        }
        
        print(f"✅ OPQ压缩完成: 压缩比 {compression_ratio:.2f}x, 耗时 {compress_time:.2f}s")
        
        return stats
    
    def auto_compress(self, 
                    vectors: np.ndarray,
                    target_compression_ratio: float = 2.0,
                    max_time: float = 10.0) -> Dict[str, Any]:
        """自动选择最优压缩策略
        
        Args:
            vectors: 原始向量数组
            target_compression_ratio: 目标压缩比
            max_time: 最大压缩时间（秒）
            
        Returns:
            最优压缩结果
        """
        print("开始自动压缩策略选择...")
        
        n_vectors = vectors.shape[0]
        results = []
        
        nlist_options = [100, 200, 400]
        nlist_options = [n for n in nlist_options if n <= n_vectors // 10]
        
        if not nlist_options:
            nlist_options = [max(10, n_vectors // 20)]
        
        for nlist in nlist_options:
            try:
                result = self.compress_ivf(vectors, nlist=nlist, quantizer_type="flat")
                results.append(result)
                
                if result['compress_time'] > max_time:
                    break
            except Exception as e:
                print(f"IVF压缩失败 (nlist={nlist}): {e}")
        
        nbits_options = [4, 8, 12]
        for nbits in nbits_options:
            try:
                result = self.compress_pq(vectors, nbits=nbits)
                results.append(result)
                
                if result['compress_time'] > max_time:
                    break
            except Exception as e:
                print(f"PQ压缩失败 (nbits={nbits}): {e}")
        
        M_options = [8, 16, 32]
        for M in M_options:
            try:
                result = self.compress_opq(vectors, nbits=8, M=M)
                results.append(result)
                
                if result['compress_time'] > max_time:
                    break
            except Exception as e:
                print(f"OPQ压缩失败 (M={M}): {e}")
        
        if not results:
            raise RuntimeError("所有压缩方法都失败了")
        
        best_result = min(results, 
                       key=lambda x: abs(x['compression_ratio'] - target_compression_ratio))
        
        print(f"✅ 最优压缩策略: {best_result['method']}, 压缩比: {best_result['compression_ratio']:.2f}x")
        
        return best_result
    
    def benchmark_compression(self, 
                          vectors: np.ndarray,
                          queries: np.ndarray,
                          k: int = 10) -> Dict[str, Any]:
        """对比不同压缩方法的性能
        
        Args:
            vectors: 原始向量数组
            queries: 查询向量数组
            k: 返回结果数量
            
        Returns:
            性能对比结果
        """
        print("开始压缩方法性能对比...")
        
        results = {}
        
        baseline_index = faiss.IndexFlatIP(self.dimension)
        baseline_index.add(vectors)
        
        baseline_time = self._measure_search_time(baseline_index, queries, k)
        results['baseline'] = {
            'method': 'flat',
            'search_time_ms': baseline_time,
            'accuracy': 1.0
        }
        
        try:
            ivf_result = self.compress_ivf(vectors, nlist=100)
            ivf_time = self._measure_search_time(ivf_result['index'], queries, k)
            ivf_accuracy = self._measure_accuracy(baseline_index, ivf_result['index'], queries, k)
            
            results['ivf'] = {
                'method': 'ivf',
                'compression_ratio': ivf_result['compression_ratio'],
                'search_time_ms': ivf_time,
                'accuracy': ivf_accuracy,
                'speedup': baseline_time / ivf_time if ivf_time > 0 else 0
            }
        except Exception as e:
            print(f"IVF基准测试失败: {e}")
        
        try:
            pq_result = self.compress_pq(vectors, nbits=8)
            pq_time = self._measure_search_time(pq_result['index'], queries, k)
            pq_accuracy = self._measure_accuracy(baseline_index, pq_result['index'], queries, k)
            
            results['pq'] = {
                'method': 'pq',
                'compression_ratio': pq_result['compression_ratio'],
                'search_time_ms': pq_time,
                'accuracy': pq_accuracy,
                'speedup': baseline_time / pq_time if pq_time > 0 else 0
            }
        except Exception as e:
            print(f"PQ基准测试失败: {e}")
        
        try:
            opq_result = self.compress_opq(vectors, nbits=8, M=16)
            opq_time = self._measure_search_time(opq_result['index'], queries, k)
            opq_accuracy = self._measure_accuracy(baseline_index, opq_result['index'], queries, k)
            
            results['opq'] = {
                'method': 'opq',
                'compression_ratio': opq_result['compression_ratio'],
                'search_time_ms': opq_time,
                'accuracy': opq_accuracy,
                'speedup': baseline_time / opq_time if opq_time > 0 else 0
            }
        except Exception as e:
            print(f"OPQ基准测试失败: {e}")
        
        return results
    
    def _measure_search_time(self, 
                          index: faiss.Index,
                          queries: np.ndarray,
                          k: int) -> float:
        """测量搜索时间"""
        if queries.ndim == 1:
            queries = queries.reshape(1, -1)
        
        start_time = time.time()
        index.search(queries, k)
        elapsed_time = (time.time() - start_time) * 1000
        
        return elapsed_time / len(queries)
    
    def _measure_accuracy(self,
                       baseline_index: faiss.Index,
                       compressed_index: faiss.Index,
                       queries: np.ndarray,
                       k: int) -> float:
        """测量压缩索引的准确率"""
        if queries.ndim == 1:
            queries = queries.reshape(1, -1)
        
        baseline_distances, baseline_indices = baseline_index.search(queries, k)
        compressed_distances, compressed_indices = compressed_index.search(queries, k)
        
        overlap_count = 0
        total_count = len(queries) * k
        
        for i in range(len(queries)):
            baseline_set = set(baseline_indices[i])
            compressed_set = set(compressed_indices[i])
            overlap_count += len(baseline_set & compressed_set)
        
        accuracy = overlap_count / total_count if total_count > 0 else 0.0
        
        return accuracy
    
    def _estimate_index_size(self, index: faiss.Index) -> int:
        """估计索引大小"""
        try:
            import io
            buffer = io.BytesIO()
            faiss.write_index(index, buffer)
            return len(buffer.getvalue())
        except:
            return 0
    
    def get_compression_recommendation(self, 
                                    n_vectors: int,
                                    dimension: int,
                                    memory_limit_mb: float) -> Dict[str, Any]:
        """获取压缩建议
        
        Args:
            n_vectors: 向量数量
            dimension: 向量维度
            memory_limit_mb: 内存限制（MB）
            
        Returns:
            压缩建议
        """
        original_size_mb = (n_vectors * dimension * 4) / (1024 * 1024)
        
        recommendations = []
        
        if original_size_mb <= memory_limit_mb:
            recommendations.append({
                'method': 'flat',
                'reason': '原始大小在内存限制内，无需压缩',
                'estimated_compression_ratio': 1.0
            })
        
        nlist = min(400, max(100, n_vectors // 100))
        ivf_compression_ratio = 2.0
        ivf_size_mb = original_size_mb / ivf_compression_ratio
        
        if ivf_size_mb <= memory_limit_mb:
            recommendations.append({
                'method': 'ivf',
                'nlist': nlist,
                'reason': f'IVF压缩后大小约 {ivf_size_mb:.2f}MB，在内存限制内',
                'estimated_compression_ratio': ivf_compression_ratio
            })
        
        pq_compression_ratio = 4.0
        pq_size_mb = original_size_mb / pq_compression_ratio
        
        if pq_size_mb <= memory_limit_mb:
            recommendations.append({
                'method': 'pq',
                'nbits': 8,
                'reason': f'PQ压缩后大小约 {pq_size_mb:.2f}MB，在内存限制内',
                'estimated_compression_ratio': pq_compression_ratio
            })
        
        opq_compression_ratio = 6.0
        opq_size_mb = original_size_mb / opq_compression_ratio
        
        if opq_size_mb <= memory_limit_mb:
            recommendations.append({
                'method': 'opq',
                'nbits': 8,
                'M': 16,
                'reason': f'OPQ压缩后大小约 {opq_size_mb:.2f}MB，在内存限制内',
                'estimated_compression_ratio': opq_compression_ratio
            })
        
        best_recommendation = recommendations[-1] if recommendations else {
            'method': 'pq',
            'nbits': 8,
            'reason': '默认使用PQ压缩',
            'estimated_compression_ratio': 4.0
        }
        
        return {
            'original_size_mb': original_size_mb,
            'memory_limit_mb': memory_limit_mb,
            'recommendations': recommendations,
            'best_recommendation': best_recommendation
        }