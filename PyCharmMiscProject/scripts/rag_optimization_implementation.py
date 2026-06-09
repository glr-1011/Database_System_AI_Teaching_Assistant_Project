"""
RAG系统优化方案实现

本脚本提供了针对当前RAG系统的具体优化实现
"""

import os
import sys
import time
import asyncio
from typing import List, Dict, Optional, Any
import numpy as np
from functools import lru_cache
import hashlib

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# 引入轻量级重排序器
from core.retrieval.lightweight_reranker import LightweightReranker, get_lightweight_reranker


class OptimizedEmbeddingModel:
    """优化的嵌入模型
    
    使用更小的模型和量化技术来提高推理速度
    """
    
    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", use_quantization: bool = True):
        """
        初始化优化的嵌入模型
        
        Args:
            model_name: 模型名称（默认使用bge-small-zh，384维，速度更快）
            use_quantization: 是否使用量化（默认True）
        """
        self.model_name = model_name
        self.use_quantization = use_quantization
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """加载模型"""
        try:
            from sentence_transformers import SentenceTransformer
            
            # 加载模型
            self.model = SentenceTransformer(self.model_name)
            
            # 量化模型以减少内存和加速推理
            if self.use_quantization:
                self._quantize_model()
            
            print(f"✅ 成功加载优化嵌入模型: {self.model_name}")
            
        except Exception as e:
            print(f"⚠️  加载模型失败: {e}")
            raise
    
    def _quantize_model(self):
        """量化模型"""
        try:
            # 将模型转换为半精度浮点数
            import torch
            self.model = self.model.half()
            print("   ✅ 模型已量化为半精度浮点数")
        except Exception as e:
            print(f"   ⚠️  量化失败: {e}")
    
    def encode(self, texts: List[str], batch_size: int = 32, normalize: bool = True) -> np.ndarray:
        """编码文本
        
        Args:
            texts: 文本列表
            batch_size: 批次大小
            normalize: 是否归一化
            
        Returns:
            嵌入向量数组
        """
        if self.model is None:
            raise RuntimeError("模型未加载")
        
        # 批量编码
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=normalize,
            convert_to_numpy=True
        )
        
        return embeddings





class SmartQueryExpander:
    """智能查询扩展器
    
    限制扩展查询数量，避免过度扩展
    """
    
    def __init__(self, max_expansions: int = 3):
        """
        初始化查询扩展器
        
        Args:
            max_expansions: 最大扩展查询数量
        """
        self.max_expansions = max_expansions
        
        # 同义词词典
        self.synonyms = {
            '数据库': ['数据存储', '数据管理系统', 'DBMS'],
            '查询': ['检索', '搜索', '查找'],
            '索引': ['目录', '索引结构', '检索索引'],
            '事务': ['交易', '数据库事务', 'ACID'],
            '范式': ['规范化', '标准形式', 'normal form'],
        }
    
    def expand(self, query: str) -> List[str]:
        """扩展查询
        
        Args:
            query: 原始查询
            
        Returns:
            扩展后的查询列表
        """
        expanded = [query]
        
        # 同义词扩展
        for word, synonyms in self.synonyms.items():
            if word in query:
                for synonym in synonyms[:2]:  # 每个词最多扩展2个同义词
                    expanded_query = query.replace(word, synonym)
                    if expanded_query not in expanded:
                        expanded.append(expanded_query)
        
        # 限制扩展数量
        return expanded[:self.max_expansions]


class MMRReranker:
    """MMR（Maximal Marginal Relevance）重排序器
    
    提高结果多样性
    """
    
    def __init__(self, lambda_param: float = 0.5):
        """
        初始化MMR重排序器
        
        Args:
            lambda_param: 相关性和多样性的平衡参数（0-1）
                        0: 完全多样性
                        1: 完全相关性
        """
        self.lambda_param = lambda_param
    
    def rerank(self, query_embedding: np.ndarray, 
               results: List[Dict[str, Any]], 
               top_k: int = 5) -> List[Dict[str, Any]]:
        """使用MMR算法重排序
        
        Args:
            query_embedding: 查询的嵌入向量
            results: 检索结果列表（每个结果包含'embedding'字段）
            top_k: 返回的top-k结果数量
            
        Returns:
            重排序后的结果列表
        """
        if not results:
            return results
        
        selected = []
        remaining = results.copy()
        
        while len(selected) < top_k and remaining:
            mmr_scores = []
            
            for doc in remaining:
                # 计算相关性分数
                doc_embedding = doc.get('embedding', np.zeros_like(query_embedding))
                relevance = float(np.dot(query_embedding, doc_embedding))
                
                # 计算多样性分数（与已选文档的最大相似度）
                if selected:
                    similarities = [
                        float(np.dot(doc_embedding, s.get('embedding', np.zeros_like(query_embedding))))
                        for s in selected
                    ]
                    diversity = max(similarities)
                else:
                    diversity = 0.0
                
                # 计算MMR分数
                mmr_score = self.lambda_param * relevance - (1 - self.lambda_param) * diversity
                mmr_scores.append(mmr_score)
            
            # 选择MMR分数最高的文档
            best_idx = np.argmax(mmr_scores)
            selected.append(remaining.pop(best_idx))
        
        return selected


class RedisCache:
    """Redis缓存
    
    使用Redis作为分布式缓存，提高缓存效率
    """
    
    def __init__(self, host: str = 'localhost', port: int = 6379, db: int = 0):
        """
        初始化Redis缓存
        
        Args:
            host: Redis主机地址
            port: Redis端口
            db: Redis数据库编号
        """
        self.host = host
        self.port = port
        self.db = db
        self.client = None
        self._connect()
    
    def _connect(self):
        """连接Redis"""
        try:
            import redis
            self.client = redis.Redis(host=self.host, port=self.port, db=self.db, decode_responses=True)
            self.client.ping()
            print(f"✅ 成功连接Redis: {self.host}:{self.port}")
        except Exception as e:
            print(f"⚠️  连接Redis失败: {e}")
            self.client = None
    
    def get(self, key: str) -> Optional[Any]:
        """获取缓存
        
        Args:
            key: 缓存键
            
        Returns:
            缓存值，如果不存在则返回None
        """
        if self.client is None:
            return None
        
        try:
            value = self.client.get(key)
            if value:
                import json
                return json.loads(value)
            return None
        except Exception as e:
            print(f"⚠️  获取缓存失败: {e}")
            return None
    
    def set(self, key: str, value: Any, ttl: int = 3600):
        """设置缓存
        
        Args:
            key: 缓存键
            value: 缓存值
            ttl: 过期时间（秒）
        """
        if self.client is None:
            return
        
        try:
            import json
            self.client.setex(key, ttl, json.dumps(value, ensure_ascii=False))
        except Exception as e:
            print(f"⚠️  设置缓存失败: {e}")
    
    def delete(self, key: str):
        """删除缓存
        
        Args:
            key: 缓存键
        """
        if self.client is None:
            return
        
        try:
            self.client.delete(key)
        except Exception as e:
            print(f"⚠️  删除缓存失败: {e}")


class AsyncRAGService:
    """异步RAG服务
    
    使用异步处理提高并发性能
    """
    
    def __init__(self, vector_store, retriever, llm_client):
        """
        初始化异步RAG服务
        
        Args:
            vector_store: 向量存储
            retriever: 检索器
            llm_client: LLM客户端
        """
        self.vector_store = vector_store
        self.retriever = retriever
        self.llm_client = llm_client
        
        # 初始化优化组件
        self.cache = RedisCache()
        self.query_expander = SmartQueryExpander(max_expansions=3)
        self.lightweight_reranker = get_lightweight_reranker()
        self.mmr_reranker = MMRReranker(lambda_param=0.5)
    
    async def answer_question(self, query: str, student_id: str = "anonymous") -> Dict[str, Any]:
        """异步回答问题
        
        Args:
            query: 用户查询
            student_id: 学生ID
            
        Returns:
            回答结果
        """
        # 生成缓存键
        cache_key = self._generate_cache_key(query, student_id)
        
        # 检查缓存
        cached = self.cache.get(cache_key)
        if cached:
            print("✅ 命中缓存")
            return cached
        
        # 异步检索
        start_time = time.time()
        
        # 查询扩展
        expanded_queries = self.query_expander.expand(query)
        print(f"   扩展查询: {expanded_queries}")
        
        # 异步检索
        results = await self._async_retrieve(expanded_queries[0])
        print(f"   检索到 {len(results)} 个结果")
        
        # 轻量级重排序
        if results:
            results = self.lightweight_reranker.rerank(query, results, top_k=10)
            print(f"   重排序后: {len(results)} 个结果")
        
        # MMR多样性重排序
        if results:
            query_embedding = self.vector_store.embedding_function([query])[0]
            results = self.mmr_reranker.rerank(query_embedding, results, top_k=5)
            print(f"   MMR重排序后: {len(results)} 个结果")
        
        # 异步生成回答
        answer = await self._async_generate_answer(query, results)
        
        elapsed_time = time.time() - start_time
        print(f"   总耗时: {elapsed_time:.3f}秒")
        
        # 构建结果
        result = {
            'query': query,
            'answer': answer,
            'sources': results,
            'execution_time': elapsed_time,
            'student_id': student_id
        }
        
        # 缓存结果
        self.cache.set(cache_key, result, ttl=3600)
        
        return result
    
    async def _async_retrieve(self, query: str) -> List[Dict[str, Any]]:
        """异步检索
        
        Args:
            query: 查询文本
            
        Returns:
            检索结果列表
        """
        # 在后台线程中执行检索
        import asyncio
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            self.retriever.retrieve,
            query,
            20  # top_k
        )
        return results.get('results', [])
    
    async def _async_generate_answer(self, query: str, sources: List[Dict[str, Any]]) -> str:
        """异步生成回答
        
        Args:
            query: 查询文本
            sources: 检索结果
            
        Returns:
            生成的回答
        """
        # 构建上下文
        context = "\n\n".join([doc.get('content', '') for doc in sources[:5]])
        
        # 构建提示
        prompt = f"基于以下信息回答问题：\n\n{context}\n\n问题：{query}\n\n回答："
        
        # 在后台线程中调用LLM
        import asyncio
        loop = asyncio.get_event_loop()
        answer = await loop.run_in_executor(
            None,
            self.llm_client.chat,
            prompt
        )
        
        return answer
    
    def _generate_cache_key(self, query: str, student_id: str) -> str:
        """生成缓存键
        
        Args:
            query: 查询文本
            student_id: 学生ID
            
        Returns:
            缓存键
        """
        key_data = f"{query}:{student_id}"
        return hashlib.md5(key_data.encode('utf-8')).hexdigest()


def benchmark_optimizations():
    """性能基准测试"""
    print("=" * 80)
    print("RAG系统优化性能基准测试")
    print("=" * 80)
    
    # 测试查询
    test_queries = [
        "什么是数据库索引？",
        "SQL中如何优化查询性能？",
        "数据库事务的ACID特性是什么？",
        "什么是数据库范式？",
        "如何创建数据库表？"
    ]
    
    print("\n1. 嵌入模型性能测试")
    print("-" * 80)
    
    # 测试原始模型
    print("   加载原始模型 (BAAI/bge-m3)...")
    try:
        from sentence_transformers import SentenceTransformer
        original_model = SentenceTransformer("BAAI/bge-m3")
        
        start_time = time.time()
        original_embeddings = original_model.encode(test_queries, batch_size=32)
        original_time = time.time() - start_time
        print(f"   ✅ 原始模型编码时间: {original_time:.3f}秒")
        print(f"   ✅ 嵌入维度: {original_embeddings.shape[1]}")
    except Exception as e:
        print(f"   ⚠️  原始模型测试失败: {e}")
        original_time = float('inf')
    
    # 测试优化模型
    print("\n   加载优化模型 (BAAI/bge-small-zh-v1.5)...")
    try:
        optimized_model = OptimizedEmbeddingModel(
            model_name="BAAI/bge-small-zh-v1.5",
            use_quantization=True
        )
        
        start_time = time.time()
        optimized_embeddings = optimized_model.encode(test_queries, batch_size=32)
        optimized_time = time.time() - start_time
        print(f"   ✅ 优化模型编码时间: {optimized_time:.3f}秒")
        print(f"   ✅ 嵌入维度: {optimized_embeddings.shape[1]}")
        
        if original_time != float('inf'):
            speedup = original_time / optimized_time
            print(f"   ✅ 加速比: {speedup:.2f}x")
    except Exception as e:
        print(f"   ⚠️  优化模型测试失败: {e}")
    
    print("\n2. 查询扩展性能测试")
    print("-" * 80)
    
    expander = SmartQueryExpander(max_expansions=3)
    
    for query in test_queries[:3]:
        start_time = time.time()
        expanded = expander.expand(query)
        elapsed = time.time() - start_time
        print(f"   查询: {query}")
        print(f"   扩展结果: {expanded}")
        print(f"   扩展时间: {elapsed:.3f}秒")
        print()
    
    print("\n3. 轻量级重排序器性能测试")
    print("-" * 80)
    
    try:
        reranker = get_lightweight_reranker()
        
        # 模拟检索结果
        mock_results = [
            {'content': f'结果{i}', 'id': i} for i in range(20)
        ]
        
        query = "什么是数据库索引？"
        
        start_time = time.time()
        reranked = reranker.rerank(query, mock_results, top_k=5)
        elapsed = time.time() - start_time
        
        print(f"   ✅ 重排序时间: {elapsed:.3f}秒")
        print(f"   ✅ 重排序结果数: {len(reranked)}")
    except Exception as e:
        print(f"   ⚠️  轻量级重排序器测试失败: {e}")
    
    print("\n4. MMR多样性重排序性能测试")
    print("-" * 80)
    
    try:
        mmr_reranker = MMRReranker(lambda_param=0.5)
        
        # 模拟检索结果（包含嵌入向量）
        mock_results = [
            {
                'content': f'结果{i}',
                'id': i,
                'embedding': np.random.randn(384).astype(np.float32)
            } for i in range(20)
        ]
        
        query_embedding = np.random.randn(384).astype(np.float32)
        
        start_time = time.time()
        reranked = mmr_reranker.rerank(query_embedding, mock_results, top_k=5)
        elapsed = time.time() - start_time
        
        print(f"   ✅ MMR重排序时间: {elapsed:.3f}秒")
        print(f"   ✅ MMR重排序结果数: {len(reranked)}")
    except Exception as e:
        print(f"   ⚠️  MMR测试失败: {e}")
    
    print("\n" + "=" * 80)
    print("性能基准测试完成")
    print("=" * 80)


if __name__ == "__main__":
    benchmark_optimizations()
