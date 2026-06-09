import sys
import os
import json
import time
import statistics
from typing import Dict, List, Any

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from core.database.vector_db_manager import VectorDBManager
from core.knowledge.unified_knowledge_graph import get_unified_knowledge_graph
from core.database.memory_vector_store import MemoryVectorStore

# 测试用的查询列表
TEST_QUERIES = [
    # 概念类
    {"type": "concept", "query": "什么是数据库？", "knowledge_points": ["数据库", "DBMS", "数据模型"]},
    {"type": "concept", "query": "什么是SQL？", "knowledge_points": ["SQL", "结构化查询语言", "关系数据库"]},
    {"type": "concept", "query": "什么是索引？", "knowledge_points": ["索引", "B树", "B+树", "哈希索引"]},
    {"type": "concept", "query": "什么是事务？", "knowledge_points": ["事务", "ACID", "原子性", "一致性", "隔离性", "持久性"]},
    
    # 对比类
    {"type": "comparison", "query": "主键和外键的区别是什么？", "knowledge_points": ["主键", "外键", "实体完整性", "参照完整性"]},
    {"type": "comparison", "query": "内连接和外连接的区别是什么？", "knowledge_points": ["内连接", "外连接", "左连接", "右连接", "全连接"]},
    {"type": "comparison", "query": "索引和视图的区别是什么？", "knowledge_points": ["索引", "视图", "性能优化", "数据安全"]},
    
    # 应用类
    {"type": "application", "query": "如何创建索引？", "knowledge_points": ["CREATE INDEX", "索引创建", "SQL"]},
    {"type": "application", "query": "如何使用JOIN进行多表查询？", "knowledge_points": ["JOIN", "多表查询", "SQL", "SELECT"]},
    {"type": "application", "query": "如何使用事务？", "knowledge_points": ["BEGIN TRANSACTION", "COMMIT", "ROLLBACK", "事务使用"]},
    
    # 示例类
    {"type": "example", "query": "给出一个SELECT语句的例子", "knowledge_points": ["SELECT", "SQL示例", "查询语句"]},
    {"type": "example", "query": "给出一个使用索引优化查询的例子", "knowledge_points": ["索引优化", "查询优化", "SQL示例"]},
    
    # 解释类
    {"type": "explanation", "query": "为什么数据库需要索引？", "knowledge_points": ["索引", "查询优化", "性能", "数据库原理"]},
    {"type": "explanation", "query": "为什么事务需要ACID特性？", "knowledge_points": ["ACID", "事务", "数据一致性", "数据库原理"]},
]

class RetrievalTester:
    """综合检索测试器"""
    
    def __init__(self):
        """初始化测试器"""
        self.db_manager = None
        self.kg = None
        self.memory_store = None
        self.results = []
        
    def setup(self):
        """设置测试环境"""
        print("=" * 80)
        print("设置测试环境")
        print("=" * 80)
        
        # 初始化向量数据库管理器
        print("\n1. 初始化向量数据库管理器...")
        self.db_manager = VectorDBManager(
            db_path="../chroma_db",
            collection_name="main",
            embedding_model="BAAI/bge-m3",
            use_memory_store=True
        )
        print("向量数据库管理器初始化成功")
        
        # 初始化知识图谱
        print("\n2. 初始化知识图谱...")
        self.kg = get_unified_knowledge_graph()
        print("知识图谱初始化成功")
        
        # 初始化内存向量存储（直接访问）
        print("\n3. 初始化内存向量存储...")
        self.memory_store = MemoryVectorStore(
            db_path="../chroma_db",
            collection_name="main",
            embedding_model="BAAI/bge-m3"
        )
        print("内存向量存储初始化成功")
        
        # 显示统计信息
        stats = self.db_manager.get_stats()
        print(f"\n数据库统计信息:")
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        
    def test_vector_search(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """测试向量检索"""
        start_time = time.time()
        
        # 使用similarity_search
        results = self.memory_store.similarity_search(
            query=query,
            top_k=top_k,
            similarity_threshold=0.0
        )
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        return {
            "method": "vector_search",
            "query": query,
            "results": results,
            "count": len(results),
            "time": elapsed_time,
            "scores": [r.get("combined_score", 0) for r in results] if results else []
        }
    
    def test_hybrid_search(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """测试混合检索"""
        start_time = time.time()
        
        results = self.memory_store.hybrid_search(
            query=query,
            top_k=top_k
        )
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        return {
            "method": "hybrid_search",
            "query": query,
            "results": results,
            "count": len(results),
            "time": elapsed_time,
            "scores": [r.get("combined_score", 0) for r in results] if results else []
        }
    
    def test_kg_search(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """测试知识图谱检索"""
        start_time = time.time()
        
        results = self.kg.search(
            query=query,
            top_k=top_k
        )
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        return {
            "method": "kg_search",
            "query": query,
            "results": results,
            "count": len(results),
            "time": elapsed_time,
            "scores": [r.get("score", 0) for r in results] if results else []
        }
    
    def test_integrated_search(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """测试综合检索（向量+知识图谱）"""
        start_time = time.time()
        
        # 向量检索
        vector_results = self.memory_store.similarity_search(
            query=query,
            top_k=top_k,
            similarity_threshold=0.0
        )
        
        # 知识图谱检索
        kg_results = self.kg.search(
            query=query,
            top_k=top_k
        )
        
        # 合并结果
        combined_results = []
        
        # 添加向量检索结果
        for result in vector_results:
            result["source_type"] = "vector"
            combined_results.append(result)
        
        # 添加知识图谱检索结果
        for result in kg_results:
            result["source_type"] = "knowledge_graph"
            combined_results.append(result)
        
        # 按分数排序
        combined_results.sort(key=lambda x: x.get("combined_score", x.get("score", 0)), reverse=True)
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        return {
            "method": "integrated_search",
            "query": query,
            "results": combined_results[:top_k],
            "count": len(combined_results[:top_k]),
            "time": elapsed_time,
            "scores": [r.get("combined_score", r.get("score", 0)) for r in combined_results[:top_k]] if combined_results else [],
            "vector_count": len(vector_results),
            "kg_count": len(kg_results)
        }
    
    def evaluate_quality(self, result: Dict[str, Any], knowledge_points: List[str]) -> Dict[str, Any]:
        """评估检索质量"""
        results = result.get("results", [])
        if not results:
            return {
                "relevant_count": 0,
                "coverage": 0.0,
                "avg_score": 0.0,
                "quality_score": 0.0
            }
        
        # 计算相关结果数量（基于分数）
        relevant_count = sum(1 for r in results if r.get("combined_score", r.get("score", 0)) > 0.5)
        
        # 计算知识点覆盖率
        covered_kps = set()
        for kp in knowledge_points:
            kp_lower = kp.lower()
            for r in results:
                content = r.get("content", "").lower()
                metadata = str(r.get("metadata", {})).lower()
                if kp_lower in content or kp_lower in metadata:
                    covered_kps.add(kp)
                    break
        
        coverage = len(covered_kps) / len(knowledge_points) if knowledge_points else 0.0
        
        # 计算平均分数
        scores = result.get("scores", [])
        avg_score = statistics.mean(scores) if scores else 0.0
        
        # 综合质量分数（相关度70% + 覆盖率30%）
        relevant_ratio = relevant_count / len(results) if results else 0.0
        quality_score = 0.7 * relevant_ratio + 0.3 * coverage
        
        return {
            "relevant_count": relevant_count,
            "coverage": coverage,
            "avg_score": avg_score,
            "quality_score": quality_score,
            "covered_kps": list(covered_kps)
        }
    
    def run_tests(self):
        """运行所有测试"""
        print("\n" + "=" * 80)
        print("开始运行检索测试")
        print("=" * 80)
        
        all_results = []
        
        for i, test_case in enumerate(TEST_QUERIES, 1):
            query_type = test_case["type"]
            query = test_case["query"]
            knowledge_points = test_case["knowledge_points"]
            
            print(f"\n{'=' * 80}")
            print(f"测试 {i}/{len(TEST_QUERIES)} - {query_type.upper()} 类型")
            print(f"查询: {query}")
            print(f"知识点: {', '.join(knowledge_points)}")
            print('=' * 80)
            
            test_case_results = {
                "test_case": i,
                "type": query_type,
                "query": query,
                "knowledge_points": knowledge_points,
                "methods": {}
            }
            
            # 测试向量检索
            print("\n测试向量检索...")
            vector_result = self.test_vector_search(query)
            vector_quality = self.evaluate_quality(vector_result, knowledge_points)
            test_case_results["methods"]["vector"] = {
                **vector_result,
                "quality": vector_quality
            }
            print(f"   结果数: {vector_result['count']}, 时间: {vector_result['time']:.4f}秒")
            print(f"   质量分数: {vector_quality['quality_score']:.4f}, 覆盖率: {vector_quality['coverage']:.4f}")
            
            # 测试混合检索
            print("\n测试混合检索...")
            hybrid_result = self.test_hybrid_search(query)
            hybrid_quality = self.evaluate_quality(hybrid_result, knowledge_points)
            test_case_results["methods"]["hybrid"] = {
                **hybrid_result,
                "quality": hybrid_quality
            }
            print(f"   结果数: {hybrid_result['count']}, 时间: {hybrid_result['time']:.4f}秒")
            print(f"   质量分数: {hybrid_quality['quality_score']:.4f}, 覆盖率: {hybrid_quality['coverage']:.4f}")
            
            # 测试知识图谱检索
            print("\n测试知识图谱检索...")
            kg_result = self.test_kg_search(query)
            kg_quality = self.evaluate_quality(kg_result, knowledge_points)
            test_case_results["methods"]["kg"] = {
                **kg_result,
                "quality": kg_quality
            }
            print(f"   结果数: {kg_result['count']}, 时间: {kg_result['time']:.4f}秒")
            print(f"   质量分数: {kg_quality['quality_score']:.4f}, 覆盖率: {kg_quality['coverage']:.4f}")
            
            # 测试综合检索
            print("\n测试综合检索...")
            integrated_result = self.test_integrated_search(query)
            integrated_quality = self.evaluate_quality(integrated_result, knowledge_points)
            test_case_results["methods"]["integrated"] = {
                **integrated_result,
                "quality": integrated_quality
            }
            print(f"   结果数: {integrated_result['count']}, 时间: {integrated_result['time']:.4f}秒")
            print(f"   质量分数: {integrated_quality['quality_score']:.4f}, 覆盖率: {integrated_quality['coverage']:.4f}")
            
            all_results.append(test_case_results)
        
        self.results = all_results
        return all_results
    
    def generate_summary(self):
        """生成测试总结"""
        print("\n" + "=" * 80)
        print("测试总结")
        print("=" * 80)
        
        if not self.results:
            print("⚠️  没有测试结果")
            return
        
        # 按查询类型分组
        results_by_type = {}
        for result in self.results:
            query_type = result["type"]
            if query_type not in results_by_type:
                results_by_type[query_type] = []
            results_by_type[query_type].append(result)
        
        # 按检索方法统计
        methods = ["vector", "hybrid", "kg", "integrated"]
        method_stats = {}
        
        for method in methods:
            method_stats[method] = {
                "times": [],
                "quality_scores": [],
                "coverages": [],
                "avg_scores": [],
                "counts": []
            }
        
        for result in self.results:
            for method in methods:
                method_data = result["methods"][method]
                quality = method_data["quality"]
                
                method_stats[method]["times"].append(method_data["time"])
                method_stats[method]["quality_scores"].append(quality["quality_score"])
                method_stats[method]["coverages"].append(quality["coverage"])
                method_stats[method]["avg_scores"].append(quality["avg_score"])
                method_stats[method]["counts"].append(method_data["count"])
        
        print("\n各检索方法的平均性能:")
        print("-" * 80)
        print(f"{'方法':<15} {'平均时间(ms)':<15} {'平均质量':<12} {'平均覆盖率':<12} {'平均结果数':<12}")
        print("-" * 80)
        
        for method in methods:
            stats = method_stats[method]
            avg_time = statistics.mean(stats["times"]) * 1000  # 转换为毫秒
            avg_quality = statistics.mean(stats["quality_scores"])
            avg_coverage = statistics.mean(stats["coverages"])
            avg_count = statistics.mean(stats["counts"])
            
            method_names = {
                "vector": "向量检索",
                "hybrid": "混合检索",
                "kg": "知识图谱",
                "integrated": "综合检索"
            }
            
            print(f"{method_names[method]:<15} {avg_time:<15.2f} {avg_quality:<12.4f} {avg_coverage:<12.4f} {avg_count:<12.2f}")
        
        # 按查询类型统计
        print("\n按查询类型的性能:")
        print("-" * 80)
        
        for query_type, type_results in results_by_type.items():
            print(f"\n{query_type.upper()} 类型 ({len(type_results)} 个查询):")
            
            for method in methods:
                times = [r["methods"][method]["time"] for r in type_results]
                qualities = [r["methods"][method]["quality"]["quality_score"] for r in type_results]
                coverages = [r["methods"][method]["quality"]["coverage"] for r in type_results]
                
                avg_time = statistics.mean(times) * 1000
                avg_quality = statistics.mean(qualities)
                avg_coverage = statistics.mean(coverages)
                
                method_names = {
                    "vector": "向量检索",
                    "hybrid": "混合检索",
                    "kg": "知识图谱",
                    "integrated": "综合检索"
                }
                
                print(f"  {method_names[method]}: 时间={avg_time:.2f}ms, 质量={avg_quality:.4f}, 覆盖率={avg_coverage:.4f}")
        
        # 保存结果到文件
        output_file = os.path.join(project_root, "test", "retrieval_test_results.json")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
        
        print(f"\n详细结果已保存到: {output_file}")
        
        # 最佳方法推荐
        print("\n最佳方法推荐:")
        best_method = max(methods, key=lambda m: statistics.mean(method_stats[m]["quality_scores"]))
        method_names = {
            "vector": "向量检索",
            "hybrid": "混合检索",
            "kg": "知识图谱",
            "integrated": "综合检索"
        }
        print(f"  基于平均质量分数，推荐使用: {method_names[best_method]}")

def main():
    """主函数"""
    print("开始综合检索测试")
    
    tester = RetrievalTester()
    
    try:
        tester.setup()
        tester.run_tests()
        tester.generate_summary()
        
        print("\n" + "=" * 80)
        print("测试完成")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
