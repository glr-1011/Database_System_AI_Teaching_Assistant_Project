import os
import sys
import re

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from core.database.memory_vector_store import MemoryVectorStore

class ImprovedRAGRetrieval:
    """改进的RAG检索系统
    
    特性：
    1. 自动检测查询语言（中文/英文）
    2. 中文查询自动翻译成英文
    3. 优化的检索算法
    4. 结果相关性评估
    5. 专业术语识别和处理
    6. 语义理解增强
    """
    
    def __init__(self, db_path=None):
        """初始化检索系统
        
        Args:
            db_path: 数据库路径
        """
        if db_path is None:
            db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory_db")
        
        # 初始化向量存储 - 使用中文模型
        self.vector_store = MemoryVectorStore(
            db_path=db_path,
            collection_name="database_course",
            embedding_model="BAAI/bge-large-zh"
        )
        
        # 语言检测和翻译功能
        self._init_translation()
        
        # 专业术语词典
        self._init_terminology()
        
        # 语义扩展规则
        self._init_semantic_expansion()
    
    def _init_terminology(self):
        """初始化专业术语词典"""
        # 数据库领域专业术语
        self.terminology = {
            # 核心概念
            "数据库": ["database", "DB"],
            "关系数据库": ["relational database", "RDB"],
            "NoSQL": ["NoSQL", "非关系型数据库"],
            "事务": ["transaction", "事务处理"],
            "ACID": ["ACID", "原子性", "一致性", "隔离性", "持久性"],
            "范式": ["normal form", "规范化"],
            "索引": ["index", "索引结构"],
            "视图": ["view", "虚拟表"],
            "触发器": ["trigger", "触发器机制"],
            "存储过程": ["stored procedure", "过程"],
            "游标": ["cursor", "游标机制"],
            
            # SQL相关
            "SQL": ["SQL", "结构化查询语言"],
            "SELECT": ["SELECT", "查询"],
            "INSERT": ["INSERT", "插入"],
            "UPDATE": ["UPDATE", "更新"],
            "DELETE": ["DELETE", "删除"],
            "CREATE": ["CREATE", "创建"],
            "DROP": ["DROP", "删除"],
            "ALTER": ["ALTER", "修改"],
            "JOIN": ["JOIN", "连接"],
            "GROUP BY": ["GROUP BY", "分组"],
            "ORDER BY": ["ORDER BY", "排序"],
            "WHERE": ["WHERE", "条件"],
            
            # 优化相关
            "优化": ["optimization", "调优"],
            "查询优化": ["query optimization", "SQL优化"],
            "索引优化": ["index optimization", "索引调优"],
            "执行计划": ["execution plan", "执行计划分析"],
            
            # 事务相关
            "并发控制": ["concurrency control", "并发"],
            "锁": ["lock", "锁定"],
            "死锁": ["deadlock", "死锁检测"],
            "隔离级别": ["isolation level", "隔离级别设置"],
            
            # 数据模型
            "ER模型": ["ER model", "实体关系模型"],
            "数据模型": ["data model", "模型"],
            "实体": ["entity", "实体"],
            "属性": ["attribute", "属性"],
            "关系": ["relationship", "关系"],
        }
        
        # 构建反向映射
        self.terminology_reverse = {}
        for term, synonyms in self.terminology.items():
            for synonym in synonyms:
                if synonym not in self.terminology_reverse:
                    self.terminology_reverse[synonym] = []
                self.terminology_reverse[synonym].append(term)
    
    def _init_semantic_expansion(self):
        """初始化语义扩展规则"""
        # 语义扩展规则
        self.semantic_expansion = {
            "查询": ["检索", "查找", "获取", "SELECT"],
            "插入": ["添加", "录入", "INSERT"],
            "更新": ["修改", "更改", "UPDATE"],
            "删除": ["移除", "DELETE"],
            "创建": ["新建", "生成", "CREATE"],
            "优化": ["调优", "改进", "提升"],
            "索引": ["索引结构", "索引优化"],
            "事务": ["事务处理", "ACID"],
            "规范化": ["范式", "normal form"],
        }
    
    def _init_translation(self):
        """初始化翻译功能"""
        try:
            from translate import Translator
            self.translator = Translator(to_lang="en", from_lang="zh")
            self.translation_available = True
        except ImportError:
            print("警告: translate库未安装，无法使用自动翻译功能")
            print("建议安装: pip install translate")
            self.translation_available = False
    
    def _is_chinese(self, text):
        """检测文本是否为中文
        
        Args:
            text: 输入文本
            
        Returns:
            bool: 是否为中文
        """
        chinese_chars = re.findall(r'[\u4e00-\u9fff]', text)
        return len(chinese_chars) > 0
    
    def _translate_to_english(self, text):
        """将中文翻译成英文
        
        Args:
            text: 中文文本
            
        Returns:
            str: 英文翻译
        """
        if not self.translation_available:
            return text
        
        try:
            translation = self.translator.translate(text)
            return translation
        except Exception as e:
            print(f"翻译失败: {e}")
            return text
    
    def _process_terminology(self, query):
        """处理专业术语
        
        Args:
            query: 查询文本
            
        Returns:
            str: 处理后的查询文本
        """
        processed_query = query
        
        # 识别并处理专业术语
        for term, synonyms in self.terminology.items():
            for synonym in synonyms:
                if synonym in query:
                    # 确保专业术语在查询中得到保留
                    if term not in processed_query:
                        processed_query += f" {term}"
        
        # 处理反向映射
        for synonym, terms in self.terminology_reverse.items():
            if synonym in query:
                for term in terms:
                    if term not in processed_query:
                        processed_query += f" {term}"
        
        return processed_query
    
    def _expand_query(self, query):
        """扩展查询语义
        
        Args:
            query: 查询文本
            
        Returns:
            str: 扩展后的查询文本
        """
        expanded_query = query
        
        # 语义扩展
        for term, expansions in self.semantic_expansion.items():
            if term in query:
                for expansion in expansions:
                    if expansion not in expanded_query:
                        expanded_query += f" {expansion}"
        
        return expanded_query
    
    def retrieve(self, query, top_k=3, use_translation=True, use_terminology=True, use_expansion=True):
        """执行检索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            use_translation: 是否使用自动翻译
            use_terminology: 是否使用专业术语处理
            use_expansion: 是否使用语义扩展
            
        Returns:
            list: 检索结果
        """
        original_query = query
        processed_query = query
        
        # 处理专业术语
        if use_terminology:
            processed_query = self._process_terminology(processed_query)
        
        # 扩展查询语义
        if use_expansion:
            processed_query = self._expand_query(processed_query)
        
        # 检测语言并翻译
        translated_query = processed_query
        if use_translation and self._is_chinese(query):
            translated_query = self._translate_to_english(processed_query)
            print(f"\n检测到中文查询，已自动翻译为: {translated_query}")
        
        # 执行检索
        results = self.vector_store.similarity_search(translated_query, top_k=top_k)
        
        # 为结果添加查询信息
        for result in results:
            result['original_query'] = original_query
            result['processed_query'] = processed_query
            result['translated_query'] = translated_query
        
        return results
    
    def evaluate_retrieval(self, query, top_k=3):
        """评估检索结果
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            
        Returns:
            dict: 评估结果
        """
        # 测试不同检索配置
        results_basic = self.retrieve(query, top_k=top_k, use_terminology=False, use_expansion=False, use_translation=False)
        results_with_terminology = self.retrieve(query, top_k=top_k, use_terminology=True, use_expansion=False, use_translation=False)
        results_with_expansion = self.retrieve(query, top_k=top_k, use_terminology=False, use_expansion=True, use_translation=False)
        results_with_all = self.retrieve(query, top_k=top_k, use_terminology=True, use_expansion=True, use_translation=True)
        
        # 计算相关性分数
        def calculate_avg_score(results):
            if not results:
                return 0.0
            scores = [r.get('combined_score', r.get('similarity', 0)) for r in results]
            return sum(scores) / len(scores)
        
        avg_score_basic = calculate_avg_score(results_basic)
        avg_score_terminology = calculate_avg_score(results_with_terminology)
        avg_score_expansion = calculate_avg_score(results_with_expansion)
        avg_score_all = calculate_avg_score(results_with_all)
        
        # 生成评估报告
        evaluation = {
            "original_query": query,
            "is_chinese": self._is_chinese(query),
            "translation_available": self.translation_available,
            "results_basic": results_basic[:2],  # 只返回前2个结果
            "results_with_terminology": results_with_terminology[:2],
            "results_with_expansion": results_with_expansion[:2],
            "results_with_all": results_with_all[:2],
            "avg_score_basic": avg_score_basic,
            "avg_score_terminology": avg_score_terminology,
            "avg_score_expansion": avg_score_expansion,
            "avg_score_all": avg_score_all,
            "improvement_terminology": ((avg_score_terminology - avg_score_basic) / avg_score_basic * 100) if avg_score_basic > 0 else 0,
            "improvement_expansion": ((avg_score_expansion - avg_score_basic) / avg_score_basic * 100) if avg_score_basic > 0 else 0,
            "improvement_all": ((avg_score_all - avg_score_basic) / avg_score_basic * 100) if avg_score_basic > 0 else 0
        }
        
        return evaluation
    
    def batch_evaluate(self, queries):
        """批量评估多个查询
        
        Args:
            queries: 查询列表
            
        Returns:
            dict: 批量评估结果
        """
        evaluations = []
        total_improvement_terminology = 0
        total_improvement_expansion = 0
        total_improvement_all = 0
        improved_count_terminology = 0
        improved_count_expansion = 0
        improved_count_all = 0
        
        for query in queries:
            eval_result = self.evaluate_retrieval(query)
            evaluations.append(eval_result)
            
            if eval_result['improvement_terminology'] > 0:
                improved_count_terminology += 1
                total_improvement_terminology += eval_result['improvement_terminology']
            
            if eval_result['improvement_expansion'] > 0:
                improved_count_expansion += 1
                total_improvement_expansion += eval_result['improvement_expansion']
            
            if eval_result['improvement_all'] > 0:
                improved_count_all += 1
                total_improvement_all += eval_result['improvement_all']
        
        # 计算平均改进
        avg_improvement_terminology = total_improvement_terminology / improved_count_terminology if improved_count_terminology > 0 else 0
        avg_improvement_expansion = total_improvement_expansion / improved_count_expansion if improved_count_expansion > 0 else 0
        avg_improvement_all = total_improvement_all / improved_count_all if improved_count_all > 0 else 0
        
        summary = {
            "total_queries": len(queries),
            "improved_count_terminology": improved_count_terminology,
            "improved_count_expansion": improved_count_expansion,
            "improved_count_all": improved_count_all,
            "avg_improvement_terminology": avg_improvement_terminology,
            "avg_improvement_expansion": avg_improvement_expansion,
            "avg_improvement_all": avg_improvement_all,
            "evaluations": evaluations
        }
        
        return summary

def test_improved_retrieval():
    """测试改进的检索系统"""
    print("=" * 80)
    print("测试改进的RAG检索系统")
    print("=" * 80)
    
    # 初始化系统
    rag_system = ImprovedRAGRetrieval()
    
    # 测试查询列表
    test_queries = [
        "数据库规范化的步骤",
        "ACID特性的详细解释",
        "如何优化SQL查询",
        "数据库索引的类型",
        "事务处理的流程"
    ]
    
    print("\n开始测试查询...")
    
    # 批量评估
    summary = rag_system.batch_evaluate(test_queries)
    
    # 打印结果
    print("\n" + "=" * 80)
    print("批量评估结果")
    print("=" * 80)
    print(f"总查询数: {summary['total_queries']}")
    print(f"专业术语处理改进数: {summary['improved_count_terminology']}")
    print(f"语义扩展改进数: {summary['improved_count_expansion']}")
    print(f"综合改进数: {summary['improved_count_all']}")
    print(f"专业术语处理平均改进率: {summary['avg_improvement_terminology']:.1f}%")
    print(f"语义扩展平均改进率: {summary['avg_improvement_expansion']:.1f}%")
    print(f"综合平均改进率: {summary['avg_improvement_all']:.1f}%")
    
    print("\n详细评估结果:")
    for i, eval_result in enumerate(summary['evaluations'], 1):
        print(f"\n[{i}] 查询: {eval_result['original_query']}")
        print(f"   基础分数: {eval_result['avg_score_basic']:.4f}")
        print(f"   专业术语处理分数: {eval_result['avg_score_terminology']:.4f}")
        print(f"   语义扩展分数: {eval_result['avg_score_expansion']:.4f}")
        print(f"   综合处理分数: {eval_result['avg_score_all']:.4f}")
        print(f"   专业术语处理改进率: {eval_result['improvement_terminology']:.1f}%")
        print(f"   语义扩展改进率: {eval_result['improvement_expansion']:.1f}%")
        print(f"   综合改进率: {eval_result['improvement_all']:.1f}%")
        
        if eval_result['results_with_all']:
            print(f"   最佳结果来源: {eval_result['results_with_all'][0].get('metadata', {}).get('source', 'N/A')}")
            print(f"   相似度: {eval_result['results_with_all'][0].get('similarity', 0):.4f}")
    
    print("\n" + "=" * 80)
    print("测试完成！")
    print("=" * 80)

if __name__ == "__main__":
    test_improved_retrieval()
