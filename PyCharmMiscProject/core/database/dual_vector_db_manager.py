from typing import List, Dict, Optional, Any
import os
from .memory_vector_store import MemoryVectorStore
from .vector_store import VectorStore

# 尝试导入ChromaDB适配器（处理sqlite3版本过低的情况）
HAS_CHROMA_ADAPTER = False
try:
    from .chroma_vector_store_adapter import ChromaVectorStoreAdapter
    HAS_CHROMA_ADAPTER = True
except ImportError as e:
    print(f"[WARNING] 无法导入ChromaVectorStoreAdapter: {e}")
except RuntimeError as e:
    # 处理sqlite3版本过低的情况
    if "sqlite3" in str(e).lower():
        print(f"[WARNING] SQLite3版本过低，无法使用ChromaDB: {e}")
    else:
        print(f"[WARNING] 初始化ChromaDB失败: {e}")


class DualVectorDBManager:
    """双向量数据库管理器
    
    管理主向量数据库和备份向量数据库：
    - 主数据库：使用BAAI/bge-m3模型（1024维）
    - 备份数据库：使用BAAI/bge-large-zh模型（1024维）
    - 支持模型切换逻辑和维度检测
    """
    
    def __init__(self, 
                 db_path: str = "./chroma_db",
                 use_memory_store: bool = True):
        """
        初始化双向量数据库管理器
        
        Args:
            db_path: 数据库存储路径
            use_memory_store: 是否使用内存向量存储
        """
        self.db_path = db_path
        self.use_memory_store = use_memory_store
        
        # 初始化主数据库和备份数据库
        self.main_db = self._create_vector_store(
            collection_name="main",
            embedding_model='BAAI/bge-m3',
            use_memory_store=self.use_memory_store
        )
        
        self.backup_db = self._create_vector_store(
            collection_name="backup",
            embedding_model='BAAI/bge-large-zh',
            use_memory_store=self.use_memory_store
        )
        
        # 默认使用主数据库
        self.current_db_type = 'main'
        self.current_model = 'BAAI/bge-m3'
        
        # 检查主数据库是否有数据，如果没有则切换到备份数据库
        self._check_and_switch_db()
        
        # 检查嵌入向量维度与模型是否匹配
        self._validate_model_dimension()
    
    @property
    def embedding_function(self):
        """获取当前数据库的嵌入函数
        
        Returns:
            当前数据库的embedding_function
        """
        current_db = self._get_current_db()
        if hasattr(current_db, 'embedding_function'):
            return current_db.embedding_function
        return None
    
    def _create_vector_store(self, collection_name: str, embedding_model: str, 
                           use_memory_store: bool) -> object:
        """创建向量存储实例
        
        Args:
            collection_name: 集合名称
            embedding_model: 嵌入模型名称
            use_memory_store: 是否使用内存存储
            
        Returns:
            向量存储实例
        """
        if use_memory_store:
            # 使用内存向量存储（从.pkl文件加载）
            return MemoryVectorStore(
                db_path=self.db_path,
                collection_name=collection_name,
                embedding_model=embedding_model
            )
        else:
            # 使用真正的ChromaDB向量存储（从ChromaDB集合加载）
            if HAS_CHROMA_ADAPTER:
                chroma_db_path = os.path.join(self.db_path, collection_name)
                os.makedirs(chroma_db_path, exist_ok=True)
                print(f"[DEBUG] 使用ChromaVectorStoreAdapter，路径: {chroma_db_path}")
                return ChromaVectorStoreAdapter(
                    db_path=chroma_db_path,
                    collection_name=collection_name,
                    embedding_model=embedding_model
                )
            else:
                # 降级到基于MemoryVectorStore的适配器
                print("[WARNING] ChromaVectorStoreAdapter不可用，降级到VectorStore适配器")
                return VectorStore(
                    db_path=self.db_path,
                    collection_name=collection_name,
                    embedding_model=embedding_model,
                    use_default_embedding=False
                )
    
    def switch_to_backup(self):
        """切换到备份数据库"""
        self.current_db_type = 'backup'
        self.current_model = 'BAAI/bge-large-zh'
        return True
    
    def switch_to_main(self):
        """切换到主数据库"""
        self.current_db_type = 'main'
        self.current_model = 'BAAI/bge-m3'
        return True
    
    def _check_and_switch_db(self):
        """检查主数据库是否有数据，如果没有则切换到备份数据库"""
        try:
            # 使用 documents 属性获取文档数量
            main_doc_count = len(self.main_db.documents) if hasattr(self.main_db, 'documents') else 0
            backup_doc_count = len(self.backup_db.documents) if hasattr(self.backup_db, 'documents') else 0
            
            print(f"[DEBUG] 主数据库文档数: {main_doc_count}")
            print(f"[DEBUG] 备份数据库文档数: {backup_doc_count}")
            
            # 如果主数据库为空但备份数据库有数据，则切换到备份数据库
            if main_doc_count == 0 and backup_doc_count > 0:
                print(f"[INFO] 主数据库为空，自动切换到备份数据库")
                self.switch_to_backup()
        except Exception as e:
            print(f"[WARNING] 检查数据库文档数失败: {e}")
    
    def _validate_model_dimension(self):
        """检查嵌入向量维度与模型是否匹配
        
        BAAI/bge-m3和BAAI/bge-large-zh都是1024维模型
        """
        try:
            # 获取实际嵌入向量维度
            main_dim = self._get_db_dimension(self.main_db)
            backup_dim = self._get_db_dimension(self.backup_db)
            
            print(f"[DEBUG] 主数据库 - 模型: {self.main_db.embedding_model}, 实际维度: {main_dim}")
            print(f"[DEBUG] 备份数据库 - 模型: {self.backup_db.embedding_model}, 实际维度: {backup_dim}")
            
            # BAAI/bge-m3和BAAI/bge-large-zh都是1024维模型
            # 检查维度是否为1024维（这是正常的）
            if main_dim > 0 and main_dim != 1024:
                print(f"[WARNING] 主数据库维度不是1024维，实际: {main_dim}")
            
            if backup_dim > 0 and backup_dim != 1024:
                print(f"[WARNING] 备份数据库维度不是1024维，实际: {backup_dim}")
                    
        except Exception as e:
            print(f"[WARNING] 检查嵌入向量维度失败: {e}")
    
    def _reload_embedding_model(self, db, model_name: str):
        """重新加载嵌入模型以匹配数据库中的向量维度
        
        Args:
            db: 数据库实例
            model_name: 模型名称
        """
        try:
            print(f"[INFO] 正在重新加载嵌入模型: {model_name}")
            
            # 检查是否有SemanticEmbeddingFunction
            if hasattr(db, 'embedding_function'):
                # 清空旧的嵌入缓存（非常重要！否则会使用旧模型生成的嵌入）
                if hasattr(db.embedding_function, 'embedding_cache'):
                    db.embedding_function.embedding_cache = {}
                    print(f"[INFO] 已清空嵌入缓存")
                
                # 更新模型名称
                db.embedding_function.model_name = model_name
                
                # 重新加载模型（SemanticEmbeddingFunction使用的是_load_model_with_manager方法）
                if hasattr(db.embedding_function, '_load_model_with_manager'):
                    db.embedding_function._load_model_with_manager()
                elif hasattr(db.embedding_function, '_fallback_load_model'):
                    db.embedding_function._fallback_load_model()
                else:
                    # 尝试直接创建新的嵌入函数
                    from core.database.memory_vector_store import SemanticEmbeddingFunction
                    db.embedding_function = SemanticEmbeddingFunction(model_name=model_name)
                
                # 验证模型是否正确加载
                test_embedding = db.embedding_function(["测试"])
                expected_dim = 1024 if model_name == 'BAAI/bge-large-zh' else 768
                if test_embedding and len(test_embedding[0]) == expected_dim:
                    print(f"[INFO] 嵌入模型 {model_name} 重新加载成功，维度: {len(test_embedding[0])}")
                else:
                    print(f"[WARNING] 嵌入模型重新加载后维度不正确，期望{expected_dim}维，实际{len(test_embedding[0]) if test_embedding else 0}维")
            else:
                print(f"[WARNING] 无法重新加载嵌入模型，db对象不支持embedding_function")
                
        except Exception as e:
            print(f"[WARNING] 重新加载嵌入模型失败: {e}")
    
    def _get_db_dimension(self, db) -> int:
        """获取数据库中嵌入向量的实际维度"""
        try:
            if hasattr(db, 'embeddings') and db.embeddings and len(db.embeddings) > 0:
                return len(db.embeddings[0])
            elif hasattr(db, '_get_embedding_dimension'):
                return db._get_embedding_dimension()
        except Exception:
            pass
        return 0
    
    def _get_current_db(self):
        """获取当前数据库实例"""
        if self.current_db_type == 'main':
            return self.main_db
        else:
            return self.backup_db
    
    def add_documents(self, documents: List[str],
                      metadatas: Optional[List[Dict]] = None,
                      ids: Optional[List[str]] = None) -> bool:
        """添加多个文档到两个数据库
        
        Args:
            documents: 文档列表
            metadatas: 元数据列表
            ids: 文档ID列表
            
        Returns:
            是否成功添加
        """
        # 同时添加到主库和备份库
        main_success = self.main_db.add_documents(documents, metadatas, ids)
        backup_success = self.backup_db.add_documents(documents, metadatas, ids)
        return main_success and backup_success
    
    def add_single_document(self, document: str,
                          metadata: Optional[Dict] = None,
                          doc_id: Optional[str] = None,
                          collection: Optional[str] = None) -> bool:
        """添加单个文档到两个数据库
        
        Args:
            document: 文档内容
            metadata: 元数据
            doc_id: 文档ID
            collection: 集合名称（可选，用于多集合支持）
            
        Returns:
            是否成功添加
        """
        # 如果提供了collection参数，更新metadata中的category字段
        if collection and metadata is not None:
            metadata['category'] = collection
        
        # 同时添加到主库和备份库
        main_success = self.main_db.add_documents(
            documents=[document],
            metadatas=[metadata or {}],
            ids=[doc_id or f"doc_{self._get_next_id()}"]
        )
        backup_success = self.backup_db.add_documents(
            documents=[document],
            metadatas=[metadata or {}],
            ids=[doc_id or f"doc_{self._get_next_id()}"]
        )
        return main_success and backup_success
    
    def add_document(self, filename: str, file_path: str, 
                    chunks: List, metadata: Dict) -> str:
        """添加文档（支持import_courseware.py调用方式）
        
        Args:
            filename: 文件名
            file_path: 文件路径
            chunks: 文本块列表
            metadata: 元数据
            
        Returns:
            文档ID
        """
        documents = []
        metadatas = []
        
        for i, chunk in enumerate(chunks):
            if isinstance(chunk, dict):
                documents.append(chunk['content'])
                chunk_metadata = metadata.copy()
                chunk_metadata.update(chunk.get('metadata', {}))
                chunk_metadata['chunk_index'] = i
                chunk_metadata['total_chunks'] = len(chunks)
                metadatas.append(chunk_metadata)
            else:
                documents.append(chunk)
                chunk_metadata = metadata.copy()
                chunk_metadata['chunk_index'] = i
                chunk_metadata['total_chunks'] = len(chunks)
                metadatas.append(chunk_metadata)
        
        ids = [f"{filename}_chunk_{i}" for i in range(len(documents))]
        
        success = self.add_documents(documents, metadatas, ids)
        
        if success:
            return filename
        else:
            raise Exception("添加文档失败")
    
    def search(self, query: str, top_k: int = 5,
               course_name: Optional[str] = None,
               chapter: Optional[int] = None,
               similarity_threshold: Optional[float] = None,
               category: Optional[str] = None) -> List[Dict]:
        """搜索文档

        根据 current_db_type 选择使用主数据库或备份数据库
        如果当前选择的数据库失败，则自动切换到另一个数据库

        Args:
            query: 查询文本
            top_k: 返回结果数量
            course_name: 课程名称过滤
            chapter: 章节过滤
            similarity_threshold: 相似度阈值
            category: 类别过滤

        Returns:
            搜索结果列表
        """
        # 构建过滤条件
        where = {}
        if course_name:
            where['course'] = course_name
        if chapter is not None:
            where['chapter'] = chapter
        if category:
            where['category'] = category

        # 根据 current_db_type 选择当前数据库
        if self.current_db_type == 'main':
            current_db = self.main_db
            current_db_name = "主数据库 (BAAI/bge-m3)"
            fallback_db = self.backup_db
            fallback_db_name = "备份数据库 (BAAI/bge-large-zh)"
        else:
            current_db = self.backup_db
            current_db_name = "备份数据库 (BAAI/bge-large-zh)"
            fallback_db = self.main_db
            fallback_db_name = "主数据库 (BAAI/bge-m3)"

        try:
            print(f"[DEBUG] DualVectorDBManager.search 开始搜索: {query}")
            if hasattr(current_db, 'hybrid_search'):
                results = current_db.hybrid_search(
                    query=query,
                    top_k=top_k
                )
                print(f"[DEBUG] hybrid_search 返回结果数量: {len(results)}")
            else:
                # 检查similarity_search方法是否支持where参数
                import inspect
                sig = inspect.signature(current_db.similarity_search)
                params = sig.parameters

                search_kwargs = {
                    'query': query,
                    'top_k': top_k,
                    'similarity_threshold': similarity_threshold
                }

                # 只有当方法支持where参数且where不为空时才传递
                if 'where' in params and where:
                    search_kwargs['where'] = where

                print(f"[DEBUG] 调用 similarity_search, 参数: {search_kwargs}")
                results = current_db.similarity_search(**search_kwargs)
                print(f"[DEBUG] similarity_search 返回结果数量: {len(results)}")
                if results:
                    print(f"[DEBUG] 第一个结果: {results[0].get('content', '')[:100]}...")

            print(f"[INFO] 使用{current_db_name}搜索")
            return self._process_results(results, top_k, similarity_threshold)

        except Exception as e:
            print(f"[WARNING] {current_db_name}搜索失败: {e}，切换到{fallback_db_name}")
            # 当前数据库失败，使用备用数据库
            try:
                if hasattr(fallback_db, 'hybrid_search'):
                    results = fallback_db.hybrid_search(
                        query=query,
                        top_k=top_k
                    )
                else:
                    # 检查similarity_search方法是否支持where参数
                    import inspect
                    sig = inspect.signature(fallback_db.similarity_search)
                    params = sig.parameters

                    search_kwargs = {
                        'query': query,
                        'top_k': top_k,
                        'similarity_threshold': similarity_threshold
                    }

                    # 只有当方法支持where参数且where不为空时才传递
                    if 'where' in params and where:
                        search_kwargs['where'] = where

                    results = fallback_db.similarity_search(**search_kwargs)

                print(f"[INFO] 使用{fallback_db_name}搜索")
                return self._process_results(results, top_k, similarity_threshold)

            except Exception as fallback_e:
                print(f"[ERROR] {fallback_db_name}搜索也失败: {fallback_e}")
                return []
    
    def advanced_search_with_reranking(self, query: str, top_k: int = 5,
                                      similarity_threshold: float = 0.02,
                                      use_reranking: bool = True,
                                      knowledge_point: Dict[str, Any] = None) -> Dict[str, Any]:
        """高级搜索带重排序（增强版检索）
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            similarity_threshold: 相似度阈值
            use_reranking: 是否使用重排序
            knowledge_point: 知识点信息（可选）
            
        Returns:
            包含检索结果和统计信息的字典
        """
        print(f"[DEBUG] DualVectorDBManager.advanced_search_with_reranking 开始搜索: {query}")
        
        # 根据 current_db_type 选择当前数据库
        if self.current_db_type == 'main':
            current_db = self.main_db
            current_db_name = "主数据库 (BAAI/bge-m3)"
            fallback_db = self.backup_db
            fallback_db_name = "备份数据库 (BAAI/bge-large-zh)"
        else:
            current_db = self.backup_db
            current_db_name = "备份数据库 (BAAI/bge-large-zh)"
            fallback_db = self.main_db
            fallback_db_name = "主数据库 (BAAI/bge-m3)"
        
        try:
            # 检查当前数据库是否支持advanced_search_with_reranking
            if hasattr(current_db, 'advanced_search_with_reranking'):
                print(f"[DEBUG] {current_db_name}支持高级检索，调用advanced_search_with_reranking")
                result = current_db.advanced_search_with_reranking(
                    query=query,
                    top_k=top_k,
                    similarity_threshold=similarity_threshold,
                    use_reranking=use_reranking,
                    knowledge_point=knowledge_point
                )
                print(f"[INFO] 使用{current_db_name}高级检索")
                return result
            else:
                # 如果不支持高级检索，回退到基础检索
                print(f"[WARNING] {current_db_name}不支持高级检索，使用基础检索")
                results = self.search(
                    query=query,
                    top_k=top_k,
                    similarity_threshold=similarity_threshold
                )
                return {
                    'results': results,
                    'sources': [],
                    'semantic_similarity_enabled': False,
                    'execution_time': 0
                }
                
        except Exception as e:
            print(f"[WARNING] {current_db_name}高级检索失败: {e}，切换到{fallback_db_name}")
            try:
                if hasattr(fallback_db, 'advanced_search_with_reranking'):
                    result = fallback_db.advanced_search_with_reranking(
                        query=query,
                        top_k=top_k,
                        similarity_threshold=similarity_threshold,
                        use_reranking=use_reranking,
                        knowledge_point=knowledge_point
                    )
                    print(f"[INFO] 使用{fallback_db_name}高级检索")
                    return result
                else:
                    results = self.search(
                        query=query,
                        top_k=top_k,
                        similarity_threshold=similarity_threshold
                    )
                    return {
                        'results': results,
                        'sources': [],
                        'semantic_similarity_enabled': False,
                        'execution_time': 0
                    }
            except Exception as fallback_e:
                print(f"[ERROR] {fallback_db_name}检索也失败: {fallback_e}")
                return {
                    'results': [],
                    'sources': [],
                    'semantic_similarity_enabled': False,
                    'execution_time': 0
                }
    
    def _process_results(self, results: List[Dict], top_k: int, 
                        similarity_threshold: Optional[float]) -> List[Dict]:
        """处理搜索结果
        
        Args:
            results: 搜索结果列表
            top_k: 返回结果数量
            similarity_threshold: 相似度阈值
            
        Returns:
            处理后的搜索结果列表
        """
        filtered_results = []
        for result in results:
            metadata = result.get('metadata', {})
            
            # 计算相似度分数（如果未提供）
            if 'similarity_score' not in result:
                if 'similarity' in result:
                    result['similarity_score'] = result['similarity']
                elif 'distance' in result:
                    result['similarity_score'] = 1.0 - result['distance']
                else:
                    result['similarity_score'] = 0
            
            # 应用相似度阈值过滤
            if similarity_threshold is not None:
                if result['similarity_score'] < similarity_threshold:
                    continue
            
            # 增强结果信息
            result['filename'] = metadata.get('source', '未知')
            result['chapter'] = metadata.get('chapter', 0)
            result['page'] = metadata.get('page', 0)
            result['category'] = metadata.get('category', '未知')
            result['course'] = metadata.get('course', '未知')
            
            filtered_results.append(result)
        
        # 按相似度分数排序
        filtered_results.sort(key=lambda x: x['similarity_score'], reverse=True)
        
        return filtered_results[:top_k]
    
    def _get_next_id(self) -> int:
        """获取下一个可用的ID"""
        try:
            existing_ids = self.main_db.collection.get()['ids']
            if existing_ids:
                max_id = max(int(id.split('_')[1]) for id in existing_ids if id.startswith('doc_'))
                return max_id + 1
        except:
            pass
        return 0
    
    def get_document(self, doc_id: str) -> Optional[Dict]:
        """根据ID获取文档"""
        try:
            return self.main_db.get_document_by_id(doc_id)
        except:
            try:
                return self.backup_db.get_document_by_id(doc_id)
            except:
                return None
    
    def update_document(self, doc_id: str,
                       document: Optional[str] = None,
                       metadata: Optional[Dict] = None) -> bool:
        """更新文档"""
        main_success = self.main_db.update_document(doc_id, document, metadata)
        backup_success = self.backup_db.update_document(doc_id, document, metadata)
        return main_success and backup_success
    
    def delete_document(self, doc_id: str) -> bool:
        """删除文档"""
        main_success = self.main_db.delete_document(doc_id)
        backup_success = self.backup_db.delete_document(doc_id)
        return main_success and backup_success
    
    def get_all_documents(self, limit: int = None) -> List[Dict]:
        """获取所有文档"""
        try:
            return self.main_db.get_all_documents(limit)
        except Exception as e:
            print(f"主数据库获取文档失败: {e}")
            try:
                return self.backup_db.get_all_documents(limit)
            except Exception as e2:
                print(f"备份数据库获取文档失败: {e2}")
                return []
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息
        
        Returns:
            统计信息字典
        """
        try:
            main_stats = self.main_db.get_collection_stats()
            backup_stats = self.backup_db.get_collection_stats()
            
            return {
                'main_database': {
                    'total_documents': main_stats.get('document_count', 0),
                    'collection_name': main_stats.get('collection_name', ''),
                    'embedding_model': 'BAAI/bge-m3'
                },
                'backup_database': {
                    'total_documents': backup_stats.get('document_count', 0),
                    'collection_name': backup_stats.get('collection_name', ''),
                    'embedding_model': 'BAAI/bge-large-zh'
                },
                'db_path': self.db_path
            }
        except:
            return {
                'main_database': {
                    'total_documents': 0,
                    'collection_name': 'main',
                    'embedding_model': 'BAAI/bge-m3'
                },
                'backup_database': {
                    'total_documents': 0,
                    'collection_name': 'backup',
                    'embedding_model': 'BAAI/bge-large-zh'
                },
                'db_path': self.db_path
            }
    
    def clear_all(self) -> bool:
        """清空所有文档"""
        try:
            main_success = self.main_db.clear_collection()
            backup_success = self.backup_db.clear_collection()
            return main_success and backup_success
        except:
            return False
