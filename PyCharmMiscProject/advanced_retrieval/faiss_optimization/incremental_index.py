from typing import List, Dict, Optional, Any
import os
import pickle
import numpy as np
import json
from datetime import datetime

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("提示: 安装 faiss-cpu 或 faiss-gpu 可启用FAISS加速: pip install faiss-cpu")


class IncrementalFAISSIndex:
    """增量FAISS索引管理器
    
    功能：
    1. 增量更新索引，避免每次都重建
    2. 支持索引压缩（IVF和PQ）
    3. 自动维护索引元数据
    4. 支持索引持久化和恢复
    """
    
    def __init__(self, 
                 index_path: str,
                 dimension: int,
                 index_type: str = "flat",
                 use_compression: bool = False,
                 nlist: int = 100,
                 nbits: int = 8):
        """初始化增量FAISS索引
        
        Args:
            index_path: 索引文件保存路径
            dimension: 向量维度
            index_type: 索引类型 (flat, ivf, ivfpq)
            use_compression: 是否使用压缩
            nlist: IVF聚类中心数量
            nbits: PQ压缩位数
        """
        self.index_path = index_path
        self.dimension = dimension
        self.index_type = index_type
        self.use_compression = use_compression
        self.nlist = nlist
        self.nbits = nbits
        
        self.index = None
        self.id_to_vector = {}
        self.vector_to_id = {}
        self.next_id = 0
        self.pending_additions = []
        self.pending_deletions = []
        
        self.metadata = {
            'created_at': None,
            'last_updated': None,
            'total_vectors': 0,
            'index_type': index_type,
            'dimension': dimension,
            'use_compression': use_compression
        }
        
        self._load_or_create_index()
    
    def _create_index(self, vectors: Optional[np.ndarray] = None):
        """创建FAISS索引"""
        if not FAISS_AVAILABLE:
            raise RuntimeError("FAISS不可用，请安装 faiss-cpu 或 faiss-gpu")
        
        if self.index_type == "flat":
            self.index = faiss.IndexFlatIP(self.dimension)
        elif self.index_type == "ivf":
            if vectors is not None and len(vectors) >= self.nlist:
                quantizer = faiss.IndexFlatIP(self.dimension)
                self.index = faiss.IndexIVFFlat(quantizer, self.dimension, self.nlist)
                self.index.train(vectors)
            else:
                print(f"警告: 向量数量({len(vectors) if vectors is not None else 0})不足，使用Flat索引")
                self.index = faiss.IndexFlatIP(self.dimension)
        elif self.index_type == "ivfpq":
            if vectors is not None and len(vectors) >= self.nlist:
                quantizer = faiss.IndexFlatIP(self.dimension)
                self.index = faiss.IndexIVFPQ(quantizer, self.dimension, self.nlist, self.nbits)
                self.index.train(vectors)
            else:
                print(f"警告: 向量数量({len(vectors) if vectors is not None else 0})不足，使用Flat索引")
                self.index = faiss.IndexFlatIP(self.dimension)
        else:
            raise ValueError(f"不支持的索引类型: {self.index_type}")
    
    def _load_or_create_index(self):
        """加载或创建索引"""
        index_file = os.path.join(self.index_path, "faiss.index")
        metadata_file = os.path.join(self.index_path, "metadata.json")
        id_map_file = os.path.join(self.index_path, "id_map.pkl")
        
        if os.path.exists(index_file) and os.path.exists(metadata_file):
            try:
                self.index = faiss.read_index(index_file)
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    self.metadata = json.load(f)
                with open(id_map_file, 'rb') as f:
                    id_map = pickle.load(f)
                    self.id_to_vector = id_map.get('id_to_vector', {})
                    self.vector_to_id = id_map.get('vector_to_id', {})
                    self.next_id = id_map.get('next_id', 0)
                
                print(f"✅ 成功加载FAISS索引，向量数量: {self.index.ntotal}")
            except Exception as e:
                print(f"⚠️  加载索引失败: {e}，创建新索引")
                self._create_index()
                self.metadata['created_at'] = datetime.now().isoformat()
        else:
            self._create_index()
            self.metadata['created_at'] = datetime.now().isoformat()
            os.makedirs(self.index_path, exist_ok=True)
    
    def add_vectors(self, vectors: np.ndarray, ids: Optional[List[str]] = None) -> bool:
        """增量添加向量
        
        Args:
            vectors: 要添加的向量数组 (n x d)
            ids: 可选的向量ID列表
            
        Returns:
            是否成功添加
        """
        try:
            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
            
            n_vectors = vectors.shape[0]
            
            if ids is None:
                ids = [str(self.next_id + i) for i in range(n_vectors)]
            
            new_ids = []
            for i, vector in enumerate(vectors):
                vector_id = ids[i]
                
                if vector_id in self.id_to_vector:
                    continue
                
                new_ids.append(vector_id)
                self.id_to_vector[vector_id] = vector.tolist()
                self.vector_to_id[tuple(vector.tolist())] = vector_id
                self.next_id += 1
            
            if not new_ids:
                return True
            
            new_vectors = np.array([self.id_to_vector[vid] for vid in new_ids], dtype=np.float32)
            
            if self.index_type in ["ivf", "ivfpq"] and not self.index.is_trained:
                self.index.train(new_vectors)
            
            self.index.add(new_vectors)
            
            self.metadata['total_vectors'] = self.index.ntotal
            self.metadata['last_updated'] = datetime.now().isoformat()
            
            return True
        except Exception as e:
            print(f"添加向量失败: {e}")
            return False
    
    def remove_vectors(self, ids: List[str]) -> bool:
        """移除向量（标记为删除，实际删除在重建时进行）
        
        Args:
            ids: 要移除的向量ID列表
            
        Returns:
            是否成功标记删除
        """
        try:
            for vector_id in ids:
                if vector_id in self.id_to_vector:
                    vector = self.id_to_vector[vector_id]
                    del self.id_to_vector[vector_id]
                    if tuple(vector) in self.vector_to_id:
                        del self.vector_to_id[tuple(vector)]
                    self.pending_deletions.append(vector_id)
            
            return True
        except Exception as e:
            print(f"移除向量失败: {e}")
            return False
    
    def search(self, query_vector: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        """搜索最相似的向量
        
        Args:
            query_vector: 查询向量
            k: 返回结果数量
            
        Returns:
            搜索结果列表，包含ID、距离和相似度
        """
        try:
            if query_vector.ndim == 1:
                query_vector = query_vector.reshape(1, -1)
            
            distances, indices = self.index.search(query_vector, k)
            
            results = []
            for i in range(len(indices[0])):
                idx = indices[0][i]
                if idx < 0:
                    continue
                
                distance = float(distances[0][i])
                similarity = float(np.exp(-distance))
                
                results.append({
                    'id': str(idx),
                    'distance': distance,
                    'similarity': similarity
                })
            
            return results
        except Exception as e:
            print(f"搜索失败: {e}")
            return []
    
    def rebuild_index(self):
        """重建索引（处理待删除的向量）"""
        if not self.pending_deletions:
            return
        
        print(f"重建索引，移除 {len(self.pending_deletions)} 个向量...")
        
        all_vectors = []
        all_ids = []
        
        for vector_id, vector in self.id_to_vector.items():
            if vector_id not in self.pending_deletions:
                all_vectors.append(vector)
                all_ids.append(vector_id)
        
        if all_vectors:
            vectors_array = np.array(all_vectors, dtype=np.float32)
            self._create_index(vectors_array)
            self.index.add(vectors_array)
            
            self.id_to_vector = {vid: self.id_to_vector[vid] for vid in all_ids}
            self.vector_to_id = {}
            for vid, vector in self.id_to_vector.items():
                self.vector_to_id[tuple(vector)] = vid
            
            self.next_id = max([int(vid) for vid in all_ids] + [0]) + 1
        
        self.pending_deletions = []
        self.metadata['total_vectors'] = self.index.ntotal
        self.metadata['last_updated'] = datetime.now().isoformat()
        
        print(f"✅ 索引重建完成，当前向量数量: {self.index.ntotal}")
    
    def save(self):
        """保存索引和元数据"""
        try:
            os.makedirs(self.index_path, exist_ok=True)
            
            index_file = os.path.join(self.index_path, "faiss.index")
            metadata_file = os.path.join(self.index_path, "metadata.json")
            id_map_file = os.path.join(self.index_path, "id_map.pkl")
            
            faiss.write_index(self.index, index_file)
            
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(self.metadata, f, ensure_ascii=False, indent=2)
            
            with open(id_map_file, 'wb') as f:
                pickle.dump({
                    'id_to_vector': self.id_to_vector,
                    'vector_to_id': self.vector_to_id,
                    'next_id': self.next_id
                }, f)
            
            print(f"✅ 索引已保存到: {self.index_path}")
        except Exception as e:
            print(f"保存索引失败: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取索引统计信息"""
        return {
            'total_vectors': self.index.ntotal if self.index else 0,
            'index_type': self.index_type,
            'dimension': self.dimension,
            'use_compression': self.use_compression,
            'pending_deletions': len(self.pending_deletions),
            'created_at': self.metadata.get('created_at'),
            'last_updated': self.metadata.get('last_updated')
        }
    
    def optimize_index(self):
        """优化索引（压缩和重建）"""
        if self.use_compression and self.index_type == "flat":
            print("优化索引：启用压缩...")
            all_vectors = np.array(list(self.id_to_vector.values()), dtype=np.float32)
            
            if len(all_vectors) >= self.nlist:
                self._create_index(all_vectors)
                self.index.add(all_vectors)
                self.metadata['use_compression'] = True
                self.metadata['index_type'] = self.index_type
                print(f"✅ 索引已优化为 {self.index_type}")
        
        if self.pending_deletions:
            self.rebuild_index()