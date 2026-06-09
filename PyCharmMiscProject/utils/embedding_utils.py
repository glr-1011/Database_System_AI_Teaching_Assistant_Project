from typing import List, Optional
import numpy as np


def normalize_embedding(embedding: List[float]) -> List[float]:
    """归一化嵌入向量
    
    Args:
        embedding: 嵌入向量
    
    Returns:
        归一化后的嵌入向量
    """
    if not embedding:
        return []
    
    norm = np.linalg.norm(embedding)
    if norm == 0:
        return embedding
    
    return (np.array(embedding) / norm).tolist()


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """计算余弦相似度
    
    Args:
        vec1: 第一个向量
        vec2: 第二个向量
    
    Returns:
        余弦相似度
    """
    if not vec1 or not vec2:
        return 0.0
    
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return float(dot_product / (norm1 * norm2))


def batch_embeddings(texts: List[str], embedding_func) -> List[List[float]]:
    """批量生成嵌入
    
    Args:
        texts: 文本列表
        embedding_func: 嵌入函数
    
    Returns:
        嵌入向量列表
    """
    embeddings = []
    for text in texts:
        embedding = embedding_func(text)
        embeddings.append(embedding)
    return embeddings


def average_embeddings(embeddings: List[List[float]]) -> List[float]:
    """计算嵌入向量的平均值
    
    Args:
        embeddings: 嵌入向量列表
    
    Returns:
        平均嵌入向量
    """
    if not embeddings:
        return []
    
    return np.mean(embeddings, axis=0).tolist()
