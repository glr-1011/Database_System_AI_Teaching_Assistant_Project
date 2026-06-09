from typing import List, Dict, Optional, Any
import os
import pickle
import numpy as np
import logging
from datetime import datetime

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logging.warning("XGBoost未安装，将使用LightGBM")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    logging.warning("LightGBM未安装，将使用XGBoost")

from core.utils.nlp_utils import nlp_utils

logger = logging.getLogger(__name__)


class LearningToRankManager:
    """学习排序模型管理器
    
    使用XGBoost或LightGBM实现学习排序，自动学习最优权重，适应不同查询类型
    """
    
    def __init__(self, model_path: str = "./models", model_type: str = "lightgbm"):
        """
        初始化学习排序模型管理器
        
        Args:
            model_path: 模型存储路径
            model_type: 模型类型 ("xgboost" 或 "lightgbm")
        """
        self.model_path = model_path
        self.model_type = model_type.lower()
        
        # 确保模型路径存在
        os.makedirs(model_path, exist_ok=True)
        
        # 模型文件路径
        self.model_file = os.path.join(model_path, f"ltr_model_{self.model_type}.pkl")
        
        # 模型实例
        self.model = None
        
        # 特征名称
        self.feature_names = [
            "similarity",           # 语义相似度
            "metadata_relevance",   # 元数据相关性
            "keyword_match_score",  # 关键词匹配分数
            "content_relevance",    # 内容相关性
            "document_quality",     # 文档质量
            "query_length",         # 查询长度
            "doc_length",           # 文档长度
            "keyword_count",        # 关键词数量
            "query_type_concept",   # 查询类型：概念
            "query_type_comparison",# 查询类型：对比
            "query_type_explanation",# 查询类型：解释
            "query_type_application",# 查询类型：应用
            "query_type_example",   # 查询类型：示例
            "collection_concepts",  # 集合类型：概念
            "collection_sql"        # 集合类型：SQL
        ]
        
        # 加载已训练的模型
        self._load_model()
        
    def _load_model(self):
        """加载已训练的模型"""
        if os.path.exists(self.model_file):
            try:
                with open(self.model_file, 'rb') as f:
                    self.model = pickle.load(f)
                logger.info(f"成功加载{self.model_type}模型: {self.model_file}")
            except Exception as e:
                logger.warning(f"加载模型失败: {e}")
                self.model = None
        else:
            logger.info(f"未找到模型文件: {self.model_file}")
    
    def _save_model(self):
        """保存模型"""
        if self.model:
            try:
                with open(self.model_file, 'wb') as f:
                    pickle.dump(self.model, f)
                logger.info(f"模型已保存: {self.model_file}")
            except Exception as e:
                logger.warning(f"保存模型失败: {e}")
    
    def extract_features(self, query: str, doc: str, metadata: Dict, collection: str) -> List[float]:
        """
        提取查询和文档的特征
        
        Args:
            query: 查询文本
            doc: 文档内容
            metadata: 文档元数据
            collection: 集合名称
            
        Returns:
            特征向量
        """
        # 1. 语义相似度（由调用方提供）
        similarity = metadata.get('similarity', 0.0)
        
        # 2. 元数据相关性
        metadata_relevance = metadata.get('metadata_relevance', 0.0)
        
        # 3. 关键词匹配分数
        keyword_match_score = metadata.get('keyword_match_score', 0.0)
        
        # 4. 内容相关性
        content_relevance = metadata.get('content_relevance', 0.0)
        
        # 5. 文档质量
        document_quality = metadata.get('document_quality', 0.0)
        
        # 6. 查询长度
        query_length = len(query)
        
        # 7. 文档长度
        doc_length = len(doc)
        
        # 8. 关键词数量
        keywords = metadata.get('keywords', [])
        keyword_count = len(keywords) if isinstance(keywords, list) else 0
        
        # 9-13. 查询类型
        query_type = metadata.get('query_type', 'other')
        query_type_concept = 1 if query_type == 'concept' else 0
        query_type_comparison = 1 if query_type == 'comparison' else 0
        query_type_explanation = 1 if query_type == 'explanation' else 0
        query_type_application = 1 if query_type == 'application' else 0
        query_type_example = 1 if query_type == 'example' else 0
        
        # 14-15. 集合类型
        collection_concepts = 1 if collection == 'database_concepts' else 0
        collection_sql = 1 if collection == 'sql_statements' else 0
        
        features = [
            similarity,
            metadata_relevance,
            keyword_match_score,
            content_relevance,
            document_quality,
            query_length,
            doc_length,
            keyword_count,
            query_type_concept,
            query_type_comparison,
            query_type_explanation,
            query_type_application,
            query_type_example,
            collection_concepts,
            collection_sql
        ]
        
        return features
    
    def train(self, X: np.ndarray, y: np.ndarray, params: Optional[Dict] = None, group: Optional[List[int]] = None):
        """
        训练模型
        
        Args:
            X: 特征矩阵
            y: 标签
            params: 模型参数
            group: 排序任务的分组信息
            
        Returns:
            是否训练成功
        """
        try:
            if self.model_type == "xgboost" and XGBOOST_AVAILABLE:
                # 使用XGBoost
                if params is None:
                    params = {
                        'objective': 'reg:squarederror',  # 使用回归任务
                        'eval_metric': 'rmse',
                        'eta': 0.1,
                        'max_depth': 6,
                        'subsample': 0.8,
                        'colsample_bytree': 0.8,
                        'min_child_weight': 1,
                        'nthread': 4
                    }
                
                self.model = xgb.XGBRegressor(**params)
                self.model.fit(X, y)
                logger.info("XGBoost模型训练完成")
                
            elif self.model_type == "lightgbm" and LIGHTGBM_AVAILABLE:
                # 使用LightGBM回归任务
                if params is None:
                    params = {
                        'objective': 'regression',
                        'metric': 'mse',
                        'learning_rate': 0.1,
                        'max_depth': 6,
                        'num_leaves': 31,
                        'subsample': 0.8,
                        'colsample_bytree': 0.8,
                        'nthread': 4
                    }
                
                self.model = lgb.LGBMRegressor(**params)
                self.model.fit(X, y)
                logger.info("LightGBM模型训练完成")
            else:
                logger.error("未找到合适的模型库")
                return False
            
            # 保存模型
            self._save_model()
            return True
        except Exception as e:
            logger.error(f"模型训练失败: {e}")
            return False
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测排序分数
        
        Args:
            X: 特征矩阵
            
        Returns:
            预测分数
        """
        if self.model is None:
            logger.warning("模型未训练，使用默认分数")
            return np.zeros(len(X))
        
        try:
            return self.model.predict(X)
        except Exception as e:
            logger.error(f"预测失败: {e}")
            return np.zeros(len(X))
    
    def update_model(self, X: np.ndarray, y: np.ndarray, params: Optional[Dict] = None):
        """
        更新模型（增量学习）
        
        Args:
            X: 新的特征矩阵
            y: 新的标签
            params: 模型参数
            
        Returns:
            是否更新成功
        """
        try:
            if self.model is None:
                # 如果模型不存在，直接训练
                return self.train(X, y, params)
            else:
                # 增量学习
                if self.model_type == "xgboost" and XGBOOST_AVAILABLE:
                    self.model.fit(X, y, xgb_model=self.model_file)
                elif self.model_type == "lightgbm" and LIGHTGBM_AVAILABLE:
                    self.model.fit(X, y, init_model=self.model)
                
                # 保存模型
                self._save_model()
                logger.info("模型已更新")
                return True
        except Exception as e:
            logger.error(f"模型更新失败: {e}")
            return False
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        获取特征重要性
        
        Returns:
            特征重要性字典
        """
        if self.model is None:
            return {}
        
        try:
            if self.model_type == "xgboost" and XGBOOST_AVAILABLE:
                importance = self.model.feature_importances_
            elif self.model_type == "lightgbm" and LIGHTGBM_AVAILABLE:
                importance = self.model.feature_importances_
            else:
                return {}
            
            feature_importance = {}
            for i, feat in enumerate(self.feature_names):
                if i < len(importance):
                    feature_importance[feat] = float(importance[i])
            
            return feature_importance
        except Exception as e:
            logger.error(f"获取特征重要性失败: {e}")
            return {}
    
    def is_model_available(self) -> bool:
        """
        检查模型是否可用
        
        Returns:
            模型是否可用
        """
        return self.model is not None


def get_learning_to_rank_manager(model_path: str = "./models", model_type: str = "lightgbm") -> LearningToRankManager:
    """
    获取学习排序模型管理器实例
    
    Args:
        model_path: 模型存储路径
        model_type: 模型类型
        
    Returns:
        学习排序模型管理器实例
    """
    return LearningToRankManager(model_path, model_type)
