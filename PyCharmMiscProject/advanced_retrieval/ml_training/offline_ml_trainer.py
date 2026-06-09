from typing import List, Dict, Optional, Any, Tuple
import numpy as np
import pickle
import json
from pathlib import Path
from datetime import datetime
import re

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("提示: 安装 scikit-learn 可启用机器学习功能: pip install scikit-learn")


class OfflineMLTrainer:
    """离线机器学习训练器
    
    功能：
    1. 训练不需要联网的机器学习模型
    2. 支持多种算法（随机森林、梯度提升、逻辑回归、SVM）
    3. 自动特征提取和模型选择
    4. 模型评估和持久化
    """
    
    def __init__(self, model_type: str = "random_forest", model_dir: str = "./models"):
        """初始化训练器
        
        Args:
            model_type: 模型类型 (random_forest, gradient_boosting, logistic_regression, svm)
            model_dir: 模型保存目录
        """
        self.model_type = model_type
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.vectorizer = None
        self.scaler = None
        self.feature_names = []
        
        self.training_stats = {
            'model_type': model_type,
            'trained_at': None,
            'training_samples': 0,
            'feature_count': 0,
            'accuracy': 0.0,
            'cross_val_scores': [],
            'feature_importance': {}
        }
        
        self._initialize_model()
    
    def _initialize_model(self):
        """初始化模型"""
        if not SKLEARN_AVAILABLE:
            raise RuntimeError("scikit-learn不可用，请安装: pip install scikit-learn")
        
        if self.model_type == "random_forest":
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == "gradient_boosting":
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
        elif self.model_type == "logistic_regression":
            self.model = LogisticRegression(
                max_iter=1000,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == "svm":
            self.model = SVC(
                kernel='rbf',
                probability=True,
                random_state=42
            )
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")
        
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            ngram_range=(1, 2),
            stop_words=None
        )
        
        self.scaler = StandardScaler()
    
    def prepare_training_data(self, 
                             texts: List[str],
                             labels: List[int],
                             metadata: Optional[List[Dict[str, Any]]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """准备训练数据
        
        Args:
            texts: 文本列表
            labels: 标签列表
            metadata: 元数据列表
            
        Returns:
            特征矩阵和标签数组
        """
        if not texts or not labels:
            raise ValueError("训练数据和标签不能为空")
        
        if len(texts) != len(labels):
            raise ValueError("文本和标签数量不匹配")
        
        text_features = self.vectorizer.fit_transform(texts).toarray()
        
        additional_features = []
        if metadata:
            for meta in metadata:
                features = self._extract_metadata_features(meta)
                additional_features.append(features)
            
            if additional_features:
                additional_features = np.array(additional_features)
                additional_features = self.scaler.fit_transform(additional_features)
                
                features = np.hstack([text_features, additional_features])
            else:
                features = text_features
        else:
            features = text_features
        
        labels_array = np.array(labels)
        
        self.feature_names = list(self.vectorizer.get_feature_names_out())
        if additional_features:
            self.feature_names.extend([f'meta_{i}' for i in range(additional_features.shape[1])])
        
        return features, labels_array
    
    def _extract_metadata_features(self, metadata: Dict[str, Any]) -> List[float]:
        """从元数据中提取特征"""
        features = []
        
        features.append(float(metadata.get('score', 0.0)))
        features.append(float(metadata.get('relevance_score', 0.0)))
        features.append(float(metadata.get('length', 0)))
        features.append(float(len(metadata.get('chapter', ''))))
        
        content = metadata.get('content', '')
        features.append(float(len(content.split())))
        features.append(float(len(re.findall(r'[。！？]', content))))
        features.append(float(len(re.findall(r'[，、；]', content))))
        
        features.append(float(1 if metadata.get('is_definition', False) else 0))
        features.append(float(1 if metadata.get('is_example', False) else 0))
        features.append(float(1 if metadata.get('is_explanation', False) else 0))
        
        return features
    
    def train(self,
             texts: List[str],
             labels: List[int],
             metadata: Optional[List[Dict[str, Any]]] = None,
             test_size: float = 0.2,
             use_cross_validation: bool = True,
             cv_folds: int = 5) -> Dict[str, Any]:
        """训练模型
        
        Args:
            texts: 训练文本列表
            labels: 训练标签列表
            metadata: 元数据列表
            test_size: 测试集比例
            use_cross_validation: 是否使用交叉验证
            cv_folds: 交叉验证折数
            
        Returns:
            训练结果
        """
        print(f"开始训练 {self.model_type} 模型...")
        
        features, labels_array = self.prepare_training_data(texts, labels, metadata)
        
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels_array, 
            test_size=test_size, 
            random_state=42,
            stratify=labels_array
        )
        
        print(f"训练集大小: {X_train.shape[0]}, 测试集大小: {X_test.shape[0]}")
        print(f"特征数量: {X_train.shape[1]}")
        
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"测试集准确率: {accuracy:.4f}")
        
        cv_scores = []
        if use_cross_validation:
            cv_scores = cross_val_score(self.model, X_train, y_train, cv=cv_folds)
            print(f"交叉验证准确率: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
        
        self.training_stats.update({
            'trained_at': datetime.now().isoformat(),
            'training_samples': len(texts),
            'feature_count': X_train.shape[1],
            'accuracy': accuracy,
            'cross_val_scores': cv_scores.tolist() if use_cross_validation else [],
            'test_size': test_size,
            'cv_folds': cv_folds if use_cross_validation else 0
        })
        
        if hasattr(self.model, 'feature_importances_'):
            importance_dict = dict(zip(self.feature_names, self.model.feature_importances_))
            sorted_importance = sorted(importance_dict.items(), key=lambda x: -x[1])[:20]
            self.training_stats['feature_importance'] = dict(sorted_importance)
            
            print("\n前20个重要特征:")
            for feature, importance in sorted_importance:
                print(f"  {feature}: {importance:.4f}")
        
        print("\n分类报告:")
        print(classification_report(y_test, y_pred))
        
        return {
            'accuracy': accuracy,
            'cross_val_scores': cv_scores,
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'training_stats': self.training_stats
        }
    
    def predict(self, 
               texts: List[str],
               metadata: Optional[List[Dict[str, Any]]] = None,
               return_proba: bool = False) -> List[Dict[str, Any]]:
        """预测
        
        Args:
            texts: 要预测的文本列表
            metadata: 元数据列表
            return_proba: 是否返回概率
            
        Returns:
            预测结果列表
        """
        if self.model is None:
            raise RuntimeError("模型未训练，请先调用train()方法")
        
        text_features = self.vectorizer.transform(texts).toarray()
        
        if metadata:
            additional_features = []
            for meta in metadata:
                features = self._extract_metadata_features(meta)
                additional_features.append(features)
            
            if additional_features:
                additional_features = np.array(additional_features)
                additional_features = self.scaler.transform(additional_features)
                features = np.hstack([text_features, additional_features])
            else:
                features = text_features
        else:
            features = text_features
        
        predictions = self.model.predict(features)
        
        results = []
        for i, pred in enumerate(predictions):
            result = {
                'text': texts[i],
                'prediction': int(pred),
                'confidence': None
            }
            
            if return_proba and hasattr(self.model, 'predict_proba'):
                proba = self.model.predict_proba(features[i:i+1])[0]
                result['probabilities'] = proba.tolist()
                result['confidence'] = float(max(proba))
            
            results.append(result)
        
        return results
    
    def hyperparameter_tuning(self,
                            texts: List[str],
                            labels: List[int],
                            metadata: Optional[List[Dict[str, Any]]] = None,
                            cv_folds: int = 3) -> Dict[str, Any]:
        """超参数调优
        
        Args:
            texts: 训练文本列表
            labels: 训练标签列表
            metadata: 元数据列表
            cv_folds: 交叉验证折数
            
        Returns:
            调优结果
        """
        print(f"开始 {self.model_type} 超参数调优...")
        
        features, labels_array = self.prepare_training_data(texts, labels, metadata)
        
        param_grids = {
            'random_forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10]
            },
            'gradient_boosting': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.2]
            },
            'logistic_regression': {
                'C': [0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            },
            'svm': {
                'C': [0.1, 1, 10],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto']
            }
        }
        
        param_grid = param_grids.get(self.model_type, {})
        
        if not param_grid:
            print(f"模型 {self.model_type} 不支持超参数调优")
            return {}
        
        grid_search = GridSearchCV(
            self.model,
            param_grid,
            cv=cv_folds,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(features, labels_array)
        
        print(f"最佳参数: {grid_search.best_params_}")
        print(f"最佳准确率: {grid_search.best_score_:.4f}")
        
        self.model = grid_search.best_estimator_
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'best_estimator': grid_search.best_estimator_,
            'cv_results': grid_search.cv_results_
        }
    
    def save_model(self, model_name: Optional[str] = None) -> str:
        """保存模型
        
        Args:
            model_name: 模型名称，如果为None则使用默认名称
            
        Returns:
            模型保存路径
        """
        if self.model is None:
            raise RuntimeError("模型未训练，无法保存")
        
        if model_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = f"{self.model_type}_{timestamp}"
        
        model_dir = self.model_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        
        model_path = model_dir / "model.pkl"
        vectorizer_path = model_dir / "vectorizer.pkl"
        scaler_path = model_dir / "scaler.pkl"
        stats_path = model_dir / "training_stats.json"
        
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(self.training_stats, f, ensure_ascii=False, indent=2)
        
        print(f"✅ 模型已保存到: {model_dir}")
        
        return str(model_dir)
    
    def load_model(self, model_path: str) -> bool:
        """加载模型
        
        Args:
            model_path: 模型路径
            
        Returns:
            是否成功加载
        """
        try:
            model_dir = Path(model_path)
            
            with open(model_dir / "model.pkl", 'rb') as f:
                self.model = pickle.load(f)
            
            with open(model_dir / "vectorizer.pkl", 'rb') as f:
                self.vectorizer = pickle.load(f)
            
            with open(model_dir / "scaler.pkl", 'rb') as f:
                self.scaler = pickle.load(f)
            
            with open(model_dir / "training_stats.json", 'r', encoding='utf-8') as f:
                self.training_stats = json.load(f)
            
            print(f"✅ 模型已从 {model_path} 加载")
            return True
        except Exception as e:
            print(f"⚠️  加载模型失败: {e}")
            return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        info = {
            'model_type': self.model_type,
            'is_trained': self.model is not None,
            'feature_count': len(self.feature_names),
            'training_stats': self.training_stats
        }
        
        if self.model is not None:
            if hasattr(self.model, 'n_estimators'):
                info['n_estimators'] = self.model.n_estimators
            if hasattr(self.model, 'max_depth'):
                info['max_depth'] = self.model.max_depth
            if hasattr(self.model, 'classes_'):
                info['classes'] = self.model.classes_.tolist()
        
        return info
    
    def evaluate_model(self,
                     texts: List[str],
                     labels: List[int],
                     metadata: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """评估模型
        
        Args:
            texts: 测试文本列表
            labels: 测试标签列表
            metadata: 元数据列表
            
        Returns:
            评估结果
        """
        if self.model is None:
            raise RuntimeError("模型未训练")
        
        features, labels_array = self.prepare_training_data(texts, labels, metadata)
        
        predictions = self.predict(texts, metadata)
        
        y_pred = [p['prediction'] for p in predictions]
        y_true = labels_array
        
        accuracy = accuracy_score(y_true, y_pred)
        
        return {
            'accuracy': accuracy,
            'predictions': predictions,
            'classification_report': classification_report(y_true, y_pred, output_dict=True),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
        }


class RelevanceClassifier(OfflineMLTrainer):
    """相关性分类器 - 专门用于判断检索结果的相关性"""
    
    def __init__(self, model_dir: str = "./models/relevance"):
        """初始化相关性分类器"""
        super().__init__(model_type="random_forest", model_dir=model_dir)
    
    def prepare_relevance_data(self,
                               queries: List[str],
                               documents: List[str],
                               relevance_labels: List[int],
                               metadata: Optional[List[Dict[str, Any]]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """准备相关性分类数据
        
        Args:
            queries: 查询列表
            documents: 文档列表
            relevance_labels: 相关性标签列表 (0: 不相关, 1: 相关, 2: 非常相关)
            metadata: 元数据列表
            
        Returns:
            特征矩阵和标签数组
        """
        combined_texts = []
        for query, doc in zip(queries, documents):
            combined_text = f"{query} [SEP] {doc}"
            combined_texts.append(combined_text)
        
        return self.prepare_training_data(combined_texts, relevance_labels, metadata)
    
    def train_relevance(self,
                       queries: List[str],
                       documents: List[str],
                       relevance_labels: List[int],
                       metadata: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """训练相关性分类器
        
        Args:
            queries: 查询列表
            documents: 文档列表
            relevance_labels: 相关性标签列表
            metadata: 元数据列表
            
        Returns:
            训练结果
        """
        print("开始训练相关性分类器...")
        
        combined_texts = []
        for query, doc in zip(queries, documents):
            combined_text = f"{query} [SEP] {doc}"
            combined_texts.append(combined_text)
        
        return self.train(combined_texts, relevance_labels, metadata)
    
    def predict_relevance(self,
                         query: str,
                         documents: List[str],
                         metadata: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        """预测文档与查询的相关性
        
        Args:
            query: 查询文本
            documents: 文档列表
            metadata: 元数据列表
            
        Returns:
            相关性预测结果列表
        """
        combined_texts = [f"{query} [SEP] {doc}" for doc in documents]
        
        predictions = self.predict(combined_texts, metadata, return_proba=True)
        
        for i, pred in enumerate(predictions):
            pred['document'] = documents[i]
            pred['query'] = query
        
        return predictions


class QualityEstimator(OfflineMLTrainer):
    """质量评估器 - 专门用于评估内容质量"""
    
    def __init__(self, model_dir: str = "./models/quality"):
        """初始化质量评估器"""
        super().__init__(model_type="gradient_boosting", model_dir=model_dir)
    
    def prepare_quality_data(self,
                            contents: List[str],
                            quality_labels: List[int],
                            metadata: Optional[List[Dict[str, Any]]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """准备质量评估数据
        
        Args:
            contents: 内容列表
            quality_labels: 质量标签列表 (0: 低质量, 1: 中等质量, 2: 高质量)
            metadata: 元数据列表
            
        Returns:
            特征矩阵和标签数组
        """
        return self.prepare_training_data(contents, quality_labels, metadata)
    
    def train_quality(self,
                      contents: List[str],
                      quality_labels: List[int],
                      metadata: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """训练质量评估器
        
        Args:
            contents: 内容列表
            quality_labels: 质量标签列表
            metadata: 元数据列表
            
        Returns:
            训练结果
        """
        print("开始训练质量评估器...")
        return self.train(contents, quality_labels, metadata)
    
    def estimate_quality(self,
                         contents: List[str],
                         metadata: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        """评估内容质量
        
        Args:
            contents: 内容列表
            metadata: 元数据列表
            
        Returns:
            质量评估结果列表
        """
        predictions = self.predict(contents, metadata, return_proba=True)
        
        for i, pred in enumerate(predictions):
            pred['content'] = contents[i]
            pred['quality_level'] = self._get_quality_level(pred['prediction'])
        
        return predictions
    
    def _get_quality_level(self, prediction: int) -> str:
        """获取质量等级描述"""
        quality_levels = {
            0: "低质量",
            1: "中等质量",
            2: "高质量"
        }
        return quality_levels.get(prediction, "未知")