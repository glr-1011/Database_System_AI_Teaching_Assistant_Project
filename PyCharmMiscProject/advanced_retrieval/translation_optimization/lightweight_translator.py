from typing import List, Dict, Optional, Any, Tuple
import re
import time
from functools import lru_cache
from pathlib import Path
import json

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("提示: 安装 transformers 可启用高级翻译功能: pip install transformers")

try:
    from googletrans import Translator
    GOOGLETRANS_AVAILABLE = True
except ImportError:
    GOOGLETRANS_AVAILABLE = False
    print("提示: 安装 googletrans 可启用在线翻译: pip install googletrans==4.0.0-rc1")


class LightweightTranslator:
    """轻量级离线翻译器
    
    功能：
    1. 使用轻量级的离线翻译模型
    2. 多策略翻译处理
    3. 翻译缓存机制
    4. 翻译质量评估
    """
    
    def __init__(self, 
                 model_name: str = "Helsinki-NLP/opus-mt-zh-en",
                 cache_size: int = 1000,
                 use_cache: bool = True,
                 lazy_load: bool = True):
        """初始化轻量级翻译器
        
        Args:
            model_name: 翻译模型名称
            cache_size: 缓存大小
            use_cache: 是否使用缓存
            lazy_load: 是否延迟加载模型（默认True，减少内存占用）
        """
        self.model_name = model_name
        self.cache_size = cache_size
        self.use_cache = use_cache
        self.lazy_load = lazy_load
        
        self.translator = None
        self.tokenizer = None
        self.model = None
        self._model_loaded = False
        
        self.translation_cache = {}
        self.translation_stats = {
            'total_translations': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'avg_translation_time': 0.0,
            'failed_translations': 0
        }
        
        if not self.lazy_load:
            self._load_model()
    
    def _load_model(self):
        """加载翻译模型"""
        if self._model_loaded:
            return
            
        if not TRANSFORMERS_AVAILABLE:
            print("⚠️  Transformers不可用，将使用备用翻译方法")
            return
        
        try:
            print(f"正在加载轻量级翻译模型: {self.model_name}")
            start_time = time.time()
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            
            load_time = time.time() - start_time
            print(f"✅ 模型加载完成，耗时: {load_time:.2f}秒")
            
            self.translator = pipeline(
                "translation",
                model=self.model,
                tokenizer=self.tokenizer,
                max_length=512,
                truncation=True
            )
            self._model_loaded = True
        except Exception as e:
            print(f"⚠️  模型加载失败: {e}，将使用备用翻译方法")
            self.translator = None
            self._model_loaded = False
    
    def translate(self, 
                 text: str,
                 source_lang: str = "zh",
                 target_lang: str = "en",
                 use_fallback: bool = True) -> Dict[str, Any]:
        """翻译文本
        
        Args:
            text: 要翻译的文本
            source_lang: 源语言 (zh, en)
            target_lang: 目标语言 (zh, en)
            use_fallback: 是否使用备用翻译方法
            
        Returns:
            翻译结果
        """
        if not text or not text.strip():
            return {
                'translated_text': text,
                'source_lang': source_lang,
                'target_lang': target_lang,
                'method': 'none',
                'quality_score': 1.0
            }
        
        cache_key = f"{source_lang}_{target_lang}_{text}"
        
        if self.use_cache and cache_key in self.translation_cache:
            self.translation_stats['cache_hits'] += 1
            cached_result = self.translation_cache[cache_key].copy()
            cached_result['from_cache'] = True
            return cached_result
        
        self.translation_stats['cache_misses'] += 1
        start_time = time.time()
        
        if self.lazy_load and not self._model_loaded:
            self._load_model()
        
        result = self._translate_with_model(text, source_lang, target_lang)
        
        if not result['translated_text'] and use_fallback:
            result = self._translate_with_fallback(text, source_lang, target_lang)
        
        translation_time = time.time() - start_time
        result['translation_time'] = translation_time
        
        self._update_stats(translation_time, result['translated_text'] is not None)
        
        if self.use_cache and result['translated_text']:
            self.translation_cache[cache_key] = result
            self._cleanup_cache()
        
        return result
    
    def _translate_with_model(self, 
                            text: str,
                            source_lang: str,
                            target_lang: str) -> Dict[str, Any]:
        """使用模型翻译"""
        if not self.translator:
            return {
                'translated_text': None,
                'source_lang': source_lang,
                'target_lang': target_lang,
                'method': 'model',
                'error': 'Model not available'
            }
        
        try:
            if source_lang == "zh" and target_lang == "en":
                translated = self.translator(text, max_length=512)
                translated_text = translated[0]['translation_text']
            elif source_lang == "en" and target_lang == "zh":
                translated = self.translator(text, max_length=512)
                translated_text = translated[0]['translation_text']
            else:
                return {
                    'translated_text': None,
                    'source_lang': source_lang,
                    'target_lang': target_lang,
                    'method': 'model',
                    'error': f'Unsupported language pair: {source_lang}->{target_lang}'
                }
            
            quality_score = self._evaluate_translation_quality(text, translated_text)
            
            return {
                'translated_text': translated_text,
                'source_lang': source_lang,
                'target_lang': target_lang,
                'method': 'model',
                'quality_score': quality_score
            }
        except Exception as e:
            return {
                'translated_text': None,
                'source_lang': source_lang,
                'target_lang': target_lang,
                'method': 'model',
                'error': str(e)
            }
    
    def _translate_with_fallback(self,
                                text: str,
                                source_lang: str,
                                target_lang: str) -> Dict[str, Any]:
        """使用备用方法翻译"""
        if GOOGLETRANS_AVAILABLE:
            return self._translate_with_googletrans(text, source_lang, target_lang)
        else:
            return self._translate_with_keywords(text, source_lang, target_lang)
    
    def _translate_with_googletrans(self,
                                    text: str,
                                    source_lang: str,
                                    target_lang: str) -> Dict[str, Any]:
        """使用Google翻译"""
        try:
            translator = Translator()
            
            lang_map = {'zh': 'zh-CN', 'en': 'en'}
            src_lang = lang_map.get(source_lang, source_lang)
            tgt_lang = lang_map.get(target_lang, target_lang)
            
            result = translator.translate(text, src=src_lang, dest=tgt_lang)
            translated_text = result.text
            
            quality_score = self._evaluate_translation_quality(text, translated_text)
            
            return {
                'translated_text': translated_text,
                'source_lang': source_lang,
                'target_lang': target_lang,
                'method': 'googletrans',
                'quality_score': quality_score
            }
        except Exception as e:
            return {
                'translated_text': None,
                'source_lang': source_lang,
                'target_lang': target_lang,
                'method': 'googletrans',
                'error': str(e)
            }
    
    def _translate_with_keywords(self,
                                text: str,
                                source_lang: str,
                                target_lang: str) -> Dict[str, Any]:
        """使用关键词映射翻译"""
        from .term_mapping import TERM_MAPPING
        
        translated_text = text
        
        if source_lang == "en" and target_lang == "zh":
            for en_term, zh_term in TERM_MAPPING.items():
                pattern = r'\b' + re.escape(en_term) + r'\b'
                translated_text = re.sub(pattern, zh_term, translated_text, flags=re.IGNORECASE)
        elif source_lang == "zh" and target_lang == "en":
            for en_term, zh_term in TERM_MAPPING.items():
                pattern = r'\b' + re.escape(zh_term) + r'\b'
                translated_text = re.sub(pattern, en_term, translated_text)
        
        quality_score = self._evaluate_translation_quality(text, translated_text)
        
        return {
            'translated_text': translated_text,
            'source_lang': source_lang,
            'target_lang': target_lang,
            'method': 'keywords',
            'quality_score': quality_score
        }
    
    def translate_batch(self,
                       texts: List[str],
                       source_lang: str = "zh",
                       target_lang: str = "en") -> List[Dict[str, Any]]:
        """批量翻译
        
        Args:
            texts: 要翻译的文本列表
            source_lang: 源语言
            target_lang: 目标语言
            
        Returns:
            翻译结果列表
        """
        results = []
        for text in texts:
            result = self.translate(text, source_lang, target_lang)
            results.append(result)
        return results
    
    def _evaluate_translation_quality(self,
                                     original_text: str,
                                     translated_text: str) -> float:
        """评估翻译质量"""
        if not original_text or not translated_text:
            return 0.0
        
        original_len = len(original_text)
        translated_len = len(translated_text)
        
        length_ratio = min(original_len, translated_len) / max(original_len, translated_len)
        
        original_words = set(original_text.split())
        translated_words = set(translated_text.split())
        
        if not original_words or not translated_words:
            return 0.5
        
        word_overlap = len(original_words & translated_words)
        word_similarity = word_overlap / len(original_words | translated_words)
        
        quality_score = 0.6 * length_ratio + 0.4 * word_similarity
        
        return min(1.0, max(0.0, quality_score))
    
    def _update_stats(self, translation_time: float, success: bool):
        """更新统计信息"""
        self.translation_stats['total_translations'] += 1
        
        if success:
            current_avg = self.translation_stats['avg_translation_time']
            n = self.translation_stats['total_translations'] - self.translation_stats['failed_translations']
            self.translation_stats['avg_translation_time'] = (
                (current_avg * (n - 1) + translation_time) / n
            )
        else:
            self.translation_stats['failed_translations'] += 1
    
    def _cleanup_cache(self):
        """清理缓存"""
        if len(self.translation_cache) > self.cache_size:
            items = list(self.translation_cache.items())
            self.translation_cache = dict(items[-self.cache_size:])
    
    def get_stats(self) -> Dict[str, Any]:
        """获取翻译统计信息"""
        stats = self.translation_stats.copy()
        
        if stats['total_translations'] > 0:
            stats['cache_hit_rate'] = stats['cache_hits'] / stats['total_translations']
            stats['success_rate'] = (
                (stats['total_translations'] - stats['failed_translations']) / 
                stats['total_translations']
            )
        else:
            stats['cache_hit_rate'] = 0.0
            stats['success_rate'] = 0.0
        
        stats['cache_size'] = len(self.translation_cache)
        stats['model_loaded'] = self.translator is not None
        
        return stats
    
    def clear_cache(self):
        """清空缓存"""
        self.translation_cache.clear()
        print("✅ 翻译缓存已清空")
    
    def save_cache(self, filepath: str):
        """保存缓存到文件"""
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(self.translation_cache, f, ensure_ascii=False, indent=2)
            print(f"✅ 翻译缓存已保存到: {filepath}")
        except Exception as e:
            print(f"⚠️  保存缓存失败: {e}")
    
    def load_cache(self, filepath: str):
        """从文件加载缓存"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                self.translation_cache = json.load(f)
            print(f"✅ 翻译缓存已从 {filepath} 加载，共 {len(self.translation_cache)} 条记录")
        except Exception as e:
            print(f"⚠️  加载缓存失败: {e}")
    
    def detect_language(self, text: str) -> str:
        """检测文本语言"""
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        english_chars = len(re.findall(r'[a-zA-Z]', text))
        
        if chinese_chars > english_chars:
            return "zh"
        elif english_chars > chinese_chars:
            return "en"
        else:
            return "unknown"
    
    def auto_translate(self, text: str, target_lang: str = "zh") -> Dict[str, Any]:
        """自动检测语言并翻译
        
        Args:
            text: 要翻译的文本
            target_lang: 目标语言
            
        Returns:
            翻译结果
        """
        detected_lang = self.detect_language(text)
        
        if detected_lang == target_lang:
            return {
                'translated_text': text,
                'source_lang': detected_lang,
                'target_lang': target_lang,
                'method': 'none',
                'quality_score': 1.0,
                'auto_detected': True
            }
        
        return self.translate(text, detected_lang, target_lang)
    
    def translate_with_context(self,
                              text: str,
                              context: str,
                              source_lang: str = "zh",
                              target_lang: str = "en") -> Dict[str, Any]:
        """基于上下文的翻译
        
        Args:
            text: 要翻译的文本
            context: 上下文信息
            source_lang: 源语言
            target_lang: 目标语言
            
        Returns:
            翻译结果
        """
        combined_text = f"{context}\n\n{text}"
        
        result = self.translate(combined_text, source_lang, target_lang)
        
        if result['translated_text']:
            translated_parts = result['translated_text'].split('\n\n')
            if len(translated_parts) > 1:
                result['translated_text'] = translated_parts[-1]
                result['context_used'] = True
            else:
                result['context_used'] = False
        
        return result
    
    def benchmark_translation(self,
                            test_texts: List[Tuple[str, str]],
                            source_lang: str = "zh",
                            target_lang: str = "en") -> Dict[str, Any]:
        """基准测试翻译性能
        
        Args:
            test_texts: 测试文本列表，格式为 [(原文, 期望译文), ...]
            source_lang: 源语言
            target_lang: 目标语言
            
        Returns:
            基准测试结果
        """
        results = {
            'total_tests': len(test_texts),
            'successful_translations': 0,
            'failed_translations': 0,
            'avg_quality_score': 0.0,
            'avg_translation_time': 0.0,
            'detailed_results': []
        }
        
        total_quality = 0.0
        total_time = 0.0
        
        for i, (original_text, expected_translation) in enumerate(test_texts):
            start_time = time.time()
            result = self.translate(original_text, source_lang, target_lang)
            translation_time = time.time() - start_time
            
            if result['translated_text']:
                results['successful_translations'] += 1
                total_quality += result['quality_score']
            else:
                results['failed_translations'] += 1
            
            total_time += translation_time
            
            results['detailed_results'].append({
                'test_id': i + 1,
                'original_text': original_text,
                'expected_translation': expected_translation,
                'actual_translation': result['translated_text'],
                'quality_score': result['quality_score'],
                'translation_time': translation_time,
                'method': result['method']
            })
        
        if results['successful_translations'] > 0:
            results['avg_quality_score'] = total_quality / results['successful_translations']
            results['avg_translation_time'] = total_time / results['total_tests']
        
        return results