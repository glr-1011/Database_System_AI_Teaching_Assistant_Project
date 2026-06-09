#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
优化向量检索和翻译功能的方案
"""

import os
import sys

# 添加项目路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'PyCharmMiscProject'))

from PyCharmMiscProject.core.offline_qa import OfflineQA
from typing import List, Dict, Optional, Any
import re

class OptimizedOfflineQA(OfflineQA):
    """优化后的离线问答系统"""
    
    def __init__(self, 
                 db_path: str = None,
                 collection_name: str = "database_course",
                 embedding_model: str = "BAAI/bge-large-zh"):
        super().__init__(db_path, collection_name, embedding_model)
        
        # 扩展英文到中文的映射表
        self.english_to_chinese.update({
            # SQL语句和操作
            'subquery': '子查询',
            'join': '连接',
            'inner join': '内连接',
            'left join': '左连接',
            'right join': '右连接',
            'full join': '全连接',
            'cross join': '交叉连接',
            'union': '联合',
            'intersect': '交集',
            'except': '差集',
            'group by': '分组',
            'order by': '排序',
            'having': '分组过滤',
            'limit': '限制',
            'offset': '偏移',
            'distinct': '去重',
            
            # 数据库概念
            'entity': '实体',
            'attribute': '属性',
            'relationship': '关系',
            'tuple': '元组',
            'record': '记录',
            'schema': '模式',
            'instance': '实例',
            'constraint': '约束',
            'integrity': '完整性',
            'normalization': '规范化',
            'normal form': '范式',
            'dependency': '依赖',
            'functional dependency': '函数依赖',
            
            # 性能优化
            'index': '索引',
            'b-tree': 'B树',
            'hash': '哈希',
            'optimization': '优化',
            'performance': '性能',
            'query': '查询',
            'execution plan': '执行计划',
            'cost estimation': '成本估算',
            
            # 事务和并发
            'transaction': '事务',
            'concurrency': '并发',
            'lock': '锁',
            'deadlock': '死锁',
            'isolation': '隔离性',
            'consistency': '一致性',
            'atomicity': '原子性',
            'durability': '持久性',
            
            # 数据库设计
            'design': '设计',
            'model': '模型',
            'er model': 'ER模型',
            'entity-relationship': '实体关系',
            'diagram': '图',
            
            # 存储和恢复
            'storage': '存储',
            'backup': '备份',
            'recovery': '恢复',
            'log': '日志',
            'checkpoint': '检查点',
            
            # 常见动词和短语
            'create': '创建',
            'select': '选择',
            'insert': '插入',
            'update': '更新',
            'delete': '删除',
            'drop': '删除',
            'alter': '修改',
            'show': '显示',
            'describe': '描述',
            'explain': '解释',
            'example': '示例',
            'purpose': '目的',
            'definition': '定义',
            'feature': '特性',
            'function': '功能',
            'method': '方法',
            'approach': '方法',
            'technique': '技术',
            'algorithm': '算法',
            'procedure': '过程',
            'process': '过程',
            'system': '系统',
            'component': '组件',
            'element': '元素',
            'factor': '因素',
            'aspect': '方面',
            'characteristic': '特征',
            'property': '属性',
            'behavior': '行为',
            'operation': '操作',
            'action': '动作',
            'result': '结果',
            'output': '输出',
            'input': '输入',
            'parameter': '参数',
            'argument': '参数',
            'value': '值',
            'data': '数据',
            'information': '信息',
            'content': '内容',
            'structure': '结构',
            'format': '格式',
            'type': '类型',
            'category': '类别',
            'class': '类',
            'object': '对象',
            'instance': '实例',
            'variable': '变量',
            'constant': '常量',
            'expression': '表达式',
            'statement': '语句',
            'command': '命令',
            'instruction': '指令',
            'program': '程序',
            'code': '代码',
            'script': '脚本',
            'file': '文件',
            'document': '文档',
            'record': '记录',
            'entry': '条目',
            'item': '项目',
            'element': '元素',
            'component': '组件',
            'part': '部分',
            'section': '章节',
            'chapter': '章',
            'page': '页',
            'figure': '图',
            'table': '表',
            'list': '列表',
            'example': '示例',
            'note': '注释',
            'remark': '备注',
            'warning': '警告',
            'error': '错误',
            'exception': '异常',
            'failure': '失败',
            'success': '成功',
            'complete': '完成',
            'finish': '结束',
            'start': '开始',
            'begin': '开始',
            'end': '结束',
            'continue': '继续',
            'repeat': '重复',
            'return': '返回',
            'output': '输出',
            'print': '打印',
            'display': '显示',
            'show': '显示',
            'hide': '隐藏',
            'visible': '可见',
            'invisible': '不可见',
            'enabled': '启用',
            'disabled': '禁用',
            'active': '活动',
            'inactive': '非活动',
            'available': '可用',
            'unavailable': '不可用',
            'valid': '有效',
            'invalid': '无效',
            'correct': '正确',
            'incorrect': '不正确',
            'true': '真',
            'false': '假',
            'yes': '是',
            'no': '否',
            'and': '和',
            'or': '或',
            'not': '不',
            'if': '如果',
            'else': '否则',
            'then': '那么',
            'when': '当',
            'while': '当',
            'for': '对于',
            'each': '每个',
            'all': '所有',
            'some': '一些',
            'any': '任何',
            'none': '无',
            'only': '只有',
            'both': '两者',
            'either': '任一',
            'neither': '都不',
            'between': '之间',
            'among': '之中',
            'within': '之内',
            'without': '没有',
            'with': '带有',
            'from': '从',
            'to': '到',
            'by': '通过',
            'of': '的',
            'in': '在',
            'on': '在',
            'at': '在',
            'for': '为了',
            'with': '用',
            'about': '关于',
            'as': '作为',
            'like': '像',
            'than': '比',
            'more': '更多',
            'less': '更少',
            'most': '最多',
            'least': '最少',
            'better': '更好',
            'worse': '更差',
            'best': '最好',
            'worst': '最差',
            'high': '高',
            'low': '低',
            'fast': '快',
            'slow': '慢',
            'big': '大',
            'small': '小',
            'long': '长',
            'short': '短',
            'wide': '宽',
            'narrow': '窄',
            'thick': '厚',
            'thin': '薄',
            'heavy': '重',
            'light': '轻',
            'dark': '暗',
            'bright': '亮',
            'new': '新',
            'old': '旧',
            'young': '年轻',
            'important': '重要',
            'unimportant': '不重要',
            'necessary': '必要',
            'unnecessary': '不必要',
            'possible': '可能',
            'impossible': '不可能',
            'easy': '容易',
            'difficult': '困难',
            'simple': '简单',
            'complex': '复杂',
            'clear': '清楚',
            'unclear': '不清楚',
            'useful': '有用',
            'useless': '无用',
            'helpful': '有帮助',
            'harmful': '有害',
            'safe': '安全',
            'unsafe': '不安全',
            'dangerous': '危险',
            'secure': '安全',
            'insecure': '不安全',
            'public': '公共',
            'private': '私有',
            'open': '打开',
            'closed': '关闭',
            'free': '免费',
            'paid': '付费',
            'cheap': '便宜',
            'expensive': '昂贵',
            'good': '好',
            'bad': '坏',
            'excellent': '优秀',
            'poor': '差',
            'great': '伟大',
            'terrible': '糟糕',
            'wonderful': '精彩',
            'awful': '糟糕',
            'amazing': '惊人',
            'horrible': '可怕',
            'beautiful': '美丽',
            'ugly': '丑陋',
            'clean': '干净',
            'dirty': '脏',
            'hot': '热',
            'cold': '冷',
            'warm': '暖',
            'cool': '凉',
            'dry': '干',
            'wet': '湿',
            'hard': '硬',
            'soft': '软',
            'rough': '粗糙',
            'smooth': '光滑',
            'sharp': '尖锐',
            'dull': '钝',
            'loud': '大声',
            'quiet': '安静',
            'noisy': '吵闹',
            'silent': '沉默',
            'empty': '空',
            'full': '满',
            'busy': '忙',
            'free': '空闲',
            'ready': '准备',
            'not ready': '未准备',
            'done': '完成',
            'not done': '未完成',
            'finished': '完成',
            'not finished': '未完成',
            'completed': '完成',
            'not completed': '未完成',
            'started': '开始',
            'not started': '未开始',
            'running': '运行',
            'not running': '未运行',
            'stopped': '停止',
            'not stopped': '未停止',
            'paused': '暂停',
            'not paused': '未暂停',
            'active': '活动',
            'inactive': '非活动',
            'enabled': '启用',
            'disabled': '禁用',
            'connected': '连接',
            'disconnected': '断开',
            'online': '在线',
            'offline': '离线',
            'available': '可用',
            'unavailable': '不可用',
            'accessible': '可访问',
            'inaccessible': '不可访问',
            'readable': '可读',
            'writable': '可写',
            'executable': '可执行',
            'not executable': '不可执行',
            'modifiable': '可修改',
            'not modifiable': '不可修改',
            'deletable': '可删除',
            'not deletable': '不可删除',
            'creatable': '可创建',
            'not creatable': '不可创建',
            'updatable': '可更新',
            'not updatable': '不可更新',
            'insertable': '可插入',
            'not insertable': '不可插入',
            'selectable': '可选择',
            'not selectable': '不可选择',
            'searchable': '可搜索',
            'not searchable': '不可搜索',
            'findable': '可查找',
            'not findable': '不可查找',
            'sortable': '可排序',
            'not sortable': '不可排序',
            'filterable': '可过滤',
            'not filterable': '不可过滤',
            'groupable': '可分组',
            'not groupable': '不可分组',
            'aggregatable': '可聚合',
            'not aggregatable': '不可聚合',
            'joinable': '可连接',
            'not joinable': '不可连接',
            'mergeable': '可合并',
            'not mergeable': '不可合并',
            'splittable': '可拆分',
            'not splittable': '不可拆分',
            'comparable': '可比较',
            'not comparable': '不可比较',
            'convertible': '可转换',
            'not convertible': '不可转换',
            'transformable': '可转换',
            'not transformable': '不可转换',
            'translatable': '可翻译',
            'not translatable': '不可翻译',
            'printable': '可打印',
            'not printable': '不可打印',
            'exportable': '可导出',
            'not exportable': '不可导出',
            'importable': '可导入',
            'not importable': '不可导入',
            'downloadable': '可下载',
            'not downloadable': '不可下载',
            'uploadable': '可上传',
            'not uploadable': '不可上传',
            'copyable': '可复制',
            'not copyable': '不可复制',
            'movable': '可移动',
            'not movable': '不可移动',
            'renameable': '可重命名',
            'not renameable': '不可重命名',
            'deleteable': '可删除',
            'not deleteable': '不可删除',
            'createable': '可创建',
            'not createable': '不可创建',
            'updateable': '可更新',
            'not updateable': '不可更新',
            'readable': '可读',
            'not readable': '不可读',
            'writable': '可写',
            'not writable': '不可写',
            'executable': '可执行',
            'not executable': '不可执行',
            'visible': '可见',
            'not visible': '不可见',
            'hidden': '隐藏',
            'not hidden': '未隐藏',
            'locked': '锁定',
            'not locked': '未锁定',
            'unlocked': '解锁',
            'not unlocked': '未解锁',
            'protected': '受保护',
            'not protected': '未受保护',
            'encrypted': '加密',
            'not encrypted': '未加密',
            'decrypted': '解密',
            'not decrypted': '未解密',
            'compressed': '压缩',
            'not compressed': '未压缩',
            'decompressed': '解压缩',
            'not decompressed': '未解压缩',
            'archived': '归档',
            'not archived': '未归档',
            'backed up': '已备份',
            'not backed up': '未备份',
            'restored': '已恢复',
            'not restored': '未恢复',
            'synced': '已同步',
            'not synced': '未同步',
            'backed': '已备份',
            'not backed': '未备份',
            'restoring': '恢复中',
            'not restoring': '未恢复',
            'syncing': '同步中',
            'not syncing': '未同步',
            'backing': '备份中',
            'not backing': '未备份',
            'restoring': '恢复中',
            'not restoring': '未恢复',
            'syncing': '同步中',
            'not syncing': '未同步',
            'backing': '备份中',
            'not backing': '未备份',
        })
    
    def _is_english(self, text: str) -> bool:
        """判断文本是否主要是英文（优化版）"""
        if not text:
            return False
        
        # 计算英文字符和字符总数
        english_chars = sum(1 for c in text if c.isalpha() and c.isascii())
        total_chars = sum(1 for c in text if c.isalpha())
        
        if total_chars == 0:
            return False
        
        # 降低英文比例要求，从70%降低到50%
        english_ratio = english_chars / total_chars
        
        # 检查是否包含常见的英文单词
        common_english_words = ['the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'her', 'was', 'one', 'our', 'out', 'has', 'have', 'had', 'his', 'how', 'its', 'may', 'new', 'now', 'old', 'see', 'two', 'way', 'who', 'boy', 'did', 'its', 'let', 'put', 'say', 'she', 'too', 'use', 'what', 'with', 'that', 'this', 'from', 'they', 'them', 'then', 'than', 'when', 'will', 'just', 'into', 'over', 'such', 'your', 'about', 'would', 'could', 'should', 'which', 'their', 'there', 'these', 'being', 'after', 'before', 'where', 'while', 'since', 'until', 'because', 'although', 'through', 'during', 'without', 'between', 'against', 'within', 'among', 'upon', 'above', 'below', 'around', 'across', 'behind', 'beyond', 'toward', 'towards', 'along', 'except', 'inside', 'outside', 'beside', 'beneath', 'underneath']
        
        text_lower = text.lower()
        has_common_words = any(word in text_lower for word in common_english_words)
        
        # 如果包含常见英文单词，降低英文比例要求
        if has_common_words:
            return english_ratio > 0.3
        else:
            return english_ratio > 0.5
    
    def _translate_text(self, text: str, max_retries: int = 2) -> Optional[str]:
        """翻译英文文本为中文（优化版）"""
        if not text:
            return None
        
        # 优化：降低英文比例要求
        if not self._is_english(text):
            return None
        
        text_lower = text.lower().strip(' ?!')
        
        # 优化：优先使用映射表
        for en_term, cn_term in self.english_to_chinese.items():
            if en_term in text_lower:
                return cn_term
        
        # 优化：如果translator不可用，返回None而不是尝试翻译
        if not self.translator:
            return None
        
        # 优化：限制翻译文本长度，避免超时
        if len(text) > 500:
            text = text[:500]
        
        # 优化：减少重试次数，加快响应速度
        for attempt in range(max_retries + 1):
            try:
                result = self.translator.translate(text, src='en', dest='zh-cn')
                if result and hasattr(result, 'text'):
                    return result.text
            except Exception as e:
                if attempt < max_retries:
                    continue
                return None
        
        return None
    
    def _search_vector_db(self, question: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """在向量数据库中搜索（优化版）"""
        if not self.retriever:
            return []
        
        try:
            # 优化：根据问题类型选择合适的检索策略
            if self._is_concept_question(question):
                strategy = "keyword"  # 概念类问题使用关键词检索
                similarity_threshold = 0.1  # 降低阈值，提高召回率
            else:
                strategy = "hybrid"  # 其他问题使用混合检索
                similarity_threshold = 0.2  # 降低阈值，提高召回率
            
            # 优化：增加检索数量，提高召回率
            search_results = self.retriever.retrieve(
                question, 
                top_k=top_k * 10,  # 检索更多结果
                strategy=strategy,
                similarity_threshold=None  # 不在这里过滤，在验证后过滤
            )
            
            # 验证相关性
            verified_results = self.retriever.verify_relevance(
                question, 
                search_results, 
                min_relevance_score=similarity_threshold
            )
            
            # 优化：对包含问题关键词的文档给予额外加分
            question_keywords = self._extract_keywords(question)
            for result in verified_results:
                content = result.get('content', '').lower()
                metadata = result.get('metadata', {})
                
                # 检查是否包含查询中的关键词
                keyword_match_score = 0.0
                for kw in question_keywords:
                    if kw.lower() in content:
                        keyword_match_score += 0.3  # 提高关键词匹配的权重
                
                # 更新相关性分数
                result['relevance_score'] = result.get('relevance_score', 0.0) + keyword_match_score
            
            # 重新排序
            verified_results.sort(key=lambda x: x.get('relevance_score', 0.0), reverse=True)
            
            results = []
            for item in verified_results[:top_k]:
                metadata = item.get('metadata', {})
                content = item.get('content', '')
                content = self._clean_content(content)
                source = metadata.get('source', '未知')
                page_number = metadata.get('page', metadata.get('page_number', '未知'))
                
                chapter = metadata.get('chapter', '未知')
                if chapter == '未知':
                    chapter_match = re.search(r'Chapter\s*\+?\s*(\d+)', source)
                    chapter = int(chapter_match.group(1)) if chapter_match else '未知'
                
                # 使用验证后的相关性分数
                relevance_score = item.get('relevance_score', 0.0)
                
                results.append({
                    'content': content,
                    'source': source,
                    'chapter': chapter,
                    'page': page_number,
                    'score': relevance_score,
                    'metadata': metadata,
                    'verified': True
                })
            
            return results
        except Exception as e:
            print(f"向量数据库搜索失败: {e}")
            import traceback
            traceback.print_exc()
            return []

def test_optimized_system():
    """测试优化后的系统"""
    print("=== 测试优化后的离线问答系统 ===")
    
    # 初始化优化后的系统
    optimized_qa = OptimizedOfflineQA()
    
    # 测试问题列表
    test_questions = [
        "什么是SQL子查询？",
        "如何使用IN子查询？",
        "什么是数据库规范化的步骤？",
        "如何创建数据库表？",
        "什么是事务的ACID特性？",
        "如何使用JOIN语句？",
        "什么是视图的作用？",
        "如何创建索引？",
        "什么是存储过程？",
        "如何优化SQL查询？"
    ]
    
    for question in test_questions:
        print(f"\n\n=== 测试问题: {question} ===")
        try:
            # 调用离线问答接口
            result = optimized_qa.ask(question, top_k=3)
            
            # 打印回答
            print("\n回答:")
            print(result['answer'])
            
            # 打印向量数据库检索结果
            print("\n向量数据库检索结果:")
            vector_sources = [s for s in result['sources'] if s['metadata'].get('type') != 'builtin']
            
            if vector_sources:
                for i, source in enumerate(vector_sources):
                    print(f"\n向量来源 {i+1}:")
                    print(f"  文件名: {source['source']}")
                    print(f"  章节: {source['chapter']}")
                    print(f"  相关度: {source['relevance_score']:.2f}")
                    print(f"  内容片段: {source['content'][:150]}...")
                    
                    # 评估相关性
                    relevance_evaluation = "相关" if source['relevance_score'] >= 0.5 else "部分相关" if source['relevance_score'] >= 0.3 else "不相关"
                    print(f"  相关性评估: {relevance_evaluation}")
            else:
                print("  未从向量数据库检索到相关内容")
            
            # 打印内置知识结果
            print("\n内置知识结果:")
            builtin_sources = [s for s in result['sources'] if s['metadata'].get('type') == 'builtin']
            
            if builtin_sources:
                for i, source in enumerate(builtin_sources):
                    print(f"\n内置来源 {i+1}:")
                    print(f"  关键词: {source['metadata'].get('key', 'N/A')}")
                    print(f"  相关度: {source['relevance_score']:.2f}")
                    print(f"  内容: {source['content']}")
            else:
                print("  未从内置知识库获取相关内容")
            
        except Exception as e:
            print(f"测试失败: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    test_optimized_system()
    print("\n\n=== 测试完成 ===")
