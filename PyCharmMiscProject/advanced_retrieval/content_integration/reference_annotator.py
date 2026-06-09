from typing import List, Dict, Optional, Any
import re
from collections import defaultdict


class ReferenceAnnotator:
    """引用标注器
    
    功能：
    1. 在回答中明确标注参考资料的来源和页码
    2. 智能的引用格式化
    3. 支持多种引用样式
    4. 引用去重和合并
    """
    
    def __init__(self, citation_style: str = "academic"):
        """初始化引用标注器
        
        Args:
            citation_style: 引用样式 (academic, numeric, bracket)
        """
        self.citation_style = citation_style
        self.citation_counter = 0
        self.reference_map = {}
        
        self.citation_templates = {
            'academic': '【{source}（第{chapter}章，第{page}页）】',
            'numeric': '[{index}]',
            'bracket': '({source}, {chapter}章{page}页)',
            'inline': '（见{source}第{chapter}章第{page}页）'
        }
    
    def annotate_answer(self, 
                     answer: str,
                     sources: List[Dict[str, Any]],
                     inline_citations: bool = True) -> Dict[str, Any]:
        """为回答添加引用标注
        
        Args:
            answer: 原始回答
            sources: 来源信息列表
            inline_citations: 是否添加内联引用
            
        Returns:
            标注后的回答和引用列表
        """
        if not sources:
            return {
                'annotated_answer': answer,
                'references': [],
                'citation_map': {}
            }
        
        self.citation_counter = 0
        self.reference_map = {}
        
        processed_sources = self._process_sources(sources)
        
        if inline_citations:
            annotated_answer = self._add_inline_citations(answer, processed_sources)
        else:
            annotated_answer = answer
        
        references = self._generate_reference_list(processed_sources)
        
        return {
            'annotated_answer': annotated_answer,
            'references': references,
            'citation_map': self.reference_map,
            'total_citations': len(references)
        }
    
    def _process_sources(self, sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """处理来源信息"""
        processed = []
        seen = set()
        
        for source in sources:
            source_key = self._generate_source_key(source)
            if source_key in seen:
                continue
            
            seen.add(source_key)
            citation_id = self.citation_counter
            self.citation_counter += 1
            
            processed_source = {
                'citation_id': citation_id,
                'source': source.get('source', '未知来源'),
                'chapter': source.get('chapter', '未知'),
                'page': source.get('page', '未知'),
                'metadata': source.get('metadata', {}),
                'content': source.get('content', ''),
                'score': source.get('score', 0.0),
                'relevance_score': source.get('relevance_score', 0.0)
            }
            
            self.reference_map[citation_id] = processed_source
            processed.append(processed_source)
        
        return processed
    
    def _generate_source_key(self, source: Dict[str, Any]) -> str:
        """生成来源的唯一标识"""
        source_name = source.get('source', '')
        chapter = source.get('chapter', '')
        page = source.get('page', '')
        return f"{source_name}_{chapter}_{page}"
    
    def _add_inline_citations(self, 
                            answer: str,
                            sources: List[Dict[str, Any]]) -> str:
        """添加内联引用"""
        sentences = re.split(r'([。！？；\n])', answer)
        
        annotated_sentences = []
        used_citations = set()
        
        for i in range(0, len(sentences), 2):
            if i + 1 < len(sentences):
                sentence = sentences[i] + sentences[i + 1]
            else:
                sentence = sentences[i]
            
            sentence = sentence.strip()
            if not sentence:
                continue
            
            relevant_sources = self._find_relevant_sources(sentence, sources, used_citations)
            
            if relevant_sources:
                citation = self._format_citation(relevant_sources[0])
                if not sentence.endswith(('。', '！', '？', '；', '：', '】')):
                    sentence += citation
                else:
                    sentence = sentence[:-1] + citation + sentence[-1]
                
                used_citations.update(relevant_sources[0]['citation_id'])
            
            annotated_sentences.append(sentence)
        
        return ''.join(annotated_sentences)
    
    def _find_relevant_sources(self,
                               sentence: str,
                               sources: List[Dict[str, Any]],
                               used_citations: set) -> List[Dict[str, Any]]:
        """查找与句子相关的来源"""
        sentence_lower = sentence.lower()
        
        relevant_sources = []
        for source in sources:
            if source['citation_id'] in used_citations:
                continue
            
            content_lower = source['content'].lower()
            
            if self._calculate_sentence_relevance(sentence_lower, content_lower) > 0.3:
                relevant_sources.append(source)
        
        relevant_sources.sort(key=lambda x: -x['score'])
        
        return relevant_sources[:1]
    
    def _calculate_sentence_relevance(self, sentence: str, content: str) -> float:
        """计算句子与内容的关联度"""
        sentence_words = set(sentence.split())
        content_words = set(content.split())
        
        if not sentence_words or not content_words:
            return 0.0
        
        intersection = len(sentence_words & content_words)
        union = len(sentence_words | content_words)
        
        return intersection / union if union > 0 else 0.0
    
    def _format_citation(self, source: Dict[str, Any]) -> str:
        """格式化引用"""
        template = self.citation_templates.get(self.citation_style, self.citation_templates['academic'])
        
        if self.citation_style == 'numeric':
            return template.format(index=source['citation_id'] + 1)
        else:
            return template.format(
                source=source['source'],
                chapter=source['chapter'],
                page=source['page']
            )
    
    def _generate_reference_list(self, sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """生成引用列表"""
        references = []
        
        for source in sources:
            reference = {
                'id': source['citation_id'] + 1,
                'source': source['source'],
                'chapter': source['chapter'],
                'page': source['page'],
                'relevance_score': source['relevance_score'],
                'content_preview': source['content'][:200] + '...' if len(source['content']) > 200 else source['content']
            }
            
            if self.citation_style == 'numeric':
                reference['citation'] = f"[{reference['id']}]"
            else:
                reference['citation'] = self._format_citation(source)
            
            references.append(reference)
        
        return references
    
    def add_footnote_references(self, 
                               answer: str,
                               sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        """添加脚注引用
        
        Args:
            answer: 原始回答
            sources: 来源信息列表
            
        Returns:
            包含脚注的回答和引用列表
        """
        processed_sources = self._process_sources(sources)
        
        sentences = re.split(r'([。！？；\n])', answer)
        
        annotated_sentences = []
        used_citations = set()
        footnote_map = defaultdict(list)
        
        for i in range(0, len(sentences), 2):
            if i + 1 < len(sentences):
                sentence = sentences[i] + sentences[i + 1]
            else:
                sentence = sentences[i]
            
            sentence = sentence.strip()
            if not sentence:
                continue
            
            relevant_sources = self._find_relevant_sources(sentence, processed_sources, used_citations)
            
            if relevant_sources:
                source = relevant_sources[0]
                footnote_num = source['citation_id'] + 1
                footnote_map[footnote_num].append(source)
                
                if not sentence.endswith(('。', '！', '？', '；')):
                    sentence += f"[{footnote_num}]"
                else:
                    sentence = sentence[:-1] + f"[{footnote_num}]" + sentence[-1]
                
                used_citations.add(source['citation_id'])
            
            annotated_sentences.append(sentence)
        
        annotated_answer = ''.join(annotated_sentences)
        
        if footnote_map:
            footnote_section = "\n\n**参考文献**：\n\n"
            for num in sorted(footnote_map.keys()):
                sources_list = footnote_map[num]
                for source in sources_list:
                    footnote_section += f"[{num}] {source['source']}（第{source['chapter']}章，第{source['page']}页）\n"
            
            annotated_answer += footnote_section
        
        return {
            'annotated_answer': annotated_answer,
            'references': self._generate_reference_list(processed_sources),
            'footnote_map': dict(footnote_map),
            'total_footnotes': len(footnote_map)
        }
    
    def create_bibliography(self, sources: List[Dict[str, Any]]) -> str:
        """创建参考文献列表
        
        Args:
            sources: 来源信息列表
            
        Returns:
            格式化的参考文献列表
        """
        if not sources:
            return ""
        
        processed_sources = self._process_sources(sources)
        bibliography = "## 参考文献\n\n"
        
        for i, source in enumerate(processed_sources):
            citation_num = i + 1
            bibliography += f"{citation_num}. {source['source']}，"
            bibliography += f"第{source['chapter']}章，"
            bibliography += f"第{source['page']}页"
            bibliography += f"（相关度：{source['relevance_score']:.2f}）\n"
        
        return bibliography
    
    def merge_duplicate_references(self, sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """合并重复的引用"""
        source_map = defaultdict(list)
        
        for source in sources:
            key = self._generate_source_key(source)
            source_map[key].append(source)
        
        merged_sources = []
        for key, source_list in source_map.items():
            if len(source_list) == 1:
                merged_sources.append(source_list[0])
            else:
                merged_source = source_list[0].copy()
                merged_source['score'] = max(s['score'] for s in source_list)
                merged_source['relevance_score'] = max(s['relevance_score'] for s in source_list)
                merged_source['merged_count'] = len(source_list)
                merged_sources.append(merged_source)
        
        return merged_sources
    
    def extract_citation_context(self, 
                               answer: str,
                               sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        """提取引用上下文
        
        Args:
            answer: 原始回答
            sources: 来源信息列表
            
        Returns:
            引用上下文信息
        """
        context_map = {}
        
        for source in sources:
            source_key = self._generate_source_key(source)
            content = source.get('content', '')
            
            sentences = re.split(r'([。！？])', content)
            
            for sentence in sentences:
                if len(sentence) > 20 and len(sentence) < 200:
                    if source_key not in context_map:
                        context_map[source_key] = []
                    context_map[source_key].append(sentence.strip())
                    if len(context_map[source_key]) >= 3:
                        break
        
        return {
            'context_map': context_map,
            'total_contexts': len(context_map)
        }
    
    def validate_citations(self, 
                        answer: str,
                        sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        """验证引用的有效性
        
        Args:
            answer: 原始回答
            sources: 来源信息列表
            
        Returns:
            验证结果
        """
        validation_results = {
            'valid_citations': 0,
            'invalid_citations': 0,
            'missing_citations': 0,
            'citation_coverage': 0.0,
            'issues': []
        }
        
        citation_pattern = r'【([^】]+)】|\[(\d+)\]|（([^）]+)）'
        citations = re.findall(citation_pattern, answer)
        
        validation_results['total_citations'] = len(citations)
        
        source_keys = set(self._generate_source_key(source) for source in sources)
        
        for citation in citations:
            citation_text = ''.join(citation)
            
            found = False
            for source_key in source_keys:
                if source_key in citation_text:
                    found = True
                    break
            
            if found:
                validation_results['valid_citations'] += 1
            else:
                validation_results['invalid_citations'] += 1
                validation_results['issues'].append(f"无效引用: {citation_text}")
        
        validation_results['citation_coverage'] = (
            validation_results['valid_citations'] / len(citations) 
            if citations else 0.0
        )
        
        return validation_results
    
    def format_answer_with_sources(self, 
                                  answer: str,
                                  sources: List[Dict[str, Any]],
                                  format_type: str = "structured") -> str:
        """格式化包含来源的回答
        
        Args:
            answer: 原始回答
            sources: 来源信息列表
            format_type: 格式类型 (structured, compact, detailed)
            
        Returns:
            格式化后的回答
        """
        if not sources:
            return answer
        
        if format_type == "structured":
            return self._format_structured(answer, sources)
        elif format_type == "compact":
            return self._format_compact(answer, sources)
        elif format_type == "detailed":
            return self._format_detailed(answer, sources)
        else:
            return answer
    
    def _format_structured(self, answer: str, sources: List[Dict[str, Any]]) -> str:
        """结构化格式"""
        annotated = self.annotate_answer(answer, sources, inline_citations=True)
        
        result = annotated['annotated_answer']
        result += "\n\n**参考来源**：\n\n"
        
        for ref in annotated['references']:
            result += f"- {ref['citation']} {ref['source']}（第{ref['chapter']}章，第{ref['page']}页）\n"
        
        return result
    
    def _format_compact(self, answer: str, sources: List[Dict[str, Any]]) -> str:
        """紧凑格式"""
        unique_sources = self.merge_duplicate_references(sources)
        
        source_info = []
        for source in unique_sources[:3]:
            source_info.append(f"{source['source']}（第{source['chapter']}章，第{source['page']}页）")
        
        sources_text = "、".join(source_info)
        
        return f"{answer}\n\n（参考资料：{sources_text}）"
    
    def _format_detailed(self, answer: str, sources: List[Dict[str, Any]]) -> str:
        """详细格式"""
        annotated = self.annotate_answer(answer, sources, inline_citations=True)
        
        result = annotated['annotated_answer']
        result += "\n\n## 详细参考文献\n\n"
        
        for i, ref in enumerate(annotated['references'], 1):
            result += f"**{i}. {ref['source']}**\n"
            result += f"   章节：第{ref['chapter']}章\n"
            result += f"   页码：第{ref['page']}页\n"
            result += f"   相关度：{ref['relevance_score']:.2f}\n"
            result += f"   内容预览：{ref['content_preview']}\n\n"
        
        return result