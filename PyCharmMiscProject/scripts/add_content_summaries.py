import os
import sys
import time

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# 直接导入ChromaVectorStore，避免导入MemoryVectorStore
from infrastructure.database.vector.chroma_vector_store import ChromaVectorStore

# 直接导入ContentSummarizer
from transformers import BartForConditionalGeneration, BartTokenizer
import torch

class ContentSummarizer:
    def __init__(self, model_name: str = "facebook/bart-large-cnn"):
        self.tokenizer = BartTokenizer.from_pretrained(model_name)
        self.model = BartForConditionalGeneration.from_pretrained(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
    
    def summarize(self, text: str, max_length: int = 150, min_length: int = 30) -> str:
        inputs = self.tokenizer(text, max_length=1024, truncation=True, return_tensors="pt").to(self.device)
        summary_ids = self.model.generate(inputs["input_ids"], max_length=max_length, min_length=min_length, num_beams=4, early_stopping=True)
        return self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)

def get_content_summarizer():
    return ContentSummarizer()

def add_content_summaries():
    """为现有文档添加内容概括属性"""
    print("开始为现有文档添加内容概括...")
    
    # 初始化向量存储
    vector_store = ChromaVectorStore()
    
    # 获取所有文档
    documents = vector_store.get_all_documents()
    print(f"找到 {len(documents)} 个文档")
    
    # 初始化内容概括生成器
    summarizer = get_content_summarizer()
    
    # 为每个文档生成内容概括并更新元数据
    processed_count = 0
    failed_count = 0
    
    start_time = time.time()
    
    for doc in documents:
        doc_id = doc['id']
        content = doc['content']
        metadata = doc['metadata']
        
        # 检查是否已经有内容概括
        if 'content_summary' in metadata:
            print(f"文档 {doc_id} 已经有内容概括，跳过")
            continue
        
        try:
            # 生成内容概括
            summary = summarizer.summarize(content)
            
            # 更新元数据
            metadata['content_summary'] = summary
            
            # 保存更新
            success = vector_store.update_metadata(doc_id, metadata)
            
            if success:
                processed_count += 1
                print(f"✓ 成功为文档 {doc_id} 添加内容概括")
            else:
                failed_count += 1
                print(f"✗ 无法更新文档 {doc_id} 的元数据")
                
        except Exception as e:
            failed_count += 1
            print(f"✗ 处理文档 {doc_id} 时出错: {str(e)}")
        
        # 每处理10个文档休息一下，避免API限制
        if processed_count % 10 == 0:
            time.sleep(2)
    
    end_time = time.time()
    total_time = end_time - start_time
    
    print(f"\n处理完成!")
    print(f"成功处理: {processed_count} 个文档")
    print(f"失败: {failed_count} 个文档")
    print(f"总耗时: {total_time:.2f} 秒")

if __name__ == "__main__":
    add_content_summaries()
