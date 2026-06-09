#!/usr/bin/env python3
"""
对意图分类器进行微调，提高分类准确率和置信度
"""

import os
import sys
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertForSequenceClassification, BertTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

class IntentDataset(Dataset):
    """意图分类数据集"""
    
    def __init__(self, data, tokenizer, max_length=128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        text = item['text']
        label = item['label']
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'label': torch.tensor(label, dtype=torch.long)
        }

def load_training_data():
    """加载训练数据"""
    data_path = os.path.join(project_root, 'data', 'intent_training_data.json')
    
    if os.path.exists(data_path):
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    else:
        # 如果没有标注数据，生成一些示例数据
        sample_data = [
            # 概念类问题
            {'text': '什么是数据库事务的ACID特性？', 'label': 0},
            {'text': 'SQL的全称是什么？', 'label': 0},
            {'text': '数据库索引的作用是什么？', 'label': 0},
            {'text': '什么是范式？', 'label': 0},
            {'text': '主键和外键的区别是什么？', 'label': 0},
            
            # 应用类问题
            {'text': '如何创建数据库表？', 'label': 1},
            {'text': '怎样使用SQL进行多表查询？', 'label': 1},
            {'text': '如何优化SQL查询性能？', 'label': 1},
            {'text': '怎样创建索引？', 'label': 1},
            {'text': '如何进行数据库备份？', 'label': 1},
            
            # 比较类问题
            {'text': 'MySQL和PostgreSQL的区别是什么？', 'label': 2},
            {'text': '内连接和外连接的区别是什么？', 'label': 2},
            {'text': '聚集索引和非聚集索引的区别是什么？', 'label': 2},
            {'text': '事务和存储过程的区别是什么？', 'label': 2},
            {'text': 'SQL和NoSQL的区别是什么？', 'label': 2},
            
            # 解释类问题
            {'text': '为什么需要数据库规范化？', 'label': 3},
            {'text': '事务是如何保证数据一致性的？', 'label': 3},
            {'text': '索引是如何提高查询性能的？', 'label': 3},
            {'text': '为什么会发生死锁？', 'label': 3},
            {'text': '数据库的隔离级别是如何工作的？', 'label': 3},
            
            # 示例类问题
            {'text': '请举一个SQL JOIN的例子', 'label': 4},
            {'text': '请给出一个事务的例子', 'label': 4},
            {'text': '请举例说明如何使用GROUP BY', 'label': 4},
            {'text': '请举一个索引优化的例子', 'label': 4},
            {'text': '请给出一个触发器的例子', 'label': 4},
            
            # 其他类型
            {'text': '你好', 'label': 5},
            {'text': '谢谢', 'label': 5},
            {'text': '再见', 'label': 5},
            {'text': '帮我查一下天气', 'label': 5},
            {'text': '今天星期几？', 'label': 5},
        ]
        
        # 保存示例数据
        with open(data_path, 'w', encoding='utf-8') as f:
            json.dump(sample_data, f, ensure_ascii=False, indent=2)
        
        return sample_data

def fine_tune_intent_classifier():
    """微调意图分类器"""
    print("开始微调意图分类器...")
    
    # 加载数据
    data = load_training_data()
    print(f"加载了 {len(data)} 条训练数据")
    
    # 分割数据
    train_data, val_data = train_test_split(data, test_size=0.2, random_state=42)
    print(f"训练集: {len(train_data)} 条, 验证集: {len(val_data)} 条")
    
    # 初始化tokenizer和模型
    model_name = "bert-base-chinese"
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertForSequenceClassification.from_pretrained(
        model_name,
        num_labels=6  # 6种意图类型
    )
    
    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"使用设备: {device}")
    
    # 创建数据集和数据加载器
    train_dataset = IntentDataset(train_data, tokenizer)
    val_dataset = IntentDataset(val_data, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8)
    
    # 优化器和学习率调度器
    optimizer = AdamW(model.parameters(), lr=2e-5, eps=1e-8)
    total_steps = len(train_loader) * 3  # 3个epoch
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=total_steps
    )
    
    # 训练参数
    epochs = 3
    best_val_accuracy = 0.0
    best_model_path = os.path.join(project_root, 'model_cache', 'intent_classifier_finetuned')
    
    # 确保模型缓存目录存在
    os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
    
    # 训练循环
    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        
        # 训练
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            # 前向传播
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            
            # 反向传播
            loss.backward()
            total_loss += loss.item()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            # 更新参数
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        
        avg_train_loss = total_loss / len(train_loader)
        print(f"训练损失: {avg_train_loss:.4f}")
        
        # 验证
        model.eval()
        val_loss = 0
        predictions = []
        true_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['label'].to(device)
                
                outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                val_loss += loss.item()
                
                # 获取预测
                logits = outputs.logits
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                predictions.extend(preds)
                true_labels.extend(labels.cpu().numpy())
        
        avg_val_loss = val_loss / len(val_loader)
        print(f"验证损失: {avg_val_loss:.4f}")
        
        # 计算准确率
        from sklearn.metrics import accuracy_score
        accuracy = accuracy_score(true_labels, predictions)
        print(f"验证准确率: {accuracy:.4f}")
        
        # 保存最佳模型
        if accuracy > best_val_accuracy:
            best_val_accuracy = accuracy
            model.save_pretrained(best_model_path)
            tokenizer.save_pretrained(best_model_path)
            print(f"保存最佳模型，准确率: {best_val_accuracy:.4f}")
    
    # 评估最佳模型
    print("\n评估最佳模型...")
    best_model = BertForSequenceClassification.from_pretrained(best_model_path)
    best_model.to(device)
    best_model.eval()
    
    all_predictions = []
    all_true_labels = []
    
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            outputs = best_model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_predictions.extend(preds)
            all_true_labels.extend(labels.cpu().numpy())
    
    # 生成分类报告
    intent_map = {
        0: "concept",      # 概念理解
        1: "application",  # 方法应用
        2: "comparison",   # 比较分析
        3: "explanation",  # 原理解释
        4: "example",      # 示例请求
        5: "other"         # 其他类型
    }
    
    print("\n分类报告:")
    print(classification_report(
        all_true_labels, 
        all_predictions, 
        target_names=[intent_map[i] for i in range(6)]
    ))
    
    print(f"\n微调完成！最佳模型准确率: {best_val_accuracy:.4f}")
    print(f"模型保存路径: {best_model_path}")

if __name__ == "__main__":
    fine_tune_intent_classifier()
