#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修复向量存储数据
检查并修复向量存储中可能存在的格式问题
"""

import os
import sys
import pickle
import json

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)


def fix_vector_store_data():
    """修复向量存储数据"""
    db_path = "./chroma_db"
    collection_name = "database_course"
    
    pickle_path = os.path.join(db_path, f"{collection_name}.pkl")
    
    if not os.path.exists(pickle_path):
        print("Pickle file not found:", pickle_path)
        return False
    
    print("Loading data from:", pickle_path)
    
    try:
        with open(pickle_path, 'rb') as f:
            data = pickle.load(f)
        
        print("Documents loaded:", len(data.get('documents', [])))
        
        need_fix = False
        fixed_docs = []
        
        for doc in data.get('documents', []):
            if isinstance(doc, dict):
                need_fix = True
                if 'content' in doc:
                    fixed_docs.append(doc['content'])
                else:
                    fixed_docs.append(str(doc))
            else:
                fixed_docs.append(doc)
        
        if need_fix:
            print("Fixing document format...")
            data['documents'] = fixed_docs
            
            backup_path = pickle_path + '.backup'
            print("Backing up to:", backup_path)
            os.rename(pickle_path, backup_path)
            
            with open(pickle_path, 'wb') as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            
            print("Fixed data saved.")
        else:
            print("Data format is OK.")
        
        print("Checking metadata for summary field...")
        has_summary = False
        has_content_summary = False
        for meta in data.get('metadatas', [])[:5]:
            if isinstance(meta, dict):
                if 'summary' in meta:
                    has_summary = True
                if 'content_summary' in meta:
                    has_content_summary = True
        
        if has_summary:
            print("Found 'summary' field in metadata.")
        if has_content_summary:
            print("Found 'content_summary' field in metadata.")
        
        return True
        
    except Exception as e:
        print("Error:", e)
        import traceback
        traceback.print_exc()
        return False


def main():
    print("Vector Store Fix Tool")
    print("="*60)
    
    success = fix_vector_store_data()
    
    if success:
        print("="*60)
        print("Done.")
        return 0
    else:
        print("="*60)
        print("Failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
