#!/usr/bin/env python3
"""
下载NLTK数据的脚本
使用镜像源下载NLTK数据包
"""

import os
import urllib.request
import zipfile
import shutil

NLTK_DATA_DIR = "C:/nltk_data"

MIRRORS = [
    "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages",
    "https://cdn.jsdelivr.net/gh/nltk/nltk_data@gh-pages/packages",
]

PACKAGES = [
    "tokenizers/punkt",
    "corpora/stopwords",
    "taggers/averaged_perceptron_tagger",
]


def download_nltk_data():
    """下载NLTK数据"""
    os.makedirs(NLTK_DATA_DIR, exist_ok=True)
    
    for package in PACKAGES:
        package_name = package.split('/')[-1]
        
        download_dir = os.path.join(NLTK_DATA_DIR, *package.split('/')[:-1])
        os.makedirs(download_dir, exist_ok=True)
        
        zip_path = os.path.join(download_dir, f"{package_name}.zip")
        
        print(f"正在下载: {package_name}")
        
        downloaded = False
        for mirror in MIRRORS:
            url = f"{mirror}/{package}.zip"
            print(f"尝试镜像: {url}")
            
            try:
                urllib.request.urlretrieve(url, zip_path)
                print(f"下载完成: {package_name}")
                
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(download_dir)
                print(f"解压完成: {package_name}")
                
                os.remove(zip_path)
                print(f"清理临时文件: {package_name}")
                downloaded = True
                break
            except Exception as e:
                print(f"镜像下载失败: {e}")
                continue
        
        if not downloaded:
            print(f"所有镜像都失败，跳过: {package_name}")
    
    print(f"\nNLTK数据下载完成！")
    print(f"数据保存在: {NLTK_DATA_DIR}")


if __name__ == "__main__":
    download_nltk_data()
