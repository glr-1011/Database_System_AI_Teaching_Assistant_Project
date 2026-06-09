import nltk
import os
import zipfile
import shutil

# 设置NLTK数据路径
data_path = "C:\\Users\\churi\\OneDrive\\Desktop\\北京交通大学\\大创\\PyCharmMiscProject\\model_cache"
os.makedirs(data_path, exist_ok=True)

print('NLTK data path:', data_path)

# 检查资源是否已存在
def check_resource_exists(resource_name):
    """检查资源是否已存在"""
    if resource_name == 'punkt':
        resource_dir = os.path.join(data_path, 'tokenizers', 'punkt')
    elif resource_name == 'stopwords':
        resource_dir = os.path.join(data_path, 'corpora', 'stopwords')
    elif resource_name == 'wordnet':
        resource_dir = os.path.join(data_path, 'corpora', 'wordnet')
    else:
        return False
    return os.path.exists(resource_dir)

# 从本地文件复制资源（如果有）
def copy_from_local():
    """尝试从本地已有资源复制"""
    # 检查是否有本地NLTK数据
    local_nltk_data = os.path.join(os.path.expanduser('~'), 'AppData', 'Roaming', 'nltk_data')
    if os.path.exists(local_nltk_data):
        print('Checking local NLTK data...')
        
        # 复制punkt
        src_punkt = os.path.join(local_nltk_data, 'tokenizers', 'punkt')
        dst_punkt = os.path.join(data_path, 'tokenizers', 'punkt')
        if os.path.exists(src_punkt) and not os.path.exists(dst_punkt):
            print('Copying punkt from local...')
            os.makedirs(os.path.dirname(dst_punkt), exist_ok=True)
            shutil.copytree(src_punkt, dst_punkt)
            print('Punkt copied successfully')
        
        # 复制stopwords
        src_stopwords = os.path.join(local_nltk_data, 'corpora', 'stopwords')
        dst_stopwords = os.path.join(data_path, 'corpora', 'stopwords')
        if os.path.exists(src_stopwords) and not os.path.exists(dst_stopwords):
            print('Copying stopwords from local...')
            os.makedirs(os.path.dirname(dst_stopwords), exist_ok=True)
            shutil.copytree(src_stopwords, dst_stopwords)
            print('Stopwords copied successfully')
        
        # 复制wordnet
        src_wordnet = os.path.join(local_nltk_data, 'corpora', 'wordnet')
        dst_wordnet = os.path.join(data_path, 'corpora', 'wordnet')
        if os.path.exists(src_wordnet) and not os.path.exists(dst_wordnet):
            print('Copying wordnet from local...')
            os.makedirs(os.path.dirname(dst_wordnet), exist_ok=True)
            shutil.copytree(src_wordnet, dst_wordnet)
            print('Wordnet copied successfully')

# 主函数
def main():
    # 首先检查资源是否已存在
    all_exist = True
    resources = ['punkt', 'stopwords', 'wordnet']
    for resource in resources:
        if not check_resource_exists(resource):
            all_exist = False
            break
    
    if all_exist:
        print('All NLTK resources already exist')
        return
    
    # 尝试从本地复制
    copy_from_local()
    
    # 再次检查资源是否已存在
    all_exist = True
    for resource in resources:
        if not check_resource_exists(resource):
            all_exist = False
            break
    
    if all_exist:
        print('All NLTK resources copied successfully from local')
        return
    
    # 如果本地没有，提示用户手动下载
    print('\nPlease manually download NLTK resources from the following links:')
    print('1. Punkt: https://github.com/nltk/nltk_data/raw/gh-pages/packages/tokenizers/punkt.zip')
    print('2. Stopwords: https://github.com/nltk/nltk_data/raw/gh-pages/packages/corpora/stopwords.zip')
    print('3. Wordnet: https://github.com/nltk/nltk_data/raw/gh-pages/packages/corpora/wordnet.zip')
    print('\nAfter downloading, extract the zip files to the following directories:')
    print(f'1. Punkt: {os.path.join(data_path, "tokenizers")}')
    print(f'2. Stopwords: {os.path.join(data_path, "corpora")}')
    print(f'3. Wordnet: {os.path.join(data_path, "corpora")}')
    print('\nMake sure the extracted folders are named exactly as "punkt", "stopwords", and "wordnet".')

if __name__ == '__main__':
    main()
