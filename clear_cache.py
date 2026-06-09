#!/usr/bin/env python3
"""
清除缓存并重启测试
"""
import sys
import os

# 添加项目路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'PyCharmMiscProject'))

from infrastructure.retrieval.cache import retrieval_cache

print("清除缓存...")
retrieval_cache.clear()
print("缓存已清除")
