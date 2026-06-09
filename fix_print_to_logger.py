import re

file_path = r"c:\Users\churi\OneDrive\Desktop\北京交通大学\大创\PyCharmMiscProject\core\database\memory_vector_store.py"

with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

# 替换print语句为logger语句
replacements = [
    (r'print\(f"   ✅ 成功加载本地缓存模型: {local_path}"\)', 'logger.info(f"成功加载本地缓存模型: {local_path}")'),
    (r'print\(f"   ⚠️  本地模型 {local_path} 加载失败: {e}"\)', 'logger.warning(f"本地模型 {local_path} 加载失败: {e}")'),
    (r'print\(f"   ✅ 成功加载语义嵌入模型: {model_name} \(1024维\)"\)', 'logger.info(f"成功加载语义嵌入模型: {model_name} (1024维)")'),
    (r'print\(f"   ⚠️  模型 {model_name} 加载后测试失败"\)', 'logger.warning(f"模型 {model_name} 加载后测试失败")'),
    (r'print\("   警告: sentence_transformers未安装"\)', 'logger.warning("sentence_transformers未安装")'),
    (r'print\(f"   ⚠️  加载模型 {model_name} 失败: {e}"\)', 'logger.warning(f"加载模型 {model_name} 失败: {e}")'),
    (r'print\(f"   语义嵌入失败，使用简单哈希: {e}"\)', 'logger.warning(f"语义嵌入失败，使用简单哈希: {e}")'),
    (r'print\(f"✅ 持久化向量存储初始化成功"\)', 'logger.info("持久化向量存储初始化成功")'),
    (r'print\(f"   数据库路径: {db_path}"\)', 'logger.info(f"数据库路径: {db_path}")'),
    (r'print\(f"   已加载文档数: {len\(self\.documents\)}"\)', 'logger.info(f"已加载文档数: {len(self.documents)}")'),
    (r'print\(f"   FAISS加速: 已启用"\)', 'logger.info("FAISS加速: 已启用")'),
    (r'print\(f"   增量索引: 已启用"\)', 'logger.info("增量索引: 已启用")'),
    (r'print\(f"   FAISS加速: 未启用"\)', 'logger.info("FAISS加速: 未启用")'),
    (r'print\("🔄 开始异步初始化向量存储..."\)', 'logger.info("开始异步初始化向量存储...")'),
    (r'print\("✅ 异步初始化完成"\)', 'logger.info("异步初始化完成")'),
    (r'print\(f"   ✅ FAISS索引已创建（维度: {dimension}）"\)', 'logger.info(f"FAISS索引已创建（维度: {dimension})")'),
    (r'print\(f"   ⚠️  嵌入维度不匹配，期望{dimension}维，实际{embeddings_array\.shape\[1\]}维"\)', 'logger.warning(f"嵌入维度不匹配，期望{dimension}维，实际{embeddings_array.shape[1]}维")'),
    (r'print\(f"   正在重新初始化FAISS索引为{dimension}维"\)', 'logger.info(f"正在重新初始化FAISS索引为{dimension}维")'),
    (r'print\(f"   ⚠️  保存的FAISS索引维度\({self\.faiss_index\.d}\)不匹配，重新构建"\)', 'logger.warning(f"保存的FAISS索引维度({self.faiss_index.d})不匹配，重新构建")'),
    (r'print\(f"   ✅ FAISS索引已从文件加载（维度: {dimension}）"\)', 'logger.info(f"FAISS索引已从文件加载（维度: {dimension})")'),
    (r'print\(f"   ⚠️  FAISS索引加载失败，重新构建: {e}"\)', 'logger.warning(f"FAISS索引加载失败，重新构建: {e}")'),
    (r'print\(f"   ✅ FAISS索引已构建（维度: {dimension}，文档数: {len\(valid_embeddings\)}）"\)', 'logger.info(f"FAISS索引已构建（维度: {dimension}，文档数: {len(valid_embeddings)})")'),
    (r'print\(f"   ⚠️  FAISS索引初始化失败: {e}"\)', 'logger.warning(f"FAISS索引初始化失败: {e}")'),
    (r'print\(f"   ⚠️  FAISS索引保存失败: {e}"\)', 'logger.warning(f"FAISS索引保存失败: {e}")'),
    (r'print\(f"   ✅ FAISS索引已重建（文档数: {len\(self\.documents\)}）"\)', 'logger.info(f"FAISS索引已重建（文档数: {len(self.documents)})")'),
    (r'print\(f"   ⚠️  FAISS索引重建失败: {e}"\)', 'logger.warning(f"FAISS索引重建失败: {e}")'),
    (r'print\(f"✅ 成功添加 {len\(documents\)} 个文档"\)', 'logger.info(f"成功添加 {len(documents)} 个文档")'),
    (r'print\(f"添加文档时出错: {e}"\)', 'logger.error(f"添加文档时出错: {e}")'),
    (r'print\(f"   ✅ FAISS索引增量更新完成，新增 {vectors_to_add} 个向量"\)', 'logger.info(f"FAISS索引增量更新完成，新增 {vectors_to_add} 个向量")'),
    (r'print\(f"   ⚠️  FAISS索引增量更新失败: {e}，将重建索引"\)', 'logger.warning(f"FAISS索引增量更新失败: {e}，将重建索引")'),
    (r'print\(f"搜索时出错: {e}"\)', 'logger.error(f"搜索时出错: {e}")'),
    (r'print\(f"获取文档时出错: {e}"\)', 'logger.error(f"获取文档时出错: {e}")'),
    (r'print\("✅ 集合已清空"\)', 'logger.info("集合已清空")'),
    (r'print\(f"清空集合时出错: {e}"\)', 'logger.error(f"清空集合时出错: {e}")'),
    (r'print\(f"计算相似度时出错: {e}"\)', 'logger.error(f"计算相似度时出错: {e}")'),
    (r'print\(f"保存数据时出错: {e}"\)', 'logger.error(f"保存数据时出错: {e}")'),
    (r'print\(f"   未找到已保存的数据文件: {save_path}"\)', 'logger.info(f"未找到已保存的数据文件: {save_path}")'),
    (r'print\(f"   ⚠️  检测到嵌入模型不匹配:"\)', 'logger.warning("检测到嵌入模型不匹配:")'),
    (r'print\(f"      数据库模型: {stored_model}"\)', 'logger.warning(f"数据库模型: {stored_model}")'),
    (r'print\(f"      请求模型: {self\.embedding_model}"\)', 'logger.warning(f"请求模型: {self.embedding_model}")'),
    (r'print\(f"      将使用数据库模型进行查询"\)', 'logger.warning("将使用数据库模型进行查询")'),
    (r'print\(f"   ✅ 成功加载 {len\(self\.documents\)} 个文档"\)', 'logger.info(f"成功加载 {len(self.documents)} 个文档")'),
    (r'print\(f"加载数据时出错: {e}"\)', 'logger.error(f"加载数据时出错: {e}")'),
    (r'print\(f"✅ 已为 {updated_count} 个文档更新关键词属性"\)', 'logger.info(f"已为 {updated_count} 个文档更新关键词属性")'),
    (r'print\(f"计算语义相似度失败: {e}"\)', 'logger.error(f"计算语义相似度失败: {e}")'),
    (r'print\(f"   从缓存加载Cross-Encoder模型: {self\.cross_encoder_model_name}"\)', 'logger.info(f"从缓存加载Cross-Encoder模型: {self.cross_encoder_model_name}")'),
    (r'print\(f"   下载Cross-Encoder模型: {self\.cross_encoder_model_name}"\)', 'logger.info(f"下载Cross-Encoder模型: {self.cross_encoder_model_name}")'),
    (r'print\(f"   模型已缓存到: {model_cache_path}"\)', 'logger.info(f"模型已缓存到: {model_cache_path}")'),
    (r'print\(f"   模型缓存失败（继续使用内存中的模型）: {save_error}"\)', 'logger.warning(f"模型缓存失败（继续使用内存中的模型）: {save_error}")'),
    (r'print\(f"   Cross-Encoder模型操作失败: {e}"\)', 'logger.warning(f"Cross-Encoder模型操作失败: {e}")'),
    (r'print\("   警告: sentence_transformers未安装，无法使用Cross-Encoder重排序"\)', 'logger.warning("sentence_transformers未安装，无法使用Cross-Encoder重排序")'),
    (r'print\(f"   Cross-Encoder模型加载失败: {e}"\)', 'logger.warning(f"Cross-Encoder模型加载失败: {e}")'),
    (r'print\(f"   Cross-Encoder重排序失败: {e}"\)', 'logger.warning(f"Cross-Encoder重排序失败: {e}")'),
]

for pattern, replacement in replacements:
    content = re.sub(pattern, replacement, content)

with open(file_path, 'w', encoding='utf-8') as f:
    f.write(content)

print("Print语句已替换为Logger语句")
