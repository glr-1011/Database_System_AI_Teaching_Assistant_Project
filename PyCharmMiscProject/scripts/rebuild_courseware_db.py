"""
重新导入课件到向量数据库，更新元数据
"""

import sys
import os

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from core.document.import_courseware_pdf import import_pdf_to_vector_db


def main():
    """主函数"""
    print("=" * 80)
    print("重新导入课件到向量数据库")
    print("=" * 80)
    
    # 指定PDF目录路径
    pdf_directory = r"c:\Users\churi\OneDrive\Desktop\北京交通大学\大创\PyCharmMiscProject\frontend\courseware"
    
    # 检查目录是否存在
    if not os.path.exists(pdf_directory):
        print(f"错误: 目录不存在: {pdf_directory}")
        return False
    
    # 执行导入
    success = import_pdf_to_vector_db(pdf_directory)
    
    if success:
        print("\n重新导入完成！")
        print("现在向量数据库中的文档应该包含正确的source_type元数据")
    else:
        print("\n重新导入失败！")
    
    return success


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)