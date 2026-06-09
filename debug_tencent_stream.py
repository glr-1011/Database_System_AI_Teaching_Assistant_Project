#!/usr/bin/env python3
"""
调试腾讯云混元API流式响应结构
"""
import sys
import os
from dotenv import load_dotenv

# 加载环境变量
env_path = os.path.join(os.path.dirname(__file__), 'PyCharmMiscProject', '.env')
load_dotenv(env_path)

# 添加项目路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'PyCharmMiscProject'))

print("=" * 70)
print("调试腾讯云混元API流式响应")
print("=" * 70)

# 检查环境变量
import os
secret_id = os.environ.get('TENCENT_SECRET_ID')
secret_key = os.environ.get('TENCENT_SECRET_KEY')
print(f"\n1. 环境变量检查:")
print(f"   TENCENT_SECRET_ID: {'已设置' if secret_id else '未设置'}")
print(f"   TENCENT_SECRET_KEY: {'已设置' if secret_key else '未设置'}")

if not secret_id or not secret_key:
    print("\n错误: 请设置环境变量")
    sys.exit(1)

# 初始化客户端
print("\n2. 初始化客户端:")
try:
    from tencentcloud.common import credential
    from tencentcloud.hunyuan.v20230901 import hunyuan_client, models
    
    cred = credential.Credential(secret_id, secret_key)
    client = hunyuan_client.HunyuanClient(cred, "ap-beijing")
    print("   ✓ 客户端初始化成功")
except Exception as e:
    print(f"   ✗ 客户端初始化失败: {e}")
    sys.exit(1)

# 测试非流式调用
print("\n3. 测试非流式调用:")
try:
    req = models.ChatCompletionsRequest()
    req.Model = "hunyuan-pro"
    msg = models.Message()
    msg._Role = "user"
    msg._Content = "你好，请用一句话介绍数据库。"
    req.Messages = [msg]
    req.Temperature = 0.3
    
    resp = client.ChatCompletions(req)
    print(f"   响应类型: {type(resp)}")
    print(f"   响应属性: {dir(resp)}")
    
    if hasattr(resp, 'Response'):
        print(f"   resp.Response类型: {type(resp.Response)}")
        print(f"   resp.Response属性: {dir(resp.Response)}")
        if hasattr(resp.Response, 'Choices'):
            print(f"   resp.Response.Choices: {resp.Response.Choices}")
            if resp.Response.Choices:
                choice = resp.Response.Choices[0]
                print(f"   choice类型: {type(choice)}")
                print(f"   choice属性: {dir(choice)}")
                if hasattr(choice, 'Message'):
                    print(f"   Message类型: {type(choice.Message)}")
                    print(f"   Message属性: {dir(choice.Message)}")
                    if hasattr(choice.Message, 'Content'):
                        print(f"   ✓ 内容: {choice.Message.Content[:100]}...")
except Exception as e:
    print(f"   ✗ 非流式调用失败: {e}")
    import traceback
    traceback.print_exc()

# 测试流式调用
print("\n4. 测试流式调用:")
try:
    req = models.ChatCompletionsRequest()
    req.Model = "hunyuan-pro"
    msg = models.Message()
    msg._Role = "user"
    msg._Content = "你好，请用一句话介绍数据库。"
    req.Messages = [msg]
    req.Temperature = 0.3
    req.Stream = True
    
    resp = client.ChatCompletions(req)
    print(f"   流式响应类型: {type(resp)}")
    
    chunk_count = 0
    for chunk in resp:
        chunk_count += 1
        print(f"\n   --- Chunk {chunk_count} ---")
        print(f"   chunk类型: {type(chunk)}")
        print(f"   chunk属性: {dir(chunk)}")
        
        # 打印chunk的所有属性值
        if hasattr(chunk, '__dict__'):
            print(f"   chunk.__dict__: {chunk.__dict__}")
        
        # 检查Response属性
        if hasattr(chunk, 'Response'):
            print(f"   chunk.Response类型: {type(chunk.Response)}")
            print(f"   chunk.Response属性: {dir(chunk.Response)}")
            if hasattr(chunk.Response, '__dict__'):
                print(f"   chunk.Response.__dict__: {chunk.Response.__dict__}")
            
            # 检查Choices
            if hasattr(chunk.Response, 'Choices'):
                print(f"   Choices: {chunk.Response.Choices}")
                if chunk.Response.Choices:
                    choice = chunk.Response.Choices[0]
                    print(f"   choice类型: {type(choice)}")
                    print(f"   choice属性: {dir(choice)}")
                    if hasattr(choice, '__dict__'):
                        print(f"   choice.__dict__: {choice.__dict__}")
                    
                    # 检查Delta
                    if hasattr(choice, 'Delta'):
                        print(f"   Delta类型: {type(choice.Delta)}")
                        print(f"   Delta属性: {dir(choice.Delta)}")
                        if hasattr(choice.Delta, '__dict__'):
                            print(f"   Delta.__dict__: {choice.Delta.__dict__}")
                        if hasattr(choice.Delta, 'Content'):
                            print(f"   ✓ Delta.Content: {choice.Delta.Content}")
                    
                    # 检查Message
                    if hasattr(choice, 'Message'):
                        print(f"   Message类型: {type(choice.Message)}")
                        print(f"   Message属性: {dir(choice.Message)}")
                        if hasattr(choice.Message, '__dict__'):
                            print(f"   Message.__dict__: {choice.Message.__dict__}")
                        if hasattr(choice.Message, 'Content'):
                            print(f"   ✓ Message.Content: {choice.Message.Content}")
        
        # 只打印前3个chunk
        if chunk_count >= 3:
            print("\n   ... (跳过剩余chunks)")
            break
    
    print(f"\n   总共收到 {chunk_count} 个chunks")
    
except Exception as e:
    print(f"   ✗ 流式调用失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 70)
print("调试完成")
print("=" * 70)
