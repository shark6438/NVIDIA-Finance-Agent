import os
import time
import torch
from dotenv import load_dotenv
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

# 1. 配置环境变量（准研一必备技能：镜像站加速）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "true"

def run_day2_chunking(input_md_path):
    print("🚀 开始 Day 2 任务：语义切分...")
    
    # 2. 读取 Day 1 生成的 Markdown
    if not os.path.exists(input_md_path):
        print(f"❌ 错误：找不到文件 {input_md_path}")
        return

    with open(input_md_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    # 3. 初始化 Embedding 模型 (全自动下载模式)
    print("正在加载 BAAI/bge-m3 模型...")
    print("提示：如果本地缓存没有，程序将通过镜像站自动下载约 2.3GB 的权重文件。")
    
    # 强制使用你的 3060 显卡进行向量运算
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-m3",
            model_kwargs={'device': device},
            encode_kwargs={'normalize_embeddings': True}
        )
    except Exception as e:
        print(f"❌ 加载失败：{e}")
        print("💡 建议：请检查网络或运行 pip install 'transformers<4.48.0'")
        return

    # 4. 配置语义切分器
    # 
    print(f"正在使用 {device.upper()} 启动语义切分引擎...")
    splitter = SemanticChunker(
        embeddings, 
        breakpoint_threshold_type="percentile" # 基于百分比的动态阈值
    )

    # 5. 执行切分并计时
    start_time = time.time()
    print("开始计算语义断点，3060 正在全速运转...")
    
    chunks = splitter.create_documents([content])
    
    end_time = time.time()

    # 6. 输出统计信息
    print(f"\n" + "★"*20)
    print(f"✅ 语义切分成功！")
    print(f"- 处理耗时: {end_time - start_time:.2f} 秒")
    print(f"- 原始字符数: {len(content)}")
    print(f"- 生成块数 (Chunks): {len(chunks)}")
    print(f"- 平均块大小: {len(content)//len(chunks)} 字符")
    print("★"*20)

    # 7. 预览成果
    print("\n[验收预览：切分后的前两个块]")
    for i, chunk in enumerate(chunks[:2]):
        print(f"Chunk {i+1}: {chunk.page_content[:120]}...")
        print("-" * 30)

    return chunks

if __name__ == "__main__":
    # 确保 nvidia_2024.md 文件在当前目录下
    run_day2_chunking("nvidia_2024.md")