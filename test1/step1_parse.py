import os
from llama_parse import LlamaParse
from dotenv import load_dotenv

load_dotenv() # 从 .env 文件加载环境变量

def parse_financial_report(file_path):
    # 初始化解析器
    parser = LlamaParse(
        result_type="markdown",  # 我们的核心目标：Markdown
        num_workers=4,           # 开启多线程加速
        verbose=True,            # 输出详细日志
        language="ch_sim"        # 如果财报里有中文，建议加上这个 暂时无
    )
    
    print(f"开始解析文件: {file_path}...")
    
    # 异步解析（LlamaParse 默认支持）
    documents = parser.load_data(file_path)
    
    # 将解析结果合并并写入文件
    full_text = ""
    for doc in documents:
        full_text += doc.text + "\n\n---PAGE BREAK---\n\n"
        
    with open("nvidia_2024.md", "w", encoding="utf-8") as f:
        f.write(full_text)
        
    print("解析完成！结果已保存至 nvidia_2024.md")

if __name__ == "__main__":
    parse_financial_report("./data/nvidia_2024.pdf")