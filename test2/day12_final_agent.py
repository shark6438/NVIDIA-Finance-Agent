import os
from typing import List, TypedDict, Literal
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv

# 确保你的 src 文件夹下有 retriever.py 且类名正确
try:
    from src.retriever import FinancialRetriever
except ImportError:
    print("❌ 未找到 src.retriever，请检查目录结构。")

load_dotenv()

# --- 1. 状态定义 (State) ---
class AgentState(TypedDict):
    question: str
    documents: List[str]
    web_search_needed: bool
    generation: str

# --- 2. 结构化输出定义 (Pydantic) ---
class GradeDocuments(BaseModel):
    """用于判断文档相关性的二元评分模型"""
    binary_score: Literal["yes", "no"] = Field(
        description="文档是否与问题相关, 'yes' 表示相关, 'no' 表示不相关"
    )

# --- 3. 节点逻辑 (Nodes) ---

# 这里的 retriever 会在主进程中初始化
retriever = None

def retrieve_node(state: AgentState):
    print("\n--- 🔍 步骤 1: 检索本地财报库 ---")
    question = state["question"]
    # 调用你上周写的混合检索逻辑
    results = retriever.search(question, top_k=3)
    documents = [res['content'] for res in results]
    return {"documents": documents}

def grade_node(state: AgentState):
    print("--- ⚖️ 步骤 2: 审计员核查文档质量 ---")
    
    # 初始化审计 LLM
    llm = ChatOpenAI(
        model="glm-4-flash", 
        temperature=0,
        openai_api_key=os.getenv("ZHIPUAI_API_KEY"),
        openai_api_base="https://open.bigmodel.cn/api/paas/v4/"
    )
    # 强制 JSON 模式，防止 Windows 上的解析错误
    structured_llm = llm.with_structured_output(GradeDocuments, method="json_mode")
    
    question = state["question"]
    documents = state["documents"]
    
    filtered_docs = []
    search_needed = False

    system_prompt = """你是一名财务审计员。判断文档是否与问题相关。
    必须输出 JSON 格式: {"binary_score": "yes" 或 "no"}。不要解释。"""

    for doc in documents:
        res = structured_llm.invoke([
            ("system", system_prompt),
            ("human", f"问题: {question} \n\n 文档: {doc}")
        ])
        if res.binary_score == "yes":
            filtered_docs.append(doc)
        else:
            search_needed = True 

    print(f"✅ 通过审计的文档数: {len(filtered_docs)}")
    return {"documents": filtered_docs, "web_search_needed": search_needed}

def web_search_node(state: AgentState):
    print("--- 🌐 步骤 3: 触发 Tavily 联网补漏 ---")
    from tavily import TavilyClient
    tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    
    question = state["question"]
    response = tavily.search(query=question, search_depth="advanced", k=3)
    
    new_contents = [res["content"] for res in response.get("results", [])]
    # 将联网搜索内容追加到现有文档中
    updated_docs = state["documents"] + new_contents
    
    return {"documents": updated_docs, "web_search_needed": False}

def generate_node(state: AgentState):
    print("--- ✍️ 步骤 4: 撰写最终分析研报 ---")
    llm = ChatOpenAI(
        model="glm-4-flash",
        temperature=0.3,
        openai_api_key=os.getenv("ZHIPUAI_API_KEY"),
        openai_api_base="https://open.bigmodel.cn/api/paas/v4/"
    )
    
    context = "\n\n".join([f"[数据源 {i+1}]: {doc}" for i, doc in enumerate(state["documents"])])
    prompt = f"""你是一名资深金融分析师。请根据资料回答问题。
    
    问题: {state['question']}
    资料: {context}
    
    要求: 使用 Markdown，标注来源如 (来源[1])，严谨专业。"""
    
    res = llm.invoke([("system", "你只根据资料说话。"), ("human", prompt)])
    return {"generation": res.content}

# --- 4. 路由逻辑 (Router) ---
def decide_to_generate(state: AgentState):
    if state["web_search_needed"] or not state["documents"]:
        return "search_path"
    else:
        return "generate_path"

# --- 5. 组装图 (Workflow) ---
def create_app():
    workflow = StateGraph(AgentState)

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade", grade_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("generate", generate_node)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade")
    
    workflow.add_conditional_edges(
        "grade",
        decide_to_generate,
        {
            "search_path": "web_search",
            "generate_path": "generate"
        }
    )
    
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()

# --- 6. 主程序入口 (核心保护) ---
if __name__ == "__main__":
    # 步骤 A: 显式初始化模型，避免子进程冲突
    print("🔋 正在初始化英伟达 2024 财报检索系统...")
    retriever = FinancialRetriever()
    
    # 步骤 B: 构建图
    app = create_app()
    
    # 步骤 C: 运行
    # 这个问题通常需要本地 RPO 数据 + 联网查最新股价，是完美的测试案例
    query = "分析英伟达 2024 财年的 RPO 数据，并结合目前最新的股价波动给出简评。"
    
    inputs = {"question": query, "documents": [], "web_search_needed": False}
    
    print(f"\n🚀 Agent 开始工作，目标问题: {query}")
    
    final_state = None
    # 使用 stream 模式查看节点流转
    for output in app.stream(inputs):
        for key, value in output.items():
            print(f"== 节点 [{key}] 执行完毕 ==")
            final_state = value

    print("\n" + "="*25 + " 💡 最终分析报告 " + "="*25)
    # 注意：最终答案可能在 generate 节点的 output 里
    if "generation" in final_state:
        print(final_state["generation"])
    else:
        # 兼容性处理
        print(final_state.get("generation", "未能生成报告"))
    print("="*66)