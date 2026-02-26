import os
from typing import List, TypedDict, Annotated, Literal
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# LangChain & LangGraph 组件
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END, add_messages
from langgraph.checkpoint.memory import MemorySaver

# 导入你之前的组件
try:
    from src.retriever import FinancialRetriever
except ImportError:
    print("❌ 未找到 src.retriever，请检查路径。")

load_dotenv()

# --- 1. 升级版状态定义 (State) ---
class AgentState(TypedDict):
    # add_messages 会自动把新消息附加到旧消息列表后面，形成记忆
    messages: Annotated[List[BaseMessage], add_messages]
    documents: List[str]
    web_search_needed: bool
    generation: str

# --- 2. 结构化输出定义 ---
class GradeDocuments(BaseModel):
    binary_score: Literal["yes", "no"] = Field(description="文档是否相关")

# --- 3. 节点逻辑 (Nodes) ---

retriever = None  # 全局变量，在 main 中初始化

def retrieve_node(state: AgentState):
    print("\n--- 🔍 步骤 1: 检索本地财报库 ---")
    # 从消息历史中获取最后一条用户提问
    last_message = state["messages"][-1].content
    
    results = retriever.search(last_message, top_k=3)
    documents = [res['content'] for res in results]
    return {"documents": documents}

def grade_node(state: AgentState):
    print("--- ⚖️ 步骤 2: 审计员核查相关性 ---")
    llm = ChatOpenAI(model="glm-4-flash", temperature=0, 
                     openai_api_key=os.getenv("ZHIPUAI_API_KEY"),
                     openai_api_base="https://open.bigmodel.cn/api/paas/v4/")
    structured_llm = llm.with_structured_output(GradeDocuments, method="json_mode")
    
    # 拿到最新问题和检索到的文档
    last_query = state["messages"][-1].content
    documents = state["documents"]
    
    filtered_docs = []
    search_needed = False
    for doc in documents:
        res = structured_llm.invoke([
            ("system", "判断文档是否能回答问题，输出 JSON: {'binary_score': 'yes'/'no'}"),
            ("human", f"问题: {last_query} \n\n 文档: {doc}")
        ])
        if res.binary_score == "yes":
            filtered_docs.append(doc)
        else:
            search_needed = True

    return {"documents": filtered_docs, "web_search_needed": search_needed}

def web_search_node(state: AgentState):
    print("--- 🌐 步骤 3: 联网获取实时信息 (Tavily) ---")
    from tavily import TavilyClient
    tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    
    last_query = state["messages"][-1].content
    response = tavily.search(query=last_query, search_depth="advanced", k=3)
    new_contents = [res["content"] for res in response.get("results", [])]
    
    return {"documents": state["documents"] + new_contents, "web_search_needed": False}

def generate_node(state: AgentState):
    print("--- ✍️ 步骤 4: 结合记忆生成回答 ---")
    llm = ChatOpenAI(model="glm-4-flash", temperature=0.3,
                     openai_api_key=os.getenv("ZHIPUAI_API_KEY"),
                     openai_api_base="https://open.bigmodel.cn/api/paas/v4/")
    
    # 将检索到的文档作为上下文注入
    context = "\n\n".join([f"[资料{i+1}]: {doc}" for i, doc in enumerate(state["documents"])])
    
    system_msg = f"""你是一名资深金融分析师。请结合以下【参考资料】和我们的【对话历史】来回答问题。
    
    【参考资料】:
    {context}
    
    要求：使用 Markdown，标注引用如 (来源[1])。"""

    # 关键：把之前的 messages 全部传给 LLM，让它拥有语境记忆
    full_messages = [("system", system_msg)] + state["messages"]
    
    res = llm.invoke(full_messages)
    # 将 AI 的回复封装成消息返回
    return {"messages": [res], "generation": res.content}

# --- 4. 路由与构建 ---
def decide_to_generate(state: AgentState):
    if state["web_search_needed"] or not state["documents"]:
        return "search"
    return "generate"

def create_app():
    workflow = StateGraph(AgentState)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade", grade_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("generate", generate_node)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade")
    workflow.add_conditional_edges("grade", decide_to_generate, {
        "search": "web_search",
        "generate": "generate"
    })
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("generate", END)

    # --- 关键：添加内存保存器 ---
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)

# --- 5. 验收测试 (Q1 & Q2) ---
if __name__ == "__main__":
    retriever = FinancialRetriever()
    app = create_app()
    
    # 必须提供 thread_id 才能启用记忆
    config = {"configurable": {"thread_id": "internship_test_001"}}

    # 第一轮对话
    print("\n" + "🚀" * 10 + " 第一轮对话 " + "🚀" * 10)
    q1 = "分析英伟达 2024 财年的 RPO 数据。"
    for output in app.stream({"messages": [HumanMessage(content=q1)]}, config=config):
        for key, value in output.items():
            print(f"节点 [{key}] 运行完毕")

    # 第二轮对话：验收“指代消解”能力
    print("\n" + "🚀" * 10 + " 第二轮对话 (验收记忆) " + "🚀" * 10)
    q2 = "那它的竞争对手 AMD 表现如何？"
    # 注意：此时输入只发 q2，Agent 会自动从 thread_id="internship_test_001" 找回 q1 的上下文
    for output in app.stream({"messages": [HumanMessage(content=q2)]}, config=config):
        if "generate" in output:
            print("\n" + "="*20 + " 记忆验收报告 " + "="*20)
            print(output["generate"]["generation"])
            print("="*42)