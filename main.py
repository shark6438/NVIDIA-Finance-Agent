# main.py
from src.retriever import FinancialRetriever
from src.graph import FinanceAgentGraph
from langchain_core.messages import HumanMessage

if __name__ == "__main__":
    # 1. 初始化模型
    retriever = FinancialRetriever()
    
    # 2. 构建图
    agent_factory = FinanceAgentGraph()
    agent_factory.set_retriever(retriever)
    app = agent_factory.compile_graph()
    
    # 3. 运行对话
    config = {"configurable": {"thread_id": "test_001"}}
    
    while True:
        user_input = input("\n💬 请输入问题 (q 退出): ")
        if user_input.lower() == 'q': break
        
        inputs = {"messages": [HumanMessage(content=user_input)]}
        for output in app.stream(inputs, config=config):
            # 可以在这里打印节点流转信息
            pass
            
        