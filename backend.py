from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Annotated
import os
from langchain_core.messages import BaseMessage
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode,tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from dotenv import load_dotenv
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3



load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id='meta-llama/Llama-3.1-8B-Instruct',
    max_new_tokens=512,
    temperature=0.3,
    huggingfacehub_api_token=os.getenv('HUGGINGFACEHUB_ACCESS_TOKEN')
)

chat_model=ChatHuggingFace(llm=llm)

#Tools
search_tool= DuckDuckGoSearchRun(region='us-en')

@tool
def calculator(first_num:float,second_num:float,operation:str)->dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div

    """ 

    try:
        if operation=="add":
            result=first_num+second_num
        elif operation=="sub":
            result=first_num-second_num
        elif operation=="mul":
            result=first_num*second_num
        elif operation=="div":
            if second_num==0:
                return {'error':'Division by zero is not allowed'}
            result=first_num/second_num
        else:
            return {"error":f"Unsupported operation '{operation}'"}

        return {'first_num':first_num,"second_num":second_num,"operation":operation,"result":result}

    except Exception as e:
        return {"error":str(e)}


tools=[search_tool,calculator]
llm_with_tools=chat_model.bind_tools(tools)
    



class ChatState(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]

def chat_node(state:ChatState):

    #take user query from state
    messages=state['messages']

    #send to llm
    response=llm_with_tools.invoke(messages)

    #response store in state
    return {'messages':[response]}

tool_node=ToolNode(tools)

conn=sqlite3.connect(database='chatbot.db',check_same_thread=False)
checkpointer=SqliteSaver(conn=conn)

graph=StateGraph(ChatState)

#nodes
graph.add_node('chat_node',chat_node)
graph.add_node("tools",tool_node)

#edges
graph.add_edge(START,'chat_node')
graph.add_conditional_edges("chat_node",tools_condition)
graph.add_edge('tools','chat_node')
chatbot=graph.compile(checkpointer=checkpointer)

def retrieve_all_threads():
    all_threads=set()
    for checkpoint in  checkpointer.list(None): # none means kisi particular thread ka checkpoint nhi ssaare threads ka checkpoint chhaiye
        all_threads.add(checkpoint.config['configurable']['thread_id']) 
    return list(all_threads) 