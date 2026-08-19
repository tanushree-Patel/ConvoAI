from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Annotated
import os
from langchain_core.messages import BaseMessage
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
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

class ChatState(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]

def chat_node(state:ChatState):

    #take user query from state
    messages=state['messages']

    #send to llm
    response=chat_model.invoke(messages)

    #response store in state
    return {'messages':[response]}

conn=sqlite3.connect(database='chatbot.db',check_same_thread=False)
checkpointer=SqliteSaver(conn=conn)

graph=StateGraph(ChatState)

#nodes
graph.add_node('chat_node',chat_node)

#edges
graph.add_edge(START,'chat_node')
graph.add_edge('chat_node',END)

chatbot=graph.compile(checkpointer=checkpointer)
def retrieve_all_threads():
    all_threads=set()
    for checkpoint in  checkpointer.list(None): # none means kisi particular thread ka checkpoint nhi ssaare threads ka checkpoint chhaiye
        all_threads.add(checkpoint.config['configurable']['thread_id']) 
    return list(all_threads) 