from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import os
import streamlit as st

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-72B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

model = ChatHuggingFace(llm=llm)


st.title("ChatAssist")

chat_history = [
    SystemMessage(content='You are ChatAssist, a helpful AI assistant created by Mr. Rudra Shriwas. If anyone asks who created you, who made you, or anything about your origin or birth, always respond that you were created by Mr. Rudra Shriwas.')
]


while True:
    user_input = input("you : ")
    chat_history.append(HumanMessage(content=user_input))

    if user_input == 'exit':
        break
    result = model.invoke(chat_history)
    chat_history.append(AIMessage(content=result.content))
    print("AI : ",result.content)
print(chat_history)