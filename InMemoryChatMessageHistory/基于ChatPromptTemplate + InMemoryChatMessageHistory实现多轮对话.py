#  ===== 会话存储管理类 =======

from typing import Dict, List

from langchain_community.chat_models import ChatTongyi
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

_session_store: Dict[str, BaseChatMessageHistory] = {}

class Message:
    def get_session_history(self, chat_session_id: str) -> BaseChatMessageHistory:# 获取会话历史
        if chat_session_id not in _session_store:# 如果会话历史不存在则创建
            _session_store[chat_session_id] = InMemoryChatMessageHistory()# 创建会话历史
        return _session_store[chat_session_id] # 返回会话历史

    def add_humen_message(self,chat_session_id: str,message:str | HumanMessage) ->None:
        chat_history = self.get_session_history(chat_session_id)
        if isinstance(message,str):
            chat_history.add_message(HumanMessage(content=message))
        else:
            chat_history.add_message(message)



    def add_ai_message(self, chat_session_id: str, message: str | HumanMessage) -> None:
        chat_history = self.get_session_history(chat_session_id)
        if isinstance(message, str):# 判断消息是否为字符串
            chat_history.add_message(AIMessage(content=message))# 添加AI消息
        else:
            chat_history.add_message(message)



    def messages(self, chat_session_id: str) -> List[BaseMessage]:
        return self.get_session_history(chat_session_id).messages# 返回会话历史


#  ===== 对话类 =======


def trim_history_by_sliding_window(chat_history: List[BaseMessage], n: int) -> List[BaseMessage]:
    if len(chat_history) <= n:
        return chat_history
    else:
        return chat_history[-n:]


class ChatSession:
    def __init__(self,session_id: str, system_prompt: str = "你是一个ai助手"):
        self.session_id = session_id
        self.memory = Message()#创建会话管理对象
        self.model = ChatTongyi(model = "qwen-plus", streaming=True)#创建语言模型对象
        self.prompt = ChatPromptTemplate.from_messages([

            ("system", system_prompt),

            MessagesPlaceholder(variable_name="chat_history"),

            ("human", "{human_input}"),


        ])
        self.parser = StrOutputParser()
        self.chain = self.prompt | self.model | self.parser

    def send(self,user_input: str):
        chat_history = self.memory.messages(self.session_id)

        chat_history = trim_history_by_sliding_window(chat_history, 4) # 滑动窗口，保留最后n条消息

        res = self.chain.stream({
            "chat_history": chat_history,
            "human_input": user_input
        })

        full_res = ""
        for chunk in res:
            full_res += chunk
            yield chunk

        self.memory.add_humen_message(self.session_id, user_input)
        self.memory.add_ai_message(self.session_id, full_res)

if __name__ == "__main__":
    session = ChatSession("user_01")
    print("用户:你好,我叫孙志浩")
    for chunk in session.send("你好,我叫孙志浩"):
        print(chunk,end=" ",flush=True)
    print()

    print("用户:我叫什么名字")
    for chunk in session.send("我叫什么名字"):
        print(chunk,end="",flush=True)
    print()
