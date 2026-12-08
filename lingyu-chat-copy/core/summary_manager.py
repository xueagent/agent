from typing import Dict, List
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
#会话摘要
_summary_store: Dict[str,str] = {}
#未摘要的数量
_unsummarized_count: Dict[str,int] = {}
#默认配置

SUMMARY_BATCH_SIZE = 12

str_out_parser = StrOutputParser()

class SummaryManager:
    def __init__(self,chat_session_id:str) -> None:
        self.chat_session_id = chat_session_id
        #初始化会话摘要
        if self.chat_session_id not in _summary_store:
            _summary_store[self.chat_session_id] = ""
        #初始化未摘要数量
        if self.chat_session_id not in _unsummarized_count:
            _unsummarized_count[self.chat_session_id] = 0


    def get_summary(self):
        """获取当前会话摘要"""
        return _summary_store.get(self.chat_session_id,"")
    def update_summary(self,new_message:BaseMessage):
        """更新会话摘要"""
        _summary_store[self.chat_session_id] = new_message
    def increment_unsummarized_count(self,delta:int=1):
        """增加未摘要数量"""
        _unsummarized_count[self.chat_session_id] += delta

    def get_unsummarized_count(self) ->int:
        """获取未摘要数量"""
        return _unsummarized_count.get(self.chat_session_id,0)
    def reset_unsummarized_count(self):
        """重置未摘要数量"""
        _unsummarized_count[self.chat_session_id] = 0
    def should_trigger_summary(self) -> bool:
        """是否需要摘要"""
        return self.get_unsummarized_count() >= SUMMARY_BATCH_SIZE

    def generate_summary(self,old_summary:str,new_message:List[BaseMessage],llm) ->str:
        """生成会话摘要"""
        if not new_message:
            return old_summary
        #提取新消息
        message_text = ""
        for msg in new_message:
            if isinstance(msg,HumanMessage):
                message_text += f"Human: {msg.content}\n"
            elif isinstance(msg,AIMessage):
                message_text += f"AI: {msg.content}\n"

            if not llm:
                return self._simple_summary(old_summary,message_text)

            try:
                summary_prompt = ChatPromptTemplate.from_messages([
                    ("system","SUMMARY_GENERTION_PROMPT"),
                    ("human",f"旧摘要:{old_summary}\n新消息:{message_text}")
                ])
                chain = summary_prompt | llm | str_out_parser
                res = chain.invoke(input={})
                new_summary = res.strip()
                return new_summary


            except:
                return self._simple_summary(old_summary,message_text)


    def _simple_summary(self,old_summary:str,message_text:str) -> str:
            if  old_summary  :
                old_part = old_summary[:150] if len(old_summary) > 150 else old_summary
                new_part = message_text[:150] if len(message_text) > 150 else message_text
                return f"{old_part}...{new_part}"
            else:
                new_part = message_text[:150] if len(message_text) > 150 else message_text
                return f"[摘要] {new_part}"


