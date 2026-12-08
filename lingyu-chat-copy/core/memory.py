from typing import List, Dict

from langchain_core.messages import BaseMessage, AIMessage, HumanMessage

from core.chat_history_manager import ChatHistoryManager
from core.facts_manager import FactManager
from core.summary_manager import SummaryManager

SESSION_KEY = "session"
class Memory:
    """记忆管理整合类,组合三个独立管理器"""
    def __init__(self,chat_session_id:str) ->None:
        self.chat_session_id = chat_session_id
        self.session_key = f"{SESSION_KEY}:{chat_session_id}"
        """初始化三个子管理器"""
        self.history = ChatHistoryManager(self.session_key)
        self.summary = SummaryManager(self.session_key)
        self.facts = FactManager(self.session_key)

    #======== (意图识别)对话历史相关(委托) ========

    def get_session_history(self):
        return self.history.get_history()

    def get_messages(self):
        return self.history.get_messages()

    def get_recent_messages(self,recent_n:int) ->List[BaseMessage]:
        return self.history.get_recent_messages(recent_n)

    def get_recent_messages_text(self,recent_n: int) -> str:
        message = self.get_recent_messages(recent_n)
        #获取完最近几轮消息之后,将消息处理成text"str"
        message_text = ""
        for msg in message:
            if isinstance(msg, HumanMessage):
                message_text += f"Human: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                message_text += f"AI: {msg.content}\n"
    #========== 增加消息(触发摘要逻辑) ==========

    def add_user_message(self,message:str,llm=None) ->None:
        """增加用户消息并检查是否需要触发摘要"""
        self.history.add_user_message(message)
        self.summary.increment_unsummarized_count(1)
        #判断是否需要触发摘要更新
        self._trim_and_summarized(llm)
    def add_ai_message(self,message:str,llm=None):
        """增加AI消息并检查是否需要触发摘要"""
        self.history.add_ai_message(message)
        self.summary.increment_unsummarized_count(1)
        #判断是否需要出发摘要更新
        self._trim_and_summarized(llm)

    #========== 关键事实相关 ==========


    def get_key_fact(self) ->Dict[str,str]:
        return self.facts.get_all_facts()
    def update_key_facts(self,facts:Dict[str,str]) -> None:
         """更新关键事实"""
         self.facts.update_facts(facts)

    def clear_key_facts(self) -> None:
        self.facts.clear_facts()


    #========== 摘要相关 ========
    def _trim_and_summarized(self,llm=None) ->None:
        if not self.summary.should_trigger_summary():
            return
        history = self.history.get_history()
        if not history:
            return
        message = self.get_messages()
        unsummarized_count = self.summary.get_unsummarized_count()
        total_count = len(message)
        summarized_count = total_count - unsummarized_count

        #获取未摘要的消息
        recent_new_messages = message[summarized_count:]
        if recent_new_messages:
            old_summary = self.summary.get_summary()
            new_summary = self.summary.generate_summary(
                old_summary,
                recent_new_messages,
                llm
            )

            self.summary.update_summary(new_summary)
            self.summary.reset_unsummarized_count()
            print("摘要生成")

    #========== 准备LLM上下文 ==========


    def prepare_memory_for_llm(self) ->List[BaseMessage]:
        """准备传递给LLM的上下文(事实 + 摘要 + 最近消息(未摘要))"""
        result = []
        # 1, 增加关键事实
        facts = self.facts.get_all_facts()
        if facts:
            facts_text = "|".join([f"{k}:{v}" for k,v in facts.items()])
            result.append(AIMessage(content=f"[关键事实] {facts_text}"))

        # 2, 增加摘要

        summary = self.summary.get_summary()
        if summary:
            result.append(AIMessage(countent=f"[摘要] {summary}"))

        # 3, 增加最近未摘要的消息
        unsummarized_count = self.summary.get_unsummarized_count()
        if unsummarized_count > 0 :
            messages = self.get_messages()
            recent_messages = messages[-unsummarized_count:]
            result.extend(recent_messages)

        return result