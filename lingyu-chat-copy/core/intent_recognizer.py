import json
import re
from dataclasses import dataclass
from typing import List, Dict, Any
import logging
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from core.TT import INTENT_RECOGNIZE_PROMPT

@dataclass(frozen=True)
class IntentResult:
    intents: List[str]
    slots: Dict[str,Any]
    confidence: float

class IntentRecognizer:
    def __init__(self,llm) -> None:
        self._prompt =ChatPromptTemplate.from_messages([
            ("system",INTENT_RECOGNIZE_PROMPT),
            ("ai","上下文内容: {chat_history}"),
            ("human","用户输入: {user_input}")
        ])
        self._llm = llm
        self._chain = self._prompt | self._llm | StrOutputParser()

    def recognize(self, user_input: str, chat_history: str | None = None) -> IntentResult:
        # 1 , 调用llm去识别用户的意图,输出str格式的json字符串
        chat_history = chat_history if chat_history else ""
        result = self._chain.invoke(input={"chat_history": chat_history,
                            "user_input": user_input})

        # 2 , 解析大模型输出 并 将str转换成 json(dict)
        data = self._parse_str_to_json(result)
        # 2.1. 解析intents意图
        intents = data.get("intents")
        if not isinstance(intents, list):
            intent = data.get("intent")
            intents = [intent] if isinstance(intent, str) else []
        # 2.2. 解析slots插槽
        slots = data.get("slots") if isinstance(data.get("slots"), dict) else {}
        # 2.3. 解析confidence自信度
        try:
            confidence = float(data.get("confidence"))

        except(TypeError,ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))
        # 3 返回结果
        return IntentResult(intents=intents,slots=slots,confidence=confidence)






    #str转json
    def _parse_str_to_json(self,text:str) ->dict[str,Any]:

        if not text or not text.strip():

            return {"intents": ["general"], "slots": {}, "confidence": 0.0}
        # 尝试将str转换为json(dict)
        text = text.strip()
        try:
            return json.loads(text)

        except json.decoder.JSONDecodeError:
            pass

        # 如果尝试失败,尝试提取出正确的json格式

        find_text = re.search(r"{{.*}",text,re.DOTALL)
        if find_text:
            try:
                return json.loads(text)

            except json.decoder.JSONDecodeError:
                pass
        #没找到
        return {"intents": ["general"], "slots": {}, "confidence": 0.0}