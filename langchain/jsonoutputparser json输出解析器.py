from langchain_community.chat_models import ChatTongyi
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate

parser = JsonOutputParser()


prompt = PromptTemplate.from_template(
    "请根据以下描述,推荐一本相同类型书并以json格式输出\n"
    "描述：{description}"
)
model = ChatTongyi(
    model="qwen-plus",
    streaming=True,
)

chain = prompt | model | parser

res = chain.invoke(input={"description": "三体这是一本关于科幻的书"})

print(type(res))
print(res)

