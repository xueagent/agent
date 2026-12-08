from langchain_community.embeddings import DashScopeEmbeddings


#创建模型对象,默认使用 text-embedding-v1


#创建模型对象,默认使用 text-embedding-v1
embeddings = DashScopeEmbeddings()

user_input = "猫坐在垫子上"

result = embeddings.embed_documents(user_input)
print(type(result))
print(len(result))
print(result)


"""
2,====== 批量转化 =====

"""

texts = ["猫坐在垫子上","一只猫在垫子上休息","今天天气很好"]

results= embeddings.embed_documents(texts)

for text, result in zip(texts, results):
    print(f"文本: {text}")
    print(f"向量: {result}")
    print("-" * 40)
