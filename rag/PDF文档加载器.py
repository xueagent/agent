from langchain_community.document_loaders import PyMuPDFLoader

file_path = r"D:\OneDrive\Desktop\人工智能概述.pdf"

loader = PyMuPDFLoader(file_path=file_path)

#1. load一次性加载所有文档

docs = loader.load()
print(type(docs))
print(len(docs))
print(docs)

#2. 惰性加载
for doc in loader.lazy_load():
  
    print(doc)

