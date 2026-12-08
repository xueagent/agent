from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


file_path = r"D:\OneDrive\Desktop\人工智能概述.txt"
# 1 加载文档
loader = TextLoader(file_path=file_path, encoding='utf-8')
docs = loader.load()

# 2 文本拆分
splitter = RecursiveCharacterTextSplitter(
    chunk_size=55, # 每个块的大小
    chunk_overlap=8, # 每个块的重叠部分
    separators=["\n\n", "\n", ".", ",", ""],# 分隔符
    length_function=len # 文本长度计算函数
)

chunks = splitter.split_text(docs[0].page_content)

for i,chunk in enumerate(chunks):
    print(f"---块{i+1}({len(chunk)}个字符)---")
    print(chunk)
    print()
