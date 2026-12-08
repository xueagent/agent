from langchain_text_splitters import RecursiveCharacterTextSplitter


text = "这是一个超长超长超长超长超长超长超长超长超长超长超长超长超长超长超长超长的单词"

splitter = RecursiveCharacterTextSplitter(
    separators=["", ""],# 分隔符
    is_separator_regex=False,# 是否为正则表达式
    chunk_size=20,# 块大小
    chunk_overlap=5,# 块重叠
    length_function=len,# 长度函数
)

chunks = splitter.split_text(text)

for i, chunk in enumerate(chunks, 1):
    print(f"\n--块{i+1}(长度：{len(chunk)}) ---")
    print(f"内容: {chunk}")
    print("-" * 40)
