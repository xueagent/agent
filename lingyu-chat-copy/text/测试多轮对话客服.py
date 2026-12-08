import os
import sys
import time
import uuid
import traceback
from core.summary_manager import *

# 让 text 目录下的脚本能找到项目根目录的模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chat_service import ChatService
from core.protocol import ChatRequest

# 同一个 chat_session_id 才算同一场多轮对话
USER_ID = "test_user"
SESSION_ID = f"multi_turn_{int(time.time())}"

# 每一轮的用户输入,按顺序发送
TURNS = [
    "你好,我想查一下快递",
    "我的订单号是7856757536124",   # 补充槽位
    "它现在到哪了?",                # 指代上一轮,测试上下文
    "能不能帮我催一下?",            # 依赖前面的订单号
    "算了,换个问题,你们几点下班?",  # 意图切换
    "还是回到刚才那个快递,预计什么时候到?"# 测试能否记住订单号
]


def run():
    service = ChatService()
    for i, text in enumerate(TURNS, start=1):
        request = ChatRequest(
            user_id=USER_ID,
            chat_session_id=SESSION_ID,
            trace_id=str(uuid.uuid4()),
            user_input=text,
            api_key=os.getenv("DASHSCOPE_API_KEY"),
        )
        print(f"\n===== 第 {i} 轮 =====")
        print(f"用户: {text}")
        try:
            resp = service.handle(request)
            print(f"AI:   {resp.response}")
        except Exception as e:
            traceback.print_exc()
            print(f"第 {i} 轮失败: {e}")
            break



if __name__ == "__main__":
    run()
