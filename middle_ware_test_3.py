from typing import Any
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.messages import HumanMessage, SystemMessage, AIMessage

from dotenv import load_dotenv
from langgraph.runtime import Runtime
import time

load_dotenv()


class HooksDemo(AgentMiddleware):

    def __init__(self):
        super().__init__()
        self.start_time = 0.0

    def before_agent(self, state: AgentState, runtime: Runtime[None]) -> dict[str, Any] | None:
        self.start_time  = time.time()
        print('before_agent triggered')

    def before_model(self, state: AgentState, runtime: Runtime[None]) -> dict[str, Any] | None:
        print('before_model')

    def after_model(self, state: AgentState, runtime: Runtime[None]) -> dict[str, Any] | None:
        print('after_model')

    def after_agent(self, state: AgentState, runtime: Runtime[None]) -> dict[str, Any] | None:
        
        print('after_agent triggered', time.time() - self.start_time)


agent = create_agent('gpt-4.1-mini', middleware=[HooksDemo()])



response = agent.invoke({
    "messages": [
        SystemMessage('You are an AI assistance.'),
        HumanMessage("Who is the current pressident of US")
    ]
})


print(response['messages'][-1].content)