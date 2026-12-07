
from dotenv import load_dotenv
import os

from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage


# --------------------------------------------------
# 1. Load Environment Variables
# --------------------------------------------------

load_dotenv()

model_name = os.getenv("MODEL_NAME")
model_provider = os.getenv("MODEL_PROVIDER")


# --------------------------------------------------
# 2. Define Tools
# --------------------------------------------------

@tool
def add(a: float, b: float) -> float:
    """Add two numbers and return the sum."""
    return a + b


@tool
def sub(a: float, b: float) -> float:
    """Subtract second number from first number."""
    return a - b


@tool
def mul(a: float, b: float) -> float:
    """Multiply two numbers and return the result."""
    return a * b


# Register all tools
tools = [add, sub, mul]


# --------------------------------------------------
# 3. Initialize LLM
# --------------------------------------------------

llm = init_chat_model(
    f"{model_provider}:{model_name}",
    temperature=0.2,
    max_tokens=1000
)


# --------------------------------------------------
# 4. Create Agent
# --------------------------------------------------

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="""
    You are a helpful mathematical assistant.

    You have three tools:
    1. add - Addition
    2. sub - Subtraction
    3. mul - Multiplication

    Instructions:
    - Understand the user's mathematical question.
    - Select the appropriate tool.
    - Always use the tools for calculations.
    - Return the final answer with a clear explanation.
    """
)


# --------------------------------------------------
# 5. Invoke Agent
# --------------------------------------------------

if __name__ == "__main__":

    question = input("Enter your question: ")

    response = agent.invoke({
        "messages": [
            HumanMessage(content=question)
        ]
    })

    print("\nAgent Response:")
    print(response)
