from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_core.messages import ToolMessage

load_dotenv()


def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=0.7,
    )


def basic_chat_example():
    llm = get_llm()
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="What is LangChain?")
    ]
    response = llm.invoke(messages)
    print(f"Question: What is LangChain?")
    print(f"Response: {response.content}\n")


def prompt_template_example():
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that explains concepts in simple terms."),
        ("human", "Explain {concept} in one sentence.")
    ])
    chain = prompt | llm
    concept = "API"
    result = chain.invoke({"concept": concept})
    print(f"Response: {result.content}\n")


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"The weather in {city} is sunny, 25°C"


def agents_example():
    llm = get_llm()
    agent = create_agent(
        model=llm,
        tools=None,
        system_prompt="You are a helpful assistant. Be concise and accurate."
    )
    
    response = agent.invoke({"messages": [{"role": "user", "content": "What is LangChain?"}]})
    # Extract the last message (agent's response) content
    agent_message = response["messages"][-1].content
    print(f"Agent response: {agent_message}\n")


def tools_example():
    llm = get_llm()
    agent = create_agent(
        model=llm,
        tools=[get_weather],
        system_prompt="You are a helpful assistant."
    )
    
    response = agent.invoke({"messages": [{"role": "user", "content": "What's the weather in Paris?"}]})
    agent_message = response["messages"][-1].content
    print(f"Agent response: {agent_message}\n")


def memory_example():
    llm = get_llm()
    agent = create_agent(
        model=llm,
        tools=None,
        system_prompt="You are a helpful assistant."
    )
    
    # First message - agent remembers this
    response1 = agent.invoke({"messages": [{"role": "user", "content": "My name is Alice"}]})
    
    # Second message - agent uses memory from previous conversation
    messages = response1["messages"] + [{"role": "user", "content": "What's my name?"}]
    response2 = agent.invoke({"messages": messages})
    
    agent_message = response2["messages"][-1].content
    print(f"Agent response: {agent_message}\n")


def guardrails_example():
    from pydantic import BaseModel, Field
    
    class PersonInfo(BaseModel):
        """Information about a person"""
        name: str = Field(description="Person's name")
        age: int = Field(description="Person's age", gt=0, lt=150)
        city: str = Field(description="City where person lives")
    
    llm = get_llm()
    structured_llm = llm.with_structured_output(PersonInfo)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Extract person information from the user's message. Return only valid data."),
        ("human", "{input}")
    ])
    
    chain = prompt | structured_llm
    result = chain.invoke({"input": "I'm John, 125 years old, living in New York"})
    
    print(f"Guardrails ensure structured output:")
    print(f"Name: {result.name}, Age: {result.age}, City: {result.city}\n")


def main():
    # basic_chat_example()
    # prompt_template_example()
    # agents_example()
    # tools_example()
    # memory_example()
    guardrails_example()


if __name__ == "__main__":
    main()

