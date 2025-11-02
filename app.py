import os
from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain
from langchain.schema import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=0.7,
    )


def basic_chat_example():
    
    # Initialize the chat model
    llm = get_llm()
    
    # Simple chat
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="What is LangChain?")
    ]
    
    response = llm(messages)
    print(f"\nQuestion: What is LangChain?")
    print(f"Response: {response.content}\n")


def prompt_template_example():
    
    llm = get_llm()
    
    # Create a prompt template
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that explains concepts in simple terms."),
        ("human", "Explain {concept} in one sentence.")
    ])
    
    # Create a chain
    chain = LLMChain(llm=llm, prompt=prompt)
    
    # Run the chain
    concept =  "API"
    result = chain.run(concept=concept)
    print(f"Response: {result}\n")

def main():
    """Main function to run examples"""
    # basic_chat_example()
    # prompt_template_example()
        
    

if __name__ == "__main__":
    main()

