from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import create_retriever_tool

load_dotenv()


embeddings = OpenAIEmbeddings(model='text-embedding-3-large')

texts = [
    'Apple makes very good computers.',
    'I believe Apple is innovative!',
    'I love apples.',
    'I am a fan of Macbooks.',
    'I enjoy oranes.',
    'I like Lenovo Thinkpads',
    'I think pears taste very good.',
    'I enjoy oranges',
    'I hate bananas.',
    'I dislike raspberries',
    'I despise mangos.',
    'I love Linux',
    'I hate windows'
]



vectore_store = FAISS.from_texts(texts, embedding=embeddings)

# print(vectore_store.similarity_search('Apples are my favorite food.', k=7))
# print(vectore_store.similarity_search('What fruits does the person like?.', k=7))
# print(vectore_store.similarity_search('What fruits does the person hate?', k=7))


retriever = vectore_store.as_retriever(search_kwargs={'k': 3})
retriever_tool = create_retriever_tool(retriever, name='kb_search', description='Search the small product / fruit Knowledge base for information')


agent = create_agent(
    model='gpt-4.1-mini',
    tools=[retriever_tool],
    system_prompt=(
        "You are a helpful assistant. for qeustions about Macs, apples or laptops"
        "first call the kb_search tool to retrieve context, then answer succinctly. Maybe you have to use it multiple times before answering"
    )
)

result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "what three fruits does the person like and what three fruit does the person dislike?"
        }
    ]
})

# print(result)
print(result['messages'][-1].content)