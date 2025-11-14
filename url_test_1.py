from dotenv import load_dotenv

from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model(
    'gpt-4.1-mini'
)

message = {
    'role': 'user',
    'content': [
        {'type': 'text', 'text': 'compare the both image are they same thing ?'},
        {'type': 'image', 'url': "https://cdn.onbuy.com/product/a005e7c54d534c389ce6548d039690b9/500-500/pjzb2ms.jpg" },
        {'type': 'image', 'url': "https://cdn.onbuy.com/product/9ce26652486b412e8bb2b3d86bdad87c/500-500/pfbp8mf.jpg" }
    ]
}

response = model.invoke([message])

print(response)