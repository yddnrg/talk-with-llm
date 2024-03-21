import os, sys

now_dir = os.getcwd()
sys.path.append(now_dir)
sys.path.append(os.path.join(now_dir, "GPT_SoVITS"))
os.environ["OPENAI_API_KEY"] = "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"
os.environ["SERPAPI_API_KEY"] = "9200796cba4b2569d70549a440e2ee16c690401256613ec3cdeffc46edb47652"

from Inference.TTS import tts, play_wav
from flask import Flask, request, Response, jsonify, stream_with_context, send_file
from flask_httpauth import HTTPBasicAuth

from operator import itemgetter

from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import ChatOpenAI
from BaichuanChatModel import BaichuanChatModel

app = Flask(__name__)


class Conversation:

    def __init__(self, template):
        self.model = BaichuanChatModel()

        # self.model = ChatOpenAI(streaming=True, max_tokens=2048)

        self.memory = ConversationBufferMemory(return_messages=True)

        self.prompt = ChatPromptTemplate.from_messages(template)

        self.chain = (
                RunnablePassthrough.assign(
                    history=RunnableLambda(self.memory.load_memory_variables) | itemgetter("history")
                )
                | self.prompt
                | self.model
        )

        self.data = {'cha_name': '胡桃(测试)', 'character_emotion': 'default',
                     'text': 'response_text',
                     'text_language': '多语种混合', 'batch_size': 10, 'speed': 1, 'top_k': 6, 'top_p': 0.8,
                     'temperature': 0.8,
                     'stream': 'False', 'save_temp': 'True'}
        self.history = []

    def user(self, user_message, history):
        self.history = history + [[user_message, None]]
        return "", self.history

    def file(self, file, history):
        self.history = history + [[file.name, None]]
        return self.history

    def bot_stream(self, history):
        ret = self.chain.stream({"query": history[-1][0]})
        self.history[-1][1] = ""
        for token in ret:
            self.history[-1][1] += token.content
            yield self.history

    def baichuan_bot_stream(self, history):
        ret = self.chain.stream({"query": history[-1][0]})
        self.history[-1][1] = ""
        for token in ret:
            new_content = token.content[len(self.history[-1][1]):]
            self.history[-1][1] = token.content
            yield new_content

    def bot(self, history):
        ret = self.chain.invoke({"query": history[-1][0]})
        self.history[-1][1] = ret
        return ret

    def read_aloud(self, text):
        self.data['text'] = text
        play_wav(tts(self.data))
