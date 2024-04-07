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

from langchain.memory import ConversationSummaryBufferMemory
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAI
# from BaichuanChatModel import BaichuanChatModel
from funasr import AutoModel
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.retrievers import EnsembleRetriever
from langchain_community.chat_message_histories import RedisChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

app = Flask(__name__)

SUMMARIZER_TEMPLATE = """
请将以下内容逐步概括所提供的对话内容，并将新的概括添加到之前的概括中，形成新的概括。

EXAMPLE
Current summary:
Human询问AI对人工智能的看法。AI认为人工智能是一种积极的力量。

New lines of conversation:
Human：为什么你认为人工智能是一种积极的力量？
AI：因为人工智能将帮助人类发挥他们的潜能。

New summary:
Human询问AI对人工智能的看法。AI认为人工智能是一种积极的力量，因为它将帮助人类发挥他们的潜能。
END OF EXAMPLE

Current summary:
{summary}

New lines of conversation:
{new_lines}

New summary:"""

SUMMARY_PROMPT = PromptTemplate(
    input_variables=["summary", "new_lines"], template=SUMMARIZER_TEMPLATE
)


class Conversation:
    # chat_model = BaichuanChatModel()

    chat_model = ChatOpenAI(streaming=True, max_tokens=2048)

    ASR_model = AutoModel(model="Chat/paraformer-zh", model_revision="v2.0.4",
                          vad_model="fsmn-vad", vad_model_revision="v2.0.4",
                          punc_model="ct-punc-c", punc_model_revision="v2.0.4",
                          # spk_model="cam++", spk_model_revision="v2.0.2",
                          )

    def __init__(self, template, session_id):

        self.memory = ConversationSummaryBufferMemory(
            # chat_memory=RedisChatMessageHistory(session_id, url="redis://localhost:6379"),
            llm=OpenAI(),
            prompt=SUMMARY_PROMPT,
            max_token_limit=200,
            return_messages=True
        )

        self.memory.prune()

        self.prompt = ChatPromptTemplate.from_messages(template)

        self.chain = (
                RunnablePassthrough.assign(
                    history=RunnableLambda(self.memory.load_memory_variables) | itemgetter("history"),
                    retrieve_results=itemgetter("input") | RunnableLambda(self.retrieve)
                )
                | self.prompt
                | RunnableLambda(self.print_res)
                | Conversation.chat_model
        )

        self.data = {'cha_name': '胡桃(测试)', 'character_emotion': 'default',
                     'text': 'response_text',
                     'text_language': '多语种混合', 'batch_size': 10, 'speed': 1, 'top_k': 6, 'top_p': 0.8,
                     'temperature': 0.8,
                     'stream': 'False', 'save_temp': 'True'}
        self.history = []
        self.retrieve_list = []
        self.retriever = None
        self.just_upload = False

    def get_message_history(self, session_id: str) -> RedisChatMessageHistory:
        redis_memory = RedisChatMessageHistory(session_id, url="redis://localhost:6379")
        return redis_memory

    def retrieve(self, question):
        if self.retriever and not self.just_upload:
            docs = self.retriever.invoke(question)
            res = ""
            for doc in docs:
                res += doc.page_content + "\n"
            return "。你可以选择性地参考以下内容，根据你的判断也可以不参考：" + res
        else:
            self.just_upload = False
            return ""

    def print_res(self, prompt):
        print(prompt)
        return prompt

    def user(self, user_message, history):
        self.history = history + [[user_message, None]]
        return "", self.history

    def file(self, file, history):
        self.just_upload = True
        loader = UnstructuredMarkdownLoader(file)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(docs)
        vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())
        # Retrieve and generate using the relevant snippets of the blog.
        self.retrieve_list.append(
            vectorstore.as_retriever(search_type="similarity_score_threshold", search_kwargs={"score_threshold": 0.5})
        )
        self.retriever = EnsembleRetriever(
            retrievers=self.retrieve_list, weights=[1 / len(self.retrieve_list) for _ in self.retrieve_list]
        )
        self.history = history + [[f"上传了文件{file}", None]]
        return self.history

    def bot_stream(self, history):
        # if self.just_upload:
        #     ret = self.chain_with_redis.stream(
        #         {"input": history[-1][0] + ",请你回复“已收到文件，你有什么想问的问题吗”"},
        #         config={"configurable": {"session_id": "foobar"}},
        #     )
        # else:
        #     ret = self.chain_with_redis.stream(
        #         {"input": history[-1][0], "retrieve_results": ""},
        #         config={"configurable": {"session_id": "foobar"}},
        #     )
        if self.just_upload:
            ret = self.chain.stream({"input": history[-1][0] + ",请你回复“已收到文件，你有什么想问的问题吗”"})
        else:
            ret = self.chain.stream({"input": history[-1][0], "retrieve_results": ""})
        self.history[-1][1] = ""
        for token in ret:
            self.history[-1][1] += token.content
            yield self.history

    def baichuan_bot_stream(self, history):
        if self.just_upload:
            ret = self.chain.stream({"input": history[-1][0] + ",请你回复“已收到文件，你有什么想问的问题吗”"})
        else:
            ret = self.chain.stream({"input": history[-1][0]})

        self.history[-1][1] = ""
        for token in ret:
            new_content = token.content[len(self.history[-1][1]):]
            self.history[-1][1] += new_content
            yield self.history

    def bot(self, history):
        if self.just_upload:
            ret = self.chain.stream({"input": history[-1][0] + ",请你回复“已收到文件，你有什么想问的问题吗”"})
        else:
            ret = self.chain.stream({"input": history[-1][0]})

        self.history[-1][1] = ret
        return ret

    def read_aloud(self, history):
        self.data['text'] = "。。" + history[-1][1]
        play_wav(tts(self.data))
        return None

    def listen(self, audio, history):
        user_message = Conversation.ASR_model.generate(input=audio,
                                                       batch_size_s=300,
                                                       hotword='魔搭')
        print(user_message[0]["text"])
        self.history = history + [[user_message[0]["text"], None]]
        return self.history
