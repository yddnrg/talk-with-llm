import os, sys
now_dir = os.getcwd()
sys.path.append(now_dir)
sys.path.append(os.path.join(now_dir, "GPT_SoVITS"))


from Inference.TTS import tts, play_wav
from langchain import OpenAI, ConversationChain, LLMChain, PromptTemplate
from langchain.memory import ConversationBufferWindowMemory
import os
os.environ["OPENAI_API_KEY"] = "此处填写自己的api key"
os.environ["SERPAPI_API_KEY"] = "此处填写自己的api key"

if __name__ == '__main__':
    template = """Assistant is a large language model trained by OpenAI.

    Assistant is designed to be able to assist with a wide range of tasks, from answering simple questions to providing in-depth explanations and discussions on a wide range of topics. As a language model, Assistant is able to generate human-like text based on the input it receives, allowing it to engage in natural-sounding conversations and provide responses that are coherent and relevant to the topic at hand.

    Assistant is constantly learning and improving, and its capabilities are constantly evolving. It is able to process and understand large amounts of text, and can use this knowledge to provide accurate and informative responses to a wide range of questions. Additionally, Assistant is able to generate its own text based on the input it receives, allowing it to engage in discussions and provide explanations and descriptions on a wide range of topics.

    Overall, Assistant is a powerful tool that can help with a wide range of tasks and provide valuable insights and information on a wide range of topics. Whether you need help with a specific question or just want to have a conversation about a particular topic, Assistant is here to assist.

    {history}
    Human: {human_input}
    Assistant:"""

    prompt = PromptTemplate(
        input_variables=["history", "human_input"],
        template=template
    )

    chatgpt_chain = LLMChain(
        llm=OpenAI(temperature=0),
        prompt=prompt,
        verbose=True,
        memory=ConversationBufferWindowMemory(k=2),
    )
    data = {'cha_name': '胡桃(测试)', 'character_emotion': 'default',
            'text': 'response_text',
            'text_language': '多语种混合', 'batch_size': 10, 'speed': 1, 'top_k': 6, 'top_p': 0.8,
            'temperature': 0.8,
            'stream': 'False', 'save_temp': 'True'}

    while True:
        print("\n")
        text = input("请输入内容：")
        if text == "拜拜":
            print("Assistant: 再见！")
            data['text'] = '再见'
            play_wav(tts(data))
            break
        response_text = chatgpt_chain.predict(human_input=text)
        print(response_text)
        data['text'] = response_text
        play_wav(tts(data))
