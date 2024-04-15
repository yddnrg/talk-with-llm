import soundfile as sf
from flask import Flask, request, Response, jsonify, stream_with_context, send_file
import io
import urllib.parse
import tempfile
import hashlib, json
import os, sys
from Chat.chat import Conversation
from langchain_core.prompts import MessagesPlaceholder
from Inference.load_infer_info import load_character, character_name, get_wav_from_text_api, models_path, \
    update_character_info
from flask_cors import CORS
import ffmpeg
import redis

now_dir = os.getcwd()
sys.path.append(now_dir)
sys.path.append(os.path.join(now_dir, "GPT_SoVITS"))

# 将当前文件所在的目录添加到 sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__)

CORS(app)

# 存储临时文件的字典
temp_files = {}


# 用于防止重复请求
def generate_file_hash(*args):
    """生成基于输入参数的哈希值，用于唯一标识一个请求"""
    hash_object = hashlib.md5()
    for arg in args:
        hash_object.update(str(arg).encode())
    return hash_object.hexdigest()


# 从配置文件读取配置
config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
enable_auth = False
USERS = {}
template = [("system",
             "你是一个面试官，现在你需要与用户开始一场面试，用户在对话中可能会给你提供一些资料，但为了使得对话更加真实，不要在你的回复中体现你收到了资料，"),
            MessagesPlaceholder(variable_name="history"), ("human", "{input}{retrieve_results}")]

conv_list = []
r = redis.Redis(host="localhost", port="6333")
keys = r.scan_iter("message_store:*")
for key in keys:
    conv_list.append(Conversation(template, key.decode()))

if os.path.exists(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        _config = json.load(f)
        tts_port = _config.get("tts_port", 5000)
        default_batch_size = _config.get("batch_size", 1)


def get_conv(session_id):
    for conv in conv_list:
        if conv.session_id == session_id:
            return conv
    conv = Conversation(template, session_id)
    conv_list.append(conv)
    return conv


def del_conv(session_id):
    for conv in conv_list:
        if conv.session_id == session_id:
            conv.clear()
            conv_list.remove(conv)
            return


@app.route('/character_list', methods=['GET'])
def character_list():
    return jsonify(update_character_info()['characters_and_emotions'])


@app.route('/tts', methods=['GET', 'POST'])
def tts():
    global character_name
    global models_path

    # 尝试从JSON中获取数据，如果不是JSON，则从查询参数中获取
    if request.is_json:
        data = request.json
    else:
        data = request.args

    text = urllib.parse.unquote(data.get('text', ''))
    cha_name = data.get('cha_name', None)
    expected_path = os.path.join(models_path, cha_name) if cha_name else None

    # 检查cha_name和路径
    if cha_name and cha_name != character_name and expected_path and os.path.exists(expected_path):
        character_name = cha_name
        print(f"Loading character {character_name}")
        load_character(character_name)
    elif expected_path and not os.path.exists(expected_path):
        return jsonify({"error": f"Directory {expected_path} does not exist. Using the current character."}), 400

    text_language = data.get('text_language', '多语种混合')
    try:
        batch_size = int(data.get('batch_size', default_batch_size))
        speed_factor = float(data.get('speed', 1.0))
        top_k = int(data.get('top_k', 6))
        top_p = float(data.get('top_p', 0.8))
        temperature = float(data.get('temperature', 0.8))
    except ValueError:
        return jsonify({"error": "Invalid parameters. They must be numbers."}), 400
    stream = data.get('stream', 'False').lower() == 'true'
    save_temp = data.get('save_temp', 'False').lower() == 'true'
    character_emotion = data.get('character_emotion', 'default')

    params = {
        "text": text,
        "text_language": text_language,
        "batch_size": batch_size,
        "speed_factor": speed_factor,
        "top_k": top_k,
        "top_p": top_p,
        "temperature": temperature,
        "character_emotion": character_emotion,
        "stream": stream
    }

    request_hash = generate_file_hash(text, text_language, top_k, top_p, temperature, character_emotion, character_name)
    if stream == False:
        if save_temp:
            if request_hash in temp_files:
                return send_file(temp_files[request_hash], mimetype='audio/wav')
            else:
                gen = get_wav_from_text_api(**params)
                sampling_rate, audio_data = next(gen)
                temp_file_path = tempfile.mktemp(suffix='.wav')
                with open(temp_file_path, 'wb') as temp_file:
                    sf.write(temp_file, audio_data, sampling_rate, format='wav')
                temp_files[request_hash] = temp_file_path
                return send_file(temp_file_path, mimetype='audio/wav')
        else:
            gen = get_wav_from_text_api(**params)
            sampling_rate, audio_data = next(gen)
            wav = io.BytesIO()
            sf.write(wav, audio_data, sampling_rate, format="wav")
            wav.seek(0)
            return Response(wav, mimetype='audio/wav')
    else:
        gen = get_wav_from_text_api(**params)
        return Response(stream_with_context(gen), mimetype='audio/wav')


@app.route('/chat', methods=['POST'])
def chat():
    data = request.json

    history = data.get('history', [])
    session_id = data.get('session_id')
    conv = get_conv(session_id)

    for pair in history:
        pair[0] = urllib.parse.unquote(pair[0])
        pair[1] = urllib.parse.unquote(pair[1])

    history[-1][1] = ""
    conv.history = history
    return Response(conv.bot_stream(history), mimetype='text/plain')


@app.route('/upload_file', methods=['POST'])
def upload_file():
    files = request.files
    file_storage = files['doc']
    filename = file_storage.filename
    file_storage.save(filename)

    session_id = request.form.get('session_id')
    conv = get_conv(session_id)
    conv.file(filename)

    os.remove(filename)

    return Response("already get file", mimetype='text/plain')


@app.route('/save_chat', methods=['POST'])
def save_chat():
    data = request.json

    history = data.get('history', [])
    session_id = data.get('session_id')
    conv = get_conv(session_id)

    for pair in history:
        pair[0] = urllib.parse.unquote(pair[0])
        pair[1] = urllib.parse.unquote(pair[1])

    conv.memory.save_context({"input": history[-1][0]}, {"output": history[-1][1]})
    return history[-1][1]


@app.route('/redis_chat', methods=['GET'])
def redis_chat():
    data = request.args

    session_id = data.get('session_id')
    conv = get_conv(session_id)

    return conv.history


@app.route('/all_redis_chat', methods=['GET'])
def all_redis_chat():
    response = []
    for conv in conv_list:
        response.append([conv.session_id, conv.history])

        return response


@app.route('/asr', methods=['POST'])
def asr():
    files = request.files
    file_storage = files['audio']
    file_storage.save("input.wav")
    ffmpeg.input("input.wav").output("input.mp3").run()
    os.remove("input.wav")
    ffmpeg.input("input.mp3").output("input.wav").run()
    os.remove("input.mp3")

    session_id = request.form.get('session_id')
    audio = "input.wav"
    conv = get_conv(session_id)

    audio_text = conv.listen(audio)

    return audio_text


@app.route('/delete_chat', methods=['POST'])
def delete_chat():
    data = request.json

    session_id = data.get('session_id')

    del_conv(session_id)

    return Response("already delete", mimetype='text/plain')


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=tts_port)
