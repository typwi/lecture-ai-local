import os
import base64
import subprocess
import platform
from io import BytesIO
import uvicorn
from fastapi import FastAPI, Form, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from groq import Groq
from PIL import Image

PORT = int(os.getenv("PORT", 8000))
HOST_URL = f"http://localhost:{PORT}"

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")

storage = {}
LLM_CONTEXT_LIMIT = 20

SYSTEM_PROMPT = (
    "Ты — помощник-конспектер лекций. Твоя задача — запоминать данные и отвечать на вопросы.\n"
    "1. Если сообщение пользователя — это просто лекция (без вопроса), ответь: NO_QUESTION\n"
    "2. Если есть вопрос, ответь в формате:\n"
    "[Точная цитата вопроса]\n\n"
    "❗️ [Твой ответ: кратко и по делу]"
)


@app.get("/")
async def read_index():
    return FileResponse("static/index.html")


@app.get("/api/get_history")
async def get_history(user_id: int):
    if user_id not in storage:
        return {"messages": []}

    formatted_messages = []
    for msg in storage[user_id]:
        if msg["role"] == "user":
            formatted_messages.append({"role": "user", "content": msg["content"]})
        else:
            resp = msg["content"]
            ans = "Запись принята." if "NO_QUESTION" in resp else resp.split("❗️")[-1].strip()
            formatted_messages.append({"role": "assistant", "content": ans})

    return {"messages": formatted_messages}


@app.post("/api/process_text")
async def process_text(user_text: str = Form(...), user_id: int = Form(...), api_key: str = Form(...)):
    text = user_text.strip()
    if not text:
        return {"answer": "Текст пуст", "transcription": ""}

    if not api_key:
        return {"answer": "API ключ не предоставлен. Пожалуйста, введите ключ в настройках.", "transcription": ""}

    try:
        client = Groq(api_key=api_key)

        if user_id not in storage:
            storage[user_id] = []

        storage[user_id].append({"role": "user", "content": text})

        context_messages = storage[user_id][-LLM_CONTEXT_LIMIT:] if len(storage[user_id]) > LLM_CONTEXT_LIMIT else \
        storage[user_id]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + context_messages

        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
        )
        response_text = completion.choices[0].message.content

        storage[user_id].append({"role": "assistant", "content": response_text})
        main_answer = "Запись принята." if "NO_QUESTION" in response_text else response_text.split("❗️")[-1].strip()

        return {"transcription": text, "answer": main_answer}

    except Exception as e:
        print(f"Ошибка API: {e}")
        return {"answer": f"Ошибка соединения с нейросетью. Проверьте правильность API ключа.\nПодробности: {str(e)}",
                "transcription": ""}


@app.post("/api/process_image")
async def process_image(user_id: int = Form(...), file: UploadFile = File(...), api_key: str = Form(...)):
    if not api_key:
        return {"answer": "API ключ не предоставлен. Пожалуйста, введите ключ в настройках.", "transcription": ""}

    try:
        client = Groq(api_key=api_key)
        contents = await file.read()

        img = Image.open(BytesIO(contents))
        if img.mode != 'RGB':
            img = img.convert('RGB')

        img.thumbnail((1024, 1024))
        buffered = BytesIO()
        img.save(buffered, format="JPEG", quality=85)
        base64_image = base64.b64encode(buffered.getvalue()).decode('utf-8')

        completion = client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text",
                         "text": "Распознай весь текст на этом изображении. Выведи ТОЛЬКО распознанный текст, без своих комментариев. Если текста нет, напиши 'Текст не найден'."},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                    ],
                }
            ],
        )

        extracted_text = completion.choices[0].message.content.strip()

        if not extracted_text or "текст не найден" in extracted_text.lower():
            return {"answer": "На фото не удалось найти текст.", "transcription": ""}

        return await process_text(user_text=extracted_text, user_id=user_id, api_key=api_key)

    except Exception as e:
        print(f"Ошибка чтения фото: {e}")
        return {"answer": "Произошла ошибка при обработке изображения или неверный API ключ.", "transcription": ""}


@app.post("/api/clear_history")
async def clear_history(user_id: int = Form(...)):
    if user_id in storage:
        storage[user_id] = []
    return {"status": "success"}


def copy_to_clipboard(text: str):
    system = platform.system()
    try:
        if system == 'Darwin':
            subprocess.run('pbcopy', text=True, input=text, check=True)
        elif system == 'Windows':
            subprocess.run('clip', text=True, input=text, check=True)
    except Exception:
        pass


if __name__ == "__main__":
    copy_to_clipboard(HOST_URL)
    print("\n" + "=" * 55)
    print(" 🚀 ИИ-КОНСПЕКТЕР УСПЕШНО ЗАПУЩЕН!")
    print(f" 🌐 Ссылка: {HOST_URL} (скопирована в буфер!)")
    print(" 💡 Инструкция по получению ключа находится на сайте.")
    print("=" * 55 + "\n")
    uvicorn.run("main:app", host="0.0.0.0", port=PORT)