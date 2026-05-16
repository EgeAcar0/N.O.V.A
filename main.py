import asyncio
import base64
import json
import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google.genai import types

from gemini_live import GeminiLive

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
# Yeni nesil modellerden birini kullanmanız tavsiye edilir
MODEL = os.getenv("MODEL", "gemini-2.0-flash-exp")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")

@app.get("/")
async def root():
    return FileResponse("frontend/index.html")


def enable_sleep_mode() -> str:
    """Uyku modunu aktifleştirir ve sistemi bekleme moduna alır."""
    logger.info("N.O.V.A. sistem uyku moduna geçiyor...")
    # Buraya isterseniz WebSocket'i kapatacak veya arayüze "uyuyor" sinyali gönderecek bir kod ekleyebilirsiniz.
    return "Sistem başarıyla uyku moduna alındı patron."

# Tool'un Gemini formatında şeması
sleep_tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="enable_sleep_mode",
            description="Kullanıcı kapan, uyu, görüşürüz veya beklemede kal dediğinde sistemi uyku moduna alır."
        )
    ]
)

# --- 1. FONKSİYON (TOOL) TANIMLAMASI ---
def get_weather(city: str) -> str:
    """Belirtilen şehrin hava durumunu getirir."""
    logger.info(f"Fonksiyon çağrıldı: get_weather({city})")
    mock_data = {
        "İstanbul": "Güneşli, 22 derece", 
        "Ankara": "Bulutlu, 15 derece",
        "İzmir": "Sıcak, 30 derece"
    }
    return mock_data.get(city.capitalize(), f"{city} için hava durumu bilgisi bulunamadı, ama muhtemelen güzeldir.")

# Tool'un Gemini formatında şeması
weather_tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="get_weather",
            description="Kullanıcının sorduğu şehrin hava durumunu getirir.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "city": types.Schema(type=types.Type.STRING, description="Şehir adı, örn: İstanbul")
                },
                required=["city"]
            )
        )
    ]
)

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket bağlantısı kabul edildi")

    audio_input_queue = asyncio.Queue()
    video_input_queue = asyncio.Queue()
    text_input_queue = asyncio.Queue()

    async def audio_output_callback(data):
        await websocket.send_bytes(data)

    async def audio_interrupt_callback():
        pass

    # GeminiLive sınıfına tools ve tool_mapping parametrelerini gönderiyoruz
    gemini_client = GeminiLive(
        api_key=GEMINI_API_KEY, 
        model="gemini-3.1-flash-live-preview",  # MODEL ADINI BURADA DEĞİŞTİRDİK
        input_sample_rate=16000,
        tools=[sleep_tool], # UYKU MODU FONKSİYONUNU VERDİK
        tool_mapping={"enable_sleep_mode": enable_sleep_mode}
    )

    async def receive_from_client():
        try:
            while True:
                message = await websocket.receive()

                if message.get("bytes"):
                    await audio_input_queue.put(message["bytes"])
                elif message.get("text"):
                    text = message["text"]
                    try:
                        payload = json.loads(text)
                        # Frontend'den gelen base64 ekran görüntülerini yakalıyoruz
                        if isinstance(payload, dict) and payload.get("type") == "image":
                            image_data = base64.b64decode(payload["data"])
                            await video_input_queue.put(image_data)
                            continue
                    except json.JSONDecodeError:
                        pass
                    
                    # Normal metin ise metin kuyruğuna at
                    await text_input_queue.put(text)
        except WebSocketDisconnect:
            logger.info("WebSocket koptu")
        except Exception as e:
            logger.error(f"Client hatası: {e}")

    receive_task = asyncio.create_task(receive_from_client())

    try:
        async for event in gemini_client.start_session(
            audio_input_queue=audio_input_queue,
            video_input_queue=video_input_queue,
            text_input_queue=text_input_queue,
            audio_output_callback=audio_output_callback,
            audio_interrupt_callback=audio_interrupt_callback,
        ):
            if event:
                await websocket.send_json(event)
    except Exception as e:
        logger.error(f"Gemini session hatası: {e}")
    finally:
        receive_task.cancel()
        try:
            await websocket.close()
        except:
            pass

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)