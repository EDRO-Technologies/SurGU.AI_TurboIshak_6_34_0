import whisper
import librosa
import os
import tempfile

class VoiceRecognition:
    def __init__(self):
        self.model = None
        self.load_model()
    
    def load_model(self):
        try:
            print("Загрузка модели Whisper...")
            self.model = whisper.load_model("small")
        except Exception as e:
            print(f"Ошибка загрузки модели Whisper: {e}")
            self.model = None
    
    def transcribe_audio(self, audio_path):
        if not self.model:
            return None, "Модель распознавания речи не загружена"
        
        if not os.path.exists(audio_path):
            return None, f"Файл {audio_path} не найден"
        
        try:
            audio, sr = librosa.load(audio_path, sr=16000, mono=True)

            result = self.model.transcribe(audio, language="ru")
            transcribed_text = result["text"].strip()

            return transcribed_text, None
            
        except Exception as e:
            print(f"Ошибка транскрипции: {e}")
            return None, str(e)
    
    def transcribe_audio_file(self, audio_file):
        if not self.model:
            return None, "Модель распознавания речи не загружена"
        
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_file:
                audio_file.save(temp_file.name)
                temp_path = temp_file.name

            transcribed_text, error = self.transcribe_audio(temp_path)

            try:
                os.unlink(temp_path)
            except:
                pass
            
            return transcribed_text, error
            
        except Exception as e:
            print(f"Ошибка обработки аудиофайла: {e}")
            return None, str(e)

voice_recognizer = VoiceRecognition()
