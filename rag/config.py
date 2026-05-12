import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    MONGO_URI: str = os.getenv("MONGO_URI", "")
    CHROMA_DB_DIR: str = os.getenv("CHROMA_DB_DIR", "./chroma_db")
    GLOBAL_CORPUS_DIR: str = os.getenv("GLOBAL_CORPUS_DIR", "./global_corpus")
    ALLOWED_EXTENSIONS: set = {"pdf"}
    MAX_FILE_SIZE_MB: int = int(os.getenv("MAX_FILE_SIZE_MB", "50"))

    def __init__(self):
        if not self.OPENROUTER_API_KEY:
            raise ValueError(
                "OPENROUTER_API_KEY is required. Please set it in your .env file."
            )
        if not self.MONGO_URI:
            raise ValueError(
                "MONGO_URI is required. Please set it in your .env file."
            )


config = Config()
