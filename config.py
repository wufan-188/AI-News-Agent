import os
from dotenv import load_dotenv

load_dotenv()  # 加载.env文件

class Config:
    # 模型配置
    MODEL_NAME = os.getenv("MODEL_NAME", "all-MiniLM-L6-v2")
    ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY")  # 模型API Key
    # 向量库路径
    CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma_news_db")
    # 输入输出文件
    INPUT_CSV = os.getenv("INPUT_CSV", "standard_articles.csv")
    OUTPUT_CSV = os.getenv("OUTPUT_CSV", "classified_articles.csv")
    # API配置
    API_HOST = os.getenv("API_HOST", "0.0.0.0")
    API_PORT = int(os.getenv("API_PORT", 8000))
    # 日志级别
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

    # 校验必填配置
    def validate(self):
        if not self.ZHIPU_API_KEY:
            raise ValueError("ZHIPU_API_KEY 未配置，请在.env文件中设置")
        if not os.getenv("INPUT_CSV"):
            raise ValueError("INPUT_CSV 未配置，请在.env文件中设置")