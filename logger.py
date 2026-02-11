import logging
from logging.handlers import TimedRotatingFileHandler
import os
from config import Config

def setup_logger(name="news_agent", log_file="logs/app.log"):
    # 确保日志目录存在
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, Config.LOG_LEVEL))
    
    # 避免重复添加处理器
    if logger.handlers:
        return logger
    
    # 格式化器
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件处理器（按天轮转）
    file_handler = TimedRotatingFileHandler(
        log_file,
        when="D",  # 按天轮转
        backupCount=7,  # 保留7天的日志
        encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger

# 初始化全局日志实例
logger = setup_logger()