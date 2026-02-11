import os
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict

# 导入封装好的Agent
from agent_core import NewsClassifyAgent

# ===================== 服务初始化 =====================
app = FastAPI(
    title="AI新闻分类Agent服务",
    description="提供新闻自动处理全流程的RESTful接口，支持一键运行、结果查询与统计",
    version="1.0.0",
    docs_url=None,    
    redoc_url="/redoc"
)

# 跨域配置，支持外部调用
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===================== 响应模型定义 =====================
class RunResponse(BaseModel):
    status: str
    message: str
    data: Dict = {}

class ClassifyResultItem(BaseModel):
    文章标题: str
    文章正文_摘要: str
    分类结果: str

class ClassifyStatItem(BaseModel):
    分类名称: str
    新闻数量: int

# ===================== 核心业务接口 =====================
@app.post("/agent/run", response_model=RunResponse, summary="一键运行Agent全流程")
async def run_agent():
    """
    触发新闻分类全流程：
    1. 加载标准化数据
    2. 构建/加载向量库
    3. 批量新闻分类
    4. 导出结果至CSV文件
    """
    try:
        # 延迟初始化，避免服务启动阻塞
        agent = NewsClassifyAgent()
        agent.run()
        return RunResponse(
            status="success",
            message="全流程执行完成，结果已保存至 classified_articles.csv"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"执行失败：{str(e)}"
        )

@app.get("/agent/results", response_model=List[ClassifyResultItem], summary="获取全部分类结果")
async def get_classify_results():
    """读取并返回所有新闻的分类结果(JSON格式)"""
    agent = NewsClassifyAgent()
    result_path = os.path.join(agent.base_dir, agent.config["output_csv"])
    
    if not os.path.exists(result_path):
        raise HTTPException(status_code=404, detail="请先调用 /agent/run 生成结果")
    
    try:
        df = pd.read_csv(result_path, encoding="utf-8-sig")
        return df.to_dict("records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"读取文件失败：{str(e)}")

@app.get("/agent/stats", response_model=List[ClassifyStatItem], summary="获取分类数量统计")
async def get_classify_stats():
    """统计各分类下的新闻条数"""
    agent = NewsClassifyAgent()
    result_path = os.path.join(agent.base_dir, agent.config["output_csv"])
    
    if not os.path.exists(result_path):
        raise HTTPException(status_code=404, detail="请先调用 /agent/run 生成结果")
    
    try:
        df = pd.read_csv(result_path, encoding="utf-8-sig")
        stats = df["分类结果"].value_counts().reset_index()
        stats.columns = ["分类名称", "新闻数量"]
        return stats.to_dict("records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"统计数据失败：{str(e)}")

# ===================== 服务启动入口 =====================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)