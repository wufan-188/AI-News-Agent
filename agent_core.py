import os
import pandas as pd
from langchain_chroma import Chroma
from langchain_community.chat_models import ChatZhipuAI
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import DataFrameLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from config import Config
from logger import logger
from exceptions import ConfigError, AgentExecutionError

class NewsClassifyAgent:
    def __init__(self):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        from config import Config  
        config_obj = Config()
        self.config = {
            "input_csv": config_obj.INPUT_CSV,
            "output_csv": config_obj.OUTPUT_CSV,
            "chunk_size": 500,  
            "chunk_overlap": 50,
            "retrieve_k": 3,     # 检索top-k数量，可调整
            "categories": ["技术突破", "国内动态", "国外动态"],  # 你的分类列表
            "llm_model": "glm-4",  # 模型名
            "llm_api_key": config_obj.ZHIPU_API_KEY,  # 从环境变量读取的API Key
            "MODEL_NAME": config_obj.MODEL_NAME,
            "CHROMA_PATH": config_obj.CHROMA_PATH
        }

        try:
            if not self.config["llm_api_key"]:
                raise ValueError("ZHIPU_API_KEY 未配置，请在.env文件中设置")
        except ValueError as e:
            logger.error(f"配置校验失败: {str(e)}")
            raise ConfigError(str(e))
        
        
        self.raw_df = None
        self.split_docs = None
        self.vector_db = None
        self.classify_chain = None
        logger.info("NewsClassifyAgent 初始化完成（适配旧代码结构）")
    

    def _load_data(self):
        """加载标准化数据"""
        try:
            input_path = os.path.join(self.base_dir, self.config.INPUT_CSV)
            df = pd.read_csv(input_path, encoding="utf-8-sig")
            logger.info(f"成功加载数据，共 {len(df)} 条新闻")
            return df
        except Exception as e:
            logger.error(f"加载数据失败: {str(e)}", exc_info=True)
            raise AgentExecutionError(f"加载数据失败: {str(e)}")
    
    def _load_and_split_data(self):
        """私有方法：加载CSV数据并完成文本分块（内部调用）"""
        input_path = os.path.join(self.base_dir, self.config["input_csv"])
        self.raw_df = pd.read_csv(input_path)
        print(f"加载数据完成，共{len(self.raw_df)}条新闻")

        # 加载DataFrame为文档对象
        loader = DataFrameLoader(self.raw_df, page_content_column="文章正文_摘要")
        documents = loader.load()

        # 文本分块配置
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config["chunk_size"],
            chunk_overlap=self.config["chunk_overlap"],
            length_function=len
        )
        self.split_docs = text_splitter.split_documents(documents)
        print(f"文本分块完成：原始{len(documents)}条 → 分块后{len(self.split_docs)}段")
        return self.split_docs
    
    def _build_vector_store(self):
        """构建/增量更新向量库"""
        try:
            chroma_path = os.path.join(self.base_dir, self.config["CHROMA_PATH"])
            embedding_model = HuggingFaceEmbeddings(model_name=self.config["MODEL_NAME"])
            
            if os.path.exists(chroma_path):
                self.vector_db = Chroma(
                    persist_directory=chroma_path,
                    embedding_function=embedding_model, 
                    collection_name="news_collection"
                )
                self.vector_db.add_documents(documents=self.split_docs)
                logger.info("向量库已存在，完成增量数据更新")
            else:
                self.vector_db = Chroma.from_documents(
                    documents=self.split_docs,
                    embedding=embedding_model,
                    persist_directory=chroma_path,
                    collection_name="news_collection"
                )
                logger.info("全新向量库构建完成并持久化")
            return self.vector_db
        except Exception as e:
            logger.error(f"构建向量库失败: {str(e)}", exc_info=True)
            raise AgentExecutionError(f"构建向量库失败: {str(e)}")
    
    def _build_classify_chain(self):
        """构建LCEL分类链，解决检索失效问题"""
        # 初始化检索器
        retriever = self.vector_db.as_retriever(search_kwargs={"k": self.config["retrieve_k"]})

        # 格式化检索文档，适配大模型输入
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        # 约束化提示词模板，保证输出格式统一
        prompt = PromptTemplate.from_template("""
        你是专业的新闻分类助手，严格遵守以下规则：
        1. 仅从指定分类中选择一个作为结果：{categories}
        2. 参考内容仅作为辅助依据，最终以新闻标题核心语义为准
        3. 仅输出分类名称，无任何多余文字、解释、标点

        参考内容：{context}
        新闻标题：{title}
        分类结果：
        """).partial(categories=", ".join(self.config["categories"]))

        # 初始化模型
        model = ChatZhipuAI(
            model=self.config["llm_model"],
            api_key=self.config["llm_api_key"],
            temperature=0  # 关闭随机性，保证分类结果稳定
        )

        # 标准LCEL链结构
        self.classify_chain = (
                RunnablePassthrough()
                | {
                    "context": RunnableLambda(lambda x: x["title"]) | retriever | format_docs,
                    "title": RunnableLambda(lambda x: x["title"])
                }
                | prompt
                | model
                | StrOutputParser()
        )
        print("分类推理链构建完成")
        return self.classify_chain

    def batch_classify(self):
        """公共方法：批量执行新闻分类并导出结果文件"""
        # 前置校验
        if not self.classify_chain or self.raw_df is None:
            raise ValueError("流程未初始化，请先调用run()方法执行全流程")

        # 构造批量输入数据
        batch_inputs = [{"title": str(row["文章标题"])} for _, row in self.raw_df.iterrows()]

        try:
            # 批量调用大模型分类
            classify_results = self.classify_chain.batch(batch_inputs)
            print(f"批量分类完成，成功处理 {len(classify_results)} 条数据")

            # 拼接结果并导出CSV
            output_path = os.path.join(self.base_dir, self.config["output_csv"])
            self.raw_df["分类结果"] = classify_results
            self.raw_df.to_csv(output_path, index=False, encoding="utf-8-sig")
            print(f"分类结果已导出至：{output_path}")
            return self.raw_df

        except Exception as e:
            logger.error(f"批量分类执行失败，错误信息：{str(e)}", exc_info=True)
            raise AgentExecutionError(f"批量分类执行失败: {str(e)}")
    
    def run(self):
        logger.info("开始执行新闻处理全流程（智谱模型）")
        try:
            # 1. 加载数据+文本分块
            self._load_and_split_data()  
            # 2. 构建/增量更新向量库
            self._build_vector_store()
            # 3. 构建分类链
            self._build_classify_chain()
            # 4. 批量分类
            classified_df = self.batch_classify()
            # 5. 保存结果
            logger.info("新闻分类全流程执行完成")
            return classified_df
        except Exception as e:
            logger.error(f"全流程执行失败: {str(e)}", exc_info=True)
            raise AgentExecutionError(f"全流程执行失败: {str(e)}")