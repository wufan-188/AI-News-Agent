import pandas as pd
import re
import os
from pydantic import BaseModel, Field, ValidationError
from typing import List, Dict, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_CLEANED_CSV = os.path.join(BASE_DIR, "cleaned_articles.csv")
OUTPUT_STANDARD_CSV = os.path.join(BASE_DIR, "standard_articles.csv")
ALLOWED_COLUMNS = ["公众号名称", "文章标题", "文章链接", "发布时间", "文章正文_摘要"]

# 打印路径用于排查
print("=" * 60)
print(f"脚本所在目录: {BASE_DIR}")
print(f"读取文件路径: {INPUT_CLEANED_CSV}")
print(f"输出文件路径: {OUTPUT_STANDARD_CSV}")
print("=" * 60)


def text_standardize(text: str) -> str:
    """文本最终标准化：去除特殊字符、多余空格、换行，适配Agent处理"""
    if pd.isna(text):
        return ""
    # 去除HTML标签
    text = re.sub(r"<.*?>", "", text)
    # 修复正则转义警告，使用原始字符串
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9，。！？：；\"\"''()（）、·\s]", "", text)
    # 替换多余换行/空格为单个空格
    text = re.sub(r"\n+|\s+", " ", text).strip()
    return text

# 定义Agent数据入参模型
class ArticleDataModel(BaseModel):
    公众号名称: str = Field(min_length=1, description="公众号名称非空")
    文章标题: str = Field(min_length=1, description="文章标题非空")
    文章链接: str = Field(min_length=5, description="链接需有效")
    发布时间: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}", description="发布时间格式：YYYY-MM-DD")
    文章正文_摘要: str = Field(min_length=10, description="正文/摘要至少10个字符")

def validate_and_standardize_data() -> pd.DataFrame:
    """
    核心逻辑：Pydantic强校验 + 文本标准化
    对公司清洗后的数据做二次校验，生成Agent可直接处理的标准数据
    """
    # 检查源文件是否存在
    if not os.path.exists(INPUT_CLEANED_CSV):
        raise FileNotFoundError(f"❌ 数据文件不存在！路径：{INPUT_CLEANED_CSV}\n请确认文件已放入脚本同级目录")
    
    # 读取数据并强制保留指定列
    df = pd.read_csv(INPUT_CLEANED_CSV, encoding="utf-8-sig")
    df = df.reindex(columns=ALLOWED_COLUMNS, fill_value="")
    print(f"📥 承接公司清洗后数据：{len(df)}条")
    
    # 存储校验通过的数据
    valid_data = []
    error_count = 0

    # 逐行校验+标准化
    for idx, row in df.iterrows():
        # 文本标准化处理
        row["文章标题"] = text_standardize(row["文章标题"])
        row["文章正文_摘要"] = text_standardize(row["文章正文_摘要"])
        row["公众号名称"] = text_standardize(row["公众号名称"])
        
        # Pydantic格式校验
        try:
            article = ArticleDataModel(
                公众号名称=row["公众号名称"],
                文章标题=row["文章标题"],
                文章链接=row["文章链接"],
                发布时间=row["发布时间"],
                文章正文_摘要=row["文章正文_摘要"]
            )
            valid_data.append(article.dict())
        except ValidationError as e:
            error_count += 1
            continue  # 过滤异常数据

    # 生成标准数据
    standard_df = pd.DataFrame(valid_data)
    # 兜底去重
    standard_df = standard_df.drop_duplicates(subset=["文章标题", "文章链接"], keep="first")
    # 保存标准化后的数据
    standard_df.to_csv(OUTPUT_STANDARD_CSV, index=False, encoding="utf-8-sig")

    # 打印执行结果
    print(f"\n✅ 数据校验&标准化完成")
    print(f"有效数据：{len(standard_df)}条 | 过滤异常数据：{error_count}条")
    print(f"📤 标准数据已保存至：{OUTPUT_STANDARD_CSV}")
    return standard_df

if __name__ == "__main__":
    try:
        validate_and_standardize_data()
    except Exception as e:
        print(f"\n❌ 程序执行失败：{str(e)}")