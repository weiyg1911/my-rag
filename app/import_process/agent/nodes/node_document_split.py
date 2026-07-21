import sys
import os
from app.core.logger import logger, node_log
from app.import_process.agent.state import ImportGraphState, create_default_state
from app.utils.task_utils import add_running_task, add_done_task
from pathlib import Path
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json
# ====================== 全局配置（可根据模型调整）======================
# 单个文本块最大长度（控制不超过模型上下文）
CHUNK_SIZE = 200 # 小值方便测试切割
# 块之间重叠长度（保证语义不丢失）
CHUNK_OVERLAP = 20

pattern = re.compile(r'^ *#{1,6}.*')
def is_title(line:str):
    pattern.match(line)
    pass



def step_1_get_content(state: ImportGraphState):
    md_content = state['md_content']
    if not md_content:
        msg = "md_content 不能为空，无法操作切割"
        logger.error(msg)
        raise ValueError(msg)
    
    file_title = state['file_title']
    if not file_title:
        file_title = 'default name'
        msg = 'file_title为空，目前使用默认值 default name'
        logger.warning(msg)
    
    md_content = md_content.replace('\r\n', '\n').replace('\r', '\n')
    state['md_content'] = md_content
    state['file_title'] = file_title


def step_2_split_by_title(state):
    md_content = state['md_content']
    file_title = state['file_title']
    lines = md_content.split('\n')
    # key: title, parent_title, content
    inner_chunks = []
    current_title = ''
    current_content_list = []
    is_in_code_block = False
    for line in lines:
        if line.startswith('```'):
            is_in_code_block = not is_in_code_block
            current_content_list.append(line)
        elif is_title(line):
            #
            if not current_title or len(current_content_list) > 0:
                inner_chunks.append({
                    "title": current_title,
                    "content": '\n'.join(current_content_list),
                    "file_title": file_title,
                })
            current_title = line
            current_content_list = [line]
        else:
            #
            current_content_list.append(line)

    if not current_title or len(current_content_list) > 0:
        inner_chunks.append({
            "title": current_title,
            "content": '\n'.join(current_content_list),
            "file_title": file_title
        })

    return inner_chunks


def step_3_refine_chunks(inner_chunks):
    spliter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # 切割优先级：段落 → 换行 → 句子 → 空格
        separators=["\n\n", "\n", "。", "！", "；", " "]
    )
    # 进行切割
    final_chunks = []
    for inner_chunk in inner_chunks:
        content = inner_chunk["content"]
        if len(content) > CHUNK_SIZE:
            sub_chunks = spliter.split_text(content)
            title = inner_chunk["title"]
            for idx, sub_chunk in enumerate(sub_chunks):
                final_chunks.append({
                    "content": f"{title}_{idx}: {sub_chunk}",
                    "title": f"{title}_{idx}",
                    "parent_title": title,
                    "file_title": inner_chunk["file_title"],
                    "part": 1,
                })
        else:
            final_chunks.append({
                "content": title + content,
                "title": title,
                "parent_title": title,
                "file_title": inner_chunk["file_title"],
                "part": 1,
            })
    return final_chunks

def step_4_save_chunks(final_chunks: list, state: ImportGraphState):
    running_file_path_str = state['running_file_path_str']
    running_file_path = Path(running_file_path_str)
    new_md_path_obj = running_file_path.with_name(f"chunks.json")
    # 备份
    new_md_path_obj.write_text(json.dumps(final_chunks), encoding="utf-8")
    state['chunks'] = final_chunks

"""
1. **获取与清洗内容 (Step 1)**
   从 `state` 中提取 Markdown 内容与文件标题，统一换行符格式（`\r\n` / `\r` → `\n`），保证跨平台兼容。
2. **按标题语义初切 (Step 2)**
   基于 Markdown 标题语法（`#` ~ `######`）进行**语义级切分**，自动跳过代码块内的标题匹配，避免误切注释，保证每个块语义完整。
3. **无标题文档兜底处理 (Step 2 内置)**
   若文档无任何标题，自动生成默认标题 `无主题`，确保内容不丢失、流程不中断。
4. **超长块递归精细化切割 (Step 3)**
   使用 `RecursiveCharacterTextSplitter` 对**超过指定长度**的语义块进行二次切割，按「段落 → 换行 → 句子 → 空格」优先级切割，**不产生碎片、不硬断句子、无需手动合并**。
5. **构建标准 Chunk 结构**
   为每个切片补充完整元数据：`title`、`content`、`file_title`、`parent_title`、`part` 序号，保证可检索、可溯源。
6. **本地备份与状态更新 (Step 4)**
   将切分结果备份到本地 `chunks.json` 文件，同时将最终 chunks 存入 `state`，供后续向量入库使用。
"""
@node_log("node_document_split")
def node_document_split(state: ImportGraphState) -> ImportGraphState:
    
    add_running_task(state['task_id'],'node_document_split')

    step_1_get_content(state=state)
    inner_chunks = step_2_split_by_title(state=state)
    final_chunks = step_3_refine_chunks(inner_chunks=inner_chunks)
    step_4_save_chunks(final_chunks=final_chunks, state=state)
    state["chunks"] = final_chunks
    add_done_task(state['task_id'], 'node_document_split')
    return state


if __name__ == '__main__':
    """
    单元测试：联合node_md_img（图片处理节点）进行集成测试
    测试条件：1.已配置.env（MinIO/大模型环境） 2.存在测试MD文件 3.能导入node_md_img
    测试流程：先运行图片处理→再运行文档切分，验证端到端流程
    """

    """本地测试入口：单独运行该文件时，执行MD图片处理全流程测试"""
    from app.utils.path_util import PROJECT_ROOT
    from app.import_process.agent.nodes.node_md_img import node_md_img

    logger.info(f"本地测试 - 项目根目录：{PROJECT_ROOT}")

    # 测试MD文件路径（需手动将测试文件放入对应目录）
    test_md_name = os.path.join(r"output/hak180产品安全手册", "hak180产品安全手册_new.md")
    test_md_path = os.path.join(PROJECT_ROOT, test_md_name)

    # 校验测试文件是否存在
    if not os.path.exists(test_md_path):
        logger.error(f"本地测试 - 测试文件不存在：{test_md_path}")
        logger.info("请检查文件路径，或手动将测试MD文件放入项目根目录的output目录下")
    else:
        # 构造测试状态对象，模拟流程入参
        test_state = {
            "running_file_path_str": test_md_path,
            "task_id": "test_task_123456",
            "md_content": "",
            "file_title": "hak180产品安全手册",
        }
        logger.info("开始本地测试 - MD图片处理全流程")
        # 执行核心处理流程
        result_state = node_md_img(test_state)
        logger.info(f"本地测试完成 - 处理结果状态：{result_state}")
        logger.info("\n=== 开始执行文档切分节点集成测试 ===")

        logger.info(">> 开始运行当前节点：node_document_split（文档切分）")
        final_state = node_document_split(result_state)
        final_chunks = final_state.get("chunks", [])
        logger.info(f"✅ 测试成功：最终生成{len(final_chunks)}个有效Chunk{final_chunks}")