import os

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from pymilvus import DataType, MilvusClient
from app.conf.lm_config import lm_config

from app.conf.milvus_config import milvus_config
# 导入自定义模块：
# 1. 流程状态载体：ImportGraphState为LangGraph流程的统一状态管理对象
from app.import_process.agent.state import ImportGraphState
# 2. Milvus工具：获取单例Milvus客户端，实现连接复用
from app.clients.milvus_utils import get_milvus_client
# 3. 大模型工具：获取大模型客户端，统一模型调用入口
from app.lm.lm_utils import get_llm_client
# 4. 向量工具：BGE-M3模型实例、向量生成方法（稠密+稀疏向量）
from app.lm.embedding_utils import get_bge_m3_ef, generate_embeddings
# 5. 稀疏向量工具：归一化处理，保证向量长度为1，提升检索准确性
from app.utils.normalize_sparse_vector import normalize_sparse_vector
# 6. 任务工具：更新任务运行状态，用于任务监控和管理
from app.utils.task_utils import add_running_task, add_done_task
# 7. 日志工具：项目统一日志入口，分级输出（info/warning/error）
from app.core.logger import logger,node_log,step_log
# 8. 提示词工具：加载本地prompt模板，实现提示词与代码解耦
from app.core.load_prompt import load_prompt

from app.utils.escape_milvus_string_utils import escape_milvus_string

# --- 配置参数 (Configuration) ---
# 大模型识别商品名称的上下文切片数：取前5个切片，避免上下文过长导致大模型输入超限
DEFAULT_ITEM_NAME_CHUNK_K = 5
# 单个切片内容截断长度：防止单切片内容过长，占满大模型上下文
SINGLE_CHUNK_CONTENT_MAX_LEN = 800
# 大模型上下文总字符数上限：适配主流大模型输入限制，默认2500
CONTEXT_TOTAL_MAX_CHARS = 10000

ITEM_NAME_COLLECTION="yg_item_names"

def step_1_check_content(state: ImportGraphState):
    chunks = state["chunks"]
    if not chunks:
        msg = "chunks 不能为空，无法进行item识别"
        logger.error(msg)
        raise ValueError(msg)
    
    file_title = state['file_title']
    if not file_title:
        file_title = 'default name'
        msg = 'file_title为空，目前使用默认值 default name'
        logger.warning(msg)
    pass

def step_2_document_context(state: ImportGraphState):
    chunks = state["chunks"]
    file_title = state['file_title']
    chunks_list = chunks[0:DEFAULT_ITEM_NAME_CHUNK_K]

    context_list = []
    for chunk in chunks_list:
        contents = chunk['contents']
        context_list.append(contents[0: SINGLE_CHUNK_CONTENT_MAX_LEN])
    context = '\n'.join(context_list)
    item_name_prompt = load_prompt('item_name_recognition', file_title=file_title, context=context)
    llm_client = get_llm_client(lm_config.llm_model)
    system_prompt_str = load_prompt("product_recognition_system")
    msg = [
        SystemMessage(content=system_prompt_str),
        HumanMessage(content=item_name_prompt)
    ]
    # item_name = llm_client.invoke(input=msg)
    logger.info("line 71")
    chains = llm_client | StrOutputParser()
    # 4. 调用并获取结果
    item_name = chains.invoke(msg)
    if not item_name:
        item_name = file_title
        logger.warning(f"llm 没有识别到item_name，目前使用file_name做替补，值为：{file_title}")
    for chunk in chunks:
        chunk["item_name"] = item_name

    logger.info("line 81")

    state['chunks'] = chunks
    state['item_name'] = item_name

def init_milvus():
    client = get_milvus_client()
    

    schema = client.create_schema(
        auto_id=True,
        enable_dynamic_field= True
    )
    schema.add_field(
        field_name="pk",
        datatype=DataType.INT64,
        is_primary=True,
        auto_id=True,
    )
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR) 
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="sparse_vector", # Name of the vector field to be indexed
        index_type="SPARSE_INVERTED_INDEX", # Type of the index to create
        metric_type="IP", # Metric type used to measure similarity
        index_name="sparse_vector_index",
        params={"inverted_index_algo": "DAAT_MAXSCORE"}  #跳过0 比较有值的位置
    )
    index_params.add_index(
        field_name="dense_vector",
        index_name="dense_vector_index",
        index_type="AUTOINDEX",
        metric_type="IP",
    )

    client.create_collection(
            collection_name=ITEM_NAME_COLLECTION,
            schema=schema,
            index_params=index_params
        )




def step_3_insert_milvus(state: ImportGraphState):
    client = get_milvus_client()
    if not client.has_collection(ITEM_NAME_COLLECTION):
        init_milvus()
    

    item_name = state["item_name"]
    file_title = state["file_title"]
    client.delete(collection_name=ITEM_NAME_COLLECTION ,filter=f"item_name == '{item_name}'")
    logger.info("140")
    result = generate_embeddings([item_name])
    # 当前文本对应的稠密向量
    dense_vector = result['dense'][0]
    sparse_vector = result['sparse'][0]
    data = [
        {
            "file_title":file_title,
            "item_name":item_name,
            "dense_vector":dense_vector,
            "sparse_vector":sparse_vector
        }
    ]
    client.insert(collection_name=ITEM_NAME_COLLECTION , data=data)


@node_log("node_item_name_recognition")
def node_item_name_recognition(state: ImportGraphState) -> ImportGraphState:

    add_running_task(state['task_id'],"node_item_name_recognition")
    step_1_check_content(state=state)
    step_2_document_context(state)
    logger.info("line 161")

    step_3_insert_milvus(state)
    logger.info("line 164")

    add_done_task(state['task_id'],"node_item_name_recognition")
    return state


def test_node_item_name_recognition():
    """
    商品名称识别节点本地测试方法
    功能：模拟LangGraph流程输入，独立测试node_item_name_recognition节点全链路逻辑
    适用场景：本地开发、调试、单节点功能验证，无需启动整个LangGraph流程
    测试前准备：
        1. 确保项目环境变量配置完成（MILVUS_URL/ITEM_NAME_COLLECTION等）
        2. 确保大模型、Milvus、BGE-M3服务均可正常访问
        3. 确保prompt模板（item_name_recognition/product_recognition_system）已存在
    使用方法：
        直接运行该函数：if __name__ == "__main__": test_node_item_name_recognition()
    """
    logger.info("=== 开始执行商品名称识别节点本地测试 ===")
    try:
        # 1. 构造模拟的ImportGraphState状态（模拟上游节点产出数据）
        mock_state = ImportGraphState({
            "task_id": "test_task_123456",  # 测试任务ID
            "file_title": "华为Mate60 Pro手机使用说明书",  # 模拟文件标题
            # 模拟文本切片列表（上游切片节点产出，含title/content字段）
            "chunks": [
                {
                    "title": "产品简介",
                    "contents": "华为Mate60 Pro是华为公司2023年发布的旗舰智能手机，搭载麒麟9000S芯片，支持卫星通话功能，屏幕尺寸6.82英寸，分辨率2700×1224。"
                },
                {
                    "title": "拍照功能",
                    "contents": "华为Mate60 Pro后置5000万像素超光变摄像头+1200万像素超广角摄像头+4800万像素长焦摄像头，支持5倍光学变焦，100倍数字变焦。"
                },
                {
                    "title": "电池参数",
                    "contents": "电池容量5000mAh，支持88W有线超级快充，50W无线超级快充，反向无线充电功能。"
                }
            ]
        })

        # 2. 调用商品名称识别核心节点
        result_state = node_item_name_recognition(mock_state)

        # 3. 打印测试结果（调试用）
        logger.info("=== 商品名称识别节点本地测试完成 ===")
        logger.info(f"测试任务ID：{result_state.get('task_id')}")
        logger.info(f"最终识别商品名称：{result_state.get('item_name')}")
        logger.info(f"切片数量：{len(result_state.get('chunks', []))}")
        logger.info(f"第一个切片商品名称：{result_state.get('chunks', [{}])[0].get('item_name')}")

        # 4. 验证Milvus存储（可选）
        milvus_client = get_milvus_client()
        collection_name = ITEM_NAME_COLLECTION
        if milvus_client and collection_name:
            milvus_client.load_collection(collection_name)
            # 检索测试结果
            item_name = result_state.get('item_name')
            safe_name = item_name
            res = milvus_client.query(
                collection_name=collection_name,
                filter=f'item_name=="{safe_name}"',
                output_fields=["file_title", "item_name"]
            )
            logger.info(f"Milvus中检索到的数据：{res}")

    except Exception as e:
        logger.error(f"商品名称识别节点本地测试失败，原因：{str(e)}", exc_info=True)


# 测试方法运行入口：直接执行该文件即可触发测试
if __name__ == "__main__":
    # 执行本地测试
    test_node_item_name_recognition()