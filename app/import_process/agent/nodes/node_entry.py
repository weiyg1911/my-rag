import sys

from app.core.logger import logger, node_log
from app.import_process.agent.state import ImportGraphState, create_default_state, EnterFileType
from app.utils.task_utils import add_running_task, add_done_task
from pathlib import Path


@node_log("node_entry")
def node_entry(state: ImportGraphState) -> ImportGraphState:

    add_running_task(state["task_id"], "node_entry")

    user_input_file_str = state["user_input_file_str"]

    if not user_input_file_str:
        msg = f"用户输入文件名为空"
        logger.error(msg)
        raise ValueError(msg)
        
    if user_input_file_str.endswith(".md"):
        state["user_entry_file_type"] = EnterFileType.MARKDOWN
    elif user_input_file_str.endswith(".pdf"):
        state["user_entry_file_type"] = EnterFileType.PDF
    else:
        state["user_entry_file_type"] = EnterFileType.UNKNOWN
        msg = f'不支持的文件类型, {user_input_file_str}'
        logger.warning(msg)
        add_done_task(state["task_id"], "node_entry")
        return state

    user_input_file_path = Path(user_input_file_str)

    state["file_title"] = user_input_file_path.stem
    state['running_file_path_str'] = user_input_file_str

    add_done_task(state["task_id"], "node_entry")

    return state


if __name__ == '__main__':

    # 单元测试：覆盖不支持类型、MD、PDF三种场景
    logger.info("===== 开始node_entry节点单元测试 =====")

    # 测试1: 不支持的TXT文件
    test_state1 = create_default_state(
        task_id="test_task_001",
        user_input_file_str="联想海豚用户手册.txt"
    )
    node_entry(test_state1)

    logger.info(f"测试1结果: {test_state1}")

    # 测试2: MD文件
    test_state2 = create_default_state(
        task_id="test_task_002",
        user_input_file_str="小米用户手册.md"
    )
    node_entry(test_state2)

    logger.info(f"测试2结果: {test_state2}")

    # 测试3: PDF文件
    test_state3 = create_default_state(
        task_id="test_task_003",
        user_input_file_str="万用表的使用.pdf"
    )
    node_entry(test_state3)

    logger.info("===== 结束node_entry节点单元测试 =====")