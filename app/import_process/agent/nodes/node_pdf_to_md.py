import os
import shutil
import sys

import requests
from httpx import NetworkError
from app.conf.mineru_config import mineru_config
from app.core.logger import logger, node_log
from app.import_process.agent.state import ImportGraphState, create_default_state
from app.utils.path_util import PROJECT_ROOT
from app.utils.task_utils import add_running_task, add_done_task
from pathlib import Path
import time

def step_1_validate_paths(state: ImportGraphState):
    running_file_path_str = state["running_file_path_str"]
    rag_output_dir_str = state["rag_output_dir_str"]
    if not running_file_path_str:
        msg = f"输入的pdf文件， running_file_path_str，为空"
        logger.error(msg)
        raise ValueError(msg)

    if not rag_output_dir_str:
        logger.warning("节点输出的rag_output_dir_str 目录为空")
        rag_output_dir_str = PROJECT_ROOT / 'output'
    
    running_file_path = Path(running_file_path_str)
    rag_output_dir_path = Path(rag_output_dir_str)
    if not running_file_path.exists():
        msg = f"{running_file_path_str}不存在文件"
        logger.error(msg)
        raise ValueError(msg)

    if not rag_output_dir_path.exists():
        logger.warning(f"节点输出的{rag_output_dir_str}目录不存在，已经手动新建")
        rag_output_dir_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"running_file_path_str:{running_file_path_str}")
    logger.info(f"rag_output_dir_str:{rag_output_dir_str}")

    state["running_file_path_str"] = running_file_path_str
    state["rag_output_dir_str"] =  rag_output_dir_str


def step_2_upload_and_poll(state: ImportGraphState):
    running_file_path_str = state["running_file_path_str"]
    running_file_path = Path(running_file_path_str)

    base_url = mineru_config.base_url
    api_key = mineru_config.api_key
    if not base_url or not api_key:
        logger.error("minerU配置错误，请检查minerU配置")
        raise ValueError("minerU配置错误，请检查minerU配置")

    url = f"{base_url}/file-urls/batch"
    header = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    data = {
        "files": [
            {"name": f"{running_file_path_str}"}
        ],
        "model_version": "vlm"
    }
    response = requests.post(url,headers=header,json=data)

    if not response.status_code == 200:
        msg = f"获取文件上传地址网络请求失败,code:{response.status_code}, res: {response}"
        logger.error(msg)
        raise NetworkError(msg)

    result = response.json()

    if not result["code"] == 0:
        msg = "获取文件上传地址失败" + result["msg"]
        logger.error(msg)
        raise RuntimeError(msg)


    batch_id = result["data"]["batch_id"]
    url = result["data"]["file_urls"][0]
    logger.info(f"minerU文件上传地址是{url}")
    f = running_file_path.read_bytes()
    res_upload_net = requests.put(url, data=f)

    if not res_upload_net.status_code == 200:
        msg = f"上传minerU待解析的文件失败{res_upload_net.status_code}, res: {res_upload_net}"
        logger.error(msg)
        raise NetworkError(msg)

    timeout = 600 # 超时时间
    interval_time = 3 # 轮询时间

    start_time = time.time()

    zip_url = ''
    while True:
        now_time = time.time()
        time_long = now_time - start_time
        if time_long > timeout:
            msg = "获取minerU处理结果的网络请求超时"
            logger.error(msg)
            raise TimeoutError(msg)
        else:
            time.sleep(interval_time)
            url = f"{base_url}/extract-results/batch/{batch_id}"
            header = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}"
            }
            poll_status = requests.get(url, headers=header)
            poll_status_code = poll_status.status_code
            if poll_status_code == 200:
                poll_result = poll_status.json()
                if poll_result["code"] == 0:
                    extract_result = poll_result["data"]["extract_result"][0]
                    if extract_result["state"] == "done":
                        zip_url = extract_result["full_zip_url"]
                        break
                    elif extract_result["state"] == "failed":
                        msg = f"已经完成了解析，但是失败了，失败信息：{extract_result}"
                        logger.error(msg)
                        raise RuntimeError(msg)
                    else:
                        logger.info(f"当前文件解析状态:{extract_result['state']}")

            elif 500 <= poll_status_code < 600:
                logger.warning(f"minerU服务器故障code: {poll_status_code}, {poll_status}")
            else:
                msg = f"minerU，文件状态轮询错误，状态码{poll_status_code}"
                logger.error(msg)
                raise RuntimeError(msg)

    if not zip_url:
        msg = f"已经完成解析，但是url为空"
        logger.error(msg)
        raise RuntimeError(msg)

    return zip_url



def step_3_download_and_extract(zip_url: str, state: ImportGraphState):
    resp = requests.get(zip_url, timeout=60)
    rag_output_dir_str = state["rag_output_dir_str"]

    rag_output_dir_path = Path(rag_output_dir_str)

    running_file_path_str = state["running_file_path_str"]

    state['file_title'] = Path(running_file_path_str).stem
    file_title = state['file_title']
    
    download_zip = rag_output_dir_path / f"{file_title}.zip"
    
    download_zip.write_bytes(resp.content)
    
    unpack_dir_path = rag_output_dir_path / file_title

    if unpack_dir_path.exists():
        logger.warning("解压目录已经存在")
        shutil.rmtree(unpack_dir_path)

    unpack_dir_path.mkdir(parents=True, exist_ok=True)

    shutil.unpack_archive(download_zip, unpack_dir_path)
    
    md_file_list = list(unpack_dir_path.rglob("*.md"))

    if not md_file_list or len(md_file_list) == 0:
        msg = f"{unpack_dir_path} 文件解压失败"
        logger.error(msg)
        raise RuntimeError(msg)

    target_md_obj = None
    for md_file in md_file_list:
        if md_file.stem == file_title:
            target_md_obj = md_file
            break

    if not target_md_obj:
        target_md_obj = md_file_list[0]

    final_md_path_obj = target_md_obj.rename(target_md_obj.with_name(f"{file_title}.md"))

    state['running_file_path_str'] = str(final_md_path_obj)




@node_log("node_pdf_to_md")
def node_pdf_to_md(state: ImportGraphState) -> ImportGraphState:
    add_running_task(state["task_id"], "node_pdf_to_md")

    step_1_validate_paths(state)

    zip_url = step_2_upload_and_poll(state)

    step_3_download_and_extract(zip_url, state)

    add_done_task(state["task_id"], "node_entry")
    return state

if __name__ == "__main__":

    # 单元测试：验证PDF转MD全流程
    logger.info("===== 开始node_pdf_to_md节点单元测试 =====")

    from app.utils.path_util import PROJECT_ROOT
    logger.info(f"测试获取根地址：{PROJECT_ROOT}")

    test_pdf_name = os.path.join("doc", "hak180产品安全手册.pdf")
    test_pdf_path = os.path.join(PROJECT_ROOT, test_pdf_name)

    # 构造测试状态
    test_state = create_default_state(
        task_id="test_pdf2md_task_001",
        running_file_path_str=test_pdf_path,
        rag_output_dir_str=os.path.join(PROJECT_ROOT, "output")
    )

    node_pdf_to_md(test_state)

    logger.info("===== 结束node_pdf_to_md节点单元测试 =====")