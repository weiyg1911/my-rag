import mimetypes
import os
import re
import sys
import base64
from app.conf.lm_config import lm_config
from langchain_core.messages import HumanMessage
from minio.deleteobjects import DeleteObject

from app.clients.minio_utils import get_minio_client
from app.conf.minio_config import minio_config
from app.core.logger import logger, node_log
from app.import_process.agent.state import ImportGraphState, create_default_state
from app.lm.lm_utils import get_llm_client
from app.load_prompt import load_prompt
from app.utils.task_utils import add_running_task, add_done_task
from pathlib import Path

# MinIO支持的图片格式集合（小写后缀，统一匹配标准）
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}

def is_supported_image(filename: str) -> bool:
    """
    判断文件是否为MinIO支持的图片格式（后缀不区分大小写）
    :param filename: 文件名（含后缀）
    :return: 支持返回True，否则False
    """
    return os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS

def step_1_get_content(state: ImportGraphState):
    running_file_path_str = state['running_file_path_str']
    if not running_file_path_str:
        msg = f"md文档文件路径为空"
        logger.error(msg)
        raise ValueError(msg)

    running_file_path = Path(running_file_path_str)
    if not running_file_path.exists() or running_file_path.suffix != ".md":
        msg = f"md文档文件路径不存在或者不是md文档"
        logger.error(msg)
        raise ValueError(msg)

    md_content = running_file_path.read_text()
    state['md_content'] = md_content



def step_2_scan_images(state: ImportGraphState):
    running_file_path_str = state['running_file_path_str']
    running_file_path = Path(running_file_path_str)
    file_title = state['file_title']

    md_img_path = running_file_path.parent / 'images'
    if not md_img_path.exists():
        logger.warning("图片目录不存在")
        return

    minio_client = get_minio_client()
    list_objs_in_minio = minio_client.list_objects(
        bucket_name=minio_config.bucket_name,
        prefix=f"{minio_config.minio_img_dir}/{file_title}/",
        recursive=True)

    image_name_list = []
    for file in md_img_path.iterdir():
        file_name = file.name
        if not is_supported_image(file_name):
            logger.warning(f"{file_name}不是图片，无需处理")
            continue
        image_name_list.append(file_name)

    delete_obj_list = [DeleteObject(name) for name in image_name_list]

    if list_objs_in_minio:
        errors = minio_client.remove_objects(
            bucket_name=minio_config.bucket_name, 
            delete_object_list=delete_obj_list)

        for err in errors:
            logger.warning(f"删除失败，原因是{err}")

        logger.debug("删除成功")

    image_dict = {}

    for name in image_name_list:
        file_path_str = md_img_path / name
        minio_client.fput_object(
            bucket_name=minio_config.bucket_name,
            object_name=f"{minio_config.minio_img_dir}/{file_title}/{name}",
            file_path=file_path_str,
            content_type=mimetypes.guess_type(name)[0])
        image_minio_url = f"http://{minio_config.endpoint}/{minio_config.bucket_name}/{minio_config.minio_img_dir}/{file_title}/{name}"
        logger.info(f"图片{name}上传成功， 地址为{image_minio_url}")
        image_dict[name] = {}
        image_dict[name]["image_minio_url"] = image_minio_url

    return image_dict

def step_3_images_summary(image_dict: dict, state: ImportGraphState):
    image_names = image_dict.keys()
    md_content = state['md_content']
    file_title = state['file_title']
    running_file_path_str = state['running_file_path_str']
    running_file_path = Path(running_file_path_str)

    md_img_path = running_file_path.parent / 'images'
    vm = get_llm_client(lm_config.lv_model)

    for name in image_names:
        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(name) + r".*?\)")
        match_obj = pattern.search(md_content)
        if not match_obj:
            logger.warning(f"{name}不在本次的md中使用，跳过本次处理")
            continue
        start, end = match_obj.span()
        pre_context = md_content[max(start - 100, 0): start]
        pos_context = md_content[end: min(len(md_content), end + 100)]
        image_dict[name]["pre_context"] = pre_context
        image_dict[name]["pos_context"] = pos_context
        image_context_prompt = load_prompt("image_summary", root_folder = file_title, image_content = [pre_context, pos_context])
        image_path_str = md_img_path / name
        image_data = base64.b64encode(Path(image_path_str).read_bytes()).decode("utf-8")

        msg = HumanMessage(content=[
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mimetypes.guess_type(name)[0]};base64,{image_data}"
                    },
                },
                {"type": "text", "text": image_context_prompt},
            ])

        summary = vm.invoke(input=[msg])
        image_dict[name]["summary"] = summary.content

    return image_dict

def step_4_get_new_md_content(image_dict: dict, state: ImportGraphState):
    image_names = image_dict.keys()
    new_md_content = state['md_content']

    for name in image_names:
        image_info = image_dict[name]
        image_minio_url = image_info["image_minio_url"]
        if "summary" not in image_info:
            continue  # 跳过未生成摘要的图片
        summary = image_info["summary"]
        rep = re.compile(r"\!\[.*?\]\(.*?" + re.escape(name) + ".*?\)")
        new_md_content =  rep.sub(lambda _:f"![{summary}]({image_minio_url})",new_md_content)

    state["md_content"] = new_md_content

    return new_md_content


def step_5_save_new_md_content(new_md_content: str, state: ImportGraphState):
    running_file_path_str = state['running_file_path_str']
    running_file_path = Path(running_file_path_str)
    new_md_path_obj = running_file_path.with_name(f"{running_file_path.stem}_new.md")
    # 备份
    new_md_path_obj.write_text(new_md_content,encoding="utf-8")




@node_log("node_md_img")
def node_md_img(state: ImportGraphState) -> ImportGraphState:

    # step_1 读出md_content 的内容
    step_1_get_content(state)

    # step_2 将images文件夹中的图片，上传到minio中
    image_dict = step_2_scan_images(state)

    # step_3 将images文件夹中的图片和上下文，上传到vlm模型中去做翻译
    image_dict = step_3_images_summary(image_dict, state)

    # step_4 将 md文档中的md_content 用网络图片 & summary做替换
    new_md_content = step_4_get_new_md_content(image_dict, state)

    # step_5 将md_content 在本地做备份
    step_5_save_new_md_content(new_md_content, state)

    return state

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    """本地测试入口：单独运行该文件时，执行MD图片处理全流程测试"""
    from app.utils.path_util import PROJECT_ROOT
    logger.info(f"本地测试 - 项目根目录：{PROJECT_ROOT}")


    # 测试MD文件路径（需手动将测试文件放入对应目录）
    test_file_title = "hak180产品安全手册"
    test_md_name = os.path.join(r"output/" + test_file_title, test_file_title + ".md")
    test_md_path = os.path.join(PROJECT_ROOT, test_md_name)

    # 校验测试文件是否存在
    if not os.path.exists(test_md_path):
        logger.error(f"本地测试 - 测试文件不存在：{test_md_path}")
        logger.info("请检查文件路径，或手动将测试MD文件放入项目根目录的output目录下")
    else:
        # 构造测试状态对象，模拟流程入参
        test_state = {
            "file_title": test_file_title,
            "running_file_path_str": test_md_path,
            "task_id": "test_task_123456",
            "md_content": ""
        }
        logger.info("开始本地测试 - MD图片处理全流程")
        # 执行核心处理流程
        result_state = node_md_img(test_state)
        logger.info(f"本地测试完成 - 处理结果状态：{result_state}")