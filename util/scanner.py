# scanner.py
import os
import importlib.util
import inspect
from typing import List, Dict, Type, Any
from abstract.BaseClass import BaseClass
class Scanner(BaseClass):
    def __init__(self, args):
        BaseClass.__init__(self, args)

    def scan(self):
        network_classes = self.scan_annotated_classes(self.args.net_dir, "__network_meta__")
        data_classes = self.scan_annotated_classes(self.args.data_dir, "__dataset_meta__")
        loss_function_classes = self.scan_annotated_classes(self.args.loss_function_dir, "__loss_function_meta__")
        return {
            "network" : network_classes,
            "dataset": data_classes,
            "loss_function": loss_function_classes
        }

    def scan_annotated_classes(self, target_dir: str, annotation_token: str) -> List[Dict[str, Any]]:
        """
        扫描指定文件夹内所有带@network注解的类，并保留类对象的引用
        :param annotation_token:
        :param target_dir: 目标文件夹路径
        :return: 包含类引用、注解信息的列表
                 每个元素结构：
                 {
                     "module": 模块名（如 network_classes.tcp_client）,
                     "class_name": 类名（如 TCPClient）,
                     "class_ref": 类对象的直接引用,
                     "network_meta": 注解元数据（如 {"name": "TCPClient"}）,
                     "full_path": 类的完整路径（如 network_classes.tcp_client.TCPClient）
                 }
        """
        annotated_classes = []

        # 递归遍历文件夹内所有.py文件
        for root, _, files in os.walk(target_dir):
            for file in files:
                if file.endswith(".py") and not file.startswith("__"):  # 排除__init__.py等特殊文件
                    # 1. 构造模块名（如 network_classes.tcp_client）
                    rel_path = os.path.relpath(root, start=os.getcwd())
                    module_name = (rel_path.replace(os.sep, ".") + "." + file[:-3]).lstrip(".")

                    # 2. 动态导入模块（避免手动import）
                    try:
                        spec = importlib.util.spec_from_file_location(module_name, os.path.join(root, file))
                        module = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(module)

                        # 3. 遍历模块内的所有对象，筛选带@network注解的类
                        for obj_name, obj in inspect.getmembers(module):
                            # 条件：是类 + 带有__network_meta__属性（被@network注解标记）annotation_token
                            if (inspect.isclass(obj) and hasattr(obj, "__annotations_meta__")
                                    and annotation_token in obj.__annotations_meta__):
                                annotated_classes.append({
                                    "module": module_name,
                                    "class_name": obj_name,
                                    "class_ref": obj,  # 核心：保存类对象的直接引用
                                    "meta": obj.__annotations_meta__[annotation_token],
                                    "full_path": f"{module_name}.{obj_name}"
                                })
                    except Exception as e:
                        print(f"⚠️ 导入模块 {module_name} 失败：{str(e)}")
                        continue

        return annotated_classes

    def scan_from_classes(self, target, classes):
        for c in classes:
            if c["meta"] == target:
                 return c["class_ref"]
        return None