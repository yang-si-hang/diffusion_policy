
import numpy as np
import json


def find_unserializable_items(data, path=""):
    """
    递归地遍历一个数据结构, 找出所有不能被JSON序列化的项。
    """
    # 定义标准的、可被JSON序列化的Python类型
    good_types = (int, float, str, bool, type(None))
    
    if isinstance(data, dict):
        for key, value in data.items():
            # 递归检查字典的每一个值
            find_unserializable_items(value, path=f"{path}['{key}']")
    elif isinstance(data, (list, tuple)):
        for i, item in enumerate(data):
            # 递归检查列表/元组的每一个元素
            find_unserializable_items(item, path=f"{path}[{i}]")
    elif not isinstance(data, good_types):
        # 如果数据的类型不属于“安全”类型，就打印出来！
        print(f"!!! Found unserializable item !!!")
        print(f"  - Path: root{path}")
        print(f"  - Type: {type(data)}")
        print(f"  - Value: {data}")


class NumpyJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyJSONEncoder, self).default(obj)