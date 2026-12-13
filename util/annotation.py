from typing import Any, Optional, Callable, Dict

def create_annotation(
        meta_key: str,
        default_desc: str = "标记自定义注解的对象"
) -> Callable[[Optional[str]], Callable[[Any], Any]]:
    """
    通用注解生成器：封装注解的核心逻辑，参数化定制差异化信息
    :param meta_key: 元数据存储的键名（如 "__network_meta__"、"__data_meta__"）
    :param default_desc: 注解的默认描述（用于文档字符串）
    :return: 自定义注解装饰器
    """

    def annotation_decorator(
            name: Optional[str] = None,  # 自定义名称，默认使用对象名
    ) -> Callable[[Any], Any]:
        """
        {default_desc}
        :param name: 注解名称（默认=被修饰对象的名称）
        """
        # 动态替换文档字符串（保留语义化说明）
        annotation_decorator.__doc__ = annotation_decorator.__doc__.format(default_desc=default_desc)

        def decorator(obj: Any) -> Any:
            # 核心逻辑：默认名称为对象名，自定义名称优先
            actual_name = name if name is not None else obj.__name__

            # 统一元数据存储规范：避免属性名冲突，用固定键"annotations"存储所有注解
            if not hasattr(obj, "__annotations_meta__"):
                obj.__annotations_meta__ = {}  # 初始化总元数据字典
            obj.__annotations_meta__[meta_key] = actual_name  # 存储当前注解的元数据

            return obj

        return decorator

    return annotation_decorator

network = create_annotation(
    meta_key="__network_meta__",
    default_desc="标记网络相关的函数/类"
)


dataset = create_annotation(
    meta_key="__dataset_meta__",
    default_desc="标记数据相关的函数/类"
)

loss_function = create_annotation(
    meta_key="__loss_function_meta__",
    default_desc="标记损失函数相关的函数/类"
)

