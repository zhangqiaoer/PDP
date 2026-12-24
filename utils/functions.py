def dict_to_str(src_dict):
    dst_str = ""
    for key in src_dict.keys(): # 遍历输入字典的所有键（key）
        dst_str += " %s: %.4f " %(key, src_dict[key]) # 格式化键值对：键（key）+ 值（保留4位小数），拼接到结果字符串
        # 例如：输入{"ACC": 0.7214, "F1": 0.7257} → 输出" ACC: 0.7214  F1: 0.7257 "
    return dst_str

#实现 “属性式访问”（如obj.foo等价于obj['foo']）
class Storage(dict):
    """
    A Storage object is like a dictionary except `obj.foo` can be used inadition to `obj['foo']`
    ref: https://blog.csdn.net/a200822146085/article/details/88430450
    """
    def __getattr__(self, key):
        # # 1. 重写“属性获取”方法：当通过`obj.key`访问时触发
        try:
            return self[key] if key in self else False# # 2. 若key在Storage中，返回对应值；否则返回False（而非抛出KeyError）
        except KeyError as k:
            raise AttributeError(k)# # 3. 若获取时发生KeyError（如key不存在且触发其他异常），转为AttributeError（属性错误）

    def __setattr__(self, key, value):
         # 1. 重写“属性赋值”方法：当通过`obj.key = value`赋值时触发
        self[key] = value# 2. 将属性赋值转换为字典键值对赋值（如`obj.embed_dim = 128`等价于`obj['embed_dim'] = 128`）

    def __delattr__(self, key):
         # 1. 重写“属性删除”方法：当通过`del obj.key`删除时触发
        try:
            del self[key] # 2. 若key在Storage中，删除对应键值对
        except KeyError as k:
            raise AttributeError(k)# 3. 若删除时key不存在（触发KeyError），转为AttributeError（属性错误）

    def __str__(self):
         # 1. 重写“字符串表示”方法：当打印Storage对象（如`print(obj)`）时触发
        # 2. 格式化输出：包含类名+字典原生表示（如`<Storage {'embed_dim': 128, 'num_heads': 4}>`）
        return "<" + self.__class__.__name__ + dict.__repr__(self) + ">"

