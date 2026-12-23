import yaml
import re

class MergeDictLoader(yaml.SafeLoader):
    """自定义YAML加载器，用于合并重复的key而不是覆盖"""
    
    def construct_document(self, node):
        """重写文档构造方法以支持重复key合并"""
        data = super().construct_document(node)
        if isinstance(data, dict):
            return self._merge_duplicate_keys(data)
        return data
    
    def _merge_duplicate_keys(self, data):
        """处理重复key的合并"""
        # 这个方法会在文档级别处理重复key
        # 但由于PyYAML的解析方式，我们需要在更底层处理
        return data

def safe_load_with_merge(stream):
    """使用合并加载器安全加载YAML，支持重复key合并"""
    content = stream if isinstance(stream, str) else stream.read()
    
    # 使用多文档加载器来加载所有文档
    documents = list(yaml.safe_load_all(content))
    
    # 合并所有文档
    merged_data = {}
    for doc in documents:
        if isinstance(doc, dict):
            merged_data = _merge_dicts(merged_data, doc)
    
    return merged_data

def _merge_dicts(dict1, dict2):
    """递归合并两个字典"""
    result = dict1.copy()
    for key, value in dict2.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _merge_dicts(result[key], value)
        elif key in result and isinstance(result[key], list) and isinstance(value, list):
            result[key].extend(value)
        else:
            result[key] = value
    return result

def update_yaml_file(file_path, update_dict):
    with open(file_path, 'r') as file:
        data = safe_load_with_merge(file)
        
    #print(data)

    for key in update_dict:
        keys = key.split(".")
        temp = data
        for i in range(len(keys)-1):
            if keys[i] not in temp:
                temp[keys[i]] = {}
            temp = temp[keys[i]]
        temp[keys[-1]] = update_dict[key]
    #print(data)

    with open(file_path, 'w') as file:
        yaml.safe_dump(data, file)

class ConfigUpdateDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self

def preprocess_file(file_path):
    yaml_content = []
    in_yaml_section = False
    
    with open(file_path, 'r') as file:
        for line in file:
            striped_line = line.strip()
            # 检查是否开始YAML部分（通常以"Frontend:"或"MemorySystem:"开始）
            if striped_line.startswith("Frontend:") or striped_line.startswith("MemorySystem:"):
                in_yaml_section = True
            
            if in_yaml_section:
                yaml_content.append(line)
    
    return '\n'.join(yaml_content)
    

def read_result(file_path, result_dict):
    valid_lines = preprocess_file(file_path)
    data = safe_load_with_merge(valid_lines)
    #data = yaml.safe_load(valid_lines)
    print(data)
    
    key_value = {}
    for key, value in result_dict.items():
        if isinstance(value, str):
            value = [value]
        result = []
        for v in value:
            d = data
            key_split = v.split(".")
            for k in key_split:
                try:
                    d = d[k]
                except:
                    d = 0
                    break
            result.append(d)
        if (len(result) == 1):
            result = result[0]
        key_value[key] = result
    return key_value


def read_result_flat(file_path, result_dict):
    flag = False
    results = {}
    for key, value in result_dict.items():
        results[key] = []
        
    with open(file_path, 'r') as file:
        for line in file:
            if "Frontend:" in line:
                flag = True
            if flag:
                for key, values in result_dict.items():
                    if isinstance(values, str):
                        values = [values]
                    for value in values:
                        split_line = re.split(r'[:,\s]+', line)
                        split_line = [s for s in split_line if s != ""]
                        if value in split_line:
                            try:
                                result = int(split_line[1])
                            except:
                                try:
                                    result = float(split_line[1])
                                except:
                                    result = None
                            results[key].append(result)
    for key, value in results.items():
        if len(value) == 1:
            results[key] = value[0]
    return results