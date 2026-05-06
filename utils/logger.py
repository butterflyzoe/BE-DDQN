"""简单的日志记录器"""

import os
import json
from typing import Any, Dict

class Logger:
    """简单的日志记录器"""
    
    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        # 创建日志文件
        self.scalar_log_file = os.path.join(log_dir, 'scalars.json')
        self.scalars = {}
        
    def log_scalar(self, tag: str, value: float, step: int):
        """记录标量值"""
        if tag not in self.scalars:
            self.scalars[tag] = []
        
        self.scalars[tag].append({
            'step': step,
            'value': value
        })
        
        # 保存到文件
        with open(self.scalar_log_file, 'w') as f:
            json.dump(self.scalars, f, indent=2)
    
    def log_dict(self, data: Dict[str, Any], step: int):
        """记录字典数据"""
        for key, value in data.items():
            if isinstance(value, (int, float)):
                self.log_scalar(key, value, step)
    
    def get_scalars(self, tag: str = None):
        """获取记录的标量值"""
        if tag is None:
            return self.scalars
        return self.scalars.get(tag, [])