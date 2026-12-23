import sys
sys.path.append('../')
import os

from common import ArchitetureConfig

from .layer import Layer
from abc import ABC, abstractmethod


class LLM(ABC):
    name: str
    layers: list[Layer]
    tail_layers: list[Layer]
    layer_num: int
    N: int  # token_length
    trace_type: str

    dram_config: ArchitetureConfig

    def __init__(self, name, dram_config, trace_type, **kwargs):
        self.name = name
        self.dram_config = dram_config
        self.kwargs = kwargs
        self.trace_type = trace_type
        for key, value in kwargs.items():
            self.__setattr__(key, value)
            
    @abstractmethod
    def make_layers(self):
        pass

    def gen_trace(self, trace_path, prefix='', block_size=None, pim_trace_name='pim.trace'):
        if prefix != '':
            prefix = prefix + '_'
        layer_paths = []
        tail_paths = []
        for layer in self.layers:
            lp_dir = os.path.join(trace_path, prefix + "layer_" + layer.name)
            os.makedirs(lp_dir, exist_ok=True)
            lp = os.path.join(lp_dir, pim_trace_name)
            ls = layer.gen_trace(lp, True, block_size)
            layer_paths.append((layer.name, lp_dir, ls))
        for layer in self.tail_layers:
            tp_dir = os.path.join(trace_path, prefix + "tail_" + layer.name)
            os.makedirs(tp_dir, exist_ok=True)
            tp = os.path.join(tp_dir, pim_trace_name)
            ts = layer.gen_trace(tp, True, block_size)
            tail_paths.append((layer.name, tp_dir, ts))
        return layer_paths, tail_paths
    