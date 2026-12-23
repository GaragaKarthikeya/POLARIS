from .LLM import LLM
from .LinearLayer import Linear
from .GQALayer import Attention_GQA

class OneAttention(LLM):
    head_group:int = 1
    def __init__(self, name, dram_config, trace_type, N, h, d, d_kv, **kwargs):
        super().__init__(name, dram_config, trace_type, **kwargs)
        self.layer_num = 1
        self.N = N  
        self.h = h
        self.d = d
        self.d_kv = d_kv
        self.make_layers()

    def make_layers(self):
        kwargs = self.kwargs
        d = self.d
        N = self.N
        h = self.h
        d_kv = self.d_kv
        self.attention = Attention_GQA(self.name + "_attention", self.dram_config, self.trace_type, N, d, d_kv, h, **kwargs)

        self.layers = [self.attention]
        #self.layers = [self.gen, self.attention, self.mlp_gate, self.mlp_down, self.mlp_up]
        self.tail_layers = []
