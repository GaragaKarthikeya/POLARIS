from .LLM import LLM
from .LinearLayer import Linear_SD
from .AttentionLayer import Attention_SD

class DSGen(LLM):
    head_group:int = 1
    def __init__(self, name, dram_config, trace_type, N, h, d, **kwargs):
        super().__init__(name, dram_config, trace_type, **kwargs)
        self.layer_num = 1
        self.N = N  
        self.h = h
        self.d = d
        self.make_layers()

    def make_layers(self):
        kwargs = self.kwargs
        d = self.d
        N = self.N
        h = self.h
        # self.attention = Attention_SD(self.name + "_attention", self.dram_config, self.trace_type, N, d, h, **kwargs)
        self.attention = Linear_SD(self.name + "_gen", self.dram_config, self.trace_type, [N, N], **kwargs)

        self.layers = [self.attention]
        #self.layers = [self.gen, self.attention, self.mlp_gate, self.mlp_down, self.mlp_up]
        self.tail_layers = []

