from .LLM import LLM
from .LinearLayer import Linear, Linear_SD
from .AttentionLayer import Attention

class OneLinear(LLM):
    head_group:int = 1
    def __init__(self, name, dram_config, trace_type, m, n, **kwargs):
        super().__init__(name, dram_config, trace_type, **kwargs)
        self.layer_num = 1
        self.m = m  
        self.n = n
        self.make_layers()

    def make_layers(self):
        kwargs = self.kwargs
        self.layer = Linear(self.name + "_gen", self.dram_config, self.trace_type, [self.m, self.n], **kwargs)

        self.layers = [self.layer]
        #self.layers = [self.gen, self.attention, self.mlp_gate, self.mlp_down, self.mlp_up]
        self.tail_layers = []



class OneLinear_SD(LLM):
    head_group:int = 1
    def __init__(self, name, dram_config, trace_type, m, n, **kwargs):
        super().__init__(name, dram_config, trace_type, **kwargs)
        self.layer_num = 1
        self.m = m  
        self.n = n
        self.make_layers()

    def make_layers(self):
        kwargs = self.kwargs
        self.layer = Linear_SD(self.name + "_gen", self.dram_config, self.trace_type, [self.m, self.n], **kwargs)

        self.layers = [self.layer]
        #self.layers = [self.gen, self.attention, self.mlp_gate, self.mlp_down, self.mlp_up]
        self.tail_layers = []
