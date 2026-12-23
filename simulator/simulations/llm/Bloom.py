from .LLM import LLM
from .LinearLayer import Linear, Linear_SD
from .AttentionLayer import Attention, Attention_SD

class Bloom(LLM):
    head_group:int = 1
    def __init__(self, name, dram_config, trace_type, layer_num, N, h, d, sample, batch=1, static_div=False, **kwargs):
        super().__init__(name, dram_config, trace_type, **kwargs)
        self.layer_num = layer_num
        self.N = N  
        self.h = h
        self.d = d
        self.sample = sample
        self.batch = batch
        self.static_div = static_div
        self.make_layers()

    def make_layers(self):
        kwargs = self.kwargs
        d = self.d
        N = self.N
        h = self.h
        sample = self.sample
        if not self.static_div:
            self.gen = Linear(self.name + "_gen", self.dram_config, self.trace_type, [d, d * 4], **kwargs)
            self.attention = Attention(self.name + "_attention", self.dram_config, self.trace_type, N, d, h, **kwargs)
            self.mlp_gate = Linear(self.name + "_mlp_gate", self.dram_config, self.trace_type, [d, sample], **kwargs)
            self.mlp_down = Linear(self.name + "_mlp_down", self.dram_config, self.trace_type, [sample, d], **kwargs)
            self.mlp_up = Linear(self.name + "_mlp_up", self.dram_config, self.trace_type, [d, sample], **kwargs)
            self.output = Linear(self.name + "_output", self.dram_config, self.trace_type, [d, 250880], **kwargs)
        else:
            self.gen = Linear_SD(self.name + "_gen", self.dram_config, self.trace_type, [d, d * 4], **kwargs)
            self.attention = Attention_SD(self.name + "_attention", self.dram_config, self.trace_type, N, d, h, **kwargs)
            self.mlp_gate = Linear_SD(self.name + "_mlp_gate", self.dram_config, self.trace_type, [d, sample], **kwargs)
            self.mlp_down = Linear_SD(self.name + "_mlp_down", self.dram_config, self.trace_type, [sample, d], **kwargs)
            self.mlp_up = Linear_SD(self.name + "_mlp_up", self.dram_config, self.trace_type, [d, sample], **kwargs)
            self.output = Linear_SD(self.name + "_output", self.dram_config, self.trace_type, [d, 250880], **kwargs)

        # self.layers = [self.mlp_gate]
        self.layers = [self.gen, self.attention, self.mlp_gate, self.mlp_down, self.mlp_up]
        self.tail_layers = [self.output]
