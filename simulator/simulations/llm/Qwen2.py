from .LLM import LLM
from .LinearLayer import Linear, Linear_SD
from .AttentionLayer import Attention, Attention_SD
from .GQALayer import Attention_GQA, Attention_GQA_SD

#Qwen2-0.5B
#https://zhuanlan.zhihu.com/p/31698213642

class Qwen2(LLM):
    head_group:int = 1
    def __init__(self, name, dram_config, trace_type, layer_num, N, h, d_kv, d, sample, batch=1, static_div=False, **kwargs):
        super().__init__(name, dram_config, trace_type, **kwargs)
        self.layer_num = layer_num
        self.N = N  
        self.h = h
        self.d_kv = d_kv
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
        d_kv = self.d_kv
        sample = self.sample
        
        if self.static_div:
            self.gen = Linear_SD(self.name + "_gen", self.dram_config, self.trace_type, [d_kv + d * 2, d], **kwargs)
            # self.attention = Attention_GQA(self.name + "_attention", self.dram_config, self.trace_type, N, d, d_kv, h, **kwargs)
            self.attention = Attention_SD(self.name + "_attention", self.dram_config, self.trace_type, N, d, h, **kwargs)
            self.mlp_gate = Linear_SD(self.name + "_mlp_gate", self.dram_config, self.trace_type, [d, sample], **kwargs)
            self.mlp_down = Linear_SD(self.name + "_mlp_down", self.dram_config, self.trace_type, [sample, d], **kwargs)
            self.mlp_up = Linear_SD(self.name + "_mlp_up", self.dram_config, self.trace_type, [d, sample], **kwargs)
            self.output = Linear_SD(self.name + "_output", self.dram_config, self.trace_type, [d, 151936], **kwargs)
        else:
            self.gen = Linear(self.name + "_gen", self.dram_config, self.trace_type, [d_kv + d * 2, d], **kwargs)
            self.attention = Attention_GQA(self.name + "_attention", self.dram_config, self.trace_type, N, d, d_kv, h, **kwargs)
            self.mlp_gate = Linear(self.name + "_mlp_gate", self.dram_config, self.trace_type, [d, sample], **kwargs)
            self.mlp_down = Linear(self.name + "_mlp_down", self.dram_config, self.trace_type, [sample, d], **kwargs)
            self.mlp_up = Linear(self.name + "_mlp_up", self.dram_config, self.trace_type, [d, sample], **kwargs)
            self.output = Linear(self.name + "_output", self.dram_config, self.trace_type, [d, 151936], **kwargs)

        # self.layers = [self.attention]
        self.layers = [self.gen, self.attention, self.mlp_gate, self.mlp_down, self.mlp_up]
        self.tail_layers = [self.output]
        # self.tail_layers = []
