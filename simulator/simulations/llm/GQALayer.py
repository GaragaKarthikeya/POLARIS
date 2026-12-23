from .layer import Layer
from .LinearLayer import Linear, Linear_SD
from .SoftmaxLayer import Softmax
from common import div_ceil
import numpy as np

class Attention_GQA(Layer):
    N_size: int
    d_size: int
    head_num: int
    d_kv_size: int

    k_cache: Linear
    v_cache: Linear
    softmax: Softmax

    def __init__(self, name, dram_config, trace_type, N, d, d_kv, head_num, **kwargs):
        super().__init__(name, dram_config, trace_type, **kwargs)
        self.N_size = N
        self.d_size = d
        self.d_kv_size = d_kv
        self.head_num = head_num
        self.pim_num = self.dram_config.total_bank()
        g = d // d_kv
        self.head_group_num = g

        # k cache
        # self.k_cache = Linear( self.name + "_k_cache", dram_config, self.trace_type, [d_kv, N * g], division=[head_num, 1], **kwargs)
        kwargs.pop("print")
        kwargs.pop("division", None)
        self.k_cache = Linear( self.name + "_k_cache", dram_config, self.trace_type, [d_kv, N * g], division=[self.head_group_num, 1], is_lora = False, **kwargs)
        # self.k_cache = Linear( self.name + "_k_cache", dram_config, self.trace_type, [d_kv, N * g], division=[self.head_group_num, self.pim_num // self.head_group_num], **kwargs)
        self.softmax = Softmax(self.name + "_softmax", dram_config, self.trace_type, N * g * d_kv, **kwargs)
        # v cache
        self.v_cache = Linear(self.name + "_v_cache", dram_config, self.trace_type, [N*g, d_kv], division=[1, self.head_group_num], is_lora = False, **kwargs)
        # self.v_cache = Linear(self.name + "_v_cache", dram_config, self.trace_type, [N*g, d_kv], division=[self.pim_num // self.head_group_num, self.head_group_num], **kwargs)
        # self.v_cache = Linear(self.name + "_v_cache", dram_config, self.trace_type, [N*g, d_kv], division=[1, head_num], **kwargs)
        # if kwargs.get("auto_division", False):
        # self.print(self.division)
        if self.division == "auto":
            self.auto_division_func()
            
        self.division = [self.k_cache.division, self.v_cache.division]
        self.softmax.pim_num_used = self.k_cache.pim_num_used
        
        d_m, d_n = self.k_cache.division
        input_panelty = self.k_cache.estimate_input_panelty(d_m, d_n)
        compute_panelty = self.k_cache.estimate_compute_panelty(d_m, d_n)
        compute_panelty += self.v_cache.estimate_compute_panelty(d_n, d_m)
        compute_panelty += self.softmax.estimate_compute_panelty(d_m* d_n)
        output_panelty = self.v_cache.estimate_output_panelty(d_n, d_m)
        mid_panelty = 0
        head_group = self.head_num // self.head_group_num
        if d_m > head_group and d_n > 1:
            mid_panelty = self.k_cache.estimate_output_panelty(d_m, d_n)
        panelty_parts = [input_panelty, compute_panelty, output_panelty + mid_panelty]
        self.print(f"layer [{self.name}] divisioned: {self.division}, panelty: {sum(panelty_parts)}, parts: {panelty_parts}")
            
    def auto_division_func(self):
        N, d, g, d_kv = self.N_size, self.d_size, self.head_group_num, self.d_kv_size
        head_group = self.head_num // self.head_group_num
        min_panelty = np.inf
        min_panelty_parts = []
        # self.print(f"Auto divisioning layer {self.name}")
        for d_m in range(head_group, d_kv + head_group, head_group):
            for d_n in range (1, N * g):
                if (d_m * d_n > self.pim_num):
                    break
                input_panelty = self.k_cache.estimate_input_panelty(d_m, d_n)
                compute_panelty = self.k_cache.estimate_compute_panelty(d_m, d_n)
                compute_panelty += self.v_cache.estimate_compute_panelty(d_n, d_m)
                output_panelty = self.v_cache.estimate_output_panelty(d_n, d_m)
                mid_panelty = 0
                if d_m > head_group and d_n > 1:
                    mid_panelty = self.k_cache.estimate_output_panelty(d_m, d_n)
                if input_panelty + compute_panelty + output_panelty + mid_panelty < min_panelty:
                    self.k_cache.division = [d_m, d_n]
                    self.v_cache.division = [d_n, d_m]
                    self.softmax.division = [d_n, d_m]
                    self.softmax.pim_num_used = d_n * d_m
                    min_panelty = input_panelty + compute_panelty + output_panelty + mid_panelty
                    min_panelty_parts = [input_panelty, compute_panelty, output_panelty + mid_panelty]
                    # self.print(f"\t update divisioned: {self.k_cache.division}, panelty: {min_panelty}, parts: {min_panelty_parts}")

    def gen_trace_write_input(self, trace_path, clear_file=False, scale=1.0):
        self.k_cache.gen_trace_write_input(trace_path, clear_file, scale)

    def gen_trace_read_output(self, trace_path, clear_file=False, scale=1.0):
        self.v_cache.gen_trace_read_output(trace_path, clear_file, scale)
        self.k_cache.gen_trace_read_output(trace_path, False, scale) # read k output to compute softmax, do not need to write back, because only write the max value to each bank

    
    def get_compute_length(self):
        length = 0
        length += self.k_cache.get_compute_length()
        length += self.softmax.get_compute_length()
        length += self.v_cache.get_compute_length()
        return length


    def gen_trace_compute_commandctrl(self, trace_path, clear_file=False, scale=1.0):
        self.k_cache.gen_trace_compute_commandctrl(trace_path, clear_file, scale)
        self.softmax.gen_trace_compute_commandctrl(trace_path, False, scale)
        self.v_cache.gen_trace_compute_commandctrl(trace_path, False, scale)
        

class Attention_GQA_SD(Layer):
    N_size: int
    d_size: int
    head_num: int
    d_kv_size: int

    k_cache: Linear
    v_cache: Linear
    softmax: Softmax

    def __init__(self, name, dram_config, trace_type, N, d, d_kv, head_num, **kwargs):
        super().__init__(name, dram_config, trace_type, **kwargs)
        self.N_size = N
        self.d_size = d
        self.d_kv_size = d_kv
        self.head_num = head_num
        self.pim_num = self.dram_config.total_bank()
        g = d // d_kv
        self.head_group_num = g

        # k cache
        # self.k_cache = Linear( self.name + "_k_cache", dram_config, self.trace_type, [d_kv, N * g], division=[head_num, 1], **kwargs)
        self.k_cache = Linear_SD( self.name + "_k_cache", dram_config, self.trace_type, [d_kv, N * g], division=[self.head_group_num, self.pim_num // self.head_group_num], **kwargs)
        self.softmax = Softmax(self.name + "_softmax", dram_config, self.trace_type, N * head_num, **kwargs)
        # v cache
        self.v_cache = Linear_SD(self.name + "_v_cache", dram_config, self.trace_type, [N*g, d_kv], division=[self.pim_num // self.head_group_num, self.head_group_num], **kwargs)
        # self.v_cache = Linear(self.name + "_v_cache", dram_config, self.trace_type, [N*g, d_kv], division=[1, head_num], **kwargs)

    def gen_trace_write_input(self, trace_path, clear_file=False, scale=1.0):
        self.k_cache.gen_trace_write_input(trace_path, clear_file, scale)

    def gen_trace_read_output(self, trace_path, clear_file=False, scale=1.0):
        self.v_cache.gen_trace_read_output(trace_path, clear_file, scale)
        self.k_cache.gen_trace_read_output(trace_path, False, scale) # read k output to compute softmax, do not need to write back, because only write the max value to each bank

    
    def get_compute_length(self):
        length = 0
        length += self.k_cache.get_compute_length()
        length += self.softmax.get_compute_length()
        length += self.v_cache.get_compute_length()
        return length


    def gen_trace_compute_commandctrl(self, trace_path, clear_file=False, scale=1.0):
        self.k_cache.gen_trace_compute_commandctrl(trace_path, clear_file, scale)
        self.softmax.gen_trace_compute_commandctrl(trace_path, False, scale)
        self.v_cache.gen_trace_compute_commandctrl(trace_path, False, scale)