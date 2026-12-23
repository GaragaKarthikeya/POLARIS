from .layer import Layer
from .LinearLayer import Linear, Linear_SD
from .SoftmaxLayer import Softmax
from common import div_ceil
import numpy as np

class Attention(Layer):
    N_size: int
    d_size: int
    head_num: int

    k_cache: Linear
    v_cache: Linear
    softmax: Softmax

    def __init__(self, name, dram_config, trace_type, N, d, head_num, **kwargs):
        super().__init__(name, dram_config, trace_type, **kwargs)
        self.N_size = N
        self.d_size = d
        self.head_num = head_num
        self.pim_num = self.dram_config.total_bank()
        
        # k cache
        self.k_cache = Linear( self.name + "_k_cache", dram_config, self.trace_type, [d, N], division=[head_num, self.pim_num // head_num], **kwargs)
        self.softmax = Softmax(self.name + "_softmax", dram_config, self.trace_type, N * head_num, **kwargs)
        # v cache
        self.v_cache = Linear(self.name + "_v_cache", dram_config, self.trace_type, [N, d], division=[self.pim_num // head_num, head_num], **kwargs)

        # if kwargs.get("auto_division", False):
        if self.division == "auto":
            self.auto_division_func()
            
    def auto_division_func(self):
        N, d = self.N_size, self.d_size
        head_num = self.head_num
        min_panelty = np.inf
        for d_m in range(head_num, d + head_num, head_num):
            for d_n in range (1, N):
                if (d_m * d_n > self.pim_num):
                    continue
                input_panelty = self.k_cache.estimate_input_panelty(d_m, d_n)
                compute_panelty = self.k_cache.estimate_compute_panelty(d_m, d_n)
                compute_panelty += self.v_cache.estimate_compute_panelty(d_m, d_n)
                output_panelty = self.k_cache.estimate_output_panelty(d_m, d_n)
                mid_panelty = 0
                if d_m > head_num and d_n > 1:
                    mid_panelty = self.k_cache.estimate_output_panelty(d_m, d_n)
                if input_panelty + compute_panelty + output_panelty + mid_panelty < min_panelty:
                    self.k_cache.division = [d_m, d_n]
                    self.v_cache.division = [d_m, d_n]
                    min_panelty = input_panelty + compute_panelty + output_panelty + mid_panelty
                    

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
       
       
class Attention_SD(Layer):
    N_size: int
    d_size: int
    head_num: int

    k_cache: Linear
    v_cache: Linear
    softmax: Softmax

    def __init__(self, name, dram_config, trace_type, N, d, head_num, **kwargs):
        super().__init__(name, dram_config, trace_type, **kwargs)
        self.N_size = N
        self.d_size = d
        self.head_num = head_num
        self.pim_num = self.dram_config.total_bank()

        # k cache
        self.k_cache = Linear_SD( self.name + "_k_cache", dram_config, self.trace_type, [d, N], division=[head_num, self.pim_num // head_num], **kwargs)
        self.softmax = Softmax(self.name + "_softmax", dram_config, self.trace_type, N * head_num, **kwargs)
        # v cache
        self.v_cache = Linear_SD(self.name + "_v_cache", dram_config, self.trace_type, [N, d], division=[self.pim_num // head_num, head_num], **kwargs)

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
         