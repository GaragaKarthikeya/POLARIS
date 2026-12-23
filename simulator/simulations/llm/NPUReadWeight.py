from sys import implementation
from .LLM import LLM
from .layer import Layer
import numpy as np


class NPUReadWeightLayer(Layer):
    weight_size: list
    division: list

    def __init__(self, name, dram_config, trace_type, weight_size, division, is_normal=True, **kwargs):
        super().__init__(name, dram_config, trace_type, **kwargs)
        self.weight_size = weight_size #[m, n]
        self.division = division
        if self.division[0] == -1:
            assert self.division[1] != -1
            self.division[0] = self.dram_config.total_bank() // self.division[1]
        elif self.division[1] == -1:
            assert self.division[0] != -1
            self.division[1] = self.dram_config.total_bank() // self.division[0]
        self.pim_num = self.dram_config.total_bank()
        self.pim_num_used = np.prod(self.division)
        self.is_normal = is_normal
       

    def auto_division_func(self):
        raise ValueError(f"{self.auto_division_func.__name__} of {NPUReadWeightLayer.__name__} is not implementated")
    
    
    def gen_trace_write_input(self, trace_path, clear_file=False, scale=1.0):
        raise ValueError(f"{self.gen_trace_write_input.__name__} of {NPUReadWeightLayer.__name__} is not implementated")
                                        
                                        
    def gen_trace_read_output(self, trace_path, clear_file=False, scale=1.0):
        m, n = self.weight_size
        d_m, d_n = self.division
        n_ch, n_ra, n_bg, n_ba, n_co = self.dram_config.n_channel, self.dram_config.n_rank, self.dram_config.n_bankgroup, self.dram_config.n_bank, self.dram_config.n_col
        bl = self.dram_config.burst_length

        if not self.is_normal:
            with open(trace_path, 'a+') as f:
                if clear_file:
                    f.truncate(0)
                cont_size_per_bank = int(np.ceil(n / d_n * self.data_type_weight / bl))
                cont_num_per_row = int(np.floor(n_co / cont_size_per_bank / bl))
                row_num_per_bank = int(np.ceil(m / d_m * scale / cont_num_per_row))
                # broadcast input
                for r in range(row_num_per_bank):
                    for ra in range (n_ra):
                        for ba in range (n_ba):
                            for bg in range (n_bg):
                                for coh in range(0, n_co, cont_size_per_bank * bl):
                                    for ch in range (n_ch):
                                        bank_id = ((ra * n_ba + ba) * n_bg + bg) * n_ch + ch
                                        if bank_id >= self.pim_num_used:
                                            continue
                                        for col in range (0, cont_size_per_bank * bl, bl):
                                            co = coh + col
                                            if r * cont_num_per_row * cont_size_per_bank * bl  + co >= m * n / d_m / d_n * self.data_type_weight * scale:
                                                break
                                            f.write(f"R {ch} {ra} {ba} {bg} {r} {co}\n")
        else:
            with open(trace_path, 'a+') as f:
                if clear_file:
                    f.truncate(0)
                data_mount = m * n * self.data_type_weight
                # broadcast input
                for r in range(10000):
                    for ra in range (n_ra):
                        for ba in range (n_ba):
                            for bg in range (n_bg):
                                for co in range(0, n_co, bl):
                                    for ch in range (n_ch):
                                        f.write(f"R {ch} {ra} {ba} {bg} {r} {co}\n")
                                        data_mount -= bl
                                        if data_mount <= 0:
                                            return


    def get_compute_length(self):
        return -1
        # raise ValueError(f"{self.get_compute_length.__name__} of {NPUReadWeightLayer.__name__} is not implementated")

        
    def gen_trace_compute_commandctrl(self, trace_path, clear_file=False, scale=1.0):
        raise ValueError(f"{self.gen_trace_compute_commandctrl.__name__} of {NPUReadWeightLayer.__name__} is not implementated")

class NPUReadWeight(LLM):
    head_group:int = 1
    def __init__(self, name, dram_config, trace_type, m, n, d_m, d_n, is_normal, **kwargs):
        super().__init__(name, dram_config, trace_type, **kwargs)
        self.layer_num = 1
        self.m = m  
        self.n = n
        self.d_m = d_m
        self.d_n = d_n
        self.is_normal = is_normal
        self.make_layers()

    def make_layers(self):
        kwargs = self.kwargs
        self.layer = NPUReadWeightLayer(self.name + "_layer", self.dram_config, self.trace_type, [self.m, self.n], [self.d_m, self.d_n], self.is_normal, **kwargs)

        self.layers = [self.layer]
        #self.layers = [self.gen, self.attention, self.mlp_gate, self.mlp_down, self.mlp_up]
        self.tail_layers = []
