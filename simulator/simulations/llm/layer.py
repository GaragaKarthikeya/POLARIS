from abc import ABC, abstractmethod
import numpy as np
import os

import sys
sys.path.append('../')

from common import div_ceil, ArchitetureConfig


class Layer(ABC):
    pim_num: int
    name: str
    trace_file_name: str
    batch: int = 1
    dram_config: ArchitetureConfig
    data_type: int = 2
    data_type_weight: int = 1
    print = print
    division: list=[]

    trace_ten_part: str = "all"

    trace_type: str = None # [programmable, commandcontrol]

    def __init__(self, name, dram_config, trace_type, **kwargs):
        self.name = name
        self.batch = 1
        self.dram_config = dram_config
        self.trace_type = trace_type
        assert (self.trace_type in ["commandcontrol", "programmable", "commandreg", "commandreg_writeonly", "commandreg_br"])
        self.iso3 = kwargs.get("iso3", False)
        kwargs.pop("iso3", None)
        for key, value in kwargs.items():
            self.__setattr__(key, value)
        

    @abstractmethod
    def gen_trace_write_input(self, trace_path, clear_file=False, scale=1.0):
        pass

    @abstractmethod
    def gen_trace_read_output(self, trace_path, clear_file=False, scale=1.0):
        pass
    
    # @abstractmethod 
    def gen_trace_compute(self, trace_path, clear_file=False, scale=1.0):
        if self.trace_type == "commandcontrol" or self.trace_type == "commandreg" or self.trace_type == "commandreg_br":
            self.gen_trace_compute_commandctrl(trace_path, clear_file, scale)
        elif self.trace_type == "programmable":
            n_ch, n_ra, n_bg, n_ba, n_co = self.dram_config.n_channel, self.dram_config.n_rank, self.dram_config.n_bankgroup, self.dram_config.n_bank, self.dram_config.n_col
            with open(trace_path, "a+") as f:
                if clear_file:
                    f.truncate(0)
                for ra in range (n_ra):
                    for ba in range (n_ba):
                        for bg in range (n_bg):
                            for ch in range (n_ch):
                                f.write(f"T {int(self.get_compute_length() * scale)} {ch} {ra} {ba} {bg} {0} {0}\n")
    
    def gen_trace(self, trace_path, clear_file=False, block_size=None):
        scale = 1.0
        if block_size is not None and block_size != -1:
            scale = block_size / (self.get_compute_length() * self.pim_num)
            if scale > 1.0:
                scale = 1.0
        self.print(f"Gen Trace [{self.name}]: len {self.get_compute_length()}, scale {scale}, division {self.division}")
        if self.trace_ten_part == "all":
            self.gen_trace_write_input(trace_path, clear_file, scale)
            if (not self.iso3):
                with open(trace_path, "a+") as f:
                    f.write(f"B {0}\n")
            self.gen_trace_compute(trace_path, False, scale)
            if (not self.iso3):
                with open(trace_path, "a+") as f:
                    f.write(f"B {0}\n")
            #self.gen_trace_compute(trace_path, clear_file)
            self.gen_trace_read_output(trace_path, False, scale)
        elif self.trace_ten_part == "write_compute":
            self.gen_trace_write_input(trace_path, clear_file, scale)
            if (not self.iso3):
                with open(trace_path, "a+") as f:
                    f.write(f"B {0}\n")
            self.gen_trace_compute(trace_path, False, scale)
            if (not self.iso3):
                with open(trace_path, "a+") as f:
                    f.write(f"B {0}\n")
            #self.gen_trace_compute(trace_path, clear_file)
            # self.gen_trace_read_output(trace_path, False, scale)
        elif self.trace_ten_part == "compute_only":
            self.gen_trace_compute(trace_path, clear_file, scale)
        elif self.trace_ten_part == "read_only":
            self.gen_trace_read_output(trace_path, clear_file, scale)
        elif self.trace_ten_part == "write_only":
            self.gen_trace_write_input(trace_path, clear_file, scale)
        else:
            raise ValueError(f"Invalid trace_ten_part: {self.trace_ten_part}")
        
        with open(trace_path, "a+") as f:
            f.write(f"B {0}\n")
        return scale
    
    @abstractmethod
    def get_compute_length(self) -> int:
        pass

        

    @abstractmethod
    def gen_trace_compute_commandctrl(self, trace_path, clear_file=False):
        pass
