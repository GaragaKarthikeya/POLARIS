from .layer import Layer
import numpy as np



class Softmax(Layer):
    input_size: list
    division: list = []

    def __init__(self, name, dram_config, trace_type, input_size, **kwargs):
        super().__init__(name, dram_config, trace_type, **kwargs)
        self.input_size = input_size # m
        self.pim_num = self.dram_config.total_bank()
        self.pim_num_used = self.pim_num

    def gen_trace_write_input(self, trace_path, clear_file=False, scale=1.0):
        m = self.input_size
        n_ch, n_ra, n_bg, n_ba, n_co = self.dram_config.n_channel, self.dram_config.n_rank, self.dram_config.n_bankgroup, self.dram_config.n_bank, self.dram_config.n_col
        pim_burst = self.dram_config.pim_task_length  * self.dram_config.pim_wire_width // 8

        rand_row = randint(0, 1 << 14)

        if (self.trace_type in ["commandcontrol", "programmable"]):
            with open(trace_path, 'a+') as f:
                if clear_file:
                    f.truncate(0)
                input_row_num = int(np.ceil(m // self.pim_num * self.data_type / n_co * scale))
                # broadcast input
                for r in range(input_row_num):
                    for ra in range (n_ra):
                        for ba in range (n_ba):
                            for bg in range (n_bg):
                                for co in range(0, n_co, self.dram_config.burst_length):
                                    if r * n_co + co > m // self.pim_num * self.data_type:
                                        continue
                                    for ch in range (n_ch):
                                        f.write(f"W {ch} {ra} {ba} {bg} {r + rand_row} {co}\n")
        elif self.trace_type in ["commandreg", "commandreg_writeonly", "commandreg_br"]: 
            with open(trace_path, 'a+') as f:
                if clear_file:
                    f.truncate(0)
                input_row_num = int(np.ceil(m // self.pim_num * self.data_type / n_co * scale))
                # broadcast input
                for r in range(input_row_num):
                    for ra in range (n_ra):
                        for ba in range (n_ba):
                            for bg in range (n_bg):
                                for co in range(0, n_co, pim_burst):
                                    if r * n_co + co > m // self.pim_num * self.data_type * scale:
                                        continue
                                    for ch in range (n_ch):
                                        f.write(f"WR {ch} {ra} {ba} {bg} {r + rand_row} {co}\n")
                                        for co_l in range(0, pim_burst, self.dram_config.burst_length):
                                            f.write(f"SR {ch} {ra} {ba} {bg} {r + rand_row} {co}\n")
                                        
                                        
    def gen_trace_read_output(self, trace_path, clear_file=False, scale=1.0):
        m = self.input_size
        n_ch, n_ra, n_bg, n_ba, n_co = self.dram_config.n_channel, self.dram_config.n_rank, self.dram_config.n_bankgroup, self.dram_config.n_bank, self.dram_config.n_col   
        rand_row = randint(0, 1 << 14)

        if (self.trace_type in ["commandcontrol", "programmable", "commandreg_writeonly"]):
            with open(trace_path, 'a+') as f:
                if clear_file:
                    f.truncate(0)
                output_row_num = int(np.ceil(m // self.pim_num * self.data_type / n_co * scale))
                # broadcast input
                for r in range(output_row_num):
                    for ra in range (n_ra):
                        for ba in range (n_ba):
                            for bg in range (n_bg):
                                for co in range(0, n_co, self.dram_config.burst_length):
                                    if r * n_co + co > m // self.pim_num * self.data_type * scale:
                                        break
                                    for ch in range (n_ch):
                                        f.write(f"R {ch} {ra} {ba} {bg} {r + rand_row} {co}\n")
        elif self.trace_type == "commandreg":
            with open(trace_path, 'a+') as f:
                if clear_file:
                    f.truncate(0)
                output_row_num = int(np.ceil(m // self.pim_num * self.data_type / n_co * scale))
                # broadcast input
                for r in range(output_row_num):
                    for ra in range (n_ra):
                        for ba in range (n_ba):
                            for bg in range (n_bg):
                                for co in range(0, n_co, pim_burst):
                                    if r * n_co + co > n / d_n * self.data_type * scale:
                                        break
                                    for ch in range (n_ch):
                                        f.write(f"LR {ch} {ra} {ba} {bg} {r + rand_row} {co}\n")
                                        for co_l in range(0, pim_burst, self.dram_config.burst_length):
                                            f.write(f"RR {ch} {ra} {ba} {bg} {r + rand_row} {co}\n")

            
    def get_compute_length(self):
        m = self.input_size
        return m // self.pim_num * self.data_type * 2
    
    
    def estimate_compute_panelty(self, d):
        m = self.input_size
        # used_bank_per_channel = int(np.ceil(d_m * d_n / self.dram_config.n_channel))
        pim_burst = self.dram_config.pim_task_length  * self.dram_config.pim_wire_width // 8
        data_amount = np.ceil(np.ceil(m / d) * self.data_type / pim_burst) * pim_burst
        data_amount += np.ceil(np.ceil(m / d) * self.data_type / pim_burst) * pim_burst
        return data_amount / self.dram_config.panelty_compute
    
    def gen_trace_compute_commandctrl(self, trace_path, clear_file=False, scale=1.0):
        m = self.input_size
        n_ch, n_ra, n_bg, n_ba, n_co = self.dram_config.n_channel, self.dram_config.n_rank, self.dram_config.n_bankgroup, self.dram_config.n_bank, self.dram_config.n_col
        pim_burst = self.dram_config.pim_task_length  * self.dram_config.pim_wire_width // 8
        with open(trace_path, "a+") as f:
            if clear_file:
                f.truncate(0)
            # load input
            input_data_mount = m // self.pim_num_used * self.data_type * scale
            input_row_num = int(np.ceil(input_data_mount / n_co))
            for r in range(input_row_num):
                for ra in range (n_ra):
                    for ba in range (n_ba):
                        for bg in range (n_bg):
                            for co in range(0, n_co, pim_burst):
                                if r * n_co + co >= input_data_mount:
                                    continue
                                for ch in range (n_ch):
                                    bank_id = ((ra * n_ba + ba) * n_bg + bg) * n_ch + ch
                                    if bank_id >= self.pim_num_used:
                                        continue
                                    f.write(f"L {ch} {ra} {ba} {bg} {r} {co}\n")
            # store output
            output_data_mount = m // self.pim_num * self.data_type * scale
            output_row_num = int(np.ceil(output_data_mount / n_co))
            for r in range(output_row_num):
                for ra in range (n_ra):
                    for ba in range (n_ba):
                        for bg in range (n_bg):
                            for co in range(0, n_co, pim_burst):
                                if r * n_co + co > output_data_mount:
                                    continue
                                for ch in range (n_ch):
                                    f.write(f"S {ch} {ra} {ba} {bg} {r} {co}\n")


