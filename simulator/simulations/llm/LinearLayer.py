from .layer import Layer
import numpy as np
from random import randint 


class Linear(Layer):
    weight_size: list
    division: list

    def __init__(self, name, dram_config, trace_type, weight_size, is_lora=True, **kwargs):
        super().__init__(name, dram_config, trace_type, **kwargs)
        self.weight_size = weight_size # m * [m, n]
        self.pim_num = self.dram_config.total_bank()
        self.is_lora = is_lora
        # self.pim_num_used = self.pim_num
        
        # self.print(self.division)
        if "division" not in kwargs or not isinstance(self.division, list):
        # if (kwargs.get("division", ))
            if self.trace_type in ["commandreg_br", "commandreg_writeonly"]:
                self.division = [1, self.pim_num]
            else:
                # divide task
                # if (kwargs.get("auto_division", False)):
                # self.print("flag")
                if self.division == "auto":
                    self.auto_division_func()
                elif self.division == "uniform":
                    pim_num_sqrt = int(np.sqrt(self.pim_num))
                    if pim_num_sqrt **2 != self.pim_num:
                        pim_num_sqrt = int(np.sqrt(self.pim_num / 2))
                        self.division = [pim_num_sqrt, pim_num_sqrt * 2]
                    else:
                        self.division = [pim_num_sqrt, pim_num_sqrt]
                else:
                    m, n = self.weight_size
                    min_comm_num = np.inf
                    for d_m in range(1, self.weight_size[0]):
                        d_n = self.pim_num // d_m
                        write_num = d_n * m * 2# a panelty for write
                        read_num = d_m * n
                        comm_num = read_num + write_num
                        if (comm_num < min_comm_num):
                            min_comm_num = comm_num
                            self.division = [d_m, d_n]
        # self.pim_num_used = self.division[0] * self.division[1]

        d_m, d_n = self.division
        panelty_parts = [self.estimate_input_panelty(d_m, d_n), self.estimate_compute_panelty(d_m, d_n),self.estimate_output_panelty(d_m, d_n)]
        self.print(f"layer [{self.name}] divisioned: {self.division}, panelty: {sum(panelty_parts)}, parts: {panelty_parts}")
        
        used_bank_per_channel = int(np.ceil(d_m * d_n / self.dram_config.n_channel))
        # self.print(np.ceil(self.weight_size[0] / d_m * self.data_type) * used_bank_per_channel)
        
        m, n = self.weight_size
        pim_burst = self.dram_config.pim_task_length  * self.dram_config.pim_wire_width // 8
        # self.print(np.ceil(n / d_n) * self.data_type * used_bank_per_channel, used_bank_per_channel)
        # self.print( np.ceil(np.ceil(n / d_n) * self.data_type * used_bank_per_channel / self.dram_config.burst_length) * self.dram_config.burst_length)
        # self.print("pb::", pim_burst)
        # data_amount = np.ceil(m / d_m) * self.data_type
        # self.print(data_amount)
        # data_amount += np.ceil(m / d_m) * np.ceil(n / d_n) * self.data_type_weight
        # self.print(data_amount)
        # data_amount += np.ceil(n / d_n) * self.data_type
        # self.print(data_amount)
    @property
    def pim_num_used(self):
        if isinstance(self.division, list):
            return np.prod(self.division)
        else:
            return self.pim_num

    def auto_division_func(self):
        m, n = self.weight_size
        min_panelty = np.inf
        # min_panelty_parts = []
        # self.print(f"Auto divisioning layer {self.name}")
        for d_m in range(1, self.weight_size[0] + 1):
            for d_n in range(1, self.weight_size[1] + 1):
                if d_m * d_n > self.pim_num:
                    break
                panelty_parts = [self.estimate_input_panelty(d_m, d_n), self.estimate_compute_panelty(d_m, d_n),self.estimate_output_panelty(d_m, d_n)]
                panelty = sum(panelty_parts)
                if (panelty < min_panelty):
                    min_panelty = panelty
                    # min_panelty_parts = panelty_parts
                    self.division = [d_m, d_n]
        
    def estimate_output_panelty(self, d_m, d_n):
        _, n = self.weight_size
        used_bank_per_channel = int(np.ceil(d_m * d_n / self.dram_config.n_channel))
        data_amount = np.ceil(np.ceil(n / d_n) * self.data_type / self.dram_config.burst_length) * used_bank_per_channel * self.dram_config.burst_length
        return data_amount / self.dram_config.panelty_xfer
    
    def estimate_input_panelty(self, d_m, d_n):
        m, _ = self.weight_size
        used_bank_per_channel = int(np.ceil(d_m * d_n / self.dram_config.n_channel))
        data_amount = np.ceil(np.ceil(m / d_m) * self.data_type / self.dram_config.burst_length) * used_bank_per_channel * self.dram_config.burst_length
        return data_amount / self.dram_config.panelty_xfer
    
    def estimate_compute_panelty(self, d_m, d_n):
        m, n = self.weight_size
        # used_bank_per_channel = int(np.ceil(d_m * d_n / self.dram_config.n_channel))
        pim_burst = self.dram_config.pim_task_length  * self.dram_config.pim_wire_width // 8
        data_amount = np.ceil(np.ceil(m / d_m) * self.data_type / pim_burst) * pim_burst
        data_amount += np.ceil(np.ceil(m / d_m) * np.ceil(n / d_n) * self.data_type_weight / pim_burst) * pim_burst
        data_amount += np.ceil(np.ceil(n / d_n) * self.data_type / pim_burst) * pim_burst
        return data_amount / self.dram_config.panelty_compute
    
    
    def gen_trace_write_input(self, trace_path, clear_file=False, scale=1.0):
        m, _ = self.weight_size
        d_m, _ = self.division
        n_ch, n_ra, n_bg, n_ba, n_co = self.dram_config.n_channel, self.dram_config.n_rank, self.dram_config.n_bankgroup, self.dram_config.n_bank, self.dram_config.n_col
        pim_burst = self.dram_config.pim_task_length  * self.dram_config.pim_wire_width // 8


        rand_row = randint(0, 1 << 14)
        # self.print(m / d_m * self.data_type * scale, self.pim_num_used)
        if (self.trace_type in ["commandcontrol", "programmable"]):
            with open(trace_path, 'a+') as f:
                if clear_file:
                    f.truncate(0)
                input_row_num = int(np.ceil(m / d_m * self.data_type / n_co * scale))
                # broadcast input
                for r in range(input_row_num):
                    for co in range(0, n_co, self.dram_config.burst_length):
                        if r * n_co + co >= m / d_m * self.data_type * scale:
                            break
                        for ra in range (n_ra):
                            for ba in range (n_ba):
                                for bg in range (n_bg):
                                    for ch in range (n_ch):
                                        bank_id = ((ra * n_ba + ba) * n_bg + bg) * n_ch + ch
                                        if bank_id >= self.pim_num_used:
                                            continue
                                        f.write(f"W {ch} {ra} {ba} {bg} {r + rand_row} {co}\n")
        elif self.trace_type in ["commandreg", "commandreg_writeonly", "commandreg_br"]:
            with open(trace_path, 'a+') as f:
                if clear_file:
                    f.truncate(0)
                input_row_num = int(np.ceil(m / d_m * self.data_type / n_co * scale))
                # broadcast input
                for r in range(input_row_num):
                    for co in range(0, n_co, pim_burst):
                        if r * n_co + co > m / d_m * self.data_type * scale:
                            break
                        for ra in range (n_ra):
                            for ch in range (n_ch):
                                for co_l in range(0, pim_burst, self.dram_config.burst_length):
                                    if r * n_co + co + co_l > m / d_m * self.data_type * scale:
                                        break
                                    if self.trace_type != "commandreg_br":
                                        for ba in range (n_ba):
                                            for bg in range (n_bg):
                                                bank_id = ((ra * n_ba + ba) * n_bg + bg) * n_ch + ch
                                                if bank_id >= self.pim_num_used:
                                                    continue
                                                f.write(f"WR {ch} {ra} {ba} {bg} {r + rand_row} {co + co_l}\n")
                                    else:
                                        f.write(f"WB {ch} {ra} {0} {0} {r + rand_row} {co + co_l}\n")
                                for ba in range (n_ba):
                                    for bg in range (n_bg):
                                        bank_id = ((ra * n_ba + ba) * n_bg + bg) * n_ch + ch
                                        if bank_id >= self.pim_num_used:
                                            continue
                                        f.write(f"SR {ch} {ra} {ba} {bg} {r + rand_row} {co}\n")
                                            
        else:
            raise ValueError(f"Invalid trace_type: {self.trace_type}")
        return
                                        
                                        
    def gen_trace_read_output(self, trace_path, clear_file=False, scale=1.0):
        _, n = self.weight_size
        _, d_n = self.division
        n_ch, n_ra, n_bg, n_ba, n_co = self.dram_config.n_channel, self.dram_config.n_rank, self.dram_config.n_bankgroup, self.dram_config.n_bank, self.dram_config.n_col
        pim_burst = self.dram_config.pim_task_length  * self.dram_config.pim_wire_width // 8

        rand_row = randint(0, 1 << 14)
        # self.print(n / d_n * self.data_type * scale, self.pim_num_used)

        if (self.trace_type in ["commandcontrol", "programmable", "commandreg_writeonly"]):
        # if True:
            with open(trace_path, 'a+') as f:
                if clear_file:
                    f.truncate(0)
                output_row_num = int(np.ceil(n / d_n * self.data_type / n_co * scale))
                # broadcast input
                for r in range(output_row_num):
                    for ra in range (n_ra):
                        for ba in range (n_ba):
                            for bg in range (n_bg):
                                for co in range(0, n_co, self.dram_config.burst_length):
                                    if r * n_co + co >= n / d_n * self.data_type * scale:
                                        break
                                    for ch in range (n_ch):
                                        bank_id = ((ra * n_ba + ba) * n_bg + bg) * n_ch + ch
                                        if bank_id >= self.pim_num_used:
                                            continue
                                        f.write(f"R {ch} {ra} {ba} {bg} {r + rand_row} {co}\n")
        elif self.trace_type == "commandreg":
            with open(trace_path, 'a+') as f:
                if clear_file:
                    f.truncate(0)
                output_row_num = int(np.ceil(n / d_n * self.data_type / n_co * scale))
                # f.write(f"\t test {pim_burst}, {self.dram_config.burst_length} {n / d_n * self.data_type * scale}\n")
                # broadcast input
                for r in range(output_row_num):
                    for ra in range (n_ra):
                        for ba in range (n_ba):
                            for bg in range (n_bg):
                                for co in range(0, n_co, pim_burst):
                                    if r * n_co + co >= n / d_n * self.data_type * scale:
                                        break
                                    for ch in range (n_ch):
                                        bank_id = ((ra * n_ba + ba) * n_bg + bg) * n_ch + ch
                                        if bank_id >= self.pim_num_used:
                                            continue
                                        f.write(f"LR {ch} {ra} {ba} {bg} {r + rand_row} {co}\n")
                                        for co_l in range(0, pim_burst, self.dram_config.burst_length):
                                            if r * n_co + co_l + co > n / d_n * self.data_type * scale:
                                                break
                                            f.write(f"RR {ch} {ra} {ba} {bg} {r + rand_row} {co + co_l}\n")


    def get_compute_length(self):
        m, n = self.weight_size
        # input: 1*m, matrix: m*n, output: 1*n
        return (m + n // self.pim_num_used * m + n // self.pim_num_used) * self.data_type_weight

        
    def gen_trace_compute_commandctrl(self, trace_path, clear_file=False, scale=1.0):
        m, n = self.weight_size
        d_m, d_n = self.division
        n_ch, n_ra, n_bg, n_ba, n_co = self.dram_config.n_channel, self.dram_config.n_rank, self.dram_config.n_bankgroup, self.dram_config.n_bank, self.dram_config.n_col
        pim_burst = self.dram_config.pim_task_length  * self.dram_config.pim_wire_width // 8
        
        rand_row = randint(0, 1 << 14)
        rand_row1 = randint(0, 1 << 14)
        rand_row2 = randint(0, 1 << 14)
        
        # self.print(self.pim_num_used, int(np.ceil(m * n / self.pim_num_used * self.data_type_weight * scale)), 1)
        
        with open(trace_path, "a+") as f:
            if clear_file:
                f.truncate(0)
            # load input
            input_data_mount = int(np.ceil(m / d_m * self.data_type * scale))
            if self.is_lora :
                input_data_mount *= 17
            input_row_num = int(np.ceil(input_data_mount / n_co))
            # print(scale, m * self.data_type / n_co, input_row_num)
            for r in range(input_row_num):
                for co in range(0, n_co, pim_burst):
                    if r * n_co + co >= input_data_mount:
                        continue
                    for ra in range (n_ra):
                        for ba in range (n_ba):
                            for bg in range (n_bg):
                                for ch in range (n_ch):
                                    bank_id = ((ra * n_ba + ba) * n_bg + bg) * n_ch + ch
                                    if bank_id >= self.pim_num_used:
                                        continue
                                    f.write(f"L {ch} {ra} {ba} {bg} {r + rand_row} {co}\n")
            # compute
            weight_data_mount = int(np.ceil(m * n / self.pim_num_used * self.data_type_weight * scale))
            weight_row_num = int(np.ceil(weight_data_mount / n_co))
            for r in range(weight_row_num):
                for co in range(0, n_co, pim_burst):
                    if r * n_co + co >= weight_data_mount:
                        continue
                    for ra in range (n_ra):
                        for ba in range (n_ba):
                            for bg in range (n_bg):
                                for ch in range (n_ch):
                                    bank_id = ((ra * n_ba + ba) * n_bg + bg) * n_ch + ch
                                    if bank_id >= self.pim_num_used:
                                        continue
                                    f.write(f"L {ch} {ra} {ba} {bg} {r + rand_row1} {co}\n")
            # store output
            output_data_mount = int(np.ceil(n / d_n * self.data_type * scale))
            if self.is_lora :
                output_data_mount *= 17
            output_row_num = int(np.ceil(output_data_mount / n_co))
            for r in range(output_row_num):
                for co in range(0, n_co, pim_burst):
                    if r * n_co + co >= output_data_mount:
                        continue
                    for ra in range (n_ra):
                        for ba in range (n_ba):
                            for bg in range (n_bg):
                                for ch in range (n_ch):
                                    bank_id = ((ra * n_ba + ba) * n_bg + bg) * n_ch + ch
                                    if bank_id >= self.pim_num_used:
                                        continue
                                    f.write(f"S {ch} {ra} {ba} {bg} {r + rand_row2} {co}\n")

class Linear_SD(Layer):
    weight_size: list
    division: list

    def __init__(self, name, dram_config, trace_type, weight_size, **kwargs):
        super().__init__(name, dram_config, trace_type, **kwargs)
        self.weight_size = weight_size # m * [m, n]
        self.pim_num = self.dram_config.total_bank()
        self.pim_num_used = self.pim_num
        
        if "division" not in kwargs:
            if self.trace_type in ["commandreg_br", "commandreg_writeonly"]:
                self.division = [1, self.pim_num]
            else:
                # divide task
                m, n = self.weight_size
                min_comm_num = np.inf
                for d_m in range(1, self.weight_size[0]):
                    d_n = self.pim_num // d_m
                    write_num = d_n * m * 2 # a panelty for write
                    read_num = d_m * n
                    comm_num = read_num + write_num
                    if (comm_num < min_comm_num):
                        min_comm_num = comm_num
                        self.division = [d_m, d_n]
        self.pim_num_used = self.division[0] * self.division[1]
    
    
    def gen_trace_write_input(self, trace_path, clear_file=False, scale=1.0):
        m, _ = self.weight_size
        d_m, _ = self.division
        n_ch, n_ra, n_bg, n_ba, n_co = self.dram_config.n_channel, self.dram_config.n_rank, self.dram_config.n_bankgroup, self.dram_config.n_bank, self.dram_config.n_col
        pim_burst = self.dram_config.pim_task_length  * self.dram_config.pim_wire_width // 8


        rand_row = randint(0, 1 << 14)
        if (self.trace_type in ["commandcontrol", "programmable"]):
            with open(trace_path, 'a+') as f:
                if clear_file:
                    f.truncate(0)
                input_row_num = int(np.ceil(m / d_m * self.data_type / n_co * scale))
                # broadcast input
                for r in range(input_row_num):
                    for co in range(0, n_co, self.dram_config.burst_length):
                        if r * n_co + co > m / d_m * self.data_type * scale:
                            break
                        for ra in range (n_ra):
                            for ba in range (n_ba):
                                for bg in range (n_bg):
                                    for ch in range (n_ch):
                                        bank_id = (ra * n_ba + ba) * n_bg + ch
                                        if bank_id >= self.pim_num_used:
                                            continue
                                        f.write(f"W {ch} {ra} {ba} {bg} {r + rand_row} {co}\n")
        elif self.trace_type in ["commandreg", "commandreg_writeonly", "commandreg_br"]:
            with open(trace_path, 'a+') as f:
                if clear_file:
                    f.truncate(0)
                input_row_num = int(np.ceil(m / d_m * self.data_type / n_co * scale))
                # broadcast input
                for r in range(input_row_num):
                    for co in range(0, n_co, pim_burst):
                        if r * n_co + co > m / d_m * self.data_type * scale:
                            break
                        for ra in range (n_ra):
                            for ch in range (n_ch):
                                for co_l in range(0, pim_burst, self.dram_config.burst_length):
                                    if r * n_co + co + co_l > m / d_m * self.data_type * scale:
                                        break
                                    if self.trace_type != "commandreg_br":
                                        for ba in range (n_ba):
                                            for bg in range (n_bg):
                                                bank_id = (ra * n_ba + ba) * n_bg + ch
                                                if bank_id >= self.pim_num_used:
                                                    continue
                                                f.write(f"WR {ch} {ra} {ba} {bg} {r + rand_row} {co + co_l}\n")
                                    else:
                                        f.write(f"WB {ch} {ra} {0} {0} {r + rand_row} {co + co_l}\n")
                                for ba in range (n_ba):
                                    for bg in range (n_bg):
                                        bank_id = (ra * n_ba + ba) * n_bg + ch
                                        if bank_id >= self.pim_num_used:
                                            continue
                                        f.write(f"SR {ch} {ra} {ba} {bg} {r + rand_row} {co}\n")
                                            
        else:
            raise ValueError(f"Invalid trace_type: {self.trace_type}")
        return
                                        
                                        
    def gen_trace_read_output(self, trace_path, clear_file=False, scale=1.0):
        _, n = self.weight_size
        _, d_n = self.division
        n_ch, n_ra, n_bg, n_ba, n_co = self.dram_config.n_channel, self.dram_config.n_rank, self.dram_config.n_bankgroup, self.dram_config.n_bank, self.dram_config.n_col
        pim_burst = self.dram_config.pim_task_length  * self.dram_config.pim_wire_width // 8

        rand_row = randint(0, 1 << 14)

        if (self.trace_type in ["commandcontrol", "programmable", "commandreg_writeonly"]):
        # if True:
            with open(trace_path, 'a+') as f:
                if clear_file:
                    f.truncate(0)
                output_row_num = int(np.ceil(n / d_n * self.data_type / n_co * scale))
                # broadcast input
                for r in range(output_row_num):
                    for ra in range (n_ra):
                        for ba in range (n_ba):
                            for bg in range (n_bg):
                                for co in range(0, n_co, self.dram_config.burst_length):
                                    if r * n_co + co > n / d_n * self.data_type * scale:
                                        break
                                    for ch in range (n_ch):
                                        bank_id = (ra * n_ba + ba) * n_bg + ch
                                        if bank_id >= self.pim_num_used:
                                            continue
                                        f.write(f"R {ch} {ra} {ba} {bg} {r + rand_row} {co}\n")
        elif self.trace_type == "commandreg":
            with open(trace_path, 'a+') as f:
                if clear_file:
                    f.truncate(0)
                output_row_num = int(np.ceil(n / d_n * self.data_type / n_co * scale))
                # f.write(f"\t test {pim_burst}, {self.dram_config.burst_length} {n / d_n * self.data_type * scale}\n")
                # broadcast input
                for r in range(output_row_num):
                    for ra in range (n_ra):
                        for ba in range (n_ba):
                            for bg in range (n_bg):
                                for co in range(0, n_co, pim_burst):
                                    if r * n_co + co > n / d_n * self.data_type * scale:
                                        break
                                    for ch in range (n_ch):
                                        bank_id = (ra * n_ba + ba) * n_bg + ch
                                        if bank_id >= self.pim_num_used:
                                            continue
                                        f.write(f"LR {ch} {ra} {ba} {bg} {r + rand_row} {co}\n")
                                        for co_l in range(0, pim_burst, self.dram_config.burst_length):
                                            if r * n_co + co_l + co > n / d_n * self.data_type * scale:
                                                break
                                            f.write(f"RR {ch} {ra} {ba} {bg} {r + rand_row} {co + co_l}\n")


    def get_compute_length(self):
        m, n = self.weight_size
        # input: 1*m, matrix: m*n, output: 1*n
        return (m + n // self.pim_num_used * m + n // self.pim_num_used) * self.data_type_weight

        
    def gen_trace_compute_commandctrl(self, trace_path, clear_file=False, scale=1.0):
        m, n = self.weight_size
        n_ch, n_ra, n_bg, n_ba, n_co = self.dram_config.n_channel, self.dram_config.n_rank, self.dram_config.n_bankgroup, self.dram_config.n_bank, self.dram_config.n_col
        pim_burst = self.dram_config.pim_task_length  * self.dram_config.pim_wire_width // 8
        
        rand_row = randint(0, 1 << 14)
        rand_row1 = randint(0, 1 << 14)
        rand_row2 = randint(0, 1 << 14)
        
        with open(trace_path, "a+") as f:
            if clear_file:
                f.truncate(0)
            # load input
            input_data_mount = m * self.data_type * scale
            input_row_num = int(np.ceil(input_data_mount / n_co))
            print(scale, m * self.data_type / n_co, input_row_num)
            for r in range(input_row_num):
                for co in range(0, n_co, pim_burst):
                    if r * n_co + co > input_data_mount:
                        continue
                    for ra in range (n_ra):
                        for ba in range (n_ba):
                            for bg in range (n_bg):
                                for ch in range (n_ch):
                                    bank_id = (ra * n_ba + ba) * n_bg + ch
                                    if bank_id >= self.pim_num_used:
                                        continue
                                    f.write(f"L {ch} {ra} {ba} {bg} {r + rand_row} {co}\n")
            # compute
            weight_data_mount = m * n / self.pim_num * self.data_type_weight * scale
            weight_row_num = int(np.ceil(weight_data_mount / n_co))
            for r in range(weight_row_num):
                for co in range(0, n_co, pim_burst):
                    if r * n_co + co > weight_data_mount:
                        continue
                    for ra in range (n_ra):
                        for ba in range (n_ba):
                            for bg in range (n_bg):
                                for ch in range (n_ch):
                                    bank_id = (ra * n_ba + ba) * n_bg + ch
                                    if bank_id >= self.pim_num_used:
                                        continue
                                    f.write(f"L {ch} {ra} {ba} {bg} {r + rand_row1} {co}\n")
            # store output
            output_data_mount = n // self.pim_num * self.data_type * scale
            output_row_num = int(np.ceil(output_data_mount / n_co))
            for r in range(output_row_num):
                for co in range(0, n_co, pim_burst):
                    if r * n_co + co > output_data_mount:
                        continue
                    for ra in range (n_ra):
                        for ba in range (n_ba):
                            for bg in range (n_bg):
                                for ch in range (n_ch):
                                    bank_id = (ra * n_ba + ba) * n_bg + ch
                                    if bank_id >= self.pim_num_used:
                                        continue
                                    f.write(f"S {ch} {ra} {ba} {bg} {r + rand_row2} {co}\n")