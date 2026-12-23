
class ArchitetureConfig:
    n_channel: int
    n_rank: int
    n_bankgroup: int
    n_bank: int
    n_row: int
    n_col: int
    dq: int
    burst_length: int
    t_clk: int # ps
    cpu_clk_ratio: int
    row_open_cycle: int

    pim_wire_width: int
    pim_task_length: int
    double_rate: bool = False
    
    def __init__(self, n_channel, n_rank, **kwargs):
        self.n_channel = n_channel
        self.n_rank = n_rank
        for key, value in kwargs.items():
            setattr(self, key, value)
        self.cpu_clk = self.t_clk / self.cpu_clk_ratio

    def total_bank(self):
        return self.n_channel * self.n_rank * self.n_bankgroup * self.n_bank
    
    def bank_per_rank(self):
        return self.n_bank * self.n_bankgroup
    
    def bank_per_channel(self):
        return self.n_bank * self.n_rank * self.n_bankgroup

    @property
    def n_bl(self):
        return int(self.burst_length * 8 / self.dq / (int(self.double_rate) * 2))
    
    @property
    def panelty_compute(self): # byte per us per bank
        return self.pim_wire_width / 8 / self.t_clk * 1e6 / (1 + self.row_open_cycle / (self.n_col * 8 / self.pim_wire_width / 2))
    
    @property
    def panelty_xfer(self): # byte per us per channel
        return self.dq / 8 / self.t_clk * 1e6 * 2

class LPDDR5PIM_8Gb_x16 (ArchitetureConfig):
    n_bankgroup: int = 4
    n_bank: int = 4
    # n_col: int = 1024 * 2 // 8 # dq=16
    n_col: int = 1024 * 16 // 8 # dq=16
    t_clk: int = 1000000 / (6400/2)  # ps
    cpu_clk_ratio: int = 2   # 2.1GHz on average
    dram_clk_ratio: int = 3  # 3 GHz
    burst_length: int = 64
    dq: int = 16
    double_rate: bool = True
    row_open_cycle: int = 30

    pim_wire_width: int = 32 # bit,  ~8GB/s
    # pim_wire_width: int = 128 # bit,  32GB/s
    pim_task_length: int = 16 


class LPDDR6PIM_8Gb_x16 (ArchitetureConfig):
    n_bankgroup: int = 4
    n_bank: int = 4
    # n_col: int = 1024 * 2 // 8 # dq=16
    n_col: int = 1024 * 16 // 8 # dq=16
    t_clk: int = 1000000 / (12800/2)  # ps
    cpu_clk_ratio: int = 2   # 2.1GHz on average
    dram_clk_ratio: int = 3  # 3 GHz
    burst_length: int = 64
    dq: int = 21
    double_rate: bool = True
    row_open_cycle: int = 50

    pim_wire_width: int = 32 # bit,  ~8GB/s
    # pim_wire_width: int = 128 # bit,  32GB/s
    pim_task_length: int = 16 
    


        
def translate_bank_addr(bank_addr, dram_config):
    if dram_config.addr_mapping  in  ['RoBaRaBgChCo', 'RoBaRaBgCoCh']:
        bank = (bank_addr // (dram_config.n_rank * dram_config.n_bankgroup * dram_config.n_channel)) % dram_config.n_bank
        rank = (bank_addr // (dram_config.n_bankgroup *
                dram_config.n_channel)) % dram_config.n_rank
        bankgroup = (bank_addr // (dram_config.n_channel)) % dram_config.n_bankgroup
        channel = bank_addr % dram_config.n_channel
        return channel, rank, bankgroup, bank
    elif dram_config.addr_mapping == 'ChRaRoBaBgCo':
        channel = bank_addr // (dram_config.n_rank *
                                dram_config.n_bank *
                                dram_config.n_bankgroup)
        rank = (bank_addr // (dram_config.n_bank *
                              dram_config.n_bankgroup)) % dram_config.n_rank
        bank = (bank_addr // (dram_config.n_bankgroup)) % dram_config.n_bank
        bankgroup = bank_addr % dram_config.n_bankgroup
        return channel, rank, bankgroup, bank
    

def translate_local_addr(local_addr, dram_config):
    if dram_config.addr_mapping in ['RoBaRaBgChCo', 'RoBaRaBgCoCh']:
        row = local_addr // dram_config.n_col
        column = local_addr % dram_config.n_col
        return row, column
    elif dram_config.addr_mapping == 'ChRaRoBaBgCo':
        row = local_addr // dram_config.n_col
        column = local_addr % dram_config.n_col
        return row, column