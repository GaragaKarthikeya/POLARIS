
import sys
sys.path.append("../")
sys.path.append("simulations")
from common import run_ramulator2, ConfigUpdateDict, read_result_flat, update_yaml_file
import os
import time
import numpy as np


result_dict = {
    "cpu_cycle": "cycles_recorded_core_0",
    "sim_start_cycle": "simulation_start_clk",
    "cpu_insts": "insts_retired_core_0",
    "memory_system_cycles": "memory_system_cycles",
    "ave_read_latency": "avg_read_latency_",
    "pim_pause_num": "block_pause_count_",
    "cmd_bdw_issue_cycle": "cmd_bdw_issue_cycle_",
    "average_idle_cycle": "average_idle_cycle_",
    "average_idle_cycle_usable": "average_idle_cycle_usable_",
    "average_data_tx_cycle": "average_data_tx_cycle_",
    "data_bdw_leisure_cycle": "data_bdw_leisure_cycle_",
    "row_hits": "read_row_hits_",
    "reqs": "num_read_reqs_",
    "mc_leisure_cycle": "leisure_cycle_",
    "total_energy": "total_energy",
}
controller_key = ["ave_read_latency", "pim_pause_num", "cmd_bdw_issue_cycle", "average_idle_cycle", "average_idle_cycle_usable", "average_data_tx_cycle", "data_bdw_leisure_cycle", "row_hits", "reqs", "mc_leisure_cycle"]

def get_latency_ms(result_dict, dram_config):
    layer_cycle = result_dict["cpu_cycle"]
    sim_start_cycle = result_dict["sim_start_cycle"]
    latency = ((layer_cycle - sim_start_cycle) / 1000000 / dram_config.cpu_clk_ratio * dram_config.dram_clk_ratio) * dram_config.t_clk / 1000 # ms
    return latency

class ResultDataType:
    latency = 0
    cpu_insts = 0
    memory_cycles = 0
    bank_average_idle_cycles = 0
    bank_average_idle_cycles_usable = 0
    bank_average_data_tx_cycles = 0
    bus_leisure_cycles = 0
    mc_leisure_cycles = 0
    cmd_used_cycles = 0
    pause_num = 0
    read_reqs = 0
    read_row_hits = 0
    total_energy = 0
    
    
class ResultCollector:
    layer_data: ResultDataType = None
    tail_data: ResultDataType = None 
    
    update_config_lambda = None
    pim_type = 0
    dram_config = None
    layer_num = 0
    cpu_trace_name = ""
    origin_config_path = ""
    print = print
    total_latency = 0
    pim_task_len = None
    pim_trace = "pim.trace"
    
    def __init__(self, update_config_lambda, origin_config_path, pim_type, dram_config, layer_num, cpu_trace_name, override_pim_task_len = None, override_pim_trace=None):
        self.update_config_lambda = update_config_lambda
        self.pim_type = pim_type
        self.dram_config = dram_config
        self.layer_num = layer_num
        self.layer_data = ResultDataType()
        self.tail_data = ResultDataType()
        self.cpu_trace_name = cpu_trace_name
        self.origin_config_path = origin_config_path
        if override_pim_task_len is not None:
            self.pim_task_len = override_pim_task_len
        if override_pim_trace is not None:
            self.pim_trace = override_pim_trace
    
    def redirect_print(self, print_func):
        self.print=print_func
        
    def simulate_layer(self, layer_name: str, layer_path, layer_scale, iter_, print_info=True, cpu_insts=None, prefix=""):
        return self.simulate_a_layer(self.layer_data, layer_name, layer_path, layer_scale, iter_, print_info, cpu_insts, prefix)
        
    def simulate_tail(self, layer_name: str, layer_path, layer_scale, iter_, print_info=True, cpu_insts=None, prefix=""):
        return self.simulate_a_layer(self.tail_data, layer_name, layer_path, layer_scale, iter_, print_info, cpu_insts, prefix)
        
    def summarize(self, title = ""):
        self.print(f"---------summary [{title}]------------")
        self.total_latency = self.layer_data.latency * self.layer_num + self.tail_data.latency
        self.print(f"layer_latency: {self.layer_data.latency} * {self.layer_num}={self.layer_data.latency * self.layer_num} ms, tail_latency: {self.tail_data.latency} ms")
        self.print(f"decode latency: {self.total_latency} ms")
        pim_throughput  = 1000 / self.total_latency
        self.print(f"pim throughput: {pim_throughput} samples/s")
        cpu_insts = self.layer_data.cpu_insts * self.layer_num + self.tail_data.cpu_insts
        self.print(f"cpu_insts: {cpu_insts}")
        cpu_throughput = cpu_insts / 1000 / self.total_latency
        self.print(f"cpu throughput: {cpu_throughput} insts / us")
        total_cycle =  self.layer_data.memory_cycles * self.layer_num + self.tail_data.memory_cycles
        inner_bdw_util = 1 - (self.layer_data.bank_average_idle_cycles * self.layer_num + self.tail_data.bank_average_idle_cycles) / total_cycle
        self.print(f"banks' inner bdw utilization: {inner_bdw_util}")
        inner_bdw_usable = (self.layer_data.bank_average_idle_cycles_usable * self.layer_num + self.tail_data.bank_average_idle_cycles) / total_cycle
        self.print(f"banks' usable inner bdw utilization: {inner_bdw_usable}")
        inner_data_bdw_util = (self.layer_data.bank_average_data_tx_cycles * self.layer_num + self.tail_data.bank_average_data_tx_cycles) / total_cycle
        self.print(f"banks' inner data bdw utilization: {inner_data_bdw_util}")
        data_bdw_util = 1 - (self.layer_data.bus_leisure_cycles * self.layer_num + self.tail_data.bus_leisure_cycles) / total_cycle
        self.print(f"memory bus bdw utilization: {data_bdw_util}")
        mc_util = 1 - (self.layer_data.mc_leisure_cycles * self.layer_num + self.tail_data.mc_leisure_cycles) / total_cycle
        # self.print(f"{total_cycle} {self.layer_data.mc_leisure_cycles}")
        self.print(f"memory controller utilization: {mc_util}")
        command_bdw_util = (self.layer_data.cmd_used_cycles * self.layer_num + self.tail_data.cmd_used_cycles) / total_cycle
        self.print(f"command bdw utilization: {command_bdw_util}")
        pause_num = self.layer_data.pause_num * self.layer_num + self.tail_data.pause_num
        self.print(f"pause_num: {pause_num}")
        read_reqs = self.layer_data.read_reqs * self.layer_num + self.tail_data.read_reqs
        read_row_hits = self.layer_data.read_row_hits * self.layer_num + self.tail_data.read_row_hits
        row_hit_rate = read_row_hits / read_reqs
        self.print(f"read_row_hits: {read_row_hits} / {read_reqs} = {row_hit_rate}")
        self.total_energy = self.layer_data.total_energy * self.layer_num + self.tail_data.total_energy
        self.print(f"total_energy: {self.total_energy} J") 
        self.pim_unit_energy = 2.75 * self.total_latency * 1e9 / self.dram_config.t_clk * self.dram_config.pim_wire_width / 1e12 # J per pim unit
        
        # self.print(f"[results] {self.total_latency} {pim_throughput} {cpu_insts} {cpu_throughput} {inner_bdw_util} {data_bdw_util} {command_bdw_util}")
    
    def simulate_a_layer(self, datatype: ResultDataType, layer_name: str, layer_path, layer_scale, iter_, print_info=True, cpu_insts=None, prefix=""):
        pim_trace_file = os.path.join(layer_path, self.pim_trace)
        config_file = os.path.join(layer_path, prefix + "config.yaml")
        output_file = os.path.join(layer_path, prefix + "ramulator.log")
        if print_info:
            self.print("running layer [", prefix + layer_name, "](scale:", layer_scale, "iter:", iter_, ")...")  
            self.print("\tconfig file: ", config_file,)
            self.print("\tlog file: ", output_file,)
            self.print("\tpim_trace file: ", pim_trace_file,)
            self.print("\tcpu_trace file: ", os.getcwd() + "/simulations/traces/" + self.cpu_trace_name,)
        # update config
        self.update_config_lambda(self.origin_config_path, pim_trace_file, self.dram_config, config_file, config_type=self.pim_type, override_cpu_insts=cpu_insts, override_pim_task_len=self.pim_task_len)
        time_start = time.time()
        run_ramulator2(config_file=config_file, ramulator_path="./build/", output_file=output_file)
        # run_ramulator2(config_file=config_file, ramulator_path="./build/", use_gdb=True)
        # run_ramulator2(config_file=layer_config_file, ramulator_path="./build/")
        time_end = time.time()
        if (print_info):
            self.print("\tsimulated time:", time_end - time_start, "s")
        layer_result = read_result_flat(output_file, result_dict)
        if (print_info):
            self.print("\traw results:", layer_result)
        latency = get_latency_ms(layer_result, self.dram_config) / layer_scale / iter_
        datatype.latency += latency
        self.print("\t cur latency :", latency, "ms")
        layer_cycle = layer_result["cpu_cycle"] / layer_scale
        layer_sim_start_cycle = layer_result["sim_start_cycle"] / layer_scale
        datatype.cpu_insts += layer_result["cpu_insts"] / layer_scale / iter_
        datatype.memory_cycles += (layer_result["memory_system_cycles"] / layer_cycle * (layer_cycle - layer_sim_start_cycle)) / layer_scale / iter_
        datatype.bank_average_idle_cycles += np.mean(layer_result["average_idle_cycle"]) / layer_scale / iter_
        datatype.bank_average_idle_cycles_usable += np.mean(layer_result["average_idle_cycle_usable"]) / layer_scale / iter_
        datatype.bank_average_data_tx_cycles += np.mean(layer_result["average_data_tx_cycle"]) / layer_scale / iter_
        datatype.bus_leisure_cycles += np.mean(layer_result["data_bdw_leisure_cycle"]) / layer_scale / iter_
        datatype.mc_leisure_cycles += np.mean(layer_result["mc_leisure_cycle"]) / layer_scale / iter_
        datatype.cmd_used_cycles += np.mean(layer_result["cmd_bdw_issue_cycle"]) / layer_scale / iter_
        datatype.pause_num += np.mean(layer_result["pim_pause_num"]) / layer_scale / iter_
        datatype.read_reqs += np.mean(layer_result["reqs"])  / layer_scale/ iter_
        datatype.read_row_hits += np.mean(layer_result["row_hits"]) / layer_scale / iter_
        datatype.total_energy += layer_result["total_energy"] / layer_scale / iter_
        return layer_result
    