import argparse
import sys
import os
import logging
import numpy as np
sys.path.append("../")
sys.path.append("simulations")
import time
from llm import get_network
from common import LPDDR5PIM_8Gb_x16, LPDDR6PIM_8Gb_x16, run_ramulator2, ConfigUpdateDict, read_result_flat, update_yaml_file
from result_collector import ResultCollector, result_dict, controller_key

# 设置日志配置
def setup_logging(experiment_name):
    log_dir = f"simulations/{args.result_dir}/{experiment_name}/"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "simulation.log")
    
    # 配置日志格式
    logging.basicConfig(
        level=logging.INFO,
        # format='%(asctime)s - %(levelname)s - %(message)s',
        format='%(message)s',
        handlers=[
            logging.FileHandler(log_file, mode='w', encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

# 重定向print到日志
class PrintToLog:
    def __init__(self, logger):
        self.logger = logger
        self.original_print = print
    
    def __call__(self, *args, **kwargs):
        # 将print的参数转换为字符串
        message = ' '.join(str(arg) for arg in args)
        self.logger.info(message)
        # 同时调用原始的print函数
        #self.original_print(*args, **kwargs)

parser = argparse.ArgumentParser()
parser.add_argument("--experiment-name", type=str, required=True)
# parser.add_argument("--model", type=str, required=True, choices=["one_linear", "one_attention", "linear_compute", "linear_write", "linear_read", "attention_compute", "attention_read", "attention_write", "llama", "bloom", "deepseek", "qwen2", "bloom_kqvgen", "qwen2_kqvgen", "deepseek_kqvgen", "bloom_one_attention", "deepseek_one_attention", "qwen2_one_attention", "one_attention_MHA", "qwen2_3B", "NPUReadWeight_normal", "NPUReadWeight_unnormal"], help="model name")
parser.add_argument("--model", type=str, required=True)
parser.add_argument("--N", type=int, required=True)
parser.add_argument("--pim-type", type=int, required=True, choices=[0, 1, 2, 3, 4, 5], help="0: no PIM, 1: concurrent, 2 PIM only")
parser.add_argument("--cpu-trace", type=str, required=True)
parser.add_argument("--num-expected-insts", type=int, required=False, default=5000000)
parser.add_argument("--trace-type", type=str, required=True, choices=["programmable", "commandcontrol", "commandreg", "commandreg_writeonly", "commandreg_br"])
parser.add_argument("--pim-task-length", type=int, required=False, default=128)
parser.add_argument("--pim-task-length-min", type=int, required=False, default=16)
parser.add_argument("--pim-bitwidth", type=int, required=False, default=32)
parser.add_argument("--pim-arbiter", type=str, required=False, choices=["PIMArbiter_CPUFirstIO", "PIMArbiter_CPUFirstO3", "PIMArbiter_MaxBDW", "PIMArbiter_RandomBlock", "PIMArbiter_CPUFirstO3Predict", "PIMArbiter_SingleQueue", "None"], default="PIMArbiter_CPUFirstIO")
parser.add_argument("--cpu-scheduler", type=str, required=False, choices=["PIMScheduler", "PIMScheduler_Cluster"], default="PIMScheduler")
parser.add_argument("--block-interval", type=int, required=False, default=100)
parser.add_argument("--block-cycle", type=int, required=False, default=100)
parser.add_argument("--block-bank-num", type=int, required=False, default=1)
parser.add_argument("--additional-read-latency", type=int, required=False, default=0)
parser.add_argument("--idle-threshold", type=int, required=False, default=150)
parser.add_argument("--script-path", type=str, required=False, default="simulations/run/run.sh")
parser.add_argument("--additional-cpu-clk-ratio", type=int, required=False, default=4)
parser.add_argument("--result-dir", type=str, required=False, default="results")
parser.add_argument("--pipeline-block-size", type=int, required=False, default=1024*512)
parser.add_argument("--num-channel", type=int, required=False, default=2)
parser.add_argument("--num-rank", type=int, required=False, default=2)
parser.add_argument("--nbl64", type=int, required=False, default=None)
parser.add_argument("--pred-th", type=int, required=False, default=None)
parser.add_argument("--bus-th", type=int, required=False, default=None)
parser.add_argument("--io-send-interval", type=int, required=False, default=None)
parser.add_argument("--nrcd", type=int, required=False, default=None)
parser.add_argument("--nrp", type=int, required=False, default=None)
parser.add_argument("--auto-division", action="store_true")
args = parser.parse_args()



def update_config(config_path, pim_trace, dram_config, updated_config_path, config_type, override_cpu_insts=None, override_pim_task_len=None):
    os.system(f"cp {config_path} {updated_config_path}")
    config = ConfigUpdateDict()
    
    pwd = os.getcwd()

    config["Frontend.cpu_traces"] = [pwd + "/simulations/traces/" + args.cpu_trace]
    config["Frontend.pim_trace"] =  pim_trace
    config["Frontend.clock_ratio"] = dram_config.cpu_clk_ratio
    # print(dram_config.cpu_clk_ratio / LPDDR5PIM_8Gb_x16.cpu_clk_ratio * 160)
    # exit()
    config["Frontend.inst_window_depth"] = dram_config.cpu_clk_ratio // LPDDR5PIM_8Gb_x16.cpu_clk_ratio * 160 # Cortex A78 https://zhuanlan.zhihu.com/p/606865603 
    # config["Frontend.llc_num_mshr_per_core"] = dram_config.cpu_clk_ratio // LPDDR5PIM_8Gb_x16.cpu_clk_ratio * 16
    config["Frontend.ipc"] = 4 # Cortex A78 https://zhuanlan.zhihu.com/p/606865603 
    config["MemorySystem.PIMDRAM.org.channel"] = dram_config.n_channel
    config["MemorySystem.PIMDRAM.org.rank"] = dram_config.n_rank
    config["MemorySystem.PIMDRAM.timing.nPTL"] = args.pim_task_length
    config["MemorySystem.PIMDRAM.timing.nPTPL"] = args.pim_task_length_min
    if override_pim_task_len is not None:
        config["MemorySystem.PIMDRAM.timing.nPTL"] = override_pim_task_len
        config["MemorySystem.PIMDRAM.timing.nPTPL"] = override_pim_task_len
    config["MemorySystem.PIMDRAM.org.pim_bitwidth"] = args.pim_bitwidth
    if args.nbl64 is not None:
        config["MemorySystem.PIMDRAM.timing.nBL64"] = args.nbl64
    else:
        config["MemorySystem.PIMDRAM.timing.nBL64"] = int(dram_config.n_bl)
    if args.nrcd is not None:
        config["MemorySystem.PIMDRAM.timing.nRCd"] = args.nrcd
    if args.nrp is not None:
        config["MemorySystem.PIMDRAM.timing.nRPpb"] = args.nrp
    config["MemorySystem.PIMController.additional_read_latency"] = args.additional_read_latency
    config["MemorySystem.PIMController.PIMScheduler.impl"] = args.cpu_scheduler
    config["MemorySystem.clock_ratio"] = dram_config.dram_clk_ratio
    config["MemorySystem.PIMController.QueueAnalizer.impl"] = "QueueAnalizer_CycleAccurate"
    if args.pred_th is not None:
        config["MemorySystem.PIMController.QueueAnalizer.pred_th"] = args.pred_th
    else:
        config["MemorySystem.PIMController.QueueAnalizer.pred_th"] = 16#12
    if args.bus_th is not None:
        config["MemorySystem.PIMController.QueueAnalizer.bus_th"] = args.bus_th
    else:
        config["MemorySystem.PIMController.QueueAnalizer.bus_th"] = 2#6
    if args.io_send_interval is not None:
        config["MemorySystem.PIMController.QueueAnalizer.io_send_interval"] = args.io_send_interval
    else:
        config["MemorySystem.PIMController.QueueAnalizer.io_send_interval"] = 8*60#8*60
    config["MemorySystem.PIMController.QueueAnalizer.debug_clk"] = -1
    config["MemorySystem.PIMDRAM.drampower_enable"] = "true"

    if args.cpu_trace.startswith("x"):
        config["Frontend.Translation.impl"] = "NoTranslation"
    else:
        config["Frontend.Translation.impl"] = "RandomTranslation"
    
    
    
    idle_threshold = args.idle_threshold # if args.trace_type == "programmable" else 0
    kwargs = {}
    if args.pim_arbiter == "PIMArbiter_RandomBlock":
        kwargs.update({
            "block_interval": args.block_interval,
            "block_cycle": args.block_cycle,
            "block_bank_num": args.block_bank_num
        })
    if args.pim_arbiter == "PIMArbiter_MaxBDW":
        config["Frontend.pim_trace_iteration"] = 1
    if config_type == 0 or config_type == 3:
        config["Frontend.test_mode"] = "cpu"
        config["Frontend.cpu_warmup_round"] = "1"
        config["Frontend.max_warmup_trace"] = "10000"
        if "60" in args.cpu_trace or "51" in args.cpu_trace:
            config["Frontend.max_warmup_trace"] = "1000"
        if "30" in args.cpu_trace:
            config["Frontend.max_warmup_trace"] = "0"
        if "sp" in args.cpu_trace:
            config["Frontend.max_warmup_trace"] = "100000"
        config["Frontend.num_expected_insts"] = args.num_expected_insts
        config["MemorySystem.PIMController.PIMScheduler.impl"] = "PIMScheduler"
        if override_cpu_insts is not None:
            config["Frontend.num_expected_insts"] = override_cpu_insts
        if args.pim_arbiter != "None" and config_type == 3:
            config["MemorySystem.PIMController.plugins"] = [
                {"PIMControllerPlugin": {"impl": args.pim_arbiter, "polling_interval": 100, "idle_threshold": idle_threshold, **kwargs}}
            ]
        else:
            config["MemorySystem.PIMController.plugins"] = []
    elif config_type == 1:
        config["Frontend.test_mode"] = "concurrent"
        config["Frontend.cpu_warmup_round"] = "1"
        config["Frontend.max_warmup_trace"] = "10000"
        if "60" in args.cpu_trace or "51" in args.cpu_trace:
            config["Frontend.max_warmup_trace"] = "1000"
        if "30" in args.cpu_trace:
            config["Frontend.max_warmup_trace"] = "0"
        if "sp" in args.cpu_trace:
            config["Frontend.max_warmup_trace"] = "100000"
        if args.cpu_trace.startswith("x"):
            config["Frontend.cpu_warmup_round"] = "0"
        config["MemorySystem.PIMController.plugins"] = [
            {"PIMControllerPlugin": {"impl": args.pim_arbiter, "polling_interval": 100, "idle_threshold": idle_threshold, **kwargs}}
        ]
    elif config_type == 2:
        config["Frontend.test_mode"] = "pim"
        config["Frontend.cpu_warmup_round"] = "0"
        config["Frontend.max_warmup_trace"] = "10000"
        if "60" in args.cpu_trace or "51" in args.cpu_trace:
            config["Frontend.max_warmup_trace"] = "1000"
        if "30" in args.cpu_trace:
            config["Frontend.max_warmup_trace"] = "0"
        if "sp" in args.cpu_trace:
            config["Frontend.max_warmup_trace"] = "100000"
        if override_pim_task_len is not None: # means it is pim ideal test
            config["MemorySystem.PIMController.plugins"] = [
                {"PIMControllerPlugin": {"impl": "PIMArbiter_CPUFirstO3", "polling_interval": 100, "idle_threshold": idle_threshold, **kwargs}}
            ]
            config["Frontend.pim_trace_iteration"] = 1
        else:
            config["MemorySystem.PIMController.plugins"] = [
                {"PIMControllerPlugin": {"impl": args.pim_arbiter, "polling_interval": 100, "idle_threshold": idle_threshold, **kwargs}}
            ]
    else:
        raise ValueError("Not implemented")
    update_yaml_file(updated_config_path, config)
    
    
#result_dict = {
#    "cpu_cycle": "Frontend.cycles_recorded_core_0",
#    "cpu_insts": "Frontend.insts_retired_core_0",
#    "ave_read_latency": "MemorySystem.PIMController.avg_read_latency_",
#    "pim_pause_num": "MemorySystem.PIMController.PIMControllerPlugin.block_pause_count_",
#}

    
        
if __name__ == "__main__":
    
    # 设置日志和重定向print
    logger = setup_logging(args.experiment_name)
    print = PrintToLog(logger)

    print("EXPERIMENT NAME: ", args.experiment_name)
    
    pwd = os.getcwd()
    config_path = pwd + "/simulations/simulator/config.yaml"
    result_path = pwd + "/simulations/" + args.result_dir + "/" + args.experiment_name + "/"
    print("log file: ", result_path + "simulation.log")
    arg_print_path = os.path.join(result_path, "input_args.txt")
    with open(arg_print_path, "a") as f:
        max_key_len = 0
        for key, value in vars(args).items():
            max_key_len = max(max_key_len, len(key))
        for key, value in vars(args).items():
            f.write(f"{key:<{max_key_len}} : \t{value}\n")
        f.close()
    #sh_path = pwd + "/simulations/run/run.sh"
    sh_path = args.script_path
    os.makedirs(result_path, exist_ok=True)
    os.system(f"cp {sh_path} {result_path}")
    dram_config = LPDDR5PIM_8Gb_x16(n_channel=args.num_channel, n_rank=args.num_rank, cpu_clk_ratio=LPDDR5PIM_8Gb_x16.cpu_clk_ratio * args.additional_cpu_clk_ratio)
    # dram_config = LPDDR6PIM_8Gb_x16(n_channel=args.num_channel, n_rank=args.num_rank, cpu_clk_ratio=LPDDR6PIM_8Gb_x16.cpu_clk_ratio * args.additional_cpu_clk_ratio)
    dram_config.pim_task_length = args.pim_task_length
    dram_config.pim_wire_width = args.pim_bitwidth
    
    
    

    
    # generate trace files from DNN
    if args.pim_type != 0 and args.pim_type != 3:
        DNN = get_network(args, dram_config, print_func=PrintToLog(logger))
        layer_paths, tail_paths = DNN.gen_trace(result_path, "", block_size=args.pipeline_block_size)
    if args.pim_type == 0 or args.pim_type == 3:
        # create a virtual pim trace file to prevent bugs
        with open(result_path + "pim.trace", "w") as f:
            f.write("L 0 0 2 0 63 0")
            f.close()

    iter_ = 1
    if args.pim_arbiter == "PIMArbiter_MaxBDW":
        iter_ = 1

    if args.pim_type == 4:  
        # dram_config_pimideal = LPDDR6PIM_8Gb_x16(n_channel=args.num_channel, n_rank=args.num_rank, cpu_clk_ratio=LPDDR6PIM_8Gb_x16.cpu_clk_ratio * args.additional_cpu_clk_ratio)
        dram_config_pimideal = LPDDR5PIM_8Gb_x16(n_channel=args.num_channel, n_rank=args.num_rank, cpu_clk_ratio=LPDDR5PIM_8Gb_x16.cpu_clk_ratio * args.additional_cpu_clk_ratio)
        dram_config_pimideal.pim_task_length = 512
        dram_config_pimideal.pim_wire_width = args.pim_bitwidth
        DNN_pimideal = get_network(args, dram_config_pimideal, override_trace_type="commandreg", override_o3=True, print_func=PrintToLog(logger))
        layer_paths_pimideal, tail_paths_pimideal = DNN_pimideal.gen_trace(result_path, "", block_size=args.pipeline_block_size, pim_trace_name="pim_ideal.trace")
                
    # process keys that inside controller
    for key in controller_key:
        ck = result_dict[key]
        val = []
        for i in range(dram_config.n_channel):
            val.append(ck + str(i))
        result_dict[key] = val
    
    if args.pim_type != 0 and args.pim_type != 3:
        # simulate layer
        result_collector = ResultCollector(update_config, config_path, args.pim_type if args.pim_type != 4 else 1, dram_config, DNN.layer_num, args.cpu_trace)
        result_collector.redirect_print(PrintToLog(logger))
        if args.pim_type == 4:
            result_collector_pim_ideal = ResultCollector(update_config, config_path, 2, dram_config, DNN.layer_num, args.cpu_trace, override_pim_task_len=256, override_pim_trace="pim_ideal.trace")
            result_collector_pim_ideal.redirect_print(PrintToLog(logger))
            result_collector_cpu_ideal = ResultCollector(update_config, config_path, 0, dram_config, DNN.layer_num, args.cpu_trace)
            result_collector_cpu_ideal.redirect_print(PrintToLog(logger))
        for i, (layer_name, layer_path, layer_scale) in enumerate(layer_paths):
            res = result_collector.simulate_layer(layer_name, layer_path, layer_scale, iter_, print_info=True)
            if args.pim_type == 4:
                cpu_insts = res["cpu_insts"]
                result_collector_pim_ideal.simulate_layer(layer_name, layer_path, layer_paths_pimideal[i][2], 1, print_info=True, prefix="pim_ideal_")
                result_collector_cpu_ideal.simulate_layer(layer_name, layer_path, layer_scale, iter_, print_info=True, prefix="cpu_ideal_", cpu_insts=cpu_insts)
        for i, (layer_name, layer_path, layer_scale) in enumerate(tail_paths):
            res = result_collector.simulate_tail(layer_name, layer_path, layer_scale, iter_, print_info=True)
            if args.pim_type == 4:
                cpu_insts = res["cpu_insts"]
                result_collector_pim_ideal.simulate_tail(layer_name, layer_path, tail_paths_pimideal[i][2], 1, print_info=True, prefix="pim_ideal_")
                result_collector_cpu_ideal.simulate_tail(layer_name, layer_path, layer_scale, iter_, print_info=True, prefix="cpu_ideal_", cpu_insts=cpu_insts)
        result_collector.summarize("")
        if args.pim_type == 4:
            result_collector_pim_ideal.summarize("pim_ideal")
            result_collector_cpu_ideal.summarize("cpu_ideal")

            print("-----------power------------")
            print("concurrent power: ", result_collector.total_energy / result_collector.total_latency * 1000, "W")
            print("cpu only power: ", result_collector_cpu_ideal.total_energy / result_collector_cpu_ideal.total_latency * 1000, "W")
            print("pim only power: ", result_collector_pim_ideal.total_energy / result_collector_pim_ideal.total_latency * 1000, "W")
            print("pim unit power:", result_collector_pim_ideal.pim_unit_energy / result_collector.total_latency * 1000, "W")
            print("-----------comparision------------")
            print("PIM degradation: ", result_collector_pim_ideal.total_latency / result_collector.total_latency, "x")
            print("cpu degradation: ", result_collector_cpu_ideal.total_latency / result_collector.total_latency, "x")
            
            # print(result_collector_pim_ideal.total_energy, result_scollector_pim_ideal.pim_unit_energy)
        
    else:
        result_collector = ResultCollector(update_config, config_path, args.pim_type, dram_config, 1, args.cpu_trace)
        result_collector.redirect_print(PrintToLog(logger))
        res = result_collector.simulate_layer("cpu_ideal", result_path, 1, 1, print_info=True)
        result_collector.summarize("")

    print("\nEOF")
        