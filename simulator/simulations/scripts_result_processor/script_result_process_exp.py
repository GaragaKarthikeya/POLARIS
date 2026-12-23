import os
import sys



# RESULT_DIR = "../results_observation1-3_bdw_util"
# RESULT_DIR = "../results_observation4_external_bdw"
# RESULT_DIR = "../results_exp1_methods"
# RESULT_DIR = "../results_exp2_task_len"
# RESULT_DIR = "../results_exp3_arbitor"
# RESULT_DIR = "../results_exp4_prediction"
# RESULT_DIR = "../results_exp6_sa_task_len"
# RESULT_DIR = "../results_exp6_sa_rank_num"
# RESULT_DIR = "../results_exp6_sa_kv_len"
RESULT_DIR = "../results_exp6_sa_rp"
# TAG = "_ob1-3"
# TAG = "_ob4"
# TAG = "_exp1"
# TAG = "_exp2"
# TAG = "_exp3"
# TAG = "_exp4"
# TAG = "_exp6_nptl"
# TAG = "_exp6_rank"
# TAG = "_exp6_kvs"
TAG = "_exp6_rp"

# 获取命令行参数
if len(sys.argv) > 1:
    EXPERIMENT = sys.argv[1]
else:
    EXPERIMENT = None

print(f"figure = {EXPERIMENT}")

if EXPERIMENT == 'figure8':
    RESULT_DIR = "../results_exp1_methods"
    TAG = "_exp1"
elif EXPERIMENT == 'figure9':
    RESULT_DIR = "../results_exp2_task_len"
    TAG = "_exp2"
elif EXPERIMENT == 'figure10':
    RESULT_DIR = "../results_exp3_arbitor"
    TAG = "_exp3"
elif EXPERIMENT == 'figure11':
    RESULT_DIR = "../results_exp4_prediction"
    TAG = "_exp4"
elif EXPERIMENT == 'figure12':
    RESULT_DIR = "../results_exp5_energy"
    TAG = "_exp5"



results = {}

exp_name_head = ["type", "cpu_rate", "arbiter", "pim_task", "trace_type", "pim_type", "wait_cycle", "task_len_and_min"]
has_N = False
result_head_head = ["concurrent", "", "", "", "", "", "",
                    "pim_ideal", "", "", "", "", "",
                    "cpu_ideal", "", "", "", "", "",
                    "comparision", "",
                    "power", "", "", ""]
result_head = ["pim thpt", "cpu thpt", "bank bdw", "bank data bdw", "bus bdw", "cmd bdw", "row hit rate", 
               "pim thpt", "bank bdw", "bank data bdw", "bus bdw", "cmd bdw", "row hit rate",
               "cpu thpt", "bank bdw", "bank data bdw", "bus bdw", "cmd bdw", "row hit rate",
               "pim deg", "cpu deg", "cpu only power", "concurrent power", "pim only power", "pim part energy when concurrent"]
for exp_name in os.listdir(f"{RESULT_DIR}"):
    arbiters = exp_name.split("-")
    
    if "N" in arbiters[-1]:
        has_N = True
    summary_log_file = f"{RESULT_DIR}/{exp_name}/simulation.log"
    
    results[exp_name] = []
    
    pim_ideal_results = []
    cpu_ideal_results = []
    concurrent_results = []
    deg_results = []
    raw_power_results = []
    
    with open(summary_log_file, "r") as f:
        tp = None
        for line in f.readlines():
            if "summary [" in line:
                tp = "concurrent"
                if "pim_ideal" in line:
                    tp = "pim_ideal"
                elif "cpu_ideal" in line:
                    tp = "cpu_ideal"
            elif "comparision" in line or "---power" in line:
                tp = "degradation"
            else:
                if not tp:
                    continue
                splited_line = line.split(":")
                name = splited_line[0]
                if len(splited_line) == 1:
                    continue
                value_with_unit = splited_line[1]
                value = float(value_with_unit.strip().split(" ")[0])
                if "read_row_hits" in name:
                    value = float(value_with_unit.strip().split(" ")[-1])
                if tp == "concurrent":
                   # print(name)
                    if "pim throughput" in name:
                        concurrent_results.append(value)
                    if "cpu throughput" in name:
                        concurrent_results.append(value)
                    elif "banks' inner bdw utilization" in name:
                        concurrent_results.append(value)
                    elif "banks' inner data bdw utilization" in name:
                        concurrent_results.append(value)
                    elif "memory bus bdw utilization" in name:
                        concurrent_results.append(value)
                    elif "command bdw utilization" in name:
                        concurrent_results.append(value)
                    elif "read_row_hits" in name:
                        concurrent_results.append(value)
                elif tp == "pim_ideal":
                    if "pim throughput" in name:
                        pim_ideal_results.append(value)
                    elif "banks' inner bdw utilization" in name:
                        pim_ideal_results.append(value)
                    elif "banks' inner data bdw utilization" in name:
                        pim_ideal_results.append(value)
                    elif "memory bus bdw utilization" in name:
                        pim_ideal_results.append(value)
                    elif "command bdw utilization" in name:
                        pim_ideal_results.append(value)
                    elif "read_row_hits" in name:
                        pim_ideal_results.append(value)
                elif tp == "cpu_ideal":
                    if "cpu throughput" in name:
                        cpu_ideal_results.append(value)
                    elif "banks' inner bdw utilization" in name:
                        cpu_ideal_results.append(value)
                    elif "banks' inner data bdw utilization" in name:
                        cpu_ideal_results.append(value)
                    elif "memory bus bdw utilization" in name:
                        cpu_ideal_results.append(value)
                    elif "command bdw utilization" in name:
                        cpu_ideal_results.append(value)
                    elif "read_row_hits" in name:
                        cpu_ideal_results.append(value)
                elif tp == "degradation":
                    if "PIM degradation" in name:
                        deg_results.append(value)
                    elif "cpu degradation" in name:
                        deg_results.append(value)
                    elif "concurrent power" in name:
                        raw_power_results.append(value)
                    elif "cpu only power" in name:
                        raw_power_results.append(value)
                    elif "pim only power" in name:
                        raw_power_results.append(value)
                    elif "pim unit power" in name:
                        raw_power_results.append(value)
                
                if len(raw_power_results) != 4:
                    continue
                power_results = []
                cpu_power = raw_power_results[1]
                power_results.append(cpu_power) # cpu power
                pim_power_when_concurrent = raw_power_results[3] * 64
                concurrent_power = raw_power_results[0] + pim_power_when_concurrent
                power_results.append(concurrent_power) # concurrent power
                pim_power_when_pim_only = raw_power_results[3] * 64 * (1 / concurrent_results[0]) / (1 / pim_ideal_results[0])
                power_results.append(raw_power_results[2] + pim_power_when_pim_only) # pim power
                pim_energy = raw_power_results[3] * 64 * (1 / concurrent_results[0]) #J
                concurrent_energy = raw_power_results[0] * (1 / concurrent_results[0])
                cpu_only_energy = raw_power_results[1] * (1 / cpu_ideal_results[0])
                power_results.append(concurrent_energy + pim_energy - cpu_only_energy) # pim part energy when concurrent
                exp_result = concurrent_results + pim_ideal_results + cpu_ideal_results + deg_results + power_results
                results[exp_name] = exp_result
                
print(f"results summarty write to ./summary_{EXPERIMENT}.csv")
with open(f"./summary_{EXPERIMENT}.csv", "w") as f:
    line = ""
    if TAG in ["_exp1", "_exp5", "_exp6_nptl", "_exp6_rank", "_exp6_rp", "_ob1-3"]:
        line += ","
    for i in range(len(exp_name_head)):
        line += ","
    if has_N:
        line += ","
    for s in result_head_head:
        line += s+","
    f.write(line+"\n")
    line = ""
    if TAG in ["_exp1", "_exp5", "_exp6_nptl", "_exp6_rank", "_exp6_rp", "_ob1-3"]:
        line += "EXP_NAME,"
    for enh in exp_name_head:
        line += enh+","
    if has_N:
        line += "N,"
    for s in result_head:
        line += s+","
    f.write(line+"\n")
    
    for exp_name in results:
        res = results[exp_name]
        line = ""
        exp_names = exp_name.split("-")
        N = None
        if has_N and "N" in exp_names[-1]:
            N = exp_names[-1][1:]
            exp_names.pop()
        if len(exp_names) > len(exp_name_head):
            exp_names[-2] = exp_names[-2] + "_" + exp_names[-1]
            exp_names.pop()
        for en in exp_names:
            line += en+","
        if has_N:
            line += str(N)+","
        for i in range(len(exp_name_head) - len(exp_names)):
            line += ","
        for r in res:
            line += str(r)+","
        f.write(line+"\n")