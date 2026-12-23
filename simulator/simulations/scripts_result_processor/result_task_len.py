import os
import matplotlib.pyplot as plt
import numpy as np

X_LABEL_NAME = "trace_type"
Y_LABEL_NAMES = [["comparision", "pim deg"],
                 ["comparision", "cpu deg"],]
GROUP_NAMES = ["task_len_and_min"]
FILTERS = {"cpu_rate": "cpu8",
           "arbiter": "arbpred",
           "pim_task": "one_linear",
           #"trace_type": None,
           "wait_cycle": "0",
           "pim_type": "commandreg",
           #"task_len_and_min": None
           }
VALUE_FILTER = {("comparision", "cpu deg"): (0.97, np.inf),
                }
RESULT_FIG_PREFIX = "result_tasklen_"
USR_DEF_GROUP_SORT = {"16": ("16-16", ), "32": ("32-32", ), "64": ("64-64", ), "128": ("128-128", ), "256": ("256-256", ), "pausable-64": ("64-16", ), "pausable-128": ("128-16")}



results = {}

exp_name_head = ["type", "cpu_rate", "arbiter", "pim_task", "trace_type", "pim_type", "wait_cycle", "task_len_and_min"]
result_head_head = ["concurrent", "", "", "", "", "",
                    "pim_ideal", "", "", "", "",
                    "cpu_ideal", "", "", "", "",
                    "comparision", ""]
result_head = ["pim thpt", "cpu thpt", "bank bdw", "bank data bdw", "bus bdw", "cmd bdw", 
               "pim thpt", "bank bdw", "bank data bdw", "bus bdw", "cmd bdw",
               "cpu thpt", "bank bdw", "bank data bdw", "bus bdw", "cmd bdw",
               "pim deg", "cpu deg"]
for exp_name in os.listdir("../results"):
    arbiters = exp_name.split("-")
    summary_log_file = f"../results/{exp_name}/simulation.log"
    
    results[exp_name] = []
    
    pim_ideal_results = []
    cpu_ideal_results = []
    concurrent_results = []
    deg_results = []
    
    with open(summary_log_file, "r") as f:
        tp = None
        for line in f.readlines():
            if "summary [" in line:
                tp = "concurrent"
                if "pim_ideal" in line:
                    tp = "pim_ideal"
                elif "cpu_ideal" in line:
                    tp = "cpu_ideal"
            elif "comparision" in line:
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
                elif tp == "degradation":
                    if "PIM" in name:
                        deg_results.append(value)
                    elif "cpu" in name:
                        deg_results.append(value)
                   
                exp_result = concurrent_results + pim_ideal_results + cpu_ideal_results + deg_results
                results[exp_name] = exp_result
            
for y_label in Y_LABEL_NAMES:
    result_map = {}
    x_labels = []
    for exp_name in results:
        res = results[exp_name]
        exp_names = exp_name.split("-")
        if len(exp_names) > len(exp_name_head):
            exp_names[-2] = exp_names[-2] + "-" + exp_names[-1]
            exp_names.pop()
        for i in range(len(exp_name_head) - len(exp_names)):
            exp_names.append(0)

        filtered = False
        # key filter
        for filt_key, filt_value in FILTERS.items():
            filt_idx = exp_name_head.index(filt_key)
            if filt_value != None and exp_names[filt_idx] != filt_value:
                # if "cpu4" in exp_names and "arbio" in exp_names:
                #     print(filt_key, filt_value, exp_names[filt_idx])
                filtered = True
                break
        # if "cpu4" in exp_names and "arbio" in exp_names:
        #     print(exp_name, filtered)
        # value filter
        if not filtered:
            for filt_key, filt_value in VALUE_FILTER.items():
                for i in range (result_head_head.index(filt_key[0]), len(result_head_head)):
                    if result_head_head[i] not in ["", filt_key[0]]:
                        break
                    if result_head[i] == filt_key[1]:
                        if res[i] < filt_value[0] or res[i] > filt_value[1]:
                            filtered = True
                            break
            
        if not filtered:
            # print(exp_name)
            x_label_idx = exp_name_head.index(X_LABEL_NAME)
            x_label = exp_names[x_label_idx]
            if x_label not in x_labels:
                x_labels.append(x_label)
            
            group_label = []
            for grp in GROUP_NAMES:
                grp_label_idx = exp_name_head.index(grp)
                group_label.append(exp_names[grp_label_idx])
            group_label = tuple(group_label)
            if group_label[0] == 0:
                print(exp_name)
            
            if group_label not in result_map.keys():
                result_map[group_label] = []
                
                
            y_value_index = None
            for i in range(result_head_head.index(y_label[0]), len(result_head_head)):
                if result_head_head[i] not in ["", y_label[0]]:
                    result_head_search_end = i
                    break
                if result_head [i] == y_label[1]:
                    y_value_index = i
            y_value = res[y_value_index]
            
            # if x_label == "10" and group_label == ("128-128",):
            #     print(exp_name)
            #     print(res)
            #     print(y_value, i, y_label[1], result_head [i], result_head [i] == y_label[1])

            if y_value < 0.5:
                print("../results/" + exp_name)
            
            while len(result_map[group_label]) < len(x_labels):
                result_map[group_label].append(0)
                
            result_map[group_label][x_labels.index(x_label)] = y_value
            
    # print(result_map)
    plt.clf()
    plt.title("_".join(y_label))
    n_xvalue = len(x_labels)
    n_bars = len(result_map.keys())
    bar_width = 0.5 / n_bars 
    x_positions = range(n_xvalue)
    sort_indexes = [x_labels.index(x) for x in sorted(x_labels)]
    # print(x_labels, [x_labels[sort_indexes[i]] for i in sort_indexes])
    print(x_labels, sorted(x_labels), [x_labels[i] for i in sort_indexes])
    print(result_map.keys())
    print("found keys:", result_map.keys())
    if USR_DEF_GROUP_SORT == None:
        sorted_keys = sorted(result_map.keys())
        sorted_values = sorted_keys
    else:
        sorted_keys = list(USR_DEF_GROUP_SORT.keys())
        sorted_values = [USR_DEF_GROUP_SORT[k] for k in sorted_keys]
    print(sorted_keys, sorted_values)
    for i, group_label in enumerate(sorted_values):
        offset = (i - n_bars / 2 + 0.5) * bar_width
        positions = [x + offset for x in x_positions]
        #plt.bar(x_labels, result_map[group_label], label="_".join(str(group_label)))
        if USR_DEF_GROUP_SORT == None:
            bar_label = "_".join([str(s) for s in group_label])
        else:
            bar_label = sorted_keys[i]
        if (group_label not in result_map.keys()):
            result_map[group_label] = [0] * n_xvalue
        while len(result_map[group_label]) < len(sort_indexes):
            result_map[group_label].append(0)
        plt.bar(positions, [result_map[group_label][i] for i in sort_indexes], width=bar_width, label=bar_label)

    plt.legend()
    plt.xticks(x_positions, sorted(x_labels))
    # plt.ylim([0.5, 1])
    plt.savefig(RESULT_FIG_PREFIX + "_".join(y_label) + ".png")
    print("result saved to " + RESULT_FIG_PREFIX + "_".join(y_label) + ".png")