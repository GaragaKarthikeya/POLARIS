#!/usr/bin/env python3
import os
import sys
import subprocess
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

   # --trace-type programmable commandcontrol commandreg commandreg_writeonly
   # pim-type 0:cpu, 1: concurrent, 2: pim 3: cpu with arbiter 4: full
   # arbiter: arbio, arbo3, arbpred, arbmb, arbrb, None, 
   # DNN: one_linear, linear_compute, linear_write, linear_read, llama, bloom, one_attention
   # cpu_trace: wemeet_2_slience_v4, mc_3_day_v4, wemeet_3_whiteboard_v4

WORKING_DIR = Path(__file__).parent.parent.parent
TRACE_DIR = WORKING_DIR / "traces"


def _run_single_simulation(args):
    """执行单个模拟任务"""
    cmd, experiment_name, result_dir = args
    try:
        subprocess.run(cmd, check=True, cwd=WORKING_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # subprocess.run(cmd, check=True, cwd=WORKING_DIR)
        print(f"---- \n[Done] {experiment_name}: \nlog at {WORKING_DIR}/simulations/{result_dir}/{experiment_name}/simulation.log")
        # subprocess.run(["tail", "-n", "2", f"../{result_dir}/{experiment_name}/simulation.log"])
        subprocess.run(f"tail -n 4 ../{result_dir}/{experiment_name}/simulation.log | head -n 2", shell=True)
        return (experiment_name, True, None)
    except subprocess.CalledProcessError as e:
        return (experiment_name, False, f"error code {e.returncode}")
    except FileNotFoundError:
        return (experiment_name, False, "python3 or Simulator.py not found")
    
def main():

    # 解析命令行参数
    parser = argparse.ArgumentParser(description='Run PIM simulation experiments')
    parser.add_argument('--max-workers', type=int, default=8, help='Number of parallel workers (default: 8)')
    args = parser.parse_args()
    
    MAX_WORKERS = args.max_workers
    # 配置参数（与shell脚本保持一致）
    SKIP_EXISTING = True 
    RESULT_DIR = "results_exp3_arbitor"
    BLOCK_INTERVAL = 300
    BLOCK_CYCLE = BLOCK_INTERVAL - 1
    BLOCK_BANK_NUM = 1
    READ_LATENCY = 0
    TASK_LEN = 128 # max 512
    TASK_NAME = "linear_compute" 
    TRACE_TYPE = "commandreg"
    SCHEDULER = "PIMScheduler"
    CPU_CMD = 34699
    IDLE_THRESHOLD = 32
    PIM_TYPE = 4
    CPU_RATE = 8
    ARB = "arbio"
    CPU_TRACE_INDEX = "10"
    TASK_LEN_MIN = 16  # minim pause time after a issue
    simulations_num = 0
    # MAX_WORKERS = 8  # 并行任务数
    
    tasks = []  # 收集所有待执行的任务参数
    
    for CPU_RATE in [8]:
        for CPU_TRACE_INDEX in ["10", "22", "30", "40", "51", "60", "pa0", "pa1", "pa2", "sp70"]:
            for IDLE_THRESHOLD in [0]:
                for TASK_NAME in ["bloom_one_attention", "deepseek_one_attention", "qwen2_one_attention"]:
                    for ARB, TRACE_TYPE in [
                                            ("arbio", "commandcontrol"),
                                            ("arbo3", "commandcontrol"),
                                            ("arbo3", "commandreg"),
                                            ("arbpred", "commandreg")
                                            ]:
                        for TASK_LEN, TASK_LEN_MIN in [(128, 16)]:
                            if (TRACE_TYPE == "programmable" and TASK_LEN != 8 and TASK_LEN_MIN != 8):
                                continue
                            if (TRACE_TYPE == "programmable" and ARB != "arbio"):
                                continue
                            if ("compute" in TASK_NAME and TRACE_TYPE != "programmable" and (ARB not in ["arbio", "arbpred"] or TRACE_TYPE not in ["commandreg"])):
                                continue
                            if ARB == "arbmb" and (TRACE_TYPE not in ["commandcontrol"]):
                                continue
                            
                            if (ARB == "arbpred"):
                            # if (False):
                            # if (True):
                                sched = "PIMScheduler_Cluster"
                            else:
                                sched = SCHEDULER
                
                            # 构建实验名称
                            EXPERIMENT_NAME = f"cpu{CPU_RATE}-{ARB}-{TASK_NAME}-{CPU_TRACE_INDEX}-{TRACE_TYPE}-{IDLE_THRESHOLD}"
                            if TRACE_TYPE in ["commandcontrol", "commandreg", "commandreg_writeonly", "commandreg_br"]:
                                EXPERIMENT_NAME += f"-{TASK_LEN}-{TASK_LEN_MIN}"
                            
                            if PIM_TYPE == 0:
                                EXPERIMENT_NAME = f"cpu{CPU_RATE}-{CPU_TRACE_INDEX}-CPU_{CPU_CMD}-lat{READ_LATENCY}"
                            
                            if PIM_TYPE == 2:
                                EXPERIMENT_NAME = f"cpu{CPU_RATE}-{ARB}-{TASK_NAME}-{TRACE_TYPE}-PIM_ideal-{TASK_LEN}-{TASK_LEN_MIN}"
                                
                            if PIM_TYPE == 4:
                                EXPERIMENT_NAME = f"FULLTEST-{EXPERIMENT_NAME}"
                                
                            simulations_num += 1
                            
                            if SKIP_EXISTING and os.path.exists(f"../{RESULT_DIR}/{EXPERIMENT_NAME}"):
                                with open(f"../{RESULT_DIR}/{EXPERIMENT_NAME}/simulation.log", "r") as f:
                                    content = f.read()
                                    if "EOF" in content.splitlines()[-1]:
                                        print(f"Skipping existing experiment {EXPERIMENT_NAME}")
                                        continue
                            # print(f"Collecting: ../{RESULT_DIR}/{EXPERIMENT_NAME}/simulation.log")
                            print(f"Collecting: {EXPERIMENT_NAME}")
                            
                            arb_map = {"arbio": "PIMArbiter_CPUFirstIO", "arbo3": "PIMArbiter_CPUFirstO3", "arbrb": "PIMArbiter_RandomBlock", "arbmb": "PIMArbiter_MaxBDW", "arbpred": "PIMArbiter_CPUFirstO3Predict", "arbsq": "PIMArbiter_SingleQueue"}
                            if ARB not in arb_map:
                                arbiter = None
                            else:
                                arbiter = arb_map[ARB]
                            
                            # find cpu trace
                            file_names = os.listdir("../traces")
                            trace_file = None
                            for fn in file_names:
                                if fn.startswith(CPU_TRACE_INDEX):
                                    trace_file = fn
                                    break
                            
                            # 构建命令行参数
                            cmd = [
                                "python3", "simulations/simulator/Simulator.py",
                                "--experiment-name", EXPERIMENT_NAME,
                                "--model", TASK_NAME,
                                "--N", "16384",
                                "--pim-type", str(PIM_TYPE),
                                "--cpu-trace", str(trace_file),
                                "--num-expected-insts", str(CPU_CMD),
                                "--trace-type", TRACE_TYPE,
                                "--pim-task-length", str(TASK_LEN),
                                "--pim-task-length-min", str(TASK_LEN_MIN),
                                "--pim-arbiter", arbiter,
                                "--cpu-scheduler", sched,
                                "--block-interval", str(BLOCK_INTERVAL),
                                "--block-cycle", str(BLOCK_CYCLE),
                                "--block-bank-num", str(BLOCK_BANK_NUM),
                                "--additional-read-latency", str(READ_LATENCY),
                                "--idle-threshold", str(IDLE_THRESHOLD),
                                "--additional-cpu-clk-ratio", str(CPU_RATE),
                                "--pipeline-block-size", str(1024*1024),
                                "--script-path", str(Path(__file__).resolve()), 
                                "--result-dir", str(RESULT_DIR),
                                "--pred-th", str(24),
                                "--bus-th", str(8),
                                "--io-send-interval", str(16*60),
                            ]
                            # print(cmd)
                            
                            tasks.append((cmd, EXPERIMENT_NAME, RESULT_DIR))

    print(f"Total tasks: {len(tasks)}, Starting parallel execution with {MAX_WORKERS} workers...")
    
    # 并行执行所有任务
    success_count = 0
    failed_tasks = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(_run_single_simulation, task): task for task in tasks}
        for future in as_completed(futures):
            experiment_name, success, error = future.result()
            if success:
                print(f"\033[92m[OK]\033[0m {experiment_name} completed successfully")
                success_count += 1
            else:
                print(f"\033[91m[FAIL]\033[0m {experiment_name} failed: {error}")
                failed_tasks.append((experiment_name, error))
    
    print(f"\ntotally {simulations_num} simulations, {success_count} succeeded, {len(failed_tasks)} failed")
    if failed_tasks:
        print("Failed experiments:")
        for name, error in failed_tasks:
            print(f"  - {name}: {error}")
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
