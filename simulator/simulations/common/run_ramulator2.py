import subprocess
import os

def run_ramulator2(config_file, ramulator_path="../../build/", use_gdb=False, output_file=subprocess.PIPE):
    env = os.environ.copy()
    # env["GCCHOME"] = "/home/zhaoyilong/.local/gcc-12.4.0"
    # env["PATH"] = env["GCCHOME"] + "/bin:" + (env["PATH"] if "PATH" in env else "")
    # env["LD_LIBRARY_PATH"] = env["GCCHOME"] + "/lib64:" + (env["LD_LIBRARY_PATH"] if "LD_LIBRARY_PATH" in env else "")  
    # env["C_INCLUDE_PATH"] = env["GCCHOME"] + "/include/:" + (env["C_INCLUDE_PATH"] if "C_INCLUDE_PATH" in env else "")
    # env["CPLUS_INCLUDE_PATH"] = env["GCCHOME"] + "/include/:" + (env["CPLUS_INCLUDE_PATH"] if "CPLUS_INCLUDE_PATH" in env else "")
    # env["LD_PRELOAD"] = env["GCCHOME"] + "/lib64/libstdc++.so.6:" + (env["LD_PRELOAD"] if "LD_PRELOAD" in env else "")
    command = ramulator_path + f"/ramulator2 --config_file {config_file}"
    if use_gdb:
        command = "gdb -ex run --args " + command
    
    if output_file != subprocess.PIPE:
        with open(output_file, 'w') as file:
            subprocess.run(command, shell=True, env=env, stdout=file, stderr=file)
    else:
        subprocess.run(command, shell=True, env=env)


