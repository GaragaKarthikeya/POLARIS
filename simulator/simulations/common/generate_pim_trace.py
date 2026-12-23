import numpy as np

def gemv_trace(size, data_type, repeat, arch_setting, file_name):
    m,n = size
    n_ch, n_ra, n_bg, n_ba, n_co = arch_setting
    bank_num = n_ch * n_ra * n_bg * n_ba
    # input: 1*m, matrix: m*n, output: 1*n
    with open(file_name, "w") as f:
        input_row_num = int(np.ceil(m * data_type / n_co))
        output_row_num = int(np.ceil(n // bank_num * data_type / n_co))
        for i in range(repeat):
            # broadcast input
            for r in range(input_row_num):
                for ra in range (n_ra):
                    for ba in range (n_ba):
                        for bg in range (n_bg):
                            for co in range(0, n_co, 64):
                                if r * n_co + co > m * data_type:
                                    continue
                                for ch in range (n_ch):
                                    f.write(f"S {ch} {ra} {ba} {bg} {r} {co}\n")
            # start compuatation
            f.write(f"T {n // bank_num * m * data_type}\n")
            # read output
            for r in range(output_row_num):
                for ra in range (n_ra):
                    for ba in range (n_ba):
                        for bg in range (n_bg):
                            for co in range(0, n_co, 64):
                                if r * n_co + co > n // bank_num * data_type:
                                    continue
                                for ch in range (n_ch):
                                    f.write(f"L {ch} {ra} {ba} {bg} {r} {co}\n")
                                    
if __name__ == "__main__":
    gemv_trace((1024, 1024), 2, 5, (2, 2, 4, 4, 1024), "gemv_trace.txt")
                                
        
            