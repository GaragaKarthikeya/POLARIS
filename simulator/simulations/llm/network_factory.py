from .LLAMA import LLAMA
from .Bloom import Bloom
from .Deepseek import Deepseek
from .Qwen2 import Qwen2
from .OneLinear import OneLinear, OneLinear_SD
from .OneAttention import OneAttention
from .OneMHA import OneMHA
from .NPUReadWeight import NPUReadWeight
from .DSGen import DSGen
def get_network(args, dram_config, override_trace_type=None, override_o3=None, print_func = print):
    DNN = None
    iso3 = False
    # if "Chopim_3" in args.experiment_name or "AsyncDIMM_1" in args.experiment_name:
    #     if "_sd" in args.model:
    #         args.model  = args.model.replace("_sd", "")
    if override_trace_type is None:
        override_trace_type = args.trace_type
    if "O3" in args.pim_arbiter:
        iso3 = True
    if override_o3 is not None:
        iso3 = override_o3
    if args.model == "llama":
        DNN = LLAMA(args.model, dram_config=dram_config, trace_type=override_trace_type, layer_num=32, N=args.N, h=32, d=4096, sample=11008, data_type=2, data_type_weight=1, iso3=iso3, print=print_func)
    elif args.model == "bloom": # with accurate energy config
        DNN = Bloom(args.model, dram_config=dram_config, trace_type=override_trace_type, layer_num=16, N=args.N, h=16, d=1536, sample=6144, data_type=2, data_type_weight=1, iso3=iso3, print=print_func)
    elif args.model == "deepseek": # with accurate energy config
        DNN = Deepseek(args.model, dram_config=dram_config, trace_type=override_trace_type, layer_num=28, N=args.N, h=16, d_kv=256, d=1632, i=1536, sample=9520, data_type=2, data_type_weight=1, iso3=iso3, print=print_func)
    elif args.model == "qwen2": # with accurate energy config
        DNN = Qwen2(args.model, dram_config=dram_config, trace_type=override_trace_type, layer_num=24, N=args.N, h=16, d_kv=256, d=896, sample=4864, data_type=2, data_type_weight=1, iso3=iso3, print=print_func)
    elif args.model == "bloom_sd":
        DNN = Bloom(args.model, dram_config=dram_config, trace_type=override_trace_type, layer_num=16, N=args.N, h=16, d=1536, sample=6144, static_div=True, data_type=2, data_type_weight=1, iso3=iso3, print=print_func)
    elif args.model == "deepseek_sd":
        DNN = Deepseek(args.model, dram_config=dram_config, trace_type=override_trace_type, layer_num=28, N=args.N, h=16, d_kv=256, d=1632, i=1536, sample=9520, data_type=2, data_type_weight=1, static_div=True, iso3=iso3, print=print_func)
    elif args.model == "qwen2_sd":
        DNN = Qwen2(args.model, dram_config=dram_config, trace_type=override_trace_type, layer_num=24, N=args.N, h=16, d_kv=256, d=896, sample=4864, data_type=2, data_type_weight=1, static_div=True, iso3=iso3, print=print_func)
    elif args.model == "one_linear":
        DNN = OneLinear(args.model, dram_config=dram_config, trace_type=override_trace_type, m=args.N, n=args.N, data_type=2, data_type_weight=2, iso3=iso3, print=print_func)
    elif args.model == "bloom_kqvgen":
        DNN = OneLinear(args.model, dram_config=dram_config, trace_type=override_trace_type, m=6144, n=1536, data_type=2, data_type_weight=2, iso3=iso3, print=print_func)
    elif args.model == "deepseek_kqvgen":
        DNN = OneLinear(args.model, dram_config=dram_config, trace_type=override_trace_type, m=2048, n=1536, data_type=2, data_type_weight=2, iso3=iso3, print=print_func)
        # DNN = OneLinear(args.model, dram_config=dram_config, trace_type=override_trace_type, m=2048, n=1536, data_type=2, data_type_weight=2, iso3=iso3, print=print_func)
        # DNN = DSGen(args.model, dram_config=dram_config, trace_type=override_trace_type, N=args.N, h=16, d=1536, data_type=2, data_type_weight=2, iso3=iso3, print=print_func)
    elif args.model == "qwen2_kqvgen":
        DNN = OneLinear(args.model, dram_config=dram_config, trace_type=override_trace_type, m=1152, n=896, data_type=2, data_type_weight=2, iso3=iso3, print=print_func)
    elif args.model == "bloom_one_attention":
        DNN = OneMHA(args.model, dram_config=dram_config,trace_type=override_trace_type, N=args.N, d=1536, h=16, data_type=2, data_type_weight=2, iso3=iso3, print=print_func)
    elif args.model == "deepseek_one_attention":
        DNN = OneMHA(args.model, dram_config=dram_config,trace_type=override_trace_type, N=args.N, d=1536, d_kv=256, h=16, data_type=2, data_type_weight=1, iso3=iso3, print=print_func)
        # DNN = OneMHA(args.model, dram_config=dram_config,trace_type=override_trace_type, N=args.N, d=1536, h=16, data_type=2, data_type_weight=2, iso3=iso3, print=print_func)
    elif args.model == "qwen2_one_attention":
        # DNN = OneAttention(args.model, dram_config=dram_config,trace_type=override_trace_type, N=args.N, d=896, d_kv=256, h=16, data_type=2, data_type_weight=2, iso3=iso3, print=print_func)
        DNN = OneMHA(args.model, dram_config=dram_config,trace_type=override_trace_type, N=args.N, d=896, h=16, data_type=2, data_type_weight=2, iso3=iso3, print=print_func)
    elif args.model == "linear_compute":
        DNN = OneLinear(args.model, dram_config=dram_config, trace_type=override_trace_type, m=args.N, n=args.N, data_type=2, data_type_weight=1, trace_ten_part="compute_only", iso3=iso3, print=print_func)
    elif args.model == "one_attention":
        DNN = OneAttention(args.model, dram_config=dram_config, trace_type=override_trace_type, N=args.N, h=16, d=1536, d_kv=256, data_type=2, data_type_weight=1, iso3=iso3, print=print_func)
    elif args.model == "one_attention_MHA":
        DNN = OneMHA(args.model, dram_config=dram_config, trace_type=override_trace_type, N=args.N, h=16, d=1536, data_type=2, data_type_weight=2, iso3=iso3, print=print_func)
    elif args.model == "attention_compute":
        DNN = OneAttention(args.model, dram_config=dram_config, trace_type=override_trace_type, N=args.N, h=16, d=1536, d_kv=256, data_type=2, data_type_weight=1, trace_ten_part="compute_only", iso3=iso3, print=print_func)
    elif args.model == "attention_write_compute":
        DNN = OneAttention(args.model, dram_config=dram_config, trace_type=override_trace_type, N=args.N, h=16, d=1536, d_kv=256, data_type=2, data_type_weight=1, trace_ten_part="write_compute", iso3=iso3, print=print_func)
    elif args.model == "attention_write":
        DNN = OneAttention(args.model, dram_config=dram_config, trace_type=override_trace_type, N=args.N, h=16, d=1536, d_kv=256, trace_ten_part="write_only", data_type=2, data_type_weight=1, iso3=iso3, print=print_func)
    elif args.model == "attention_read":
        DNN = OneAttention(args.model, dram_config=dram_config, trace_type=override_trace_type, N=args.N, h=16, d=1536, d_kv=256, trace_ten_part="read_only", data_type=2, data_type_weight=1, iso3=iso3, print=print_func)
    elif args.model == "linear_write":
        DNN = OneLinear(args.model, dram_config=dram_config, trace_type=override_trace_type, m=args.N, n=args.N, data_type=2, data_type_weight=1, trace_ten_part="write_only", iso3=iso3, print=print_func)
    elif args.model == "linear_read":
        DNN = OneLinear(args.model, dram_config=dram_config, trace_type=override_trace_type, m=args.N, n=args.N, data_type=2, data_type_weight=1, trace_ten_part="read_only", iso3=iso3, print=print_func)
    elif args.model == "qwen2_3B":
        kwargs = {}
        kwargs["division"] = "uniform" 
        if args.auto_division:
            kwargs["division"] = "auto"
        DNN = Qwen2(args.model, dram_config=dram_config, trace_type=override_trace_type, layer_num=26, N=args.N, h=16, d_kv=256, d=2048, sample=11008, data_type=2, data_type_weight=0.5, iso3=iso3, print=print_func, **kwargs)
        # DNN = Qwen2(args.model, dram_config=dram_config, trace_type=override_trace_type, layer_num=26, N=args.N, h=16, d_kv=256, d=2048, sample=11008, data_type=2, trace_ten_part="compute_only", data_type_weight=0.5, iso3=iso3, print=print_func, **kwargs)
    elif args.model == "qwen2_3B_writekv":
        kwargs = {}
        kwargs["division"] = "uniform" 
        if args.auto_division:
            kwargs["division"] = "auto"
        DNN = Qwen2(args.model, dram_config=dram_config, trace_type=override_trace_type, layer_num=26, N=args.N, h=16, d_kv=256, d=2048, sample=11008, data_type=2, data_type_weight=0.5, iso3=iso3, print=print_func, **kwargs)
        # DNN = Qwen2(args.model, dram_config=dram_config, trace_type=override_trace_type, layer_num=26, N=args.N, h=16, d_kv=256, d=2048, sample=11008, data_type=2, trace_ten_part="compute_only", data_type_weight=0.5, iso3=iso3, print=print_func, **kwargs)
    elif args.model == "NPUReadWeight_normal":
        DNN = NPUReadWeight(args.model, dram_config=dram_config, trace_type=override_trace_type, m=4352, n=2048, d_n=16, d_m=-1, is_normal=True, data_type=2, data_type_weight=0.5, trace_ten_part="read_only", iso3=iso3, print=print_func)
    elif args.model == "NPUReadWeight_unnormal":
        DNN = NPUReadWeight(args.model, dram_config=dram_config, trace_type=override_trace_type, m=4352, n=2048, d_n=16, d_m=-1, is_normal=False, data_type=2, data_type_weight=0.5, trace_ten_part="read_only", iso3=iso3, print=print_func)
    else:
        raise ValueError(f"{args.model} Not implemented")
    return DNN