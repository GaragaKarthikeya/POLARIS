import numpy as np

compute_time_weight = 1 * 128
xfer_time_weight = 1200/307

def div_ceil(a, b):
    return (a + b - 1) // b

def get_min_point(params, type, is_int=False, x_range=None):
    if type == 'xy': # a/xy + b*x + c*y + d
        a, b, c, d = params
        bc_sqrt3 = ((a * a / b / c)**(1/3))
        return [a / b / bc_sqrt3, a / c / bc_sqrt3]
    elif type == 'x': # a*x + b/x + c
        a, b, c = params
        if not is_int:
            return [np.sqrt(b / a)]
        else:
            min_x = np.sqrt(b / a)
            min_x_plus = int(np.ceil(min_x))
            min_x_minus = int(np.floor(min_x))
            y_plus = a * min_x_plus + b / min_x_plus + c
            y_minus = a * min_x_minus + b / min_x_minus + c
            if y_plus < y_minus:
                return [min_x_plus]
            else:
                return [min_x_minus]
    elif type == 'linear_layer': # w1(ax + floor(b / d/x)*d*c) / (x * floor(b / d/x) * d)     + w2(ceil(d1 / x) * ceil(d2 / floor(b / d/x) / d)
        a,b,c, d,d1,d2, w1, w2 = params
        # print(a,b,c, d,d1,d2, w1, w2)
        min_value = np.inf
        min_x = -1
        if x_range is None:
            x_range = range(1, 1000000)
        for x in x_range:
            value1 = w1 * (a * x + np.floor(b / d/x) * d * c) / (x * np.floor(b / d/x) * d)
            value2 = w2 * (np.ceil(d1 / x) * np.ceil(d2 / np.floor(b / d/x) / d))
            value = value1 + value2
            if value < min_value:
                min_value = value
                min_x = x
            #print(w1 * (a * x) / (x * np.floor(b / d/x) * d))
            #print(w1 * (np.floor(b / d/x) * d * c) / (x * np.floor(b / d/x) * d))
            #print("x: ", x, "value: ", value, value1, value2)
        return [min_x]
    else:
        return None

 
def get_best_point_linear(d1, d2, d3):
    # computation time: d1 * d2 * d3 / P1 / P2
    # transfer time: d1 * d2 * P1 + d1 * d3 * P2
    compute_time = d1 * d2 * d3 # / P1 / P2
    xfer_time_broadcast = d1 * d2# * P1
    xfer_time_reduce = d1 * d3 #* P2
    optimization_parameter = [compute_time * compute_time_weight, xfer_time_broadcast * xfer_time_weight, xfer_time_reduce * xfer_time_weight, 0]
    return get_min_point(optimization_parameter, 'xy')
   
def get_best_point_attention(d, N, P, h):
        
    optimization_parameter = [0., 0., 0.]
    
    #print(module.multi_query_attention, module.num_attention_heads_per_partition, module.hidden_size_per_attention_head, module.num_multi_query_groups_per_partition)
        
    # core_attention
    qd_len = d/P
    kN_len = N 
    kd_len = d/P
    compute_time_qk =  kN_len * kd_len #(/R)
    compute_time_softmax = kN_len * 4 #(/R)
    vd_len = d/P
    compute_time_sv = kN_len * vd_len # (/R)
    broadcast_q_time = qd_len * P #(*R)
    xfer_time_P = vd_len * P # (*R)
    optimization_parameter[1] += compute_time_qk * compute_time_weight
    optimization_parameter[1] += compute_time_softmax * compute_time_weight
    optimization_parameter[1] += compute_time_sv * compute_time_weight
    optimization_parameter[0] += broadcast_q_time * xfer_time_weight
    optimization_parameter[0] += xfer_time_P * xfer_time_weight

    best_point = get_min_point(optimization_parameter, 'x')
    return best_point
    