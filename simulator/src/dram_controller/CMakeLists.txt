add_library(ramulator-controller OBJECT)

target_sources(
  ramulator-controller PRIVATE
  bh_controller.h 
  bh_scheduler.h 
  pim_controller.h
  pim_scheduler.h
  pim_plugin.h
  controller.h 
  scheduler.h 
  plugin.h
  refresh.h
  rowpolicy.h
  queue_analizer.h
  

  impl/bh_dram_controller.cpp
  impl/dummy_controller.cpp
  impl/generic_dram_controller.cpp
  impl/prac_dram_controller.cpp
  impl/pim_dram_controller.cpp

  impl/scheduler/bh_scheduler.cpp
  impl/scheduler/blocking_scheduler.cpp
  impl/scheduler/generic_scheduler.cpp
  impl/scheduler/bliss_scheduler.cpp
  impl/scheduler/prac_scheduler.cpp
  impl/scheduler/pim_scheduler.cpp
  impl/scheduler/pim_balance_scheduler.cpp
  impl/scheduler/pim_cluster_scheduler.cpp

  impl/refresh/all_bank_refresh.cpp
  impl/refresh/pim_all_bank_refresh.cpp
  
  impl/rowpolicy/basic_rowpolicies.cpp

  impl/plugin/trace_recorder.cpp
  impl/plugin/cmd_counter.cpp
  impl/plugin/para.cpp
  impl/plugin/graphene.cpp
  impl/plugin/oracle_rh.cpp
  impl/plugin/twice.cpp
  impl/plugin/hydra.cpp
  impl/plugin/rrs.cpp
  impl/plugin/aqua.cpp
  impl/plugin/rfm_manager.cpp

  impl/plugin/blockhammer/blockhammer_throttler.h 
  impl/plugin/blockhammer/blockhammer_util.h 
  impl/plugin/blockhammer/blockhammer.cpp 
  impl/plugin/blockhammer/blockhammer.h 

  impl/plugin/device_config/device_config.cpp 
  impl/plugin/device_config/device_config.h 

  impl/plugin/bliss/bliss.cpp 
  impl/plugin/bliss/bliss.h 

  impl/plugin/prac/prac.cpp 
  impl/plugin/prac/prac.h 

  impl/plugin/pim/pim_task_manager.h
  impl/plugin/pim/pim_arbiter_cpu_first.cpp
  impl/plugin/pim/pim_arbiter_cpu_first_o3.cpp
  impl/plugin/pim/pim_arbiter_cpu_first_io.cpp
  impl/plugin/pim/pim_arbiter_cpu_first_o3_pred.cpp
  impl/plugin/pim/pim_arbiter_max_bdw.cpp
  impl/plugin/pim/pim_arbiter_random_block.cpp
  impl/plugin/pim/pim_arbiter_single_queue.cpp
  
  impl/generic_dram_controller_observing.cpp

  impl/analizer/cycle_accurate_predictor.cpp
)

target_link_libraries(
  ramulator
  PRIVATE
  ramulator-controller
)