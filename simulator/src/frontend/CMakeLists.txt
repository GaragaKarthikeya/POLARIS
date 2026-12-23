add_library(ramulator-frontend OBJECT)

target_sources(
  ramulator-frontend PRIVATE
  frontend.h

  impl/memory_trace/loadstore_trace.cpp
  impl/memory_trace/readwrite_trace.cpp

  impl/processor/simpleO3/simpleO3.cpp
  impl/processor/simpleO3/core.h      impl/processor/simpleO3/core.cpp
  impl/processor/simpleO3/llc.h       impl/processor/simpleO3/llc.cpp
  impl/processor/simpleO3/trace.h     impl/processor/simpleO3/trace.cpp

  impl/processor/bhO3/bhO3.h      impl/processor/bhO3/bhO3.cpp
  impl/processor/bhO3/bhcore.h    impl/processor/bhO3/bhcore.cpp
  impl/processor/bhO3/bhllc.h     impl/processor/bhO3/bhllc.cpp

  impl/processor/O3CPU/O3CPU.cpp
  impl/processor/O3CPU/core.h      impl/processor/O3CPU/core.cpp
  impl/processor/O3CPU/llc.h      impl/processor/O3CPU/llc.cpp

  impl/processor/Concurrent_CPUPIM/CCPCPU.cpp
  impl/processor/Concurrent_CPUPIM/pim_core.h
  impl/processor/Concurrent_CPUPIM/pim_core.cpp
  impl/processor/Concurrent_CPUPIM/cpu_core.h
  impl/processor/Concurrent_CPUPIM/cpu_core.cpp
  impl/processor/Concurrent_CPUPIM/llc.h
  impl/processor/Concurrent_CPUPIM/llc.cpp

  impl/external_wrapper/gem5_frontend.cpp
)

target_link_libraries(
  ramulator
  PRIVATE
  ramulator-frontend
)