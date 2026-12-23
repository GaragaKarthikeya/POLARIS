#ifndef     RAMULATOR_FRONTEND_PROCESSOR_CONCURRENT_CPUPIM_PIM_CORE_H
#define     RAMULATOR_FRONTEND_PROCESSOR_CONCURRENT_CPUPIM_PIM_CORE_H

#include <vector>
#include <string>
#include <functional>

#include "base/type.h"
#include "base/request.h"
#include "memory_system/pim_memory_system.h"

namespace Ramulator {

class CCPLLC;

class CCPPIMCore : public Clocked<CCPPIMCore> {
  friend class ConcurrentCPUPIM;
  class Trace {
    friend class CCPPIMCore;

    struct Inst {
      int type;
      int data_size;
      AddrVec_t addr;
    };
  
    std::vector<Inst> m_trace;
    size_t m_trace_length = 0;
    size_t m_curr_trace_idx = 0;

    public:
      Trace(std::string file_path_str);
      const Inst& get_next_inst();
  };


  private:
    IMemorySystem* m_memory_system = nullptr;
    int m_id = -1;

    Trace m_trace;

    int m_inst_type = Request::Type::Read;
    int m_data_size = 0;
    AddrVec_t m_addr = {};

    int m_iteration = 0;
    int m_iteration_counter = 0;



  /************************************************
   *              Core Statistics
   ***********************************************/
  public:
    bool s_trace_finished = false;
    int s_cycle_trace_finished = 0;
    bool s_started = false;

  public:
    CCPPIMCore(int id, std::string trace_path, int iteration);

    void connect_memory_system(IMemorySystem* memory_system) { 
      m_memory_system = memory_system;
    };

    /**
     * @brief   Ticks the core.
     * 
     */
    void tick() override;

    /**
     * @brief   Checks if the core is finished.
     * 
     * @return true If the core is finished.
     * @return false Otherwise.
       */
    bool is_finished();

    void set_start() {s_started = true; }
};

}        // namespace Ramulator


#endif   // RAMULATOR_FRONTEND_PROCESSOR_CORE_H