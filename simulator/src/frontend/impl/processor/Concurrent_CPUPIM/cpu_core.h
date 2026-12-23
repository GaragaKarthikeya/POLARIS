#ifndef     RAMULATOR_FRONTEND_PROCESSOR_CONCURRENT_CPUPIM_CPU_CORE_H
#define     RAMULATOR_FRONTEND_PROCESSOR_CONCURRENT_CPUPIM_CPU_CORE_H

#include <vector>
#include <string>
#include <functional>

#include "base/type.h"
#include "base/request.h"
#include "translation/translation.h"

namespace Ramulator {

class CCPLLC;

class CCPCPUCore : public Clocked<CCPCPUCore> {
  friend class ConcurrentCPUPIM;
  class Trace {
    friend class CCPCPUCore;
    struct Inst {
      int bubble_count = 0;
      Addr_t load_addr = -1;
      Addr_t store_addr = -1;
    };
  
    std::vector<Inst> m_trace;
    size_t m_trace_length = 0;
    size_t m_curr_trace_idx = 0;
    int m_total_insts = 0;

    public:
      Trace(std::string file_path_str);
      const Inst& get_next_inst();
  };

  /**
   * @brief   Simplified ROB of an O3 processor.
   * @details
   * We model
   */
  class InstWindow {
    friend class CCPCPUCore;
    private:
      int m_ipc = 4;          // How many instructions we can retire in a cycle
      int m_depth = 128;      // How many inflight instructions we can keep track of
     

      int m_load = 0;         // The current load
      int m_head_idx = 0;     // Head index. New instructions are inserted at the head index.
      int m_tail_idx = 0;     // Tail index. The instruction at the tail will be retired first.

      std::vector<bool>   m_ready_list;   // Bitvector to mark whether each instruction is ready to be retired.
      std::vector<Addr_t> m_addr_list;    // Which address is each LD/ST instruction targeting? TODO: Perf. optimization with unordered map?

    public:
      InstWindow(int ipc = 4, int depth = 128);      


      bool   is_full();

      /**
       * @brief   Inserts an instruction to the window.
       * 
       * @param ready True if instruction is a non-memory instruction. False otherwise.
       * @param addr  -1 if non-memory, the actual LD/ST address otherwise.
       */
      void   insert(bool ready, Addr_t addr);

      /**
       * @brief   Tries to retire instructions from the tail of the window
       * 
       * @return int The number of instructions retired.
       */
      int    retire();

      /**
       * @brief   Set a memory instruction to ready. Called by the callback when a request is served by the memory
       * 
       */
      void   set_ready(Addr_t addr);

      /**
       * @brief   Checks if the window is empty.
       * 
       * @return true If the window is empty.
       * @return false Otherwise.
       */
      bool is_empty();

      // The oldest instruction waits for its data
      bool is_head_blocked() const { return m_load > 0 && !m_ready_list[m_tail_idx]; }
  };

  private:
    int m_id = -1;

    Trace m_trace;
    InstWindow m_window;
    ITranslation* m_translation;
    CCPLLC* m_llc;

    std::function<void(Request&)> m_callback;

    int    m_num_bubbles = 0;
    Addr_t m_load_addr = -1;
    Addr_t m_writeback_addr = -1;

    size_t m_num_expected_insts = 0;  
    Clk_t m_last_mem_cycle = 0; // The last cycle that a memory request departs from mc
    int m_cpu_warmup_round = 0;
    int m_max_warm_insts = 10000;

    // Application switching: the core runs one visit after the other, over and over. Each application keeps its position in
    // its trace and has its own address range.
    struct Visit { int app; long insts; };
    std::vector<Visit> m_visits;
    std::vector<Trace> m_apps;
    size_t m_visit = 0;
    long m_visit_insts_left = 0;
    int m_app = 0;
    void fetch_next();       // takes the next instruction from the trace of the running application

  /************************************************
   *              Core Statistics
   ***********************************************/
  public:
    bool reached_expected_num_insts = false;
    size_t s_insts_retired = 0; 
    size_t s_cycles_recorded = 0; 
    Clk_t  s_mem_access_cycles = 0; 
    size_t s_stall_cycles = 0;   // cycles in which nothing retires because the oldest instruction waits for its data
    bool s_have_cleared = false;

  public:
    CCPCPUCore(int id, int ipc, int depth, size_t num_expected_insts, int cpu_warmup_round, int max_warm_insts, std::string trace_path, ITranslation* translation, CCPLLC* llc);

    /**
     * @brief   Ticks the core.
     * 
     */
    void tick() override;

    /**
     * @brief   Called when a request is served by the memory.
     * 
     */
    void receive(Request& req);

    /**
     * @brief   Checks if the core is finished.
     * 
     * @return true If the core is finished.
     * @return false Otherwise.
       */
    bool is_finished();

    void load_schedule(const std::string& path);

    bool is_warmup_finished() {
      if (!m_visits.empty()) return s_insts_retired >= m_max_warm_insts;
      return s_insts_retired >= m_cpu_warmup_round * m_trace.m_total_insts || s_insts_retired >= m_max_warm_insts;
    }

    void clear_stats(){
      s_mem_access_cycles = 0;
      s_stall_cycles = 0;
      s_insts_retired = 0;
      s_have_cleared = true;
    }

    void finalize();
};

}        // namespace Ramulator


#endif   // RAMULATOR_FRONTEND_PROCESSOR_CORE_H