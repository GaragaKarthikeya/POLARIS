#include <algorithm>
#include <functional>

#include "base/live_agent.h"
#include "base/utils.h"
#include "frontend/frontend.h"
#include "translation/translation.h"
#include "frontend/impl/processor/Concurrent_CPUPIM/cpu_core.h"
#include "frontend/impl/processor/Concurrent_CPUPIM/pim_core.h"
#include "frontend/impl/processor/Concurrent_CPUPIM/llc.h"

#include "dram_controller/pim_controller.h"
#include "memory_system/pim_memory_system.h"


namespace Ramulator {

class ConcurrentCPUPIM final : public IFrontEnd, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IFrontEnd, ConcurrentCPUPIM, "ConcurrentCPUPIM", "ConcurrentCPUPIM processor frontend.")

  private:
    ITranslation*  m_translation;

    int m_num_cores = -1;
    std::vector<CCPCPUCore*> m_cores;
    std::vector<CCPCPUCore*> m_order;    // order in which the cores access the LLC in this cycle
    bool m_llc_fair = false;
    std::FILE* m_progress_log = nullptr;
    Clk_t m_progress_every = 1000;
    CCPPIMCore* m_pim_core;
    CCPLLC* m_llc;
    int m_cpu_warmup_round = 0;
    int m_max_warmup_trace = 10000;

    size_t m_num_expected_insts = 0;
    std::string m_test_mode = "0";

    std::string serialization_filename;

    int s_simulation_phase = 0; // 0: warmup, 1: simulation
    Clk_t s_simulation_start_clk = 0;



  public:
    void init() override {
      m_clock_ratio = param<uint>("clock_ratio").required();
      
      // Core params
      std::vector<std::string> trace_list = param<std::vector<std::string>>("cpu_traces").desc("A list of traces.").required();
      std::string pim_trace_path = param<std::string>("pim_trace").desc("PIM trace path.").required();
      m_num_cores = trace_list.size();
      //m_finish_when_pim_finished = param<bool>("finish_when_pim_finished").desc("Finish when PIM finished.").default_val(false);
      m_test_mode = param<std::string>("test_mode").desc("Test mode.").default_val("concurrent");


      int ipc   = param<int>("ipc").desc("IPC of the SimpleO3 core.").default_val(4);
      int depth = param<int>("inst_window_depth").desc("Instruction window size of the SimpleO3 core.").default_val(128);
      m_cpu_warmup_round = param<int>("cpu_warmup_round").desc("Warmup round of the SimpleO3 core.").default_val(1);
      m_max_warmup_trace = param<int>("max_warmup_trace").desc("Maximum number of traces to warmup.").default_val(10000);
      s_simulation_phase = 0;

      int pim_iteration = param<int>("pim_trace_iteration").desc("pim_trace iteration times").default_val(1);

      // LLC params
      int llc_latency           = param<int>("llc_latency").desc("Aggregated latency of the LLC.").default_val(47);
      int llc_linesize_bytes    = param<int>("llc_linesize").desc("LLC cache line size in bytes.").default_val(64);
      int llc_associativity     = param<int>("llc_associativity").desc("LLC set associativity.").default_val(8);
      int llc_capacity_per_core = parse_capacity_str(param<std::string>("llc_capacity_per_core").desc("LLC capacity per core.").default_val("2MB"));
      int llc_num_mshr_per_core = param<int>("llc_num_mshr_per_core").desc("Number of LLC MSHR entries per core.").default_val(16);

      m_llc_fair = param<bool>("llc_fair").desc("The core that got its last miss slot least recently accesses the LLC first (false: core 0 always first).").default_val(false);

      // Simulation parameters
      m_num_expected_insts = param<int>("num_expected_insts").desc("Number of instructions that the frontend should execute.").required();
      //if (m_finish_when_pim_finished){
      if (m_test_mode == "concurrent"){
        m_num_expected_insts = -1;
      }
      else if (m_test_mode == "pim"){
        m_num_expected_insts = 0;
      }
      else if (m_test_mode == "cpu"){
        ;
      }
      else{
        m_logger->error("Invalid test mode: {}", m_test_mode);
        exit(1);
      }

      // Create address translation module
      m_translation = create_child_ifce<ITranslation>();

      // Create the LLC
      m_llc = new CCPLLC(llc_latency, llc_capacity_per_core * m_num_cores, llc_linesize_bytes, llc_associativity, llc_num_mshr_per_core * m_num_cores);
      // m_llc->deserialize(serialization_filename);
      // m_llc->serialize(serialization_filename);

      // Create the PIM core
      m_pim_core = new CCPPIMCore(0, pim_trace_path, pim_iteration);

      // Create the cores
      for (int id = 0; id < m_num_cores; id++) {
        CCPCPUCore* core = new CCPCPUCore(id, ipc, depth, m_num_expected_insts, m_cpu_warmup_round, m_max_warmup_trace, trace_list[id], m_translation, m_llc);
        core->m_callback = [this](Request& req){return this->receive(req);} ;
        m_cores.push_back(core);
      }
      m_order = m_cores;
      m_llc->m_last_grant.assign(m_num_cores, -1);

      // Application switching: one schedule per core
      if (m_config["cpu_schedules"]) {
        auto schedules = m_config["cpu_schedules"].as<std::vector<std::string>>();
        for (int id = 0; id < m_num_cores && id < schedules.size(); id++) m_cores[id]->load_schedule(schedules[id]);
      }

      // Every progress_every cycles after the warm-up, one line per core: "<cycle> <core> <instructions> <application>"
      std::string progress_log = param<std::string>("progress_log").desc("Path of the progress log (empty: off).").default_val("");
      m_progress_every = param<int>("progress_every").desc("CPU cycles between two samples of the progress log.").default_val(1000);
      if (!progress_log.empty()) m_progress_log = std::fopen(progress_log.c_str(), "w");

      // Live runs: an agent outside the simulator picks the setting of every PIM kernel (base/live_agent.h)
      std::string agent_to = param<std::string>("agent_to").desc("Pipe to the agent (empty: no agent).").default_val("");
      std::string agent_from = param<std::string>("agent_from").desc("Pipe from the agent.").default_val("");
      int agent_delay = param<int>("agent_delay").desc("CPU cycle before which the first kernel does not start.").default_val(0);
      if (!agent_to.empty()) {
        auto& agent = LiveAgent::get();
        agent.counters = [this] {
          std::vector<LiveAgent::Counters> counters;
          for (int id = 0; id < m_num_cores; id++) {
            counters.push_back({(long)m_cores[id]->s_insts_retired, (double)m_cores[id]->s_stall_cycles});
            if (id < LiveAgent::MAX_CORES) {
              counters.back().wait = LiveAgent::get().read_wait[id][0];
              counters.back().pim_wait = LiveAgent::get().read_wait[id][1];
            }
          }
          return counters;
        };
        agent.connect(agent_to, agent_from, agent_delay);
      }

      m_logger = Logging::create_logger("O3CPU");

      // Register the stats
      register_stat(m_num_expected_insts).name("num_expected_insts");
      register_stat(m_llc->s_llc_eviction).name("llc_eviction");
      register_stat(m_llc->s_llc_read_access).name("llc_read_access");
      register_stat(m_llc->s_llc_write_access).name("llc_write_access");
      register_stat(m_llc->s_llc_read_misses).name("llc_read_misses");
      register_stat(m_llc->s_llc_write_misses).name("llc_write_misses");
      register_stat(m_llc->s_llc_mshr_unavailable).name("llc_mshr_unavailable");
      register_stat(s_simulation_start_clk).name("simulation_start_clk");
      
      for (int core_id = 0; core_id < m_cores.size(); core_id++) {
        // register_stat(m_cores[core_id]->s_insts_retired).name("cycles_retired_core_{}", core_id);
        register_stat(m_cores[core_id]->s_cycles_recorded).name("cycles_recorded_core_{}", core_id);
        register_stat(m_cores[core_id]->s_mem_access_cycles).name("memory_access_cycles_recorded_core_{}", core_id);
        register_stat(m_cores[core_id]->s_insts_retired).name("insts_retired_core_{}", core_id);
      }
      register_stat(m_pim_core->s_cycle_trace_finished).name("pim_cycle_trace_finished");
    }

    void tick() override {
      m_clk++;

      if(m_clk % 10000000 == 0) {
        m_logger->info("Processor Heartbeat {} cycles.", m_clk);
      }
       
      
      if (s_simulation_phase == 0){
        bool iwf = true;
        for (auto core : m_cores) {
          iwf &= core->is_warmup_finished();
        }
        if (iwf){
          s_simulation_phase = 1;
          for (auto core : m_cores) {
            core->clear_stats();
          }
          m_llc->clear_stats();
          m_pim_core->set_start();
          m_memory_system->clear_stats();
          s_simulation_start_clk = m_clk;
          std::cout << "[" << m_clk << "] " << "Warmup finish, Start PIM" << std::endl;
        }
      }

      if (m_llc_fair && m_num_cores > 1) {
        std::stable_sort(m_order.begin(), m_order.end(), [this](CCPCPUCore* a, CCPCPUCore* b) { return m_llc->m_last_grant[a->m_id] < m_llc->m_last_grant[b->m_id]; });
      }
      for (auto core : m_order) {
        core->tick();
      }

      m_llc->tick();
      
      m_pim_core->tick();

      if (m_progress_log && s_simulation_phase == 1 && (m_clk - s_simulation_start_clk) % m_progress_every == 0) {
        for (auto core : m_cores) {
          std::fprintf(m_progress_log, "%ld %d %ld %d\n", (long)(m_clk - s_simulation_start_clk), core->m_id, (long)core->s_insts_retired, core->m_app);
        }
      }
    }

    void receive(Request& req) {
      m_llc->receive(req);

      // TODO: LLC latency for the core to receive the request?
      for (auto r : m_llc->m_receive_requests[req.addr]) {
        r.arrive = req.arrive;
        r.depart = req.depart;
        m_cores[r.source_id]->receive(r);
      }
      m_llc->m_receive_requests.erase(req.addr);   // COSM clears the list only, which leaves an empty one for every address
    };

    bool is_finished() override {
      if (m_test_mode == "cpu"){
        for (auto core : m_cores) {
          //if (!(core->reached_expected_num_insts)){
          if (!core->is_finished()){
            return false;
          }
        }
      }
      if (m_test_mode != "cpu"){
        // Speed: checked before the controllers, which are looked up by name
        if (!m_pim_core->is_finished()){
          return false;
        }
        int num_channels = m_memory_system->get_ifce<IDRAM>()->get_level_size("channel");
        for (int i = 0; i < num_channels; i++)
        {
          auto controller = m_memory_system->get_ifce<IDRAMController>(fmt::format("Channel {}", i));
          if (controller->busy())
          {
            return false;
          }
        }
      }
      for (auto core : m_cores) {
        //if (!(core->reached_expected_num_insts)){
        core->finalize();
      }

      printf("all finished, at cycle %d\n", m_cores[0]->m_clk);
      std::cout.flush();
      return true;
    }

    void connect_memory_system(IMemorySystem* memory_system) override {
      m_llc->connect_memory_system(memory_system);
      m_pim_core->connect_memory_system(memory_system);
      m_memory_system = memory_system;
    };

    int get_num_cores() override {
      return m_num_cores;
    };
};

}        // namespace Ramulator