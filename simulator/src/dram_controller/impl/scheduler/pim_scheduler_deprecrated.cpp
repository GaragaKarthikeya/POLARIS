#include <vector>

#include "base/base.h"
#include "dram_controller/pim_controller.h"
#include "dram_controller/pim_scheduler.h"

namespace Ramulator {

class PIMScheduler : public IPIMScheduler, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IPIMScheduler, PIMScheduler, "PIMScheduler", "PIM Scheduler.")

  private:
    IPIMDRAM* m_dram;

    int m_clk = -1;

    bool m_is_debug; 
    int m_bank_num;
    int m_channel_id;
  public:
    void init() override {
    }

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {
      m_dram = cast_parent<IPIMDRAMController>()->m_dram;
      m_channel_id = cast_parent<IPIMDRAMController>()->m_channel_id;
      int n_ra = m_dram->m_organization.count[m_dram->m_levels("rank")];
      int n_bg = m_dram->m_organization.count[m_dram->m_levels("bankgroup")];
      int n_ba = m_dram->m_organization.count[m_dram->m_levels("bank")];
      m_bank_num = n_ra * n_bg * n_ba;
    }

    ReqBuffer::iterator compare(ReqBuffer::iterator req1, ReqBuffer::iterator req2) override {
      bool is_cpu1 = req1->type_id < Request::Type::CPURequest;
      bool is_cpu2 = req2->type_id < Request::Type::CPURequest;
      bool ready1 = m_dram->check_ready(req1->command, req1->addr_vec);
      bool ready2 = m_dram->check_ready(req2->command, req2->addr_vec);


      //CPU-First
      if (is_cpu1 ^ is_cpu2){
        if (is_cpu1){
          return req1;
        } else {
          return req2;
        }
      }

      //ready first
      if (ready1 ^ ready2) {
        if (ready1) {
          return req1;
        } else {
          return req2;
        }
      }

      // Fallback to FCFS
      if (req1->arrive <= req2->arrive) {
        return req1;
      } else {
        return req2;
      } 
    }

    ReqBuffer::iterator get_best_request(ReqBuffer& buffer) override {
      if (buffer.size() == 0) {
        return buffer.end();
      }

      for (auto& req : buffer) {
        req.command = m_dram->get_preq_command(req.final_command, req.addr_vec);
        
      }

      auto candidate = buffer.end();
      // find first non-blocked request
      for (int i = 0; i < buffer.size(); i++) {
        auto req_it = std::next(buffer.begin(), i);
        if (m_dram->is_pim_mode(req_it->addr_vec)) {
          auto bank_id = m_dram->vec2bankid(req_it->addr_vec);
          if (m_blocked_req_arrive_time[bank_id] == 0 || m_blocked_req_arrive_time[bank_id] > req_it->arrive) {
            m_blocked_req_arrive_time[bank_id] = req_it->arrive;
          }

          continue;
        }
        else{
          if (candidate == buffer.end()) {
            candidate = req_it;
          }
          else {
            auto last_candidate = candidate;
            candidate = compare(candidate, req_it);
            if (m_debug) {
              std::stringstream ss_last;
            }
          }
        }
      }

      return candidate;
    }

    virtual void tick() override {
      m_clk++;
      m_blocked_req_arrive_time = std::vector<Clk_t>(m_bank_num, 0);
    }
};

}       // namespace Ramulator
