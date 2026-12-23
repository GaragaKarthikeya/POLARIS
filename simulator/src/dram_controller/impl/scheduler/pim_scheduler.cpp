#include <vector>

#include "base/base.h"
#include "dram_controller/pim_controller.h"
#include "dram_controller/pim_scheduler.h"

namespace Ramulator {

class PIMScheduler : public IPIMScheduler, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IPIMScheduler, PIMScheduler, "PIMScheduler", "PIM Scheduler.")

  private:
    IPIMDRAM* m_dram;
    std::vector<std::vector<int>> m_state_info;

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
      m_state_info.resize(1, std::vector<int>(m_bank_num, 1));
    }

    ReqBuffer::iterator compare(ReqBuffer::iterator req1, ReqBuffer::iterator req2) override {
      bool ready1 = m_dram->check_ready(req1->command, req1->addr_vec);
      bool ready2 = m_dram->check_ready(req2->command, req2->addr_vec);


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

      // find first non-blocked request
      auto candidate = buffer.begin();
      for (auto next = std::next(buffer.begin(), 1); next != buffer.end(); next++) {
        if (m_state_info[0][m_dram->vec2bankid(next->addr_vec)] == 0) continue;
        candidate = compare(candidate, next);
      }
      return candidate;
    }

    virtual void tick() override {
      m_clk++;
    }

    void update_state_info(const std::vector<std::vector<int>> &_info) override{
      m_state_info = _info;
      // if (!std::all_of(m_state_info[0].begin(), m_state_info[0].end(), [](int i){return i == 1;})) printf("FLAG!\n");
      // if (m_channel_id == 0 && !m_state_info[0][0] == 1) printf("FLAG!\n");
    }
};

}       // namespace Ramulator
