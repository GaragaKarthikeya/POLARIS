#include <vector>
#include <unordered_map>
#include <limits>
#include <random>
#include <filesystem>
#include <fstream>

#include "dram_controller/pim_controller.h"
#include "dram_controller/pim_scheduler.h"
#include "dram_controller/pim_plugin.h"

namespace Ramulator {

class PIMArbiter_SingleQueue final: public IPIMControllerPlugin, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IPIMControllerPlugin, PIMArbiter_SingleQueue, "PIMArbiter_SingleQueue", "Arbiter for PIM scheduling, in order.")
  friend class PIMDRAMController;
  private:
    Clk_t m_clk = 0;
    IPIMDRAM* m_dram = nullptr;
    IPIMScheduler* m_scheduler = nullptr;
    ReqBuffer m_pim_buffer;               // PIM request buffer
    AddrVec_t m_org;
    int m_bank_num;
    int m_rank_num;
    int m_rank_bank_num;
    std::vector<int> m_activate_req_count_in_queue;

    Clk_t m_debug_param = 0;


    int s_block_pause_count = 0;

  public:
    void init() override {
    };

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {
      m_scheduler = cast_parent<IPIMDRAMController>()->m_scheduler;
      m_dram = cast_parent<IPIMDRAMController>()->m_dram;
      m_ctrl = cast_parent<IPIMDRAMController>();
      int channel_id = cast_parent<IPIMDRAMController>()->m_channel_id;
      m_org.resize(0); 
      int n_ra = m_dram->m_organization.count[m_dram->m_levels("rank")];
      int n_bg = m_dram->m_organization.count[m_dram->m_levels("bankgroup")];
      int n_ba = m_dram->m_organization.count[m_dram->m_levels("bank")];
      int n_ro = m_dram->m_organization.count[m_dram->m_levels("row")];
      int n_co = m_dram->m_organization.count[m_dram->m_levels("column")];
      m_bank_num = n_ra * n_bg * n_ba;
      m_org.push_back(n_ra);
      m_org.push_back(n_bg);
      m_org.push_back(n_ba);
      m_org.push_back(n_ro);
      m_org.push_back(n_co);
      m_bank_num = m_org[0] * m_org[1] * m_org[2];
      m_rank_num = m_org[0];
      m_rank_bank_num = m_org[1] * m_org[2];


      m_activate_req_count_in_queue.resize(m_bank_num, 0);

      m_pim_buffer.max_size = 512*3 + 32;
    };

    void update_tick(bool& request_found, ReqBuffer::iterator& req_it, ReqBuffer*& req_buffer) override {
      m_clk ++;
      // update bank status

      // if (request_found && req_it->command == m_dram->m_commands("ACT-2") || req_it->command == req_it->final_command)
      // return;
      if (m_clk == 20000 && m_ctrl->m_channel_id == 0){
        printf("test\n");
      }


      int all_bank_checked = 0;
      std::vector<bool> bank_checked(m_bank_num, false);
      for (auto req_it_tmp = m_pim_buffer.begin(); req_it_tmp != m_pim_buffer.end(); req_it_tmp = std::next(req_it_tmp, 1)){
        int bank_id = m_dram->vec2bankid(req_it_tmp->addr_vec);
        if (bank_checked[bank_id]) continue;
        all_bank_checked ++;
        bank_checked[bank_id] = true;
        if (all_bank_checked >= m_bank_num) break;
        if (m_activate_req_count_in_queue[bank_id] > 0) continue;
        req_it_tmp->command = m_dram->get_preq_command(req_it_tmp->final_command, req_it_tmp->addr_vec);
        if (m_dram->check_ready(req_it_tmp->command, req_it_tmp->addr_vec)) {
          if (! request_found || req_it_tmp->arrive < req_it->arrive){
            req_it = req_it_tmp;
            request_found = true;
            req_buffer = &m_pim_buffer;
          }
        }
      }


      if (request_found){
        int bank_idx = m_dram->vec2bankid(req_it->addr_vec);
        if (req_it->type_id == Request::Type::Read || req_it->type_id == Request::Type::Write){
          if (req_it->command == m_dram->m_commands("ACT-1")){ 
            m_activate_req_count_in_queue[bank_idx] ++;
            if (bank_idx == 5 && m_ctrl->m_channel_id == 0) printf("\t act ++ %d \n", m_activate_req_count_in_queue[bank_idx]);
          }
          if (req_it->command == req_it->final_command) {
            if (m_activate_req_count_in_queue[bank_idx] > 0){
              m_activate_req_count_in_queue[bank_idx] --;
            if (bank_idx == 5 && m_ctrl->m_channel_id == 0) printf("\t act -- %d \n", m_activate_req_count_in_queue[bank_idx]);
            }
          }
        }
      }
      
    }

    void finalize() override {
  
    }

    bool update_send(const Request& req) override {
      if (req.type_id <= Request::Type::CPURequest) return true;
      else if(is_barrier_req(req.type_id) || (req.type_id < Request::Type::RequestTypeLen && req.addr_vec[m_dram->m_levels("channel")] == m_ctrl->m_channel_id)){
        bool res = m_pim_buffer.enqueue(req);
        return res;
      }
      return false;
    }


    bool busy() override {
      return m_pim_buffer.size() > 0;
    }

    inline bool is_barrier_req(const int& req_id){
      return req_id == Request::Type::PIMBarrier;
    }
  };

}       // namespace Ramulator
