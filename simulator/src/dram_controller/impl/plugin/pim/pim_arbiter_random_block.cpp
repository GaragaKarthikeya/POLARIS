#include <vector>
#include <unordered_map>
#include <limits>
#include <random>
#include <filesystem>
#include <fstream>
#include <set>

#include "dram_controller/pim_controller.h"
#include "dram_controller/pim_scheduler.h"
#include "dram_controller/pim_plugin.h"
#include "dram_controller/impl/plugin/pim/pim_task_manager.h"

namespace Ramulator {

class PIMArbiter_RandomBlock final: public IPIMControllerPlugin, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IPIMControllerPlugin, PIMArbiter_RandomBlock, "PIMArbiter_RandomBlock", "Arbiter for PIM scheduling.")
  friend class PIMDRAMController;
  private:
    Clk_t m_clk = 0;
    IPIMDRAM* m_dram = nullptr;
    IPIMScheduler* m_scheduler = nullptr;
    AddrVec_t m_org;
    int m_bank_num;
    int m_rank_num;
    Clk_t m_block_interval = 500;
    Clk_t m_block_cycle = 100;
    Clk_t m_block_bank_num = 1;

  public:
    void init() override {
      m_block_interval = param<Clk_t>("block_interval").desc("The interval of blocking").default_val(50);
      m_block_cycle = param<Clk_t>("block_cycle").desc("The cycle of blocking").default_val(100);
      m_block_bank_num = param<int>("block_bank_num").desc("The number of banks to block").default_val(1);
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

    };

    void update_tick(bool& request_found, ReqBuffer::iterator& req_it, ReqBuffer*& req_buffer) override {
      m_clk ++;
      if (m_ctrl->m_channel_id != 0) {
        return;
      }

      if (m_clk % m_block_interval == m_block_cycle) {
        // block random banks
        std::set<int> unblocked_set;
        for (int i = 0; i < m_dram->m_organization.count[m_dram->m_levels("channel")]; i++) {
          for (int j = 0; j < m_bank_num; j++) {
            int ra, bg, ba;
            std::tie(ra, bg, ba) = bank2vec(j);
            AddrVec_t bank_vec = {i, ra, bg, ba, 0, 0};
            if (m_dram->is_pim_mode(bank_vec)) {
              m_dram->set_pim_finish(bank_vec);
            }
          }
        }
        for (int i = 0; i < m_dram->m_organization.count[m_dram->m_levels("channel")]; i++) {
          for (int j = 0; j < m_bank_num; j++) {
            int ra, bg, ba;
            std::tie(ra, bg, ba) = bank2vec(j);
            AddrVec_t bank_vec = {i, ra, bg, ba, 0, 0};
            if (m_dram->is_pim_mode(bank_vec)) {
              int bid = i * m_bank_num + j;
              unblocked_set.insert(bid);
            }
          }
        }
      }

      if (m_clk % m_block_interval == 0) {
        //printf("[%d] blocking banks, request_found: %d, req_it: %p, req_buffer: %p\n", m_clk, request_found, req_it, req_buffer);
        // update bank status
        // choose random bank to block
        std::set<int> blocked_bank_set;
        int i  = 0;
        while(i < m_block_bank_num){
          int bank_idx = rand() % m_bank_num;
          int channel_idx = rand() % m_dram->m_organization.count[m_dram->m_levels("channel")];
          int bid = channel_idx * m_bank_num + bank_idx;
          if (blocked_bank_set.find(bid) == blocked_bank_set.end()) {
            i ++;
            blocked_bank_set.insert(bid);
            int ra, bg, ba;
            std::tie(ra, bg, ba) = bank2vec(bank_idx);
            AddrVec_t bank_vec = {channel_idx, ra, bg, ba, 0, 0};
            m_dram->set_pim_mode(bank_vec);
          }
        }
        std::stringstream ss;
        for (auto bid: blocked_bank_set) {
          ss << bid << " ";
        }
        printf("[%d] blocked bank: %s\n", m_clk, ss.str().c_str());
      }
    };

    void finalize() override {
  
    }

    bool update_send(const Request& req) override {
      return true;
    }

    std::tuple<int, int, int> bank2vec(int bank_idx) {
      int ra = bank_idx / (m_org[1] * m_org[2]);
      int bg = (bank_idx % (m_org[1] * m_org[2])) / m_org[2];
      int ba = bank_idx % m_org[2];
      return {ra, bg, ba};
    }

    int vec2bank(int ra, int bg, int ba) {
      return ra * (m_org[1] * m_org[2]) + bg * m_org[2] + ba;
    }

    bool busy() override {
      return false;
    }

};

}       // namespace Ramulator
