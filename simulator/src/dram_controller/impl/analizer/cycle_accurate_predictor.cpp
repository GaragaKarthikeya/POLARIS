#include <map>
#include <vector>
#include <unordered_map>
#include <limits>
#include <random>
#include <filesystem>
#include <fstream>

#include "dram_controller/pim_controller.h"
#include "dram_controller/queue_analizer.h"
#define DEBUG_BANK 0
#define DEBUG_PENDING_ROWS 0   // 1: print all pending rows whenever a CPU read opens or closes a row, as COSM's artifact does

namespace Ramulator {

class QueueAnalizer_CycleAccurate final: public IQueueAnalizer, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IQueueAnalizer, QueueAnalizer_CycleAccurate, "QueueAnalizer_CycleAccurate", "a accurate analizer for cpu req queue.")
  friend class PIMDRAMController;
  friend class PIMArbiter_CPUFirstO3Predict;
  private:
    std::map<std::pair<int, int>, int> pending_reqs_num;
    std::vector<std::pair<int, int>> pending_rows;
    std::vector<Clk_t> last_act_cycle;
    std::vector<Clk_t> last_pre_cycle;
    std::vector<int> last_open_row;
    int m_last_req_rank = -1;
    int m_rank_bank_num = 16;
    int m_bank_num = 0;
    int m_rank_num = 0;
    int m_channel_id = 0;
    AddrVec_t m_org;
    Clk_t m_last_io_cycle = -1;
    Clk_t m_pim_last_io_cycle = -1;
    Clk_t m_debug_clk = -1;

    int pred_th = 16;
    int bus_th = 2;
    int io_send_interval = 8 * 60; // to avoid high bdw cpu progress to block the pim io too long !

    // CPU writes that wait in the controller, per (bank, row). COSM's artifact counts only reads in the bus check; its paper
    // describes the check for all outstanding CPU requests.
    bool m_check_writes = false;
    std::map<std::pair<int, int>, int> m_writes;

  public:
    void set_knobs(int new_pred_th, int new_bus_th, Clk_t new_io_send_interval) override{
      forget_predictions();
      pred_th = new_pred_th;
      bus_th = new_bus_th;
      io_send_interval = new_io_send_interval;
    }

    void init() override{
      m_check_writes = param<bool>("check_writes").desc("The bus check also counts waiting CPU writes").default_val(false);
      pred_th = param<int>("pred_th").desc("Prediction threshold").default_val(16);
      bus_th = param<int>("bus_th").desc("Prediction threshold").default_val(2);
      io_send_interval = param<Clk_t>("io_send_interval").desc("Interval between IO send").default_val(8 * 60);
      m_debug_clk = param<Clk_t>("debug_clk").desc("Debug clock").default_val(-1);
    }

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override{
      m_dram = cast_parent<IPIMDRAMController>()->m_dram;
      m_channel_id = cast_parent<IPIMDRAMController>()->m_channel_id;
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

      last_act_cycle.resize(m_bank_num, -1);
      last_pre_cycle.resize(m_bank_num, -1);
      last_open_row.resize(m_bank_num, -1);
    }
  

    bool update_send(const Request& req) override{
      forget_predictions();
      if (m_check_writes && req.type_id == Request::Type::Write){
        m_writes[{m_dram->vec2bankid(req.addr_vec), req.addr_vec[m_dram->m_levels("row")]}]++;
      }
      if (req.type_id == Request::Type::Read){
        int bank = m_dram->vec2bankid(req.addr_vec);
        int row = req.addr_vec[m_dram->m_levels("row")];
        auto index_pair = std::make_pair(bank, row);
        if (pending_reqs_num.find(index_pair) == pending_reqs_num.end()){
          pending_reqs_num[index_pair] = 1;
          pending_rows.push_back(index_pair);
        }
        else{
          pending_reqs_num[std::make_pair(bank, row)] ++;
        }
      }
      return true;
    }
    bool update_issue(const Request& req, Clk_t m_clk) override { 
      forget_predictions();
      int bank = m_dram->vec2bankid(req.addr_vec);
      int row = req.addr_vec[m_dram->m_levels("row")];
      auto index_pair = std::make_pair(bank, row);
      if (m_check_writes && req.type_id == Request::Type::Write && req.command == req.final_command){
        auto w = m_writes.find(index_pair);
        if (w != m_writes.end() && --w->second <= 0) m_writes.erase(w);
      }
      if (req.command == m_dram->m_commands("ACT-1") || req.command == m_dram->m_commands("PIMACT")){
        last_act_cycle[bank] = m_clk;
        last_open_row[bank] = req.addr_vec[m_dram->m_levels("row")];
      }
      else if (req.command == m_dram->m_commands("PRE") || req.command == m_dram->m_commands("PIMPRE")){ 
        last_act_cycle[bank] = -1;
        last_pre_cycle[bank] = m_clk;
      }
      else if (is_pim_reg_io_req(req.type_id) && req.command == req.final_command){
        m_last_io_cycle = m_clk;
        m_pim_last_io_cycle = m_clk;
      }
      else if (req.type_id == Request::Type::Read && req.command == req.final_command){
        m_last_io_cycle = m_clk;
        m_last_req_rank = bank / m_rank_bank_num;
        if (pending_reqs_num.find(index_pair) == pending_reqs_num.end()){
          return false;
        }
        else{
          if (pending_reqs_num[index_pair] > 0){
            pending_reqs_num[index_pair] --;
            if (pending_reqs_num[index_pair] == 0){
              pending_reqs_num.erase(index_pair);
              auto it = std::find(pending_rows.begin(), pending_rows.end(), index_pair);
              pending_rows.erase(it);
            }
            return true;
          }
          else{
            return false;
          }
        }
      }
      return false;
    }
    bool can_send_pre(const Request& req) override {
      int bank_idx = m_dram->vec2bankid(req.addr_vec);
      return true;
      if (last_act_cycle[bank_idx] == -1) return true;
      else {
        for (auto p:pending_rows){
          int b = p.first, r = p.second;
          if (b == bank_idx) {
            if (r == last_open_row[bank_idx]) return false;
            else break;
          }
        }
      }
      return true;
    }
    // Speed: the scheduler asks for the same bank and command many times within a cycle. The answer changes only with the
    // clock or the queue, so it is kept until one of them does.
    std::vector<Clk_t> m_predicted;
    std::vector<char> m_is_predicted;
    Clk_t m_predicted_clk = -1;
    void forget_predictions() { std::fill(m_is_predicted.begin(), m_is_predicted.end(), 0); }
    Clk_t predict(const int bank_idx, const int command, Clk_t m_clk) override {
      const size_t n_commands = m_dram->m_commands.size();
      if (m_is_predicted.empty()){
        m_predicted.assign(m_bank_num * n_commands, 0);
        m_is_predicted.assign(m_bank_num * n_commands, 0);
      }
      if (m_clk != m_predicted_clk){
        forget_predictions();
        m_predicted_clk = m_clk;
      }
      const size_t i = bank_idx * n_commands + command;
      if (!m_is_predicted[i]){
        m_predicted[i] = predict_now(bank_idx, command, m_clk);
        m_is_predicted[i] = 1;
      }
      return m_predicted[i];
    }

    // Speed: timings and command numbers are looked up by name once
    struct Constants { bool ready = false; int nBL64, nCCD, nCS, nRCD, nRPpb, nRRD, ACT1, PIMPS, PIMPS_L, PRE, rank; } K;
    void read_constants() {
      auto& t = m_dram->m_timing_vals;
      auto& c = m_dram->m_commands;
      K = {true, t("nBL64"), t("nCCD"), t("nCS"), t("nRCD"), t("nRPpb"), t("nRRD"), c("ACT-1"), c("PIMPS"), c("PIMPS_L"), c("PRE"), m_dram->m_levels("rank")};
    }

    // Work space of predict_now, kept between calls
    std::vector<std::vector<int>> m_serial_of_rank;
    std::vector<Clk_t> m_ready_clks, m_rank_act;
    std::vector<char> m_checked;
    Clk_t predict_now(const int bank_idx, const int command, Clk_t m_clk) {
      if (!K.ready) read_constants();
      int n_prepare_latency = 0;
      if (command == K.PIMPS || command == K.PIMPS_L){
        n_prepare_latency = K.nRPpb + K.nRCD + K.nCCD;
      }
      else if (command == K.PRE){
        n_prepare_latency = K.nRPpb + K.nRCD;
      }
      else if (command == K.ACT1){
        n_prepare_latency = K.nRCD;
      }
      else return -1;

      // for (int i = 0; i < pending_rows.size(); i ++){
      //   if (pending_rows[i].first == bank_idx){
      //     return i * K.nBL64 - n_prepare_latency - pred_th;
      //   }
      // }


      int rank_idx = bank_idx / m_rank_bank_num;
        if (m_clk == m_debug_clk && m_channel_id == 0){
          printf("[predict] check bank %d rank %d, n_prepare=%d\n", bank_idx, rank_idx, n_prepare_latency);
        }
      
      auto& pending_reqs_serial_of_rank = m_serial_of_rank;
      pending_reqs_serial_of_rank.resize(m_rank_num);
      for (auto& serials : pending_reqs_serial_of_rank) serials.clear();
      auto& req_ready_clks = m_ready_clks;
      req_ready_clks.assign(pending_rows.size(), -1);
      int aim_serial = -1;
      auto& bank_checked = m_checked;
      bank_checked.assign(m_bank_num, 0);
      // get recent act cycle of each rank
      auto& rank_act_cycle = m_rank_act;
      rank_act_cycle.assign(m_rank_num, -1);
      for (int j = 0; j < m_rank_num; j++){
        for (int k = j * m_rank_bank_num; k < (j + 1) * m_rank_bank_num; k++){
          rank_act_cycle [j] = std::max(rank_act_cycle[j], last_act_cycle[k]);
        }
        if (rank_act_cycle[j] == -1) rank_act_cycle[j] = m_clk - K.nRRD;
      }
      for (int i = 0; i < pending_rows.size(); i++){
        if (aim_serial != -1 && aim_serial + 6 < i) break; // only consider 6 reqs after this request (64 cycles for reorder)
        if (bank_checked[pending_rows[i].first]) continue; // do not consider second req of each bank
        int rank_of_pending_row = pending_rows[i].first / m_rank_bank_num;
        // get ready clk of each requests
        if (last_act_cycle[pending_rows[i].first] == -1){ // precharged but not acted
          req_ready_clks[i] = std::max(K.nRPpb + last_pre_cycle[pending_rows[i].first], rank_act_cycle[rank_of_pending_row]) + K.nRCD;
          rank_act_cycle[rank_of_pending_row] += K.nRRD;
          if (m_clk == m_debug_clk && m_ctrl->m_channel_id == 0){
            printf("[predict] 1caucalate ready bank %d ready %d (%d %d)\n", pending_rows[i].first, req_ready_clks[i] - m_clk, last_pre_cycle[pending_rows[i].first], m_clk);
          }
        }
        else if (last_open_row[pending_rows[i].first] != pending_rows[i].second){ // not pred and not acted
          req_ready_clks[i] = std::max(K.nRPpb + m_clk, rank_act_cycle[rank_of_pending_row]) + K.nRCD;
          rank_act_cycle[rank_of_pending_row] += K.nRRD;
          if (m_clk == m_debug_clk && m_ctrl->m_channel_id == 0){
            printf("[predict] 2caucalate ready bank %d ready %d\n", pending_rows[i].first, req_ready_clks[i] - m_clk);
          }
        }
        else{
          req_ready_clks[i] = last_act_cycle[pending_rows[i].first] + K.nRCD;
          if (m_clk == m_debug_clk && m_ctrl->m_channel_id == 0){
            printf("[predict]3 cauculate ready bank %d ready %d (last open row %d, cur row %d)\n", pending_rows[i].first, last_act_cycle[pending_rows[i].first] + K.nRCD - m_clk, last_open_row[pending_rows[i].first], pending_rows[i].second);
          }
        }

        bank_checked[pending_rows[i].first] = true;
        pending_reqs_serial_of_rank[pending_rows[i].first / m_rank_bank_num].push_back(i);
        if (pending_rows[i].first == bank_idx) aim_serial = i;
      }

      int cur_rank = m_last_req_rank;
      if (cur_rank == -1){
        return -1;
      }
      int pause_time = m_last_io_cycle + K.nBL64 - m_clk;
          if (m_clk == m_debug_clk && m_ctrl->m_channel_id == 0){
            printf("[predict] start with rank %d init pause time %d\n", cur_rank, pause_time);
          }

      int last_ret = -1;
      while(true){
        bool force_switch = false;
        if (!pending_reqs_serial_of_rank[cur_rank].size()){
          force_switch = true;
        }
        // get first ready req of this bank
        int first_ready_req_idx = -1;
        int first_ready_req_serial = -1;
        Clk_t first_ready_req_clk = -1;
        if (! force_switch){
          for (int i = 0; i < pending_reqs_serial_of_rank[cur_rank].size(); i++){
            if (req_ready_clks[pending_reqs_serial_of_rank[cur_rank][i]] == -1) continue;
            if (first_ready_req_serial == -1 || req_ready_clks[pending_reqs_serial_of_rank[cur_rank][i]] < first_ready_req_clk){
              if (first_ready_req_clk != -1 && first_ready_req_clk <= m_clk + pause_time){
                break;
              }
              first_ready_req_idx = i;
              first_ready_req_serial = pending_reqs_serial_of_rank[cur_rank][i];
              first_ready_req_clk = req_ready_clks[pending_reqs_serial_of_rank[cur_rank][i]];
            }
          }
        }

        int req_serial = first_ready_req_serial;
        if (req_serial != -1 && pending_rows[req_serial].first == bank_idx){
          if (m_clk == m_debug_clk && m_ctrl->m_channel_id == 0){
            printf("[predict] try to return %d (pause time %d, n_prepare %d)\n", ! (pause_time - n_prepare_latency < 0), pause_time, n_prepare_latency);
          } 
          if (! (pause_time + K.nCS - n_prepare_latency < 0) || last_ret != -1)
            return pause_time - n_prepare_latency - pred_th;
          last_ret = 1;
        }
        
        if (!force_switch && req_ready_clks[req_serial] < m_clk + pause_time + K.nCS && pending_rows[req_serial].first != bank_idx){
          if (req_ready_clks[req_serial] > m_clk + pause_time ) pause_time = req_ready_clks[req_serial] - m_clk;
            pause_time += pending_reqs_num[pending_rows[req_serial]] * K.nBL64;
            if (m_clk == m_debug_clk && m_ctrl->m_channel_id == 0){
              printf("[predict] issue cmd of bank %d pause time %d (cmd ready at %d)\n", pending_rows[req_serial].first, pause_time, req_ready_clks[req_serial]);
            }
            int b = pending_rows[req_serial].first;
            pending_reqs_serial_of_rank[cur_rank].erase(pending_reqs_serial_of_rank[cur_rank].begin() + first_ready_req_idx);
        }
        else{// try to switch to other ranks, get the earlist ready rank
          int last_cur_rank = cur_rank;
          if (m_clk == m_debug_clk && m_ctrl->m_channel_id == 0 && !force_switch){
            printf("[predict] rank %d (bank %d) not ready %d > %d switching\n", cur_rank, pending_rows[req_serial].first, req_ready_clks[req_serial], m_clk + pause_time);
          }
          else if(m_clk == m_debug_clk && m_ctrl->m_channel_id == 0 && force_switch){
            printf("[predict] force switch because no remained reqs\n");
          }
          Clk_t candidate_rank_ready_clk = -1;
          int candidate_rank_serial = -1;
          int candidate_rank_idx = -1;
          bool candidate_rank_ready = false;
          for (int i = 0; i < m_rank_num; i++){
            if (force_switch && cur_rank == i) continue;
            if (!pending_reqs_serial_of_rank[i].size()) continue;
            Clk_t rank_ready_clk = -1;
            bool rank_ready = -1;
            int rank_req_idx = -1;
            for (int k = 0; k < pending_reqs_serial_of_rank[i].size(); k ++){
              Clk_t new_rank_ready_clk = req_ready_clks[pending_reqs_serial_of_rank[i][k]];
              if (new_rank_ready_clk < rank_ready_clk || rank_ready_clk == -1){
                rank_ready_clk = new_rank_ready_clk;
                rank_ready = rank_ready_clk <= m_clk + pause_time + K.nCS;
                rank_req_idx = k;
              }
            }

          if (m_clk == m_debug_clk && m_ctrl->m_channel_id == 0){
            printf("\t find rank %d ready at %d ready state %d serial %d\n", i, rank_ready_clk, rank_ready, pending_reqs_serial_of_rank[i][rank_req_idx]);
          }
            if (candidate_rank_ready_clk != -1){
              // if not ready at pause, and selected rank is still not ready, select the earlist one
              if (!rank_ready && !candidate_rank_ready){ 
                if(candidate_rank_ready_clk < rank_ready_clk) continue;
                else if (candidate_rank_ready_clk == rank_ready_clk){
                  if (candidate_rank_serial < pending_reqs_serial_of_rank[i][rank_req_idx]) continue;
                }
              }
              //else select the ready one
              else if (! rank_ready) continue;
              // else if all ready, select the earlist ones
              else if (candidate_rank_ready){
                if (m_clk == m_debug_clk && m_ctrl->m_channel_id == 0){
                  printf("\t both ready, select earlist one old %d  new %d\n", candidate_rank_serial, pending_reqs_serial_of_rank[i][rank_req_idx]);
                }
                if (candidate_rank_serial < pending_reqs_serial_of_rank[i][rank_req_idx]) continue;
              }
            }

            candidate_rank_ready_clk = rank_ready_clk;
            candidate_rank_serial = pending_reqs_serial_of_rank[i][rank_req_idx];
            candidate_rank_idx = i;
            candidate_rank_ready = rank_ready;

          if (m_clk == m_debug_clk && m_ctrl->m_channel_id == 0){
            printf("\t set at candidate! %d serial %d\n", candidate_rank_idx, candidate_rank_serial);
          }
          }
          cur_rank = candidate_rank_idx;
          pause_time = std::max(int(candidate_rank_ready_clk - m_clk), pause_time) + K.nCS * (last_cur_rank != cur_rank);
          if (m_clk == m_debug_clk && m_ctrl->m_channel_id == 0){
            printf("[predict] switch to rank %d, pause time %d ready clk %d\n", cur_rank, pause_time, candidate_rank_ready_clk);
          }
          if (cur_rank == -1) return pause_time - n_prepare_latency - pred_th;
        }
      }
      return pause_time - n_prepare_latency - pred_th;
    }
  
    // The bus check for CPU writes: the same conditions as for reads
    bool write_blocks(int rank_id, int cs_lat, Clk_t m_clk) {
      for (auto& [bank_row, n] : m_writes){
        const auto& [bank, row] = bank_row;
        const Clk_t act_cycle = last_act_cycle[bank];
        const int latency = cs_lat + (bank / m_rank_bank_num != rank_id) * K.nCS + K.nBL64 - bus_th;
        if (act_cycle != -1 && last_open_row[bank] == row){
          if (act_cycle + K.nRCD < m_clk + latency) return true;
        }
        else if ((act_cycle != -1 ? K.nRPpb + K.nRCD : K.nRCD) < latency) return true;
      }
      return false;
    }

    int predict_bus(const Request& req, Clk_t m_clk){
      if (!K.ready) read_constants();
    //   if (m_channel_id == 0){
    //   //if (m_clk == m_debug_clk && m_channel_id == 0){
    //     printf("[predict] bus return \n", bank_idx, rank_idx, n_prepare_latency);
    //   }
      if (m_clk - m_pim_last_io_cycle > io_send_interval){
        return 2;
      }
      int cs_lat = 0;
      int rank_id = req.addr_vec[K.rank];
      if (m_last_req_rank != rank_id) cs_lat += K.nCS;
      for (int i = 0; i < pending_rows.size(); i++){
        Clk_t bank_act_cycle = last_act_cycle[pending_rows[i].first];
        int bank_act_row = last_open_row[pending_rows[i].first];
        int ra_temp = pending_rows[i].first / m_rank_bank_num;
        int additional_latency = cs_lat + (ra_temp != rank_id) * K.nCS;
        if (bank_act_cycle != -1 && bank_act_row == pending_rows[i].second){
          //already acted
          if (bank_act_cycle + K.nRCD < m_clk + additional_latency + K.nBL64 - bus_th) return 0;
        }
        else if (bank_act_cycle != -1 && bank_act_row != pending_rows[i].second) {
          if (K.nRPpb + K.nRCD < additional_latency + K.nBL64 - bus_th) return 0;
        }
        else if (bank_act_cycle == -1){
          if (K.nRCD < additional_latency + K.nBL64 - bus_th) return 0;
        }
      }
      if (m_check_writes && write_blocks(rank_id, cs_lat, m_clk)) return 0;
      return 1;
    }
   

    void debug_print(int inp1, int inp2, int inp3){
      if (!DEBUG_PENDING_ROWS) return;
      int tobeissue = inp1;
      int n_prepare_latency = inp2;
      int m_clk = inp3;
      printf("predict to be sent at %d (order %d) (%d %d)\n", tobeissue + n_prepare_latency + m_clk,  (tobeissue + n_prepare_latency) / m_dram->m_timing_vals("nBL64"), tobeissue, n_prepare_latency);
      printf("(ba, ro, ra, reqn) ");
      for (int i = 0; i < pending_rows.size(); i++){
        printf("(%d %d %d %d) ", pending_rows[i].first, pending_rows[i].second, pending_rows[i].first / m_rank_bank_num, pending_reqs_num[pending_rows[i]]);
      }
      printf("\n");
    }

    inline bool is_reg_req(const int& req_id){
      return req_id == Request::Type::PIMWriteReg || req_id == Request::Type::PIMBroadcastReg || req_id == Request::Type::PIMStoreReg;
    }

    inline bool is_reg_only_req(const int& req_id){
      return req_id == Request::Type::PIMWriteReg || req_id == Request::Type::PIMBroadcastReg;
    }

    inline bool is_pim_mem_bus_req(const int& req_id){
      return req_id == Request::Type::PIMWriteReg || req_id == Request::Type::PIMBroadcastReg || req_id == Request::Type::PIMReadReg || req_id == Request::Type::PIMWrite || req_id == Request::Type::PIMRead;
    }
    inline bool is_pim_reg_ls_req(const int& req_id){
      return req_id == Request::Type::PIMLoadReg || req_id == Request::Type::PIMStoreReg;
    }
    inline bool is_pim_reg_io_req(const int& req_id){
      return req_id == Request::Type::PIMReadReg || req_id == Request::Type::PIMWriteReg || req_id == Request::Type::PIMBroadcastReg;
    }
    inline bool is_bankonly_req(const int& req_id){
      return req_id == Request::Type::PIMLoad || req_id == Request::Type::PIMStore || req_id == Request::Type::PIMStoreReg || req_id == Request::Type::PIMTask;
    }
    inline bool is_barrier_req(const int& req_id){
      return req_id == Request::Type::PIMBarrier;
    }
    inline bool is_normal_req(const int& req_id){
      return req_id == Request::Type::Read || req_id == Request::Type::Write;
    }
    inline bool is_pim_read_write_req(const int& req_id){
      return req_id == Request::Type::PIMRead || req_id == Request::Type::PIMWrite;
    }
    inline bool is_broadcast_req(const int& req_id){
      return req_id == Request::Type::PIMBroadcastReg;
    }
  };

}       // namespace Ramulator
