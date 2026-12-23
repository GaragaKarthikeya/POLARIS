#include "dram/pim_dram.h"
#include "dram/lambdas.h"
#include <sstream>
#include <filesystem>

#include "DRAMUtils/memspec/MemSpec.h"
#include <DRAMPower/memspec/MemSpecLPDDR5.h>
#include <DRAMPower/standards/lpddr5/LPDDR5.h>

// optional for simulation with toggling rates
#include <DRAMUtils/config/toggling_rate.h> 

#define DEBUG_IDLE_CYCLES 0   // 1: print the idle cycles of the banks, as COSM's artifact does

namespace Ramulator {

class LPDDR5_PIM : public IPIMDRAM, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IPIMDRAM, LPDDR5_PIM, "LPDDR5_PIM", "LPDDR5_PIM Device Model")

  public:
    enum class PIMType {
      None,
      PROGRAMMABLE,
      COMMAND_CONTROL,
    };
    PIMType m_pim_type = PIMType::None;
    inline static const std::map<std::string, Organization> org_presets = {
      //   name           density   DQ   Ch Ra Bg Ba   Ro     Co
      {"LPDDR5_2Gb_x16",  {2<<10,   16, {1, 1, 4, 4, 1<<13, 1<<10}}},
      {"LPDDR5_4Gb_x16",  {4<<10,   16, {1, 1, 4, 4, 1<<14, 1<<10}}},
      {"LPDDR5_8Gb_x16",  {8<<10,   16, {1, 1, 4, 4, 1<<15, 1<<10}}},
      {"LPDDR5_16Gb_x16", {16<<10,  16, {1, 1, 4, 4, 1<<16, 1<<10}}},
      {"LPDDR5_32Gb_x16", {32<<10,  16, {1, 1, 4, 4, 1<<17, 1<<10}}},
      {"LPDDR6_24Gb_x16", {24<<10,  24, {1, 1, 4, 4, 1<<16, 1<<10}}},
    };

    inline static const std::map<std::string, std::vector<int>> timing_presets = {
      //   name         rate   nBL64  nCL  nRCD  nRPab  nRPpb   nRAS  nRC   nWR  nRTP nCWL nCCD nRRD nWTRS nWTRL nFAW  nPPD  nRFCab nRFCpb nREFI nPBR2PBR nPBR2ACT nCS,  tCK_ps, nPPR, nPL, nPTL, nPWWL, nPTPL
      //{"LPDDR5_6400",  {6400,  4,   20,   15,    17,   15,     34,   30,   28,   4,  11,   4,   4,   5,    10,   16,  2,   -1,      -1,   -1,   -1,        -1,    2,   1250}},
      {"LPDDR5_6400",  {6400,  16,    20,   15,    17,   15,    34,   30,   28,   4,  11,   4,   4,   5,   10,   16,  2,   -1,      -1,   -1,   -1,        -1,    2,   1250,   128,   1,   16,  16}},
      {"LPDDR6_12800",  {12800, 12,    20,   15,    17,   15,    34,   30,   28,   4,  11,   4,   4,   5,   10,   16,  2,   -1,      -1,   -1,   -1,        -1,    2,   1250,   128,   1,   16,  16}},
      //{"LPDDR5_6400",  {6400,  16,    20,   15,    17,   15,    34,   30,   28,   16,  11,   16,   16,   5,   10,   16,  2,   -1,      -1,   -1,   -1,        -1,    2,   1250,   15, 1}},
    };
    // nPPR: cycle of pim process row
    // nPTL: pim task latency
    // nPWWL: pim write/write latency
    // nPTPL: pim task to pause latency


  /************************************************
   *                Organization
   ***********************************************/   
    const int m_internal_prefetch_size = 16;

    inline static constexpr ImplDef m_levels = {
      "channel", "rank", "bankgroup", "bank", "row", "column",    
    };


  /************************************************
   *             Requests & Commands
   ***********************************************/
    inline static constexpr ImplDef m_commands = {
      "ACT-1",  "ACT-2",
      "PRE",    "PREA",
      "CASRD",  "CASWR",   // WCK2CK Sync
      "RD64",   "WR64",   "RD64A",   "WR64A",
      "REFab",  "REFpb",
      "RFMab",  "RFMpb",
      // pim cmd (common)
      "PIMLD", "PIMST", "PIMWR", "PIMRD",
      "PIMBR_REG", "PIMWR_REG", "PIMST_REG",
      "PIMRD_REG", "PIMLD_REG",
      // pim cmd (programmable)
      "PIMLC", "PIMPS", "PIMPS_L", "PIMPL",
      // pim cmd (command control)
      "PIMACT", "PIMPRE"
    };

    inline static const ImplLUT m_command_scopes = LUT (
      m_commands, m_levels, {
        {"ACT-1", "row"},    {"ACT-2",  "row"},
        {"PRE",   "bank"},   {"PREA",   "rank"},
        {"CASRD", "rank"},   {"CASWR",  "rank"},
        {"RD64",  "column"}, {"WR64",   "column"}, 
        {"RD64A", "column"}, {"WR64A", "column"},
        {"REFab", "rank"},   {"REFpb",  "rank"},
        {"RFMab", "rank"},   {"RFMpb",  "rank"},
        {"PIMLD", "bank"}, {"PIMST",  "bank"}, 
        {"PIMWR", "column"}, {"PIMRD", "column"}, 
        {"PIMBR_REG", "rank"}, {"PIMWR_REG", "bank"}, {"PIMST_REG", "bank"},
        {"PIMRD_REG", "bank"}, {"PIMLD_REG", "bank"},
        {"PIMLC", "bank"}, {"PIMPS", "bank"}, 
        {"PIMPS_L", "bank"}, {"PIMPL", "rank"},
        {"PIMACT", "bank"}, {"PIMPRE", "bank"}
      }
    );

    inline static const ImplLUT m_command_meta = LUT<DRAMCommandMeta> (
      m_commands, {
                // open?   close?   access?  refresh?  sb?  pim comp?  pim pause?
        {"ACT-1",  {true,   false,   false,   false}}, // 0
        {"ACT-2",  {false,  false,   false,   false}},
        {"PRE",    {false,  true,    false,   false}},
        {"PREA",   {false,  true,    false,   false}},
        {"CASRD",  {false,  false,   false,   false}},
        {"CASWR",  {false,  false,   false,   false}},
        {"RD64",   {false,  false,   true,    false}}, // 6
        {"WR64",   {false,  false,   true,    false}},
        {"RD64A",  {false,  true,    true,    false}},
        {"WR64A",  {false,  true,    true,    false}},
        {"REFab",  {false,  false,   false,   true }}, // 10
        {"REFpb",  {false,  false,   false,   true }},
        {"RFMab",  {false,  false,   false,   true }}, // 12
        {"RFMpb",  {false,  false,   false,   true }},
        {"PIMLD",  {false,  false,   true,    false,  false,  true, false}}, // 14
        {"PIMST",  {false,  false,   true,    false,  false,  true, false}}, 
        {"PIMWR",  {false,  false,   true,    false}}, // 16
        {"PIMRD",  {false,  false,   true,    false}}, 
        {"PIMBR_REG", {false,  false,false,   false}}, // 18
        {"PIMWR_REG", {false,  false,false,   false}},
        {"PIMST_REG", {false,  false,true,    false,  false,  true,   false}}, //20
        {"PIMRD_REG", {false,  false,true,    false}},
        {"PIMLD_REG", {false,  false,true,    false,  false,  true,   false}}, //22
        {"PIMLC",  {false,  false,   true,    false, }}, 
        {"PIMPS",  {false,  false,   true,    false,  false,  false,  true}}, // 24
        {"PIMPS_L",{false,  false,   true,    false,  false,  false,  true}}, 
        {"PIMPL",  {false,  false,   false,   false}}, // 26
        {"PIMACT", {true,   false,   false,   false}},
        {"PIMPRE", {false,  true,    false,   false}}, // 28
      }
    );

    inline static constexpr ImplDef m_requests = {
      "read16", "write16",
      "all-bank-refresh", "per-bank-refresh",
      "pim-load", "pim-store", "pim-write", "pim-read", "pim-write-reg", "pim-broadcast-reg", "pim-store-reg", "pim-read-reg", "pim-load-reg", "pim-launch", "pim-pause", "pim-pause-long", "pim-polling", "close-row"
    };

    inline static const ImplLUT m_request_translations = LUT (
      m_requests, m_commands, {
        {"read16", "RD64"}, {"write16", "WR64"}, 
        {"all-bank-refresh", "REFab"}, {"per-bank-refresh", "REFpb"},
        {"pim-load", "PIMLD"}, {"pim-store", "PIMST"}, 
        {"pim-write", "PIMWR"}, {"pim-read", "PIMRD"}, 
        {"pim-write-reg", "PIMWR_REG"}, {"pim-broadcast-reg", "PIMBR_REG"}, {"pim-store-reg", "PIMST_REG"},
        {"pim-read-reg", "PIMRD_REG"}, {"pim-load-reg", "PIMLD_REG"},
        {"pim-launch", "PIMLC"}, {"pim-pause", "PIMPS"}, 
        {"pim-pause-long", "PIMPS_L"}, {"pim-polling", "PIMPL"},
        {"close-row", "PRE"}
      }
    );

   
  /************************************************
   *                   Timing
   ***********************************************/
    inline static constexpr ImplDef m_timings = {
      "rate", 
      "nBL64", "nCL", "nRCD", "nRPab", "nRPpb", "nRAS", "nRC", "nWR", "nRTP", "nCWL",
      "nCCD",
      "nRRD",
      "nWTRS", "nWTRL",
      "nFAW",
      "nPPD",
      "nRFCab", "nRFCpb","nREFI",
      "nPBR2PBR", "nPBR2ACT",
      "nCS",
      "tCK_ps",
      "nPPR", "nPL", "nPTL", "nPWWL", "nPTPL"
    };


  /************************************************
   *                 Node States
   ***********************************************/
    inline static constexpr ImplDef m_states = {
    //    ACT-1       ACT-2
       "Pre-Opened", "Opened", "Closed", "PowerUp", "N/A", "Refreshing", "PIM"
    };

    inline static const ImplLUT m_init_states = LUT (
      m_levels, m_states, {
        {"channel",   "N/A"}, 
        {"rank",      "PowerUp"},
        {"bankgroup", "N/A"},
        {"bank",      "Closed"},
        {"row",       "Closed"},
        {"column",    "N/A"},
      }
    );

  public:
    struct Node : public DRAMNodeBase<LPDDR5_PIM> {
      Clk_t m_final_synced_cycle = -1; // Extra CAS Sync command needed for RD/WR after this cycle
      Clk_t m_pauseable_task_begin_at = -1;
      Clk_t m_pauseable_task_end_at = -1;
      int m_pauseable_task_finished_cycle = 0;
      int m_pauseable_task_id = -1;
      int m_pauseable_task_row = -1;
      Clk_t m_idle_cycle = 0; // idle cycle of this bank
      Clk_t m_idle_cycle_usable = 0; // usable idle cycle of this bank
      Clk_t m_idle_cycle_usable_counter = 0; // usable idle cycle of this bank
      Clk_t m_data_tx_cycle = 0;
      Clk_t m_ref_calib = 0;
      double m_average_idle_cycle = 0; // average idle cycle of this bank
      double m_average_idle_cycle_usable = 0;
      double m_average_data_tx_cycle = 0;
      BANKMODE m_bank_mode = BANKMODE::DRAM_MODE;
      int m_last_cmd = -1;
      Clk_t m_last_clear_states = -1;
      Clk_t m_last_cmd_clk = -1;
      Clk_t m_last_tx_end_cycle = -1;
      std::vector<Clk_t> m_cmd_ready_clk_bank;
      std::vector<int> m_ready_by;   // who set the earliest issue time of each command (m_track_blocker)
      std::vector<std::deque<Clk_t>> m_cmd_history_bank;   // Issue-history of each command at this level

      Node(LPDDR5_PIM* dram, Node* parent, int level, int id) : DRAMNodeBase<LPDDR5_PIM>(dram, parent, level, id) {
        if (m_level == m_spec->m_levels["bank"]){
          m_cmd_ready_clk_bank.resize(m_commands.size(), -1);
          m_cmd_history_bank.resize(m_commands.size());
          for (int cmd = 0; cmd < m_commands.size(); cmd++) {
            int window = 0;
            for (const auto& t : m_spec->m_timing_cons[level][cmd]) {
              window = std::max(window, t.window);
            }
            if (window != 0) {
              m_cmd_history_bank[cmd].resize(window, -1);
            } else {
              m_cmd_history_bank[cmd].clear();
            }
          }
        }
      };

      void get_average_idle_cycle() {
          if (m_level == m_spec->m_levels["bank"]) {
            m_average_idle_cycle = m_idle_cycle;
            m_average_idle_cycle_usable = m_idle_cycle_usable;
            m_average_data_tx_cycle = m_data_tx_cycle;
            return;
          }
          if (m_child_nodes.size() == 0) {
            m_average_idle_cycle = 0;
            m_average_idle_cycle_usable = 0;
            m_average_data_tx_cycle = 0;
            return;
          }
          Clk_t total_idle_cycle = 0;
          Clk_t total_idle_cycle_usable = 0;
          Clk_t total_data_tx_cycle = 0;
          for (auto child : m_child_nodes) {
            child->get_average_idle_cycle();
            total_idle_cycle += child->m_average_idle_cycle;
            total_idle_cycle_usable += child->m_average_idle_cycle_usable;
            total_data_tx_cycle += child->m_average_data_tx_cycle;
          }
          m_average_idle_cycle =  total_idle_cycle / m_child_nodes.size();
          m_average_idle_cycle_usable = total_idle_cycle_usable / m_child_nodes.size();
          m_average_data_tx_cycle = total_data_tx_cycle / m_child_nodes.size();
      }

      void update_timing(int command, const AddrVec_t& addr_vec, Clk_t clk) {
        if (m_level == m_spec->m_levels["bank"] && command == m_commands["REFab"]){
          m_ref_calib = m_spec->m_timing_vals("nRFCab");
        }
        //get idle cycle, only count the bank level
        if (m_level == m_spec->m_levels["bank"] && addr_vec[m_level] == m_node_id && m_spec->m_command_scopes[command] >= m_spec->m_levels["bank"]){
          if (clk > m_cmd_ready_clk[command] && clk > m_pauseable_task_end_at && m_cmd_ready_clk[command] != -1){
            if (command != m_commands["PIMPS"] && m_last_cmd != m_commands["PIMLC"] && m_bank_mode == BANKMODE::DRAM_MODE){
              Clk_t new_idle_cycle = std::min(clk - m_cmd_ready_clk_bank[command], clk - m_pauseable_task_end_at);
              new_idle_cycle = std::min(new_idle_cycle, clk - m_last_clear_states);
              new_idle_cycle = std::min(new_idle_cycle, clk - m_last_cmd_clk);
              new_idle_cycle = std::min(new_idle_cycle, clk - m_last_tx_end_cycle);
              m_idle_cycle += new_idle_cycle - m_ref_calib;

              if (new_idle_cycle - m_ref_calib > (m_spec->m_timing_vals("nRPpb") + m_spec->m_timing_vals("nRCD")) * 2 + m_spec->m_timing_vals("nPTPL")){
                m_idle_cycle_usable_counter += new_idle_cycle - m_ref_calib;
              }
              if (command >= m_commands["PIMLD"]) {// only count usable cycle when there is still PIM command!
                m_idle_cycle_usable = m_idle_cycle_usable_counter;
              }

              int bank_id = m_spec->vec2bankid(addr_vec);
              if (DEBUG_IDLE_CYCLES && bank_id == 0 && addr_vec[0] == 0){
              // if (addr_vec[0] == 0 && addr_vec[1] == 0 && addr_vec[2] == 0 && addr_vec[3] == 0){
                printf("[%d] add idle cycle %d(-%d), current %d (min from %d %d %d %d %d) usable %d counted %d\n", clk, new_idle_cycle, m_ref_calib, m_idle_cycle, clk - m_cmd_ready_clk_bank[command],  clk - m_pauseable_task_end_at, clk - m_last_clear_states, clk - m_last_cmd_clk, clk - m_last_tx_end_cycle, m_idle_cycle_usable_counter, m_idle_cycle_usable);
              } 
              m_ref_calib = 0;
            }
          }
        }
        // get data tx cycle
        if (m_level == m_spec->m_levels["bank"] && addr_vec[m_level] == m_node_id){ 
          // count the data tx cycle
          if (command == m_commands["RD64"] || command == m_commands["WR64"] || command == m_commands["RD64A"] || command == m_commands["WR64A"] || command == m_commands["PIMRD"] || command == m_commands["PIMWR"]) {
            m_data_tx_cycle += m_spec->m_timing_vals("nBL64");
            m_last_tx_end_cycle = clk + m_spec->m_timing_vals("nBL64");
          }
          else if (command == m_commands["PIMLD"] || command == m_commands["PIMST"] || command == m_commands["PIMST_REG"] || command == m_commands["PIMLD_REG"]) {
            if (m_pauseable_task_id == -1 || m_pauseable_task_end_at != -1){
              m_data_tx_cycle += m_spec->m_timing_vals("nPTL");
            }
          }
          else if(command == m_commands["PIMPS_L"] && m_last_cmd == m_commands["PIMLC"]){
            int task_cycles = clk - m_last_cmd_clk;
            int row_open_cycle =  m_spec->m_timing_vals("nRPpb") + m_spec->m_timing_vals("nRCD");
            int compute_row_cycle = m_spec->m_organization.count[m_spec->m_levels("column")] * 8 / m_spec->m_pim_bitwidth;
            int row_num = task_cycles / (row_open_cycle + compute_row_cycle);
            int tail_cycle = std::max(task_cycles % (row_open_cycle + compute_row_cycle) - row_open_cycle, 0);
            int added_cycle = row_num * compute_row_cycle + tail_cycle;
            m_data_tx_cycle += added_cycle;
            // if (addr_vec[0] == 0 && addr_vec[1] == 0 && addr_vec[2] == 0 && addr_vec[3] == 0){
            //     printf("\t[%d] add tx cycle %d, current %d\n", clk, added_cycle, m_data_tx_cycle);
            //   } 
          }
        }

        if (m_spec->m_command_scopes[command] == m_level && addr_vec[m_level] == m_node_id && !m_spec->m_command_meta[command].is_pim_pause && !m_spec->m_command_meta[command].is_pim_compute){// check if the task is done and reset the command as -1
          if (m_pauseable_task_end_at != -1 && clk >= m_pauseable_task_end_at){
            m_pauseable_task_id = -1;
            m_pauseable_task_row = -1;
            m_pauseable_task_end_at = -1;
            m_pauseable_task_begin_at = -1;
            m_pauseable_task_finished_cycle = 0;
            m_state = m_states["Opened"];
          }
          else if (m_pauseable_task_end_at != -1){
            throw("PIM task is not finished when sending normal cpu command!");
          }
        }
        
        // update bank_cmd_ready_clk
        if (m_level == m_spec->m_levels["bank"] && addr_vec[m_level] == m_node_id){
            if (m_cmd_history_bank[command].size()) {
            m_cmd_history_bank[command].pop_back();
            m_cmd_history_bank[command].push_front(clk); 
          }
          for (const auto& t : m_spec->m_timing_cons[m_level][command]) {
            if (t.sibling) continue; 
            if (m_spec->m_command_scopes[t.cmd] < m_level) continue;
            // Get the oldest history
            Clk_t past = m_cmd_history_bank[command][t.window-1];
            if (past < 0)  continue;


            // update earliest schedulable time of every command
            Clk_t last_value = m_cmd_ready_clk_bank[t.cmd];
            Clk_t future = past + t.val;
            m_cmd_ready_clk_bank[t.cmd] = std::max(m_cmd_ready_clk_bank[t.cmd], future);
            // if (addr_vec[0] == 0 && addr_vec[1] == 0 && addr_vec[2] == 0 && addr_vec[3] == 0 && t.cmd == 0){
            //   printf("\t\t\t\t [%d] bank 0 channel 0 cmd act-1 update to %d (%d %d %d %d)\n", clk, m_cmd_ready_clk_bank[t.cmd], last_value, future, t.val, past);
            // }
          }
        }
        if (!m_spec->m_track_blocker) DRAMNodeBase<LPDDR5_PIM>::update_timing(command, addr_vec, clk);
        else {   // whoever moves a command's earliest issue time is the one who holds it back
          if (m_ready_by.empty()) m_ready_by.assign(m_cmd_ready_clk.size(), BY_OTHERS);
          const std::vector<Clk_t> before = m_cmd_ready_clk;
          DRAMNodeBase<LPDDR5_PIM>::update_timing(command, addr_vec, clk);
          for (size_t i = 0; i < before.size(); i++)
            if (m_cmd_ready_clk[i] > before[i]) m_ready_by[i] = m_spec->m_issuer;
        }
        
        if (m_spec->m_command_scopes[command] >= m_level && m_node_id == addr_vec[m_level]){
          m_last_cmd = command;
          m_last_cmd_clk = clk;
        }
      }
      void update_states(int command, const AddrVec_t& addr_vec, Clk_t clk){
        DRAMNodeBase<LPDDR5_PIM>::update_states(command, addr_vec, clk);
        return;
      }
      bool check_ready(int command, const AddrVec_t& addr_vec, Clk_t clk){
        if (!m_spec->m_command_meta[command].is_pim_pause && (m_pauseable_task_end_at > clk || m_bank_mode == BANKMODE::PIM_MODE)){
          return false;
        }
        return DRAMNodeBase<LPDDR5_PIM>::check_ready(command, addr_vec, clk);
      }

      // Same walk as check_ready, but returns who holds the command back
      int blocked_by(int command, const AddrVec_t& addr_vec, Clk_t clk){
        if (!m_spec->m_command_meta[command].is_pim_pause && (m_pauseable_task_end_at > clk || m_bank_mode == BANKMODE::PIM_MODE)){
          return BY_PIM;
        }
        if (m_cmd_ready_clk[command] != -1 && clk < m_cmd_ready_clk[command]){
          return m_ready_by.empty() ? BY_OTHERS : m_ready_by[command];
        }
        if (m_level == m_spec->m_command_scopes[command] || m_child_nodes.empty()) return NOBODY;
        int child_id = addr_vec[m_level + 1];
        if (child_id != -1) return m_child_nodes[child_id]->blocked_by(command, addr_vec, clk);
        for (auto child : m_child_nodes){
          if (int who = child->blocked_by(command, addr_vec, clk)) return who;
        }
        return NOBODY;
      }

      void finalize(Clk_t clk){
        if (m_level == m_spec->m_levels["bank"]) {
          Clk_t new_idle_cycle = std::min(clk - m_pauseable_task_end_at, clk - m_last_clear_states);
          new_idle_cycle = std::min(clk - m_last_cmd_clk, new_idle_cycle);
          m_idle_cycle += new_idle_cycle;
          AddrVec_t av = {m_parent_node->m_parent_node->m_parent_node->m_node_id, m_parent_node->m_parent_node->m_node_id, m_parent_node->m_node_id, m_node_id};
          int bank_id = m_spec->vec2bankid(av);
          //if (m_parent_node->m_parent_node->m_parent_node->m_node_id == 0 && m_parent_node->m_parent_node->m_node_id == 0 && m_parent_node->m_node_id == 0 && m_node_id == 0){
            if (DEBUG_IDLE_CYCLES) printf("\t[%d] [%d] add idle cycle %d, current %d (min from %d %d %d) tx cycle %d\n", clk, bank_id, new_idle_cycle, m_idle_cycle, clk - m_pauseable_task_end_at, clk - m_last_clear_states, clk - m_last_cmd_clk, m_data_tx_cycle);
          //} 
          //printf("[FINALIZE LPDDR5] [%d %d %d %d] idle cycle %d tx cycle %d\n", m_parent_node->m_parent_node->m_parent_node->m_node_id, m_parent_node->m_parent_node->m_node_id, m_parent_node->m_node_id, m_node_id, m_idle_cycle, m_data_tx_cycle);
        }
        for (auto &child : m_child_nodes) child->finalize(clk);

      }

      bool busy(Clk_t clk){
        if (m_level == m_spec->m_levels["bank"]){
          if (clk <= m_pauseable_task_end_at) return true;
          else return false;
        }
        for (auto &child : m_child_nodes) {
          if (child->busy(clk)) return true;
        }
        return false;
      }
      bool is_pim_mode(const AddrVec_t& addr_vec){
        if (m_level == m_spec->m_levels["bank"] && addr_vec[m_level] == m_node_id){
          return m_bank_mode == BANKMODE::PIM_MODE;
        }
        return m_child_nodes[addr_vec[m_level + 1]]->is_pim_mode(addr_vec);
      }
      void set_pim_finish(const AddrVec_t& addr_vec, Clk_t clk){
        if (m_level == m_spec->m_levels["bank"] && addr_vec[m_level] == m_node_id){
          m_bank_mode = BANKMODE::DRAM_MODE;
          if(m_last_cmd == m_commands["PIMLC"]){
            int task_cycles = clk - m_last_cmd_clk;
            int row_open_cycle =  m_spec->m_timing_vals("nRPpb") + m_spec->m_timing_vals("nRCD");
            int compute_row_cycle = m_spec->m_organization.count[m_spec->m_levels("column")] * 8 / m_spec->m_pim_bitwidth;
            int row_num = task_cycles / (row_open_cycle + compute_row_cycle);
            int tail_cycle = std::max(task_cycles % (row_open_cycle + compute_row_cycle) - row_open_cycle, 0);
            int added_cycle = row_num * compute_row_cycle + tail_cycle;
            m_data_tx_cycle += added_cycle;
          }
          return;
        }
        m_child_nodes[addr_vec[m_level + 1]]->set_pim_finish(addr_vec, clk);
      }
      void set_pim_mode(const AddrVec_t& addr_vec){ 
        if (m_level == m_spec->m_levels["bank"] && addr_vec[m_level] == m_node_id){
          m_bank_mode = BANKMODE::PIM_MODE;
          return;
        }
        m_child_nodes[addr_vec[m_level + 1]]->set_pim_mode(addr_vec);
      }

      bool have_paused_req(const AddrVec_t& addr_vec, Clk_t clk){
        if (m_level == m_spec->m_levels["bank"]){
          return (m_pauseable_task_id != -1) && (m_pauseable_task_begin_at == -1);
        } 
        return m_child_nodes[addr_vec[m_level + 1]]->have_paused_req(addr_vec, clk);
      }
      int get_paused_req_id(const AddrVec_t& addr_vec, Clk_t clk){
        if (m_level == m_spec->m_levels["bank"]){
          return m_pauseable_task_id;
        } 
        return m_child_nodes[addr_vec[m_level + 1]]->get_paused_req_id(addr_vec, clk);
      }
      int get_paused_req_row(const AddrVec_t& addr_vec, Clk_t clk){
        if (m_level == m_spec->m_levels["bank"]){
          return m_pauseable_task_row;
        } 
        return m_child_nodes[addr_vec[m_level + 1]]->get_paused_req_row(addr_vec, clk);
      }
      
      void clear_stats(){
        m_idle_cycle = 0;
        m_idle_cycle_usable = 0;
        m_idle_cycle_usable_counter = 0;
        m_data_tx_cycle = 0;
        m_last_clear_states = m_spec->m_clk;
        for (auto node : m_child_nodes){
          node->clear_stats();
        }
      }
    };
    std::vector<Node*> m_channels;
    
    FuncMatrix<ActionFunc_t<Node>>  m_actions;
    FuncMatrix<PreqFunc_t<Node>>    m_preqs;
    FuncMatrix<RowhitFunc_t<Node>>  m_rowhits;
    FuncMatrix<RowopenFunc_t<Node>> m_rowopens;
    FuncMatrix<PowerFunc_t<Node>>   m_powers;

    std::vector<double> s_average_idle_cycle;
    std::vector<double> s_average_idle_cycle_usable;
    std::vector<double> s_average_data_tx_cycle;

    std::vector<DRAMPower::LPDDR5*> m_drampower_model;
    std::optional<DRAMUtils::MemSpec::MemSpecVariant> m_dramutil_memspec;
    // std::vector<std::vector<DRAMPower::Command>> m_drampower_pattern;


    double s_total_core_energy = 0; // Total background energy consumed by the device
    double s_total_intf_energy = 0;        // Total command energy consumed by the device


  public:
    void tick() override {
      m_clk++;
    };

    void init() override {
      RAMULATOR_DECLARE_SPECS();
      set_organization();
      set_timing_vals();

      set_actions();
      set_preqs();
      set_rowhits();
      set_rowopens();
      set_powers();
      
      create_nodes();
    };

    void issue_command(int command, const AddrVec_t& addr_vec) override {
      int channel_id = addr_vec[m_levels["channel"]];
      m_channels[channel_id]->update_timing(command, addr_vec, m_clk);
      m_channels[channel_id]->update_powers(command, addr_vec, m_clk);
      m_channels[channel_id]->update_states(command, addr_vec, m_clk);
      m_channels[channel_id]->get_average_idle_cycle();
      s_average_idle_cycle[channel_id] = m_channels[channel_id]->m_average_idle_cycle;
      s_average_idle_cycle_usable[channel_id] = m_channels[channel_id]->m_average_idle_cycle_usable;
      s_average_data_tx_cycle[channel_id] = m_channels[channel_id]->m_average_data_tx_cycle;
    };    
    
    void issue_command(int command, const std::vector<AddrVec_t>& addr_vecs) override {
      throw std::runtime_error("LPDDR5_PIM: issue_command(int command, const std::vector<AddrVec_t>& addr_vecs) is not implemented");
      return;
    };

    int get_preq_command(int command, const AddrVec_t& addr_vec) override {
      int channel_id = addr_vec[m_levels["channel"]];
      return m_channels[channel_id]->get_preq_command(command, addr_vec, m_clk);
    };

    bool check_ready(int command, const AddrVec_t& addr_vec) override {
      int channel_id = addr_vec[m_levels["channel"]];
      return m_channels[channel_id]->check_ready(command, addr_vec, m_clk);
    };

    int blocked_by(int command, const AddrVec_t& addr_vec) override {
      int channel_id = addr_vec[m_levels["channel"]];
      return m_channels[channel_id]->blocked_by(command, addr_vec, m_clk);
    };

    bool check_rowbuffer_hit(int command, const AddrVec_t& addr_vec) override {
      int channel_id = addr_vec[m_levels["channel"]];
      return m_channels[channel_id]->check_rowbuffer_hit(command, addr_vec, m_clk);
    };
    
    bool check_node_open(int command, const AddrVec_t& addr_vec) override {
      int channel_id = addr_vec[m_levels["channel"]];
      return m_channels[channel_id]->check_node_open(command, addr_vec, m_clk);
    };

  private:
    void set_organization() {
      // Channel width
      m_channel_width = param_group("org").param<int>("channel_width").default_val(32); // 16bit * 2 (WCK=2CK)

      // Organization
      m_organization.count.resize(m_levels.size(), -1);

      // Load organization preset if provided
      if (auto preset_name = param_group("org").param<std::string>("preset").optional()) {
        if (org_presets.count(*preset_name) > 0) {
          m_organization = org_presets.at(*preset_name);
        } else {
          throw ConfigurationError("Unrecognized organization preset \"{}\" in {}!", *preset_name, get_name());
        }
      }

      // Override the preset with any provided settings
      if (auto dq = param_group("org").param<int>("dq").optional()) {
        m_organization.dq = *dq;
      }

      for (int i = 0; i < m_levels.size(); i++){
        auto level_name = m_levels(i);
        if (auto sz = param_group("org").param<int>(level_name).optional()) {
          m_organization.count[i] = *sz;
        }
      }

      if (auto density = param_group("org").param<int>("density").optional()) {
        m_organization.density = *density;
      }

      // Sanity check: is the calculated chip density the same as the provided one?
      size_t _density = size_t(m_organization.count[m_levels["bankgroup"]]) *
                        size_t(m_organization.count[m_levels["bank"]]) *
                        size_t(m_organization.count[m_levels["row"]]) *
                        size_t(m_organization.count[m_levels["column"]]) *
                        size_t(m_organization.dq);
      _density >>= 20;
      if (m_organization.density != _density) {
        throw ConfigurationError(
            "Calculated {} chip density {} Mb does not equal the provided density {} Mb!", 
            get_name(),
            _density, 
            m_organization.density
        );
      }

      int num_banks = m_organization.count[m_levels["bank"]] * m_organization.count[m_levels["bankgroup"]] * m_organization.count[m_levels["rank"]] * m_organization.count[m_levels["channel"]];
      s_average_idle_cycle.resize(m_organization.count[m_levels["channel"]], 0.);
      s_average_idle_cycle_usable.resize(m_organization.count[m_levels["channel"]], 0.);
      s_average_data_tx_cycle.resize(m_organization.count[m_levels["channel"]], 0.);
      for (int i = 0; i < m_organization.count[m_levels["channel"]]; i ++) {
        register_stat(s_average_idle_cycle[i]).name("average_idle_cycle_{}", i);
        register_stat(s_average_idle_cycle_usable[i]).name("average_idle_cycle_usable_{}", i);
        register_stat(s_average_data_tx_cycle[i]).name("average_data_tx_cycle_{}", i);
      }
    };

    void set_timing_vals() {
      m_pim_bitwidth = param_group("org").param<int>("pim_bitwidth").default_val(64);
      m_timing_vals.resize(m_timings.size(), -1);

      // Load timing preset if provided
      bool preset_provided = false;
      if (auto preset_name = param_group("timing").param<std::string>("preset").optional()) {
        if (timing_presets.count(*preset_name) > 0) {
          m_timing_vals = timing_presets.at(*preset_name);
          preset_provided = true;
        } else {
          throw ConfigurationError("Unrecognized timing preset \"{}\" in {}!", *preset_name, get_name());
        }
      }


      // Check for rate (in MT/s), and if provided, calculate and set tCK (in picosecond)
      if (auto dq = param_group("timing").param<int>("rate").optional()) {
        if (preset_provided) {
          throw ConfigurationError("Cannot change the transfer rate of {} when using a speed preset !", get_name());
        }
        m_timing_vals("rate") = *dq;
      }
      int tCK_ps = 1E6 / (m_timing_vals("rate") / 2);
      m_timing_vals("tCK_ps") = tCK_ps;

      // Load the organization specific timings
      int dq_id = [](int dq) -> int {
        switch (dq) {
          case 16: return 0;
          default: return -1;
        }
      }(m_organization.dq);

      int rate_id = [](int rate) -> int {
        switch (rate) {
          case 6400:  return 0;
          default:    return -1;
        }
      }(m_timing_vals("rate"));

      // nPTL
      //m_timing_vals("nPTL") = param_group("timing").param<int>("nPTL").default_val(16);
      //m_timing_vals("nPWWL") = param_group("timing").param<int>("nPWWL").default_val(16);


      // Refresh timings
      // tRFC table (unit is nanosecond!)
      constexpr int tRFCab_TABLE[4] = {
      //  2Gb   4Gb   8Gb  16Gb
          130,  180,  210,  280, 
      };

      constexpr int tRFCpb_TABLE[4] = {
      //  2Gb   4Gb   8Gb  16Gb
          60,   90,   120,  140, 
      };

      constexpr int tPBR2PBR_TABLE[4] = {
      //  2Gb   4Gb   8Gb  16Gb
          60,   90,   90,  90, 
      };

      constexpr int tPBR2ACT_TABLE[4] = {
      //  2Gb   4Gb   8Gb  16Gb
          8,    8,    8,   8, 
      };

      // tREFI(base) table (unit is nanosecond!)
      constexpr int tREFI_BASE = 3906;
      int density_id = [](int density_Mb) -> int { 
        switch (density_Mb) {
          case 2048:  return 0;
          case 4096:  return 1;
          case 8192:  return 2;
          case 16384: return 3;
          default:    return -1;
        }
      }(m_organization.density);

      m_timing_vals("nRFCab")    = JEDEC_rounding(tRFCab_TABLE[density_id], tCK_ps);
      m_timing_vals("nRFCpb")    = JEDEC_rounding(tRFCpb_TABLE[density_id], tCK_ps);
      m_timing_vals("nPBR2PBR")  = JEDEC_rounding(tPBR2PBR_TABLE[density_id], tCK_ps);
      m_timing_vals("nPBR2ACT")  = JEDEC_rounding(tPBR2ACT_TABLE[density_id], tCK_ps);
      m_timing_vals("nREFI") = JEDEC_rounding(tREFI_BASE, tCK_ps);

      // pim timings
      //m_timing_vals("nPPR") = m_organization.count[m_levels["column"]] / m_pim_bitwidth * 8;
      m_timing_vals("nPPR") = 16;

      // Overwrite timing parameters with any user-provided value
      // Rate and tCK should not be overwritten
      for (int i = 1; i < m_timings.size(); i++) {
        auto timing_name = std::string(m_timings(i));
        if (timing_name == "tCK_ps") continue;

        if (auto provided_timing = param_group("timing").param<int>(timing_name).optional()) {
          // Check if the user specifies in the number of cycles (e.g., nRCD)
          m_timing_vals(i) = *provided_timing;
        } else if (auto provided_timing = param_group("timing").param<float>(timing_name.replace(0, 1, "t")).optional()) {
          // Check if the user specifies in nanoseconds (e.g., tRCD)
          m_timing_vals(i) = JEDEC_rounding(*provided_timing, tCK_ps);
        }
      }

      // Check if there is any uninitialized timings
      for (int i = 0; i < m_timing_vals.size(); i++) {
        if (m_timing_vals(i) == -1) {
          throw ConfigurationError("In \"{}\", timing {} is not specified!", get_name(), m_timings(i));
        }
      }      

      // Set read latency
      m_read_latency = m_timing_vals("nCL") + m_timing_vals("nBL64");

      // Populate the timing constraints
      #define V(timing) (m_timing_vals(timing))
      populate_timingcons(this, {
          /*** Channel ***/ 
          // CAS <-> CAS
          /// Data bus occupancy
          {.level = "channel", .preceding = {"RD64", "RD64A", "PIMRD", "PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .following = {"RD64", "RD64A", "PIMRD", "PIMPL"}, .latency = V("nBL64")},
          {.level = "channel", .preceding = {"PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .following = {"PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .latency = V("nBL64")},
          {.level = "channel", .preceding = {"RD64", "RD64A", "PIMRD"}, .following = {"PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .latency = V("nBL64") + V("nCS")},
          {.level = "channel", .preceding = {"PIMPL"}, .following = {"RD64", "RD64A", "PIMRD", "PIMBR_REG", "PIMWR_REG", "PIMPL"}, .latency = V("nPL")},
          {.level = "channel", .preceding = {"WR64", "WR64A", "PIMWR"}, .following = {"WR64", "WR64A", "PIMWR"}, .latency = V("nBL64")},

          /*** Rank (or different BankGroup) ***/ 
          // CAS <-> CAS
          {.level = "rank", .preceding = {"RD64", "RD64A", "PIMRD", "PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .following = {"RD64", "RD64A", "PIMRD", "PIMPL", "PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .latency = V("nCCD")},
          {.level = "rank", .preceding = {"PIMPL"}, .following = {"RD64", "RD64A", "PIMRD", "PIMPL", "PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .latency = V("nPL")},
          {.level = "rank", .preceding = {"WR64", "WR64A", "PIMWR"}, .following = {"WR64", "WR64A", "PIMWR"}, .latency = V("nCCD")},
          /// RD <-> WR, Minimum Read to Write, Assuming tWPRE = 1 tCK                          
          {.level = "rank", .preceding = {"RD64", "RD64A", "PIMRD", "PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .following = {"WR64", "WR64A", "PIMWR"}, .latency = V("nCL") + V("nBL64") + 2 - V("nCWL")},
          {.level = "rank", .preceding = {"PIMPL"}, .following = {"WR64", "WR64A", "PIMWR"}, .latency = V("nPL")},
          /// WR <-> RD, Minimum Read after Write
          {.level = "rank", .preceding = {"WR64", "WR64A", "PIMWR"}, .following = {"RD64", "RD64A", "PIMRD", "PIMPL", "PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .latency = V("nCWL") + V("nBL64") + V("nWTRS")},
          /// CAS <-> CAS between sibling ranks, nCS (rank switching) is needed for new DQS
          {.level = "rank", .preceding = {"RD64", "RD64A", "PIMRD", "PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .following = {"RD64", "RD64A", "PIMRD", "WR64", "WR64A", "PIMWR"}, .latency = V("nBL64") + V("nCS"), .is_sibling = true},
          {.level = "rank", .preceding = {"WR64", "WR64A", "PIMWR"}, .following = {"RD64", "RD64A", "PIMRD", "PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .latency = V("nCL")  + V("nBL64") + V("nCS") - V("nCWL"), .is_sibling = true},
          /// CAS <-> PREab
          {.level = "rank", .preceding = {"RD64", "PIMRD", "PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .following = {"PREA"}, .latency = V("nRTP")},
          {.level = "rank", .preceding = {"WR64", "PIMWR"}, .following = {"PREA"}, .latency = V("nCWL") + V("nBL64") + V("nWR")},
          /// RAS <-> RAS
          //{.level = "rank", .preceding = {"PRE"}, .following = {"PRE"}, .latency = V("nRRD")}, // important! avoid too early precharge blocks pim!
          {.level = "rank", .preceding = {"ACT-1"}, .following = {"ACT-1", "REFpb"}, .latency = V("nRRD")},          
          {.level = "rank", .preceding = {"ACT-1"}, .following = {"ACT-1"}, .latency = V("nFAW"), .window = 4},          
          {.level = "rank", .preceding = {"ACT-1"}, .following = {"PREA"}, .latency = V("nRAS")},          
          {.level = "rank", .preceding = {"PREA"}, .following = {"ACT-1"}, .latency = V("nRPab")},          
          /// RAS <-> REF
          {.level = "rank", .preceding = {"ACT-1", "PIMACT"}, .following = {"REFab"}, .latency = V("nRC")},          
          {.level = "rank", .preceding = {"PRE", "PIMPRE", "PIMLC", "PIMPS", "PIMPS_L"}, .following = {"REFab"}, .latency = V("nRPpb")},          
          {.level = "rank", .preceding = {"PREA"}, .following = {"REFab"}, .latency = V("nRPab")},          
          {.level = "rank", .preceding = {"RD64A", "PIMRD", "PIMLD", "PIMLD_REG", "PIMLC", "PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .following = {"REFab"}, .latency = V("nRPpb") + V("nRTP")},          
          {.level = "rank", .preceding = {"WR64A", "PIMWR", "PIMST", "PIMST_REG", "PIMLC"}, .following = {"REFab"}, .latency = V("nCWL") + V("nBL64") + V("nWR") + V("nRPpb")},          
          {.level = "rank", .preceding = {"REFab"}, .following = {"REFab", "ACT-1", "PIMACT", "REFpb"}, .latency = V("nRFCab")},          
          {.level = "rank", .preceding = {"ACT-1", "PIMACT"},   .following = {"REFpb"}, .latency = V("nPBR2ACT")},  
          {.level = "rank", .preceding = {"REFpb"}, .following = {"REFpb"}, .latency = V("nPBR2PBR")},  
          /// REG
          {.level = "rank", .preceding = {"PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .following = {"PIMST_REG"}, .latency = V("nCCD")},
          {.level = "bank", .preceding = {"PIMST_REG"}, .following = {"PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .latency = V("nPWWL")},

          /*** Same Bank Group ***/ 
          /// CAS <-> CAS
          {.level = "bankgroup", .preceding = {"RD64", "RD64A", "PIMRD", "PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .following = {"RD64", "RD64A", "PIMRD", "PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .latency = V("nCCD")},          
          {.level = "bankgroup", .preceding = {"WR64", "WR64A", "PIMWR"}, .following = {"WR64", "WR64A", "PIMWR"}, .latency = V("nCCD")}, 
          {.level = "bankgroup", .preceding = {"WR64", "WR64A", "PIMWR"}, .following = {"RD64", "RD64A", "PIMRD", "PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .latency = V("nCWL") + V("nBL64") + V("nWTRL")},
          /// RAS <-> RAS
          {.level = "bankgroup", .preceding = {"ACT-1"}, .following = {"ACT-1"}, .latency = V("nRRD")},    
          
          /*** Bank ***/ 
          {.level = "bank", .preceding = {"ACT-1", "PIMACT"}, .following = {"ACT-1", "PIMACT"}, .latency = V("nRC")},  
          {.level = "bank", .preceding = {"ACT-1", "PIMACT"}, .following = {"RD64", "RD64A", "WR64", "WR64A", "PIMRD", "PIMWR", "PIMLD", "PIMLD_REG", "PIMPS", "PIMPS_L", "PIMST", "PIMST_REG"}, .latency = V("nRCD")},  
          {.level = "bank", .preceding = {"ACT-1", "PIMACT"}, .following = {"PRE", "PIMPRE", "PIMLC"}, .latency = V("nRAS")},  
          {.level = "bank", .preceding = {"PRE", "PIMPRE", "PIMLC"}, .following = {"ACT-1", "PIMACT"}, .latency = V("nRPpb")},  
          {.level = "bank", .preceding = {"RD64", "PIMRD", "PIMPS"},  .following = {"PRE", "PIMPRE", "PIMLC"}, .latency = V("nRTP")},  
          {.level = "bank", .preceding = {"PIMLD", "PIMLD_REG"},  .following = {"PRE", "PIMPRE", "PIMLC"}, .latency = V("nRTP") + V("nPTPL") - V("nCCD")}, 
          {.level = "bank", .preceding = {"WR64", "PIMWR", "PIMPS_L"},  .following = {"PRE", "PIMPRE", "PIMLC"}, .latency = V("nCWL") + V("nBL64") + V("nWR")}, 
          {.level = "bank", .preceding = {"PIMST", "PIMST_REG"},  .following = {"PRE", "PIMPRE", "PIMLC"}, .latency = V("nPTPL") + V("nWR")}, 
          {.level = "bank", .preceding = {"RD64A", "PIMRD", "PIMPS"}, .following = {"ACT-1", "PIMACT"}, .latency = V("nRTP") + V("nRPpb")},  
          {.level = "bank", .preceding = {"PIMLD", "PIMLD_REG"}, .following = {"ACT-1", "PIMACT"}, .latency = V("nRTP") + V("nPTPL") - V("nCCD") + V("nRPpb")},  
          {.level = "bank", .preceding = {"WR64A", "PIMWR", "PIMPS_L"}, .following = {"ACT-1", "PIMACT"}, .latency = V("nCWL") + V("nBL64") + V("nWR") + V("nRPpb")},  
          {.level = "bank", .preceding = {"PIMST", "PIMST_REG"}, .following = {"ACT-1", "PIMACT"}, .latency = V("nCWL") + V("nPTPL") + V("nWR") + V("nRPpb")},  
          {.level = "bank", .preceding = {"PIMLC"}, .following = {"PRE", "PIMPRE", "PIMLC", "PIMPS"}, .latency = V("nPPR") + V("nRPpb") + V("nRCD")},
          {.level = "bank", .preceding = {"RD64", "RD64A", "PIMRD"}, .following = {"RD64", "RD64A", "PIMRD", "PIMLD", "PIMLD_REG"}, .latency = V("nCCD")},
          {.level = "bank", .preceding = {"WR64", "WR64A", "PIMWR"}, .following = {"WR64", "WR64A", "PIMWR", "PIMST", "PIMST_REG"}, .latency = V("nCCD")},                    
          {.level = "bank", .preceding = {"RD64", "RD64A", "PIMRD"}, .following = {"WR64", "WR64A", "PIMWR", "PIMST", "PIMST_REG"}, .latency = V("nCL") + V("nBL64") + 2 - V("nCWL")},
          {.level = "bank", .preceding = {"WR64", "WR64A", "PIMWR"}, .following = {"RD64", "RD64A", "PIMRD", "PIMLD", "PIMLD_REG"}, .latency = V("nCWL") + V("nBL64") + V("nWTRS")},
          {.level = "bank", .preceding = {"PIMLD", "PIMLD_REG"}, .following = {"RD64", "RD64A", "PIMRD", "PIMLD", "PIMLD_REG"}, .latency = V("nPPR")},
          {.level = "bank", .preceding = {"PIMST", "PIMST_REG"}, .following = {"WR64", "WR64A", "PIMWR", "PIMST", "PIMST_REG"}, .latency = V("nPPR")}, 
          {.level = "bank", .preceding = {"PIMLD", "PIMLD_REG"}, .following = {"WR64", "WR64A", "PIMWR", "PIMST", "PIMST_REG"}, .latency = V("nCL") + V("nPPR") + 2 - V("nCWL")},
          {.level = "bank", .preceding = {"PIMST", "PIMST_REG"}, .following = {"RD64", "RD64A", "PIMRD", "PIMLD", "PIMLD_REG"}, .latency = V("nCWL") + V("nPPR") + V("nWTRS")},
          {.level = "bank", .preceding = {"PIMLD", "PIMST"}, .following = {"PIMPS", "PIMPS_L"}, .latency = V("nPTPL")},
          //to make bank write & store do not conflict with CPU read, wait for a while between consecutive write & store
          {.level = "bank", .preceding = {"PIMWR", "PIMST", "PIMST_REG"}, .following = {"PIMWR", "PIMST", "PIMST_REG"}, .latency = V("nPWWL")},
          // reg confict  
          {.level = "bank", .preceding = {"PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .following = {"PIMST_REG"}, .latency = V("nBL64")},
          {.level = "bank", .preceding = {"PIMST_REG"}, .following = {"PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .latency = V("nPWWL")},

          // these are only for counting, not really used
          {.level = "bank", .preceding = {"RD64", "RD64A", "PIMRD", "PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .following = {"RD64", "RD64A", "PIMRD", "PIMPL"}, .latency = V("nBL64")},
          {.level = "bank", .preceding = {"PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .following = {"PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .latency = V("nBL64")},
          {.level = "bank", .preceding = {"RD64", "RD64A", "PIMRD"}, .following = {"PIMBR_REG", "PIMWR_REG", "PIMRD_REG"}, .latency = V("nBL64") + V("nCS")},
          {.level = "bank", .preceding = {"PIMPL"}, .following = {"RD64", "RD64A", "PIMRD", "PIMBR_REG", "PIMWR_REG", "PIMPL"}, .latency = V("nPL")},
          {.level = "bank", .preceding = {"WR64", "WR64A", "PIMWR"}, .following = {"WR64", "WR64A", "PIMWR"}, .latency = V("nBL64")},
        }
      );
      #undef V

    };
// 20250627 flag: have not check actions!
    void set_actions() {
      m_actions.resize(m_levels.size(), std::vector<ActionFunc_t<Node>>(m_commands.size()));

      // Rank Actions
      m_actions[m_levels["rank"]][m_commands["PREA"]] = Lambdas::Action::Rank::PREab<LPDDR5_PIM>;
      m_actions[m_levels["rank"]][m_commands["CASRD"]] = [this](Node *node, int cmd, int target_id, Clk_t clk)
      {
        node->m_final_synced_cycle = clk + m_timing_vals("nCL") + m_timing_vals("nBL64") + 1;
      };
      m_actions[m_levels["rank"]][m_commands["CASWR"]] = [this] (Node* node, int cmd, int target_id, Clk_t clk) {
        node->m_final_synced_cycle = clk + m_timing_vals("nCWL") + m_timing_vals("nBL64") + 1; 
      };
      m_actions[m_levels["rank"]][m_commands["RD64"]] = [this] (Node* node, int cmd, int target_id, Clk_t clk) {
        node->m_final_synced_cycle = clk + m_timing_vals("nCL") + m_timing_vals("nBL64"); 
      };
      m_actions[m_levels["rank"]][m_commands["WR64"]] = [this] (Node* node, int cmd, int target_id, Clk_t clk) {
        node->m_final_synced_cycle = clk + m_timing_vals("nCWL") + m_timing_vals("nBL64"); 
      };
      m_actions[m_levels["rank"]][m_commands["PIMRD"]] = [this] (Node* node, int cmd, int target_id, Clk_t clk) {
        node->m_final_synced_cycle = clk + m_timing_vals("nCL") + m_timing_vals("nBL64"); 
      };
      m_actions[m_levels["rank"]][m_commands["PIMWR"]] = [this] (Node* node, int cmd, int target_id, Clk_t clk) {
        node->m_final_synced_cycle = clk + m_timing_vals("nCWL") + m_timing_vals("nBL64"); 
      };
      m_actions[m_levels["rank"]][m_commands["PIMLD"]] = [this] (Node* node, int cmd, int target_id, Clk_t clk) {
        node->m_final_synced_cycle = clk + m_timing_vals("nCL") + m_timing_vals("nPTL");
      };
      m_actions[m_levels["rank"]][m_commands["PIMST"]] = [this] (Node* node, int cmd, int target_id, Clk_t clk) {
        node->m_final_synced_cycle = clk + m_timing_vals("nCWL") + m_timing_vals("nPTL"); 
      };
      m_actions[m_levels["rank"]][m_commands["PIMLC"]] = [this] (Node* node, int cmd, int target_id, Clk_t clk) {
        node->m_final_synced_cycle = clk + m_timing_vals("nCWL") + m_timing_vals("nBL64"); 
      };
      m_actions[m_levels["rank"]][m_commands["PIMPS"]] = [this] (Node* node, int cmd, int target_id, Clk_t clk) {
        node->m_final_synced_cycle = clk + m_timing_vals("nCWL") + m_timing_vals("nBL64"); 
      };
      m_actions[m_levels["rank"]][m_commands["PIMPS_L"]] = [this] (Node* node, int cmd, int target_id, Clk_t clk) {
        node->m_final_synced_cycle = clk + m_timing_vals("nCWL") + m_timing_vals("nBL64"); 
      };
      // Bank actions
      m_actions[m_levels["bank"]][m_commands["ACT-1"]] = [] (Node* node, int cmd, int target_id, Clk_t clk) {
        node->m_state = m_states["Pre-Opened"];
        node->m_row_state[target_id] = m_states["Pre-Opened"];
      };
      m_actions[m_levels["bank"]][m_commands["PIMACT"]] = m_actions[m_levels["bank"]][m_commands["ACT-1"]];
      // m_actions[m_levels["bank"]][m_commands["PIMACT"]] = Lambdas::Action::Bank::ACT<LPDDR5_PIM>;
      m_actions[m_levels["bank"]][m_commands["ACT-2"]] = Lambdas::Action::Bank::ACT<LPDDR5_PIM>;
      m_actions[m_levels["bank"]][m_commands["PRE"]]   = Lambdas::Action::Bank::PRE<LPDDR5_PIM>;
      m_actions[m_levels["bank"]][m_commands["PIMPRE"]] = Lambdas::Action::Bank::PRE<LPDDR5_PIM>;
      m_actions[m_levels["bank"]][m_commands["RD64A"]] = Lambdas::Action::Bank::PRE<LPDDR5_PIM>;
      m_actions[m_levels["bank"]][m_commands["WR64A"]] = Lambdas::Action::Bank::PRE<LPDDR5_PIM>;
      m_actions[m_levels["bank"]][m_commands["PIMLC"]] = [] (Node* node, int cmd, int target_id, Clk_t clk) {
        node->m_bank_mode = BANKMODE::PIM_MODE;
        Lambdas::Action::Bank::PRE<LPDDR5_PIM>(node, cmd, target_id, clk);
      };
      m_actions[m_levels["bank"]][m_commands["PIMPS"]] = [] (Node* node, int cmd, int target_id, Clk_t clk) {
        node->m_bank_mode = BANKMODE::DRAM_MODE;
        if (node->m_pauseable_task_id == -1){
          int act_row = target_id - 1 < 0? target_id + 1 : target_id - 1;
          Lambdas::Action::Bank::ACT<LPDDR5_PIM>(node, cmd, act_row, clk);
        }
        Lambdas::Action::Bank::PIMPause<LPDDR5_PIM>(node, cmd, target_id, clk);
      };
      m_actions[m_levels["bank"]][m_commands["PIMPS_L"]] = m_actions[m_levels["bank"]][m_commands["PIMPS"]];
      m_actions[m_levels["bank"]][m_commands["PIMLD"]] = Lambdas::Action::Bank::PIMCompute<LPDDR5_PIM>;
      m_actions[m_levels["bank"]][m_commands["PIMST"]] = Lambdas::Action::Bank::PIMCompute<LPDDR5_PIM>;
      m_actions[m_levels["bank"]][m_commands["PIMLD_REG"]] = Lambdas::Action::Bank::PIMCompute<LPDDR5_PIM>;
      m_actions[m_levels["bank"]][m_commands["PIMST_REG"]] = Lambdas::Action::Bank::PIMCompute<LPDDR5_PIM>;
    };

    void set_preqs() {
      m_preqs.resize(m_levels.size(), std::vector<PreqFunc_t<Node>>(m_commands.size()));

      // Rank Preqs
      m_preqs[m_levels["rank"]][m_commands["REFab"]] = Lambdas::Preq::Rank::RequireAllBanksClosed<LPDDR5_PIM>;
      m_preqs[m_levels["rank"]][m_commands["RFMab"]] = Lambdas::Preq::Rank::RequireAllBanksClosed<LPDDR5_PIM>;

      m_preqs[m_levels["rank"]][m_commands["REFpb"]] = [this] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk) {

        for (auto bg : node->m_child_nodes) {
          for (auto bank : bg->m_child_nodes) {
            int num_banks_per_bg = m_organization.count[m_levels["bank"]];
            int flat_bankid = bank->m_node_id + bg->m_node_id * num_banks_per_bg;
            if (flat_bankid == addr_vec[LPDDR5_PIM::m_levels["bank"]] || flat_bankid == addr_vec[LPDDR5_PIM::m_levels["bank"]] + 8) {
              switch (node->m_state) {
                case m_states["Pre-Opened"]: return m_commands["PRE"];
                case m_states["Opened"]: return m_commands["PRE"];
              }
            }
          }
        }

        return cmd;
      };
      
      m_preqs[m_levels["rank"]][m_commands["RFMpb"]] = m_preqs[m_levels["rank"]][m_commands["REFpb"]];

      // Bank Preqs
      m_preqs[m_levels["bank"]][m_commands["RD64"]] = [] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk) {
        if (node->m_bank_mode == BANKMODE::PIM_MODE){
          return m_commands["PIMPS_L"];
        }
        switch (node->m_state) {
          case m_states["Closed"]: return m_commands["ACT-1"];
          case m_states["Pre-Opened"]: {
            if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()){
              return m_commands["ACT-2"];
            } else {
              return m_commands["PRE"];
            }
          }
          case m_states["Opened"]: {
            //if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()) {
            if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()) {
              Node* rank = node->m_parent_node->m_parent_node;
              if (rank->m_final_synced_cycle < clk) {
                return m_commands["CASRD"];
              } else {
                return cmd;
              }
            } else {
              return m_commands["PRE"];
            }
          }    
          case m_states["PIM"]:{
            if (clk >= node->m_pauseable_task_end_at) {
              if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()) {
                Node* rank = node->m_parent_node->m_parent_node;
                if (rank->m_final_synced_cycle < clk) {
                  return m_commands["CASRD"];
                } else {
                  return cmd;
                }
              } else {
                return m_commands["PRE"];
              }
            }
            else if (node->m_pauseable_task_id == m_commands["PIMST"] || node->m_pauseable_task_id == m_commands["PIMST_REG"]){
              return m_commands["PIMPS_L"];
            }
            return m_commands["PIMPS"];
          } 
          default: {
            spdlog::error("[Preq::Bank] Invalid bank state for an RD/WR command! [{}]", node->m_state);
            std::exit(-1);      
          } 
        }
      };
      m_preqs[m_levels["bank"]][m_commands["WR64"]] = [] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk) {
        if (node->m_bank_mode == BANKMODE::PIM_MODE){
          return m_commands["PIMPS_L"];
        }
        switch (node->m_state) {
          case m_states["Closed"]: return m_commands["ACT-1"];
          case m_states["Pre-Opened"]:{
            if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()){
              return m_commands["ACT-2"];
            } else {
              return m_commands["PRE"];
            }
          }
          case m_states["Opened"]: {
            //if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()) {
            if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()) {
              if (node->m_row_state.size() > 1){
                printf("error! more than one row opened\n");
                for (auto row : node->m_row_state){
                  printf("row %d, state %d\n", row.first, row.second);
                }
                std::exit(-1);
              }
              Node* rank = node->m_parent_node->m_parent_node;
              if (rank->m_final_synced_cycle < clk) {
                return m_commands["CASWR"];
              } else {
                return cmd;
              }
            } else {
              return m_commands["PRE"];
            }
          }    
          case m_states["PIM"]:{
            if (clk >= node->m_pauseable_task_end_at) {
              if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()) {
                if (node->m_row_state.size() > 1){
                  printf("error! more than one row opened\n");
                  for (auto row : node->m_row_state){
                    printf("row %d, state %d\n", row.first, row.second);
                  }
                  std::exit(-1);
                }
                Node* rank = node->m_parent_node->m_parent_node;
                if (rank->m_final_synced_cycle < clk) {
                  return m_commands["CASWR"];
                } else {
                  return cmd;
                }
              } else {
                return m_commands["PRE"];
              }
            }
            return m_commands["PIMPS"];
          } 
          default: {
            spdlog::error("[Preq::Bank] Invalid bank state for an RD/WR command! [{}]", node->m_state);
            std::exit(-1);      
          } 
        }
      };
   
      m_preqs[m_levels["bank"]][m_commands["PIMRD"]] = [] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk) {
        switch (node->m_state) {
          case m_states["Closed"]: return m_commands["ACT-1"];
          case m_states["Pre-Opened"]: {
            if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()){
              return m_commands["ACT-2"];
            } else {
              return m_commands["PRE"];
            }
          }
          case m_states["Opened"]: case m_states["PIM"]: {
            //if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()) {
            if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()) {
              Node* rank = node->m_parent_node->m_parent_node;
              if (rank->m_final_synced_cycle < clk) {
                return m_commands["CASRD"];
              } else {
                return cmd;
              }
            } else {
              return m_commands["PRE"];
            }
          }   
          default: {
            spdlog::error("[Preq::Bank] Invalid bank state for an RD/WR command! [{}]", node->m_state);
            std::exit(-1);      
          } 
        }
      };
      m_preqs[m_levels["bank"]][m_commands["PIMWR"]] = [] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk) {
        switch (node->m_state) {
          case m_states["Closed"]: return m_commands["ACT-1"];
          case m_states["Pre-Opened"]:{
            if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()){
              return m_commands["ACT-2"];
            } else {
              return m_commands["PRE"];
            }
          }
          case m_states["Opened"]: case m_states["PIM"]: {
            //if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()) {
            if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()) {
              Node* rank = node->m_parent_node->m_parent_node;
              if (rank->m_final_synced_cycle < clk) {
                return m_commands["CASWR"];
              } else {
                return cmd;
              }
            } else {
              return m_commands["PRE"];
            }
          }    
          default: {
            spdlog::error("[Preq::Bank] Invalid bank state for an RD/WR command! [{}]", node->m_state);
            std::exit(-1);      
          } 
        }
      };
    

      m_preqs[m_levels["bank"]][m_commands["PIMLD"]] = [] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk) {
        switch (node->m_state) {
          case m_states["Closed"]:  return m_commands["PIMACT"];
          // case m_states["Pre-Opened"]: return m_commands["PIMPRE"];
          case m_states["Pre-Opened"]: {
            if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()){
              return m_commands["ACT-2"];
            } else {
              return m_commands["PRE"];
            }
          }
          case m_states["Opened"]:  case m_states["PIM"]:{
            //if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()) {
            if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()) {
              Node* rank = node->m_parent_node->m_parent_node;
              if (rank->m_final_synced_cycle < clk) {
                return m_commands["CASRD"];
              } else {
                return cmd;
              }
            } else {
              return m_commands["PIMPRE"];
            }
          }    
          default: {
            spdlog::error("[Preq::Bank] Invalid bank state for an RD/WR command! [{}]", node->m_state);
            std::exit(-1);      
          } 
        }
      };
      m_preqs[m_levels["bank"]][m_commands["PIMST"]] = [] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk) {
        switch (node->m_state) {
          case m_states["Closed"]: return m_commands["PIMACT"];
          // case m_states["Pre-Opened"]: return m_commands["PIMPRE"];
          case m_states["Pre-Opened"]: {
            if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()){
              return m_commands["ACT-2"];
            } else {
              return m_commands["PRE"];
            }
          }
          case m_states["Opened"]:  case m_states["PIM"]:{
            //if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()) {
            if (node->m_row_state.find(addr_vec[m_levels["row"]]) != node->m_row_state.end()) {
              Node* rank = node->m_parent_node->m_parent_node;
              if (rank->m_final_synced_cycle < clk) {
                return m_commands["CASWR"];
              } else {
                return cmd;
              }
            } else {
              return m_commands["PIMPRE"];
            }
          }    
          default: {
            spdlog::error("[Preq::Bank] Invalid bank state for an RD/WR command! [{}]", node->m_state);
            std::exit(-1);      
          } 
        }
      };
      m_preqs[m_levels["bank"]][m_commands["PIMST_REG"]] = m_preqs[m_levels["bank"]][m_commands["PIMST"]];
      m_preqs[m_levels["bank"]][m_commands["PIMLD_REG"]] = m_preqs[m_levels["bank"]][m_commands["PIMLD"]];
    };

    void set_rowhits() {
      m_rowhits.resize(m_levels.size(), std::vector<RowhitFunc_t<Node>>(m_commands.size()));

      m_rowhits[m_levels["bank"]][m_commands["RD64"]] = Lambdas::RowHit::Bank::RDWR_LPDDR<LPDDR5_PIM>;
      m_rowhits[m_levels["bank"]][m_commands["WR64"]] = Lambdas::RowHit::Bank::RDWR_LPDDR<LPDDR5_PIM>;
      m_rowhits[m_levels["bank"]][m_commands["PIMRD"]] = Lambdas::RowHit::Bank::RDWR_LPDDR<LPDDR5_PIM>;
      m_rowhits[m_levels["bank"]][m_commands["PIMWR"]] = Lambdas::RowHit::Bank::RDWR_LPDDR<LPDDR5_PIM>;
      m_rowhits[m_levels["bank"]][m_commands["PIMLD"]] = Lambdas::RowHit::Bank::RDWR_LPDDR<LPDDR5_PIM>;
      m_rowhits[m_levels["bank"]][m_commands["PIMST"]] = Lambdas::RowHit::Bank::RDWR_LPDDR<LPDDR5_PIM>;
      m_rowhits[m_levels["bank"]][m_commands["PIMST_REG"]] = Lambdas::RowHit::Bank::RDWR_LPDDR<LPDDR5_PIM>;
      m_rowhits[m_levels["bank"]][m_commands["PIMLD_REG"]] = Lambdas::RowHit::Bank::RDWR_LPDDR<LPDDR5_PIM>;
    }


    void set_rowopens() {
      m_rowopens.resize(m_levels.size(), std::vector<RowhitFunc_t<Node>>(m_commands.size()));

      m_rowopens[m_levels["bank"]][m_commands["RD64"]] = Lambdas::RowOpen::Bank::RDWR_LPDDR<LPDDR5_PIM>;
      m_rowopens[m_levels["bank"]][m_commands["WR64"]] = Lambdas::RowOpen::Bank::RDWR_LPDDR<LPDDR5_PIM>;
      m_rowopens[m_levels["bank"]][m_commands["PIMRD"]] = Lambdas::RowOpen::Bank::RDWR_LPDDR<LPDDR5_PIM>;
      m_rowopens[m_levels["bank"]][m_commands["PIMWR"]] = Lambdas::RowOpen::Bank::RDWR_LPDDR<LPDDR5_PIM>;
      m_rowopens[m_levels["bank"]][m_commands["PIMLD"]] = Lambdas::RowOpen::Bank::RDWR_LPDDR<LPDDR5_PIM>;
      m_rowopens[m_levels["bank"]][m_commands["PIMST"]] = Lambdas::RowOpen::Bank::RDWR_LPDDR<LPDDR5_PIM>;
      m_rowhits[m_levels["bank"]][m_commands["PIMST_REG"]] = Lambdas::RowOpen::Bank::RDWR_LPDDR<LPDDR5_PIM>;
      m_rowhits[m_levels["bank"]][m_commands["PIMLD_REG"]] = Lambdas::RowOpen::Bank::RDWR_LPDDR<LPDDR5_PIM>;
    }


    void set_powers() {
      
      m_drampower_enable = param<bool>("drampower_enable").default_val(false);

      if (!m_drampower_enable)
        return;

      //load jason
      std::filesystem::path json_path("ext/DRAMPower/tests/tests_drampower/resources/lpddr5.json");
      json_t config_json;
      try
      {
          if (!std::filesystem::exists(json_path))
            exit(1);
          std::ifstream file(json_path);
          if (!file.is_open())
            exit(1);
          config_json = json_t::parse(file);
      }
      catch (std::exception&)
      {
          exit(1);
      }
      printf("json: %d\n", config_json["memspec"]["memarchitecturespec"]["nbrOfColumns"].get<int>());
      //update json
      config_json["memspec"]["memarchitecturespec"]["nbrOfChannels"] = m_organization.count[m_levels["channel"]];
      config_json["memspec"]["memarchitecturespec"]["nbrOfColumns"] = m_organization.count[m_levels["column"]];
      config_json["memspec"]["memarchitecturespec"]["nbrOfRows"] = m_organization.count[m_levels["row"]];
      config_json["memspec"]["memarchitecturespec"]["width"] = m_organization.dq;
      config_json["memspec"]["memarchitecturespec"]["burstLength"] = m_timing_vals("nBL64");
      config_json["memspec"]["memarchitecturespec"]["maxBurstLength"] = m_timing_vals("nBL64");
      config_json["memspec"]["memarchitecturespec"]["dataRate"] = 2;
      config_json["memspec"]["memarchitecturespec"]["nbrOfBankGroups"] = m_organization.count[m_levels["bankgroup"]];
      config_json["memspec"]["memarchitecturespec"]["nbrOfBanks"] = m_organization.count[m_levels["bank"]] * m_organization.count[m_levels["bankgroup"]];
      config_json["memspec"]["memarchitecturespec"]["nbrOfRanks"] = m_organization.count[m_levels["rank"]];
      config_json["memspec"]["memarchitecturespec"]["nbrOfDevices"] = 1;


      m_dramutil_memspec = DRAMUtils::parse_memspec_from_json(config_json);
      if (!m_dramutil_memspec) {
          throw std::runtime_error("Could not parse memspec");
      }


      m_power_debug = param<bool>("power_debug").default_val(false);

      // TODO: Check for multichannel configs.
      int num_channels = m_organization.count[m_levels["channel"]];
      int num_ranks = m_organization.count[m_levels["rank"]];

      for (int i = 0; i < num_channels; i ++)
        m_drampower_model.push_back(new DRAMPower::LPDDR5(DRAMPower::MemSpecLPDDR5::from_memspec(*m_dramutil_memspec)));

      m_powers.resize(m_levels.size(), std::vector<PowerFunc_t<Node>>(m_commands.size()));
      // m_drampower_pattern.resize(num_channels);

      m_powers[m_levels["bank"]][m_commands["ACT-1"]] = [this] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk){
        auto ch = addr_vec[node->m_spec->m_levels("channel")];
        size_t ba = addr_vec[node->m_spec->m_levels("bank")];
        size_t bg = addr_vec[node->m_spec->m_levels("bankgroup")];
        size_t ra = addr_vec[node->m_spec->m_levels("rank")];
        size_t ro = addr_vec[node->m_spec->m_levels("row")];
        // node->m_spec->m_drampower_pattern[ch].push_back({(DRAMPower::timestamp_t)clk, DRAMPower::CmdType::ACT,  {ba, bg, ra, ro}});
        m_drampower_model[ch]->doCoreInterfaceCommand(DRAMPower::Command((DRAMPower::timestamp_t)clk, DRAMPower::CmdType::ACT,  {ba, bg, ra, ro}));
      };
      m_powers[m_levels["bank"]][m_commands["PIMACT"]] = m_powers[m_levels["bank"]][m_commands["ACT-1"]];
      m_powers[m_levels["bank"]][m_commands["PRE"]] = [this] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk){
        auto ch = addr_vec[node->m_spec->m_levels("channel")];
        size_t ba = addr_vec[node->m_spec->m_levels("bank")];
        size_t bg = addr_vec[node->m_spec->m_levels("bankgroup")];
        size_t ra = addr_vec[node->m_spec->m_levels("rank")];
        size_t ro = addr_vec[node->m_spec->m_levels("row")];
        // node->m_spec->m_drampower_pattern[ch].push_back({(DRAMPower::timestamp_t)clk, DRAMPower::CmdType::PRE,  {ba, bg, ra, ro}});
        m_drampower_model[ch]->doCoreInterfaceCommand(DRAMPower::Command((DRAMPower::timestamp_t)clk, DRAMPower::CmdType::PRE,  {ba, bg, ra, ro}));
      };
      m_powers[m_levels["bank"]][m_commands["PIMPRE"]] = m_powers[m_levels["bank"]][m_commands["PRE"]];
      m_powers[m_levels["bank"]][m_commands["RD64"]] = [this] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk){
        #define SZ_BITS(x) sizeof(x)*8
        uint8_t rd_data[] = {
            0, 0, 0, 0,  1, 1, 1, 1,
        };
        auto ch = addr_vec[node->m_spec->m_levels("channel")];
        size_t ba = addr_vec[node->m_spec->m_levels("bank")];
        size_t bg = addr_vec[node->m_spec->m_levels("bankgroup")];
        size_t ra = addr_vec[node->m_spec->m_levels("rank")];
        size_t ro = addr_vec[node->m_spec->m_levels("row")];
        // node->m_spec->m_drampower_pattern[ch].push_back({(DRAMPower::timestamp_t)clk, DRAMPower::CmdType::RD,  {ba, bg, ra, ro}, rd_data, SZ_BITS(rd_data)});
        m_drampower_model[ch]->doCoreInterfaceCommand(DRAMPower::Command((DRAMPower::timestamp_t)clk, DRAMPower::CmdType::RD,  {ba, bg, ra, ro}, rd_data, SZ_BITS(rd_data)));
        #undef SZ_BITS
      };
      m_powers[m_levels["bank"]][m_commands["PIMRD"]] = m_powers[m_levels["bank"]][m_commands["RD64"]];
      m_powers[m_levels["bank"]][m_commands["PIMLD"]] = [this] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk){ 
        if (node->m_pauseable_task_id != -1 && node->m_pauseable_task_end_at == -1)// means it is a resume, return
          return;
        #define SZ_BITS(x) sizeof(x)*8
        uint8_t rd_data[] = {
            0, 0, 0, 0,  1, 1, 1, 1,
        };
        auto ch = addr_vec[node->m_spec->m_levels("channel")];
        size_t ba = addr_vec[node->m_spec->m_levels("bank")];
        size_t bg = addr_vec[node->m_spec->m_levels("bankgroup")];
        size_t ra = addr_vec[node->m_spec->m_levels("rank")];
        size_t ro = addr_vec[node->m_spec->m_levels("row")];
        for (int i = 0; i < (m_timing_vals("nPTL") + m_timing_vals("nBL64") - 1) / m_timing_vals("nBL64"); i ++)
          m_drampower_model[ch]->doCoreInterfaceCommand(DRAMPower::Command((DRAMPower::timestamp_t)clk + i * m_timing_vals("nBL64"), DRAMPower::CmdType::RD,  {ba, bg, ra, ro}, rd_data, SZ_BITS(rd_data)));
        #undef SZ_BITS
      };
      m_powers[m_levels["bank"]][m_commands["WR64"]] = [this] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk){
        #define SZ_BITS(x) sizeof(x)*8
        uint8_t rd_data[] = {
            0, 0, 0, 0,  1, 1, 1, 1,
        };
        auto ch = addr_vec[node->m_spec->m_levels("channel")];
        size_t ba = addr_vec[node->m_spec->m_levels("bank")];
        size_t bg = addr_vec[node->m_spec->m_levels("bankgroup")];
        size_t ra = addr_vec[node->m_spec->m_levels("rank")];
        size_t ro = addr_vec[node->m_spec->m_levels("row")];
        // node->m_spec->m_drampower_pattern[ch].push_back({(DRAMPower::timestamp_t)clk, DRAMPower::CmdType::WR,  {ba, bg, ra, ro}, rd_data, SZ_BITS(rd_data)});
        m_drampower_model[ch]->doCoreInterfaceCommand(DRAMPower::Command((DRAMPower::timestamp_t)clk, DRAMPower::CmdType::WR,  {ba, bg, ra, ro}, rd_data, SZ_BITS(rd_data)));
        #undef SZ_BITS
      };
      m_powers[m_levels["bank"]][m_commands["PIMWR"]] = m_powers[m_levels["bank"]][m_commands["WR64"]];
      m_powers[m_levels["bank"]][m_commands["PIMST"]] = [this] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk){ 
        if (node->m_pauseable_task_id != -1 && node->m_pauseable_task_end_at == -1)// means it is a resume, return
          return;
        #define SZ_BITS(x) sizeof(x)*8
        uint8_t rd_data[] = {
            0, 0, 0, 0,  1, 1, 1, 1,
        };
        auto ch = addr_vec[node->m_spec->m_levels("channel")];
        size_t ba = addr_vec[node->m_spec->m_levels("bank")];
        size_t bg = addr_vec[node->m_spec->m_levels("bankgroup")];
        size_t ra = addr_vec[node->m_spec->m_levels("rank")];
        size_t ro = addr_vec[node->m_spec->m_levels("row")];
        for (int i = 0; i < (m_timing_vals("nPTL") + m_timing_vals("nBL64") - 1) / m_timing_vals("nBL64"); i ++)
          // node->m_spec->m_drampower_pattern[ch].push_back({(DRAMPower::timestamp_t)clk + i * m_timing_vals("nBL64"), DRAMPower::CmdType::WR,  {ba, bg, ra, ro}, rd_data, SZ_BITS(rd_data)});
          m_drampower_model[ch]->doCoreInterfaceCommand(DRAMPower::Command((DRAMPower::timestamp_t)clk + i * m_timing_vals("nBL64"), DRAMPower::CmdType::WR,  {ba, bg, ra, ro}, rd_data, SZ_BITS(rd_data)));
        #undef SZ_BITS
      };
      m_powers[m_levels["bank"]][m_commands["RD64A"]] = [this] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk){
        #define SZ_BITS(x) sizeof(x)*8
        uint8_t rd_data[] = {
            0, 0, 0, 0,  1, 1, 1, 1,
        };
        auto ch = addr_vec[node->m_spec->m_levels("channel")];
        size_t ba = addr_vec[node->m_spec->m_levels("bank")];
        size_t bg = addr_vec[node->m_spec->m_levels("bankgroup")];
        size_t ra = addr_vec[node->m_spec->m_levels("rank")];
        size_t ro = addr_vec[node->m_spec->m_levels("row")];
        // node->m_spec->m_drampower_pattern[ch].push_back({(DRAMPower::timestamp_t)clk, DRAMPower::CmdType::RDA,  {ba, bg, ra, ro}, rd_data, SZ_BITS(rd_data)});
        m_drampower_model[ch]->doCoreInterfaceCommand(DRAMPower::Command((DRAMPower::timestamp_t)clk, DRAMPower::CmdType::RDA,  {ba, bg, ra, ro}, rd_data, SZ_BITS(rd_data)));
        #undef SZ_BITS
      };
      m_powers[m_levels["bank"]][m_commands["WR64A"]] = [this] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk){
        #define SZ_BITS(x) sizeof(x)*8
        uint8_t rd_data[] = {
            0, 0, 0, 0,  1, 1, 1, 1,
        };
        auto ch = addr_vec[node->m_spec->m_levels("channel")];
        size_t ba = addr_vec[node->m_spec->m_levels("bank")];
        size_t bg = addr_vec[node->m_spec->m_levels("bankgroup")];
        size_t ra = addr_vec[node->m_spec->m_levels("rank")];
        size_t ro = addr_vec[node->m_spec->m_levels("row")];
        // node->m_spec->m_drampower_pattern[ch].push_back({(DRAMPower::timestamp_t)clk, DRAMPower::CmdType::WRA,  {ba, bg, ra, ro}, rd_data, SZ_BITS(rd_data)});
        m_drampower_model[ch]->doCoreInterfaceCommand(DRAMPower::Command((DRAMPower::timestamp_t)clk, DRAMPower::CmdType::WRA,  {ba, bg, ra, ro}, rd_data, SZ_BITS(rd_data)));
        #undef SZ_BITS
      };

      m_powers[m_levels["rank"]][m_commands["REFpb"]] = [this] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk){
        auto ch = addr_vec[node->m_spec->m_levels("channel")];
        size_t ba = addr_vec[node->m_spec->m_levels("bank")];
        size_t bg = addr_vec[node->m_spec->m_levels("bankgroup")];
        size_t ra = addr_vec[node->m_spec->m_levels("rank")];
        size_t ro = addr_vec[node->m_spec->m_levels("row")];
        // node->m_spec->m_drampower_pattern[ch].push_back({(DRAMPower::timestamp_t)clk, DRAMPower::CmdType::REFB,  {ba, bg, ra, ro}});
        m_drampower_model[ch]->doCoreInterfaceCommand(DRAMPower::Command((DRAMPower::timestamp_t)clk, DRAMPower::CmdType::REFB,  {ba, bg, ra, ro}));
      };
      m_powers[m_levels["rank"]][m_commands["REFab"]] = [this] (Node* node, int cmd, const AddrVec_t& addr_vec, Clk_t clk){
        auto ch = addr_vec[node->m_spec->m_levels("channel")];
        size_t ba = addr_vec[node->m_spec->m_levels("bank")];
        size_t bg = addr_vec[node->m_spec->m_levels("bankgroup")];
        size_t ra = addr_vec[node->m_spec->m_levels("rank")];
        size_t ro = addr_vec[node->m_spec->m_levels("row")];
        // node->m_spec->m_drampower_pattern[ch].push_back({(DRAMPower::timestamp_t)clk, DRAMPower::CmdType::REFA,  {ba, bg, ra, ro}});
        m_drampower_model[ch]->doCoreInterfaceCommand(DRAMPower::Command((DRAMPower::timestamp_t)clk, DRAMPower::CmdType::REFA,  {ba, bg, ra, ro}));
      };


      // register stats
      register_stat(s_total_core_energy).name("total_core_energy");
      register_stat(s_total_intf_energy).name("total_intf_energy");
      register_stat(s_total_energy).name("total_energy");
    }


    void create_nodes() {
      int num_channels = m_organization.count[m_levels["channel"]];
      for (int i = 0; i < num_channels; i++) {
        Node* channel = new Node(this, nullptr, 0, i);
        m_channels.push_back(channel);
      }
    };

    int vec2bankid(const AddrVec_t& addr_vec) override { // ch ra bg ba 
      int idx = 0;
      //idx += addr_vec[m_levels["channel"]];
      //idx *= m_organization.count[m_levels["rank"]];
      idx += addr_vec[m_levels["rank"]];
      idx *= m_organization.count[m_levels["bankgroup"]];
      idx += addr_vec[m_levels["bankgroup"]];
      idx *= m_organization.count[m_levels["bank"]];
      idx += addr_vec[m_levels["bank"]];
      return idx;
    }
    std::tuple<int, int, int> & bankid2vec(const int bank_idx) override{
      static std::tuple<int, int, int> result;
      int ra = bank_idx / (m_organization.count[m_levels["bankgroup"]] * m_organization.count[m_levels["bank"]]);
      int bg = (bank_idx % (m_organization.count[m_levels["bankgroup"]] * m_organization.count[m_levels["bank"]])) / m_organization.count[m_levels["bank"]];
      int ba = bank_idx % m_organization.count[m_levels["bank"]];
      result = std::make_tuple(ra, bg, ba);
      return result;
    }
    bool is_pim_mode(const AddrVec_t& addr_vec) override {
      //int channel_id = addr_vec[m_levels["channel"]];
      //int bank_id = vec2bankid(addr_vec);
      //return m_bank_mode[channel_id][bank_id] == BANKMODE::PIM_MODE;
      return m_channels[addr_vec[m_levels["channel"]]]->is_pim_mode(addr_vec);
    }

    void set_pim_finish(const AddrVec_t& addr_vec){
      //int channel_id = addr_vec[m_levels["channel"]];
      //int bank_id = vec2bankid(addr_vec);
      //m_bank_mode[channel_id][bank_id] = BANKMODE::DRAM_MODE;
      m_channels[addr_vec[m_levels["channel"]]]->set_pim_finish(addr_vec, m_clk);
    }

    void set_pim_mode(const AddrVec_t& addr_vec){
      //int channel_id = addr_vec[m_levels["channel"]];
      //int bank_id = vec2bankid(addr_vec);
      //m_bank_mode[channel_id][bank_id] = BANKMODE::DRAM_MODE;
      // std::stringstream ss;
      // for (auto &av: addr_vec){
      //   ss << av << " ";
      // }
      //std::cout << "set_pim_mode: " << ss.str() << std::endl;
      m_channels[addr_vec[m_levels["channel"]]]->set_pim_mode(addr_vec);
    }
    bool have_paused_req(const AddrVec_t& addr_vec) override{
      return m_channels[addr_vec[m_levels["channel"]]]->have_paused_req(addr_vec, m_clk);
    }
    int get_paused_req_id(const AddrVec_t& addr_vec) override{
      return m_channels[addr_vec[m_levels["channel"]]]->get_paused_req_id(addr_vec, m_clk);
    }
    int get_paused_req_row(const AddrVec_t& addr_vec) override{
      return m_channels[addr_vec[m_levels["channel"]]]->get_paused_req_row(addr_vec, m_clk);
    }
  
    void clear_stats() override{
      for (auto& ch : m_channels) ch->clear_stats();
      if (!m_drampower_enable) return;   // no power model to reset

      int num_channels = m_organization.count[m_levels["channel"]];
      int num_ranks = m_organization.count[m_levels["rank"]];

      for (int i = 0; i < num_channels; i ++){
        delete m_drampower_model[i];
        m_drampower_model[i] = new DRAMPower::LPDDR5(DRAMPower::MemSpecLPDDR5::from_memspec(*m_dramutil_memspec));
      }
    }
  
    void finalize() override{
      for (auto& ch : m_channels) ch->finalize(m_clk);
      for (auto& ch : m_channels) ch->get_average_idle_cycle();
      for (int i = 0; i < m_channels.size(); i++){
        s_average_idle_cycle[i] = m_channels[i]->m_average_idle_cycle;
        s_average_idle_cycle_usable[i] = m_channels[i]->m_average_idle_cycle_usable;
        s_average_data_tx_cycle[i] = m_channels[i]->m_average_data_tx_cycle;
      }
      if (!m_drampower_enable)
        return;

      int num_channels = m_organization.count[m_levels["channel"]];
      s_total_core_energy = 0;
      s_total_intf_energy = 0;
      s_total_energy = 0;
      for (int ch = 0; ch < num_channels; ch++) {
        m_drampower_model[ch]->doCoreInterfaceCommand(DRAMPower::Command((DRAMPower::timestamp_t)m_clk, DRAMPower::CmdType::END_OF_SIMULATION));
        s_total_core_energy += m_drampower_model[ch]->calcCoreEnergy(m_drampower_model[ch]->getLastCommandTime()).total();
        s_total_intf_energy += m_drampower_model[ch]->calcInterfaceEnergy(m_drampower_model[ch]->getLastCommandTime()).total();
        s_total_energy += m_drampower_model[ch]->getTotalEnergy(m_drampower_model[ch]->getLastCommandTime());
      }
    }


  
    bool busy() override{
      for (auto& ch : m_channels) if (ch->busy(m_clk)) return true;
      return false;
    }
  };


    
}        // namespace Ramulator
