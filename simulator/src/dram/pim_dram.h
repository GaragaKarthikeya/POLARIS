#ifndef RAMULATOR_DRAM_PIM_DRAM_H
#define RAMULATOR_DRAM_PIM_DRAM_H

#include <string>
#include <vector>
#include <map>
#include <functional>

#include "dram/dram.h"

namespace Ramulator {

class IPIMDRAM : public IDRAM {
  RAMULATOR_REGISTER_INTERFACE(IPIMDRAM, "PIMDRAM", "PIM Device Model Interface")

 
  /************************************************
   *            PIM management
   ***********************************************/
  public:
    enum BANKMODE: int{
      PIM_MODE = 0,
      DRAM_MODE = 1,
    };

    int m_pim_bitwidth = 64;
    //std::vector<std::vector<BANKMODE>> m_bank_mode;
    //std::vector<bool> s_pim_mode;             // Whether the device is in PIM mode
    
    //std::vector<int> s_pim_task_counter; // counter for current pim task processed data volumn
    //std::vector<int> s_pim_task_idx;  // pointer to the pim task id of each bank
    //std::vector<Clk_t> s_pim_task_start_time; // current pim task period between PIMLC and PIMPS

    //std::vector<int> m_pim_task_length; // defined by input file, is the pim task lengths

  /************************************************
   *          Device Behavior Interface
   ***********************************************/   
  public:
    
    /**
     * @brief   Issues a command with its address to the device.
     * @details
     * Issues the given command with its address to the device. This function should then update
     * the states of involved nodes in the device hierarchy and their timing information.
     * 
     */
    virtual void issue_command(int command, const AddrVec_t& addr_vec) = 0;
    virtual void issue_command(int command, const std::vector<AddrVec_t>& addr_vecs) {};

    virtual bool is_pim_mode(const AddrVec_t& addr_vec) = 0;
    virtual void set_pim_finish(const AddrVec_t& addr_vec) = 0;
    virtual void set_pim_mode(const AddrVec_t& addr_vec) = 0;
    virtual int vec2bankid(const AddrVec_t& addr_vec) = 0;
    virtual std::tuple<int, int, int> & bankid2vec(const int bank_idx) = 0;
    virtual bool have_paused_req(const AddrVec_t& addr_vec) = 0;
    virtual int get_paused_req_id(const AddrVec_t& addr_vec) = 0;
    virtual int get_paused_req_row(const AddrVec_t& addr_vec) = 0;
    virtual void clear_stats(){}
    virtual bool busy(){ return false;}

  /************************************************
   *       Who holds a command back (asm_counters)
   ***********************************************/
  public:
    enum Blocker: int { NOBODY = 0, BY_PIM = 1, BY_OTHERS = 2 };
    bool m_track_blocker = false;    // Remember who set the earliest issue time of each command
    int m_issuer = BY_OTHERS;        // Who issues the current command

    /**
     * @brief   Returns who keeps this command from being issued in this cycle.
     */
    virtual int blocked_by(int command, const AddrVec_t& addr_vec) { return NOBODY; }
};

}        // namespace Ramulator

#endif   // RAMULATOR_DRAM_DRAM_H

