#include <filesystem>
#include <iostream>
#include <fstream>

#include <spdlog/spdlog.h>

#include "base/exception.h"
#include "base/utils.h"
#include "frontend/impl/processor/Concurrent_CPUPIM/pim_core.h"
#include "frontend/impl/processor/Concurrent_CPUPIM/llc.h"

namespace Ramulator
{

  namespace fs = std::filesystem;

  CCPPIMCore::Trace::Trace(std::string file_path_str)
  {
    fs::path trace_path(file_path_str);
    if (!fs::exists(trace_path))
    {
      throw ConfigurationError("Trace {} does not exist!", file_path_str);
    }

    std::ifstream trace_file(trace_path);
    if (!trace_file.is_open())
    {
      throw ConfigurationError("Trace {} cannot be opened!", file_path_str);
    }

    int row_index = 0;
    std::string line;
    while (std::getline(trace_file, line))
    {
      std::vector<std::string> tokens;
      tokenize(tokens, line, " ");

      int num_tokens = tokens.size();
      if (num_tokens != 7 & num_tokens != 8 & num_tokens != 2)
      {
        throw ConfigurationError("Trace {} format invalid! row: {}, line: {}", file_path_str, row_index, line);
      }
      row_index++;

      //Read Write:
      //  W/R: directly write/read
      //  WB: broadcastly write register
      //  WR: write register
      //  SR: store from register
      //Compute:
      //  T: Long Task, unsynchronized
      //  L/S: Short Task, synchronized, unpauseable
      //  LP/SP: Short Task, synchronized, pausable (reuse the L/S)
      //Barrier: B

      int inst_type = Request::Type::Read;
      int data_size = -1;
      AddrVec_t addr = {};
      if (tokens[0] == "R" || tokens[0] == "W" || tokens[0] == "WB" || tokens[0] == "WR" || tokens[0] == "RR" || tokens[0] == "SR" || tokens[0] == "LR" || tokens[0] == "L" || tokens[0] == "S"){
        if (num_tokens != 7)
        {
          throw ConfigurationError("Trace {} format invalid! row: {}, line: {}", file_path_str, row_index, line);
        }
        int ch = std::stoi(tokens[1]);
        int ra = std::stoi(tokens[2]);
        int ba = std::stoi(tokens[3]);
        int bg = std::stoi(tokens[4]);
        int ro = std::stoi(tokens[5]);
        int co = std::stoi(tokens[6]);
        if (tokens[0] == "R")
        {
          inst_type = Request::Type::PIMRead;
        }
        else if (tokens[0] == "W")
        {
          inst_type = Request::Type::PIMWrite;
        }
        else if (tokens[0] == "L")
        {
          inst_type = Request::Type::PIMLoad;
        }
        else if (tokens[0] == "S")
        {
          inst_type = Request::Type::PIMStore;
        }
        else if (tokens[0] == "WB"){
          inst_type = Request::Type::PIMBroadcastReg;
        }
        else if (tokens[0] == "WR"){
          inst_type = Request::Type::PIMWriteReg;
        }
        else if (tokens[0] == "SR"){
          inst_type = Request::Type::PIMStoreReg;
        }
        else if (tokens[0] == "RR"){
          inst_type = Request::Type::PIMReadReg;
        }
        else if (tokens[0] == "LR"){
          inst_type = Request::Type::PIMLoadReg;
        }
        addr = {ch, ra, ba, bg, ro, co};
      }
      else if (tokens[0] == "T")
      {
        if (num_tokens != 8)
        {
          throw ConfigurationError("Trace {} format invalid! row: {}, line: {}", file_path_str, row_index, line);
        }
        data_size = std::stoi(tokens[1]);
        int ch = std::stoi(tokens[2]);
        int ra = std::stoi(tokens[3]);
        int ba = std::stoi(tokens[4]);
        int bg = std::stoi(tokens[5]);
        int ro = std::stoi(tokens[6]);
        int co = std::stoi(tokens[7]);
        addr = {ch, ra, ba, bg, ro, co};
        inst_type = Request::Type::PIMTask;
      }
      else if (tokens[0] == "B")
      {
        inst_type = Request::Type::PIMBarrier;
      }
      else
      {
        throw ConfigurationError("Trace {} format invalid! row: {}, line: {}", file_path_str, row_index, line);
      }
      m_trace.push_back({inst_type, data_size, addr});
    }

    trace_file.close();
    m_trace_length = m_trace.size();
  }

  const CCPPIMCore::Trace::Inst &CCPPIMCore::Trace::get_next_inst()
  {
    const Inst &inst = m_trace[m_curr_trace_idx];
    m_curr_trace_idx = (m_curr_trace_idx + 1) % m_trace_length;
    return inst;
  }

  CCPPIMCore::CCPPIMCore(int id, std::string trace_path, int iteration) : m_id(id), m_trace(trace_path), m_iteration(iteration)
  {
    // Fetch the instructions and addresses for tick 0
    auto inst = m_trace.get_next_inst();
    m_inst_type = inst.type;
    m_data_size = inst.data_size;
    m_addr = inst.addr;
  }



  void CCPPIMCore::tick()
  {
    m_clk++;

    if (!s_started){
      return;
    }

    if (s_trace_finished)
    {
      return; 
    }

    if (m_inst_type == Request::Type::PIMTask)
    {
      Request request(m_data_size, m_inst_type);
      request.addr_vec = m_addr;
      if (!m_memory_system->send(request))
      {
        return;
      }
    }
    else
    {
      // std::stringstream ss;
      // for (int i = 0; i < m_addr.size(); i++) {
      //   ss << m_addr[i] << " ";
      // }
      //printf("[PIM core %d] Sending request: (%d) %s\n", m_clk, m_inst_type, ss.str().c_str());
      Request request(m_addr, m_inst_type);
      if (!m_memory_system->send(request))
      {
        return;
      }
    }

    auto inst = m_trace.get_next_inst();
    if (m_trace.m_curr_trace_idx == 0){
      m_iteration_counter ++;
      // printf("m_iteration_counter %d %d\n", m_iteration_counter, m_iteration);
      if (m_iteration_counter >= m_iteration){
        s_trace_finished = true;
        s_cycle_trace_finished = m_clk;
        return;
      }
    }
    m_inst_type = inst.type;
    m_data_size = inst.data_size;
    m_addr = inst.addr;
  }
   bool CCPPIMCore::is_finished()
   {
    return s_trace_finished;
   }


} // namespace Ramulator
