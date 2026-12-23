#include "memory_system/memory_system.h"
#include "translation/translation.h"
#include "dram_controller/pim_controller.h"
#include "addr_mapper/addr_mapper.h"
#include "dram/pim_dram.h"

namespace Ramulator {

class PIMDRAMSystem final : public IMemorySystem, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IMemorySystem, PIMDRAMSystem, "PIMDRAMSystem", "A PIM DRAM-based memory system.");

  protected:
    Clk_t m_clk = 0;
    IPIMDRAM*  m_dram;
    IAddrMapper*  m_addr_mapper;
    std::vector<IPIMDRAMController*> m_controllers;

  public:
    int s_num_read_requests = 0;
    int s_num_write_requests = 0;
    int s_num_other_requests = 0;

    std::vector<bool> m_retry_flag;


  public:
    void init() override { 
      // Create device (a top-level node wrapping all channel nodes)
      m_dram = create_child_ifce<IPIMDRAM>();
      m_addr_mapper = create_child_ifce<IAddrMapper>();

      int num_channels = m_dram->get_level_size("channel");   

      // Create memory controllers
      for (int i = 0; i < num_channels; i++) {
        IPIMDRAMController* controller = create_child_ifce<IPIMDRAMController>();
        controller->m_impl->set_id(fmt::format("Channel {}", i));
        controller->m_channel_id = i;
        m_controllers.push_back(controller);
      }
      m_retry_flag.resize(num_channels, false);

      m_clock_ratio = param<uint>("clock_ratio").required();

      register_stat(m_clk).name("memory_system_cycles");
      register_stat(s_num_read_requests).name("total_num_read_requests");
      register_stat(s_num_write_requests).name("total_num_write_requests");
      register_stat(s_num_other_requests).name("total_num_other_requests");
    };

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override { }

    bool send(Request req) override {
      bool is_success = false;
      if (req.type_id == Request::Type::PIMBarrier)
      {
        bool is_retry = std::any_of(m_retry_flag.begin(), m_retry_flag.end(), [](bool flag) { return flag; });
        is_success = true;
        for (int i = 0; i < m_controllers.size(); i++)
        {
          if (! is_retry || m_retry_flag[i])
          {
            bool sent = m_controllers[i]->send(req);
            is_success &= sent;
            m_retry_flag[i] = !sent;
          }
        }
      }
      else{
        if (req.type_id == Request::Type::Read || req.type_id == Request::Type::Write){
          m_addr_mapper->apply(req);
        }
        int channel_id = req.addr_vec[0];
        is_success = m_controllers[channel_id]->send(req);
      }

      if (is_success) {
        switch (req.type_id) {
          case Request::Type::Read: {
            s_num_read_requests++;
            break;
          }
          case Request::Type::Write: {
            s_num_write_requests++;
            break;
          }
          default: {
            s_num_other_requests++;
            break;
          }
        }
      }

      return is_success;
    };
    
    void tick() override {
      m_clk++;
      m_dram->tick();
      for (auto controller : m_controllers) {
        controller->tick();
      }
    };

    float get_tCK() override {
      return m_dram->m_timing_vals("tCK_ps") / 1000.0f;
    }

    void clear_stats() override{
      for (auto ctrl: m_controllers) ctrl->clear_stats();
      m_dram->clear_stats();
      s_num_read_requests = 0;
      s_num_write_requests = 0;
      s_num_other_requests = 0;
    }

    // const SpecDef& get_supported_requests() override {
    //   return m_dram->m_requests;
    // };
};
  
}   // namespace 

