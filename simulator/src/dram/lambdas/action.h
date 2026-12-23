#ifndef RAMULATOR_DRAM_LAMBDAS_ACTION_H
#define RAMULATOR_DRAM_LAMBDAS_ACTION_H

#include <spdlog/spdlog.h>

#include "dram/node.h"

namespace Ramulator {
namespace Lambdas {

template<class>
inline constexpr bool false_v = false;

namespace Action {
namespace Bank {
  template <class T>
  void ACT(typename T::Node* node, int cmd, int target_id, Clk_t clk) {
    node->m_state = T::m_states["Opened"];
    node->m_row_state[target_id] = T::m_states["Opened"];
  };

  template <class T>
  void PRE(typename T::Node* node, int cmd, int target_id, Clk_t clk) {
    node->m_state = T::m_states["Closed"];
    node->m_row_state.clear();
  };

  template <class T>
  void VRR(typename T::Node* node, int cmd, int target_id, Clk_t clk) {
    node->m_state = T::m_states["Refreshing"];
  };

  template <class T>
  void VRR_end(typename T::Node* node, int cmd, int target_id, Clk_t clk) {
    node->m_state = T::m_states["Closed"];
  };

  template <class T>
  void PIMCompute(typename T::Node* node, int cmd, int target_id, Clk_t clk){
    node->m_state = T::m_states["PIM"];
    //   if (node->m_node_id == 0 && node->m_parent_node->m_node_id == 0 && node->m_parent_node->m_parent_node->m_node_id == 0&& node->m_parent_node->m_parent_node->m_parent_node->m_node_id == 0)
    //   printf("current state: %d %d %d %d\n", node->m_pauseable_task_begin_at, node->m_pauseable_task_end_at, node->m_pauseable_task_id, node->m_pauseable_task_finished_cycle);
    node->m_pauseable_task_begin_at = clk;
    if (node->m_pauseable_task_id != -1 && node->m_pauseable_task_end_at == -1){ // means it is a resume, we do not check meta, please ensure that the taks and address is right.
      node->m_pauseable_task_end_at = clk + node->m_spec->m_timing_vals("nPTL") - node->m_pauseable_task_finished_cycle;
    }
    else{
      node->m_pauseable_task_end_at = clk + node->m_spec->m_timing_vals("nPTL");
      node->m_pauseable_task_id = cmd;
      node->m_pauseable_task_row = target_id;
    }
  }
  template <class T>
  void PIMPause(typename T::Node* node, int cmd, int target_id, Clk_t clk){
    node->m_state = T::m_states["Opened"];
    // check whether it is already finished
    if (clk + node->m_spec->m_timing_vals("nCCD") >= node->m_pauseable_task_end_at){
      node->m_pauseable_task_id = -1;
      node->m_pauseable_task_finished_cycle = 0;
    }
    else{// save current state
      Clk_t already_finish_cycles = clk - node->m_pauseable_task_begin_at;
      int bursts = (already_finish_cycles + node->m_spec->m_timing_vals("nCCD") - 1) / node->m_spec->m_timing_vals("nCCD");
      node->m_pauseable_task_finished_cycle += bursts * node->m_spec->m_timing_vals("nCCD");
      if (node->m_node_id == 0 && node->m_parent_node->m_node_id == 0 && node->m_parent_node->m_parent_node->m_node_id == 0&& node->m_parent_node->m_parent_node->m_parent_node->m_node_id == 0)
        printf("Task %d paused at %d, will be end at %d, finished cycle %d\n", node->m_pauseable_task_id, clk, node->m_pauseable_task_end_at, node->m_pauseable_task_finished_cycle);
    }
    node->m_pauseable_task_begin_at = -1;
    node->m_pauseable_task_end_at = -1;
  }

}       // namespace Bank

namespace BankGroup {
template <class T>
  void PREsb(typename T::Node* node, int cmd, int target_id, Clk_t clk) {
    for (auto bank : node->m_child_nodes) {
      if (bank->m_node_id == target_id) {
        bank->m_state = T::m_states["Closed"];
        bank->m_row_state.clear();
      }
    }
  };


  template <class T>
  void REFsb(typename T::Node* node, int cmd, int target_id, Clk_t clk) {
    for (auto bank : node->m_child_nodes) {
      if (bank->m_node_id == target_id) {
        bank->m_state = T::m_states["Refreshing"];
      }
    }
  }

  template <class T>
  void REFsb_end(typename T::Node* node, int cmd, int target_id, Clk_t clk) {
    for (auto bank : node->m_child_nodes) {
      if (bank->m_node_id == target_id) {
        bank->m_state = T::m_states["Closed"];
        bank->m_row_state.clear();
      }
    }
  }

  template <class T>
  void ACT(typename T::Node* node, int cmd, int target_id, Clk_t clk) {
    assert( (T::m_levels["bank"] - T::m_levels["channel"] == 2));
    for (auto bank : node->m_child_nodes) {
      bank->m_state = T::m_states["Opened"];
      bank->m_row_state[target_id] = T::m_states["Opened"];
    }
  };

  template <class T>
  void PRE(typename T::Node* node, int cmd, int target_id, Clk_t clk) {
      assert( (T::m_levels["bank"] - T::m_levels["channel"] == 2));
      for (auto bank : node->m_child_nodes) {
        bank->m_state = T::m_states["Closed"];
        bank->m_row_state.clear();
      }
  };

}       // namespace BankGroup


namespace Rank {
  template <class T>
  void PREab(typename T::Node* node, int cmd, int target_id, Clk_t clk) {
    if constexpr (T::m_levels["bank"] - T::m_levels["rank"] == 1) {
      for (auto bank : node->m_child_nodes) {
        bank->m_state = T::m_states["Closed"];
        bank->m_row_state.clear();
      }
    } else if constexpr (T::m_levels["bank"] - T::m_levels["rank"] == 2) {
      for (auto bg : node->m_child_nodes) {
        for (auto bank : bg->m_child_nodes) {
          bank->m_state = T::m_states["Closed"];
          bank->m_row_state.clear();
        }
      }
    } else {
      static_assert(
        false_v<T>, 
        "[Action::Rank] Unsupported organization. Please write your own PREab function."
      );
    }
  };

template <class T>
  void REFab(typename T::Node* node, int cmd, int target_id, Clk_t clk) {
    for (auto bg : node->m_child_nodes) {
      for (auto bank : bg->m_child_nodes) {
        bank->m_state = T::m_states["Refreshing"];
      }
    }
  };

  template <class T>
  void REFab_end(typename T::Node* node, int cmd, int target_id, Clk_t clk) {
    for (auto bg : node->m_child_nodes) {
      for (auto bank : bg->m_child_nodes) {
        bank->m_state = T::m_states["Closed"];
      }
    }
  };


  template <class T>
  void ACT(typename T::Node* node, int cmd, int target_id, Clk_t clk) {
   // assert(constexpr (T::m_levels["bank"] - T::m_levels["channel"] == 2));
    throw std::runtime_error("ACT is not supported for multi-bank commands!");
      for (auto bg : node->m_child_nodes) {
        for (auto bank : bg->m_child_nodes) {
          bank->m_state = T::m_states["Opened"];
          bank->m_row_state[target_id] = T::m_states["Opened"]; 
        }
      }
  };

  template <class T>
  void PRE(typename T::Node* node, int cmd, int target_id, Clk_t clk) {
      //assert(constexpr (T::m_levels["bank"] - T::m_levels["channel"] == 2));
    throw std::runtime_error("PRE is not supported for multi-bank commands!");
      for (auto bg : node->m_child_nodes) {
        for (auto bank : bg->m_child_nodes) {
          bank->m_state = T::m_states["Closed"];
          bank->m_row_state.clear();
        }
      }
  };



  }       // namespace Rank

namespace Channel {
  // TODO: Make these nicer...
  template <class T>
  void PREab(typename T::Node* node, int cmd, int target_id, Clk_t clk) {
    if constexpr (T::m_levels["bank"] - T::m_levels["channel"] == 2) {
      for (auto bg : node->m_child_nodes) {
        for (auto bank : bg->m_child_nodes) {
          bank->m_state = T::m_states["Closed"];
          bank->m_row_state.clear();
        }
      }
    } else if constexpr (T::m_levels["bank"] - T::m_levels["channel"] == 3) {
      for (auto pc : node->m_child_nodes) {
        for (auto bg : pc->m_child_nodes) {
          for (auto bank : bg->m_child_nodes) {
            bank->m_state = T::m_states["Closed"];
            bank->m_row_state.clear();
          }
        }
      }
    } else {
      static_assert(
        false_v<T>, 
        "[Action::Rank] Unsupported organization. Please write your own PREab function."
      );
    }
  };
}      // namespace Channel
}       // namespace Action
}       // namespace Lambdas
};      // namespace Ramulator

#endif  // RAMULATOR_DRAM_LAMBDAS_ACTION_H