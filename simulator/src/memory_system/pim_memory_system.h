#ifndef     RAMULATOR_PIMMEMORYSYSTEM_MEMORY_H
#define     RAMULATOR_PIMMEMORYSYSTEM_MEMORY_H

#include "memory_system/memory_system.h"
#include "dram/dram.h"

namespace Ramulator {

class IPIMMemorySystem : public IMemorySystem {
  RAMULATOR_REGISTER_INTERFACE(IPIMMemorySystem, "PIMMemorySystem", "PIM Memory system interface (e.g., communicates between processor and memory controller).")
  public:
    //virtual IPIMDRAM* get_dram() { return nullptr; }
};

}        // namespace Ramulator


#endif   // RAMULATOR_PIMMEMORYSYSTEM_MEMORY_H