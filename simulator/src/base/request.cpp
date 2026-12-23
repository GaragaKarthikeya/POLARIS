#include "base/request.h"

namespace Ramulator {

Request::Request(Addr_t addr, int type): addr(addr), type_id(type), vaddr(addr) {};

Request::Request(AddrVec_t addr_vec, int type): addr_vec(addr_vec), type_id(type), vaddr(addr) {};

Request::Request(Addr_t addr, int type, int source_id, std::function<void(Request&)> callback):
addr(addr), type_id(type), source_id(source_id), callback(callback), vaddr(addr) {};

}        // namespace Ramulator

