// Copyright (c) StepMesh contributors.
#ifndef PS_INTERNAL_AF_ROUTE_H_
#define PS_INTERNAL_AF_ROUTE_H_

#include <cstddef>
#include <optional>
#include <stdexcept>

namespace ps {

enum {
  AF_FLAG_BATCH_START = 1,
  AF_FLAG_BATCH_MIDDLE = 2,
  AF_FLAG_BATCH_END = 3,
};

// One timestamp per field. Each addressed server sees one complete batch
// and contributes one response to each timestamp, including push ACKs.
class AFRoute {
 public:
  AFRoute(int servers, size_t pushes, size_t pulls,
          std::optional<int> server_rank, bool sharded)
      : first_(server_rank.value_or(0)),
        peers_(server_rank ? 1 : servers),
        sharded_(sharded) {
    if (servers <= 0 || first_ < 0 || first_ >= servers)
      throw std::invalid_argument("server_rank outside the StepMesh group");
    if (sharded && server_rank)
      throw std::invalid_argument("sharded and server_rank are mutually exclusive");
    if (sharded && (pushes != static_cast<size_t>(servers) || pulls != pushes))
      throw std::invalid_argument("sharded requires one push and pull per server");
    if ((server_rank || sharded) && (!pushes || !pulls))
      throw std::invalid_argument("directed requests need both inputs and outputs");
    if ((!pushes && !pulls) || pulls % peers_ != 0)
      throw std::invalid_argument("invalid push/pull batch size");
    pushes_ = sharded ? 1 : pushes;
    pulls_ = pulls / peers_;
  }

  int peers() const { return peers_; }
  size_t fields() const { return pushes_ + pulls_; }

  // Arguments: field timestamp index, physical server group rank, push flag,
  // index in the corresponding tensor list, batch framing command.
  template <typename Emit>
  void ForEach(Emit emit) const {
    for (size_t field = 0; field < fields(); ++field) {
      int cmd = AF_FLAG_BATCH_MIDDLE;
      if (fields() == 1) cmd = 0;
      else if (field == 0) cmd = AF_FLAG_BATCH_START;
      else if (field + 1 == fields()) cmd = AF_FLAG_BATCH_END;
      const bool push = field < pushes_;
      for (int peer = 0; peer < peers_; ++peer) {
        const size_t index = push ? (sharded_ ? peer : field)
                                  : peer * pulls_ + (field - pushes_);
        emit(field, first_ + peer, push, index, cmd);
      }
    }
  }

 private:
  int first_;
  int peers_;
  bool sharded_;
  size_t pushes_;
  size_t pulls_;
};

}  // namespace ps
#endif  // PS_INTERNAL_AF_ROUTE_H_
