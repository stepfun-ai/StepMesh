// Host-only test. No CUDA, libtorch or network required.
#include "ps/internal/af_route.h"

#include <cassert>
#include <iostream>
#include <tuple>
#include <vector>

using Event = std::tuple<size_t, int, bool, size_t, int>;
static std::vector<Event> messages(const ps::AFRoute& route) {
  std::vector<Event> result;
  std::vector<int> replies(route.fields());
  route.ForEach([&](size_t field, int dst, bool push, size_t slot, int cmd) {
    result.emplace_back(field, dst, push, slot, cmd);
    ++replies.at(field);
  });
  for (int count : replies) assert(count == route.peers());
  return result;
}

static void invalid(int n, size_t p, size_t q, std::optional<int> dst, bool split) {
  try {
    ps::AFRoute route(n, p, q, dst, split);
    (void)route;
    assert(false);
  } catch (const std::invalid_argument&) {
  }
}

int main() {
  for (int dst = 0; dst < 16; ++dst) {
    ps::AFRoute route(16, 2, 2, dst, false);
    assert(route.peers() == 1);
    assert(messages(route) == std::vector<Event>({
        {0, dst, true, 0, ps::AF_FLAG_BATCH_START},
        {1, dst, true, 1, ps::AF_FLAG_BATCH_MIDDLE},
        {2, dst, false, 0, ps::AF_FLAG_BATCH_MIDDLE},
        {3, dst, false, 1, ps::AF_FLAG_BATCH_END}}));
  }
  ps::AFRoute broadcast(2, 1, 4, std::nullopt, false);
  assert(messages(broadcast) == std::vector<Event>({
      {0, 0, true, 0, 1}, {0, 1, true, 0, 1},
      {1, 0, false, 0, 2}, {1, 1, false, 2, 2},
      {2, 0, false, 1, 3}, {2, 1, false, 3, 3}}));
  ps::AFRoute split(16, 16, 16, std::nullopt, true);
  const auto batch = messages(split);
  assert(batch.size() == 32 && split.peers() == 16 && split.fields() == 2);
  for (int i = 0; i < 16; ++i) {
    assert(batch[i] == Event(0, i, true, i, 1));
    assert(batch[i + 16] == Event(1, i, false, i, 3));
  }
  invalid(16, 1, 1, -1, false);
  invalid(16, 1, 1, 16, false);
  invalid(16, 16, 16, 0, true);
  invalid(16, 15, 16, std::nullopt, true);
  invalid(16, 1, 15, std::nullopt, false);
  invalid(16, 0, 1, 1, false);
  invalid(16, 1, 0, 1, false);
  invalid(0, 1, 1, std::nullopt, false);
  std::cout << "PASS: directed ranks 0..15, batch framing, response counts, "
               "broadcast, sharded and invalid routes\n";
}
