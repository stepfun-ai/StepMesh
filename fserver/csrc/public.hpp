/* Copyright (c) 2025, StepFun Authors. All rights reserved. */
#include <execinfo.h>
#include <stdio.h>
#include <signal.h>
#include <unistd.h>
#include <immintrin.h>

#include <atomic>
#include <tuple>
#include <unordered_map>
#include <iostream>
#include <utility>
#include <string>
#include <vector>
#include <optional>
#include <limits>

#include <chrono>

#include "./util.hpp"

#ifndef PUBLIC_OPS_
#define PUBLIC_OPS_

using ps::Node;
using ps::AFTensorServer;
using ps::AFTensorWorker;
using ps::AFTensorMeta;
using ps::KeyTensorBatch;
using ps::KeyTensor;
using ps::Backend;

AFTensorServer* fserver_;
AFTensorWorker* fworker_;
Node::Role role_;
int gpu_ = 0;
int node_rank_ = 0;
int group_size_ = 1;
int instance_id_ = 0;
int num_worker_ = 1;
uint64_t worker_mask_ = 0x1;

std::mutex mu_;
uint64_t handler_counter_ = 0;
std::unordered_map<uint64_t, AFTensorMeta> meta_map_;
std::vector<std::deque<ServerDataBatch>> q_;
std::atomic<uint64_t> q_signal_;

void RequestHandler(const AFTensorMeta& req_meta, AFTensorServer* server) {
  std::vector<torch::Tensor> tensors;
  std::vector<uint64_t> keys;
  for (auto& t : req_meta.push_tensors) {
    tensors.emplace_back(std::move(t.val));
    keys.emplace_back(t.key);
  }
  {
    std::lock_guard<std::mutex> lock(mu_);
    meta_map_[handler_counter_] = req_meta;

    q_[req_meta.sender_rank].emplace_back(handler_counter_, std::move(tensors),
                                          keys);
    q_signal_.fetch_or(1 << req_meta.sender_rank);
    ++handler_counter_;
  }
}

std::vector<ServerDataBatch> get_batch() {
  int spin_max = 1000;
  int spin_count = 0;
  while (q_signal_.load() != worker_mask_) {
    if (spin_count < spin_max) {
      spin_count++;
    } else {
      spin_count = 0;
      _mm_pause();
    }
  }

  std::lock_guard<std::mutex> lock(mu_);
  std::vector<ServerDataBatch> res;

  uint64_t new_mask = worker_mask_;
  for (int i = 0; i < num_worker_; i++) {
    res.emplace_back(std::move(q_[i][0]));
    q_[i].pop_front();
    new_mask &= ~((q_[i].empty()) << i);
  }
  q_signal_.store(new_mask);
  return res;
}

void respond(std::vector<torch::Tensor>& tensors,
             uint64_t handler,
             bool need_event) {
  AFTensorMeta reqmeta;
  {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = meta_map_.find(handler);
    TORCH_CHECK(it != meta_map_.end(), "unknown or completed handler");
    const auto& pulls = it->second.pull_metas;
    TORCH_CHECK(tensors.size() == pulls.size(), "wrong response count");
    for (size_t i = 0; i < tensors.size(); ++i) {
      const auto& t = tensors[i];
      TORCH_CHECK(t.is_contiguous() && t.nbytes() == static_cast<size_t>(pulls[i].val_len),
                  "response must be contiguous and match pull buffer byte count");
      TORCH_CHECK(!t.is_cuda() || t.get_device() == gpu_, "wrong response GPU");
    }
    reqmeta = std::move(it->second);
    meta_map_.erase(it);
  }
  std::vector<KeyTensor> result;
  for (size_t i = 0; i < tensors.size(); ++i) {
    result.push_back({reqmeta.pull_tensors[i].key, std::move(tensors[i].detach())});
  }
  fserver_->Response(reqmeta, result, need_event);
}

void respond_vec(torch::Tensor& ret_buffer,
                 std::vector<torch::Tensor>& tensors_vec,
                 std::vector<uint64_t>& handler_vec) {
  PS_CHECK_EQ(tensors_vec.size(), handler_vec.size());
  for (size_t i = 0; i < handler_vec.size(); i++) {
    int64_t tensor_shape_0 = tensors_vec[i].size(0);
    std::vector<torch::Tensor> sliced_buffer_list = {
        ret_buffer.slice(0, 0, tensor_shape_0)
    };
    respond(sliced_buffer_list, handler_vec[i], i == 0);
  }
}

int push_pull(std::vector<torch::Tensor>& push_tensors,
              std::vector<uint64_t>& push_keys,
              std::vector<torch::Tensor>& pull_tensors,
              std::vector<uint64_t>& pull_keys,
              bool need_event = true, bool sharded = false,
              std::optional<int> server_rank = std::nullopt) {
  TORCH_CHECK(fworker_, "push_pull requires an initialized worker");
  TORCH_CHECK(push_tensors.size() == push_keys.size(), "wrong push key count");
  TORCH_CHECK(pull_tensors.size() == pull_keys.size(), "wrong pull key count");
  if (server_rank || sharded) {
    for (const auto* batch : {&push_tensors, &pull_tensors}) {
      for (const auto& t : *batch) {
        TORCH_CHECK(t.dim() <= 8, "StepMesh metadata supports up to 8 dimensions");
        TORCH_CHECK(t.is_cuda() && t.get_device() == gpu_,
                    "directed transfers require CUDA tensors on STEPMESH_GPU");
        TORCH_CHECK(t.is_contiguous() && t.numel() > 0 &&
                        t.nbytes() <= std::numeric_limits<int>::max(),
                    "expected contiguous nonempty tensors below 2 GiB");
      }
    }
  }

  auto push_batch = KeyTensorBatch(push_tensors.size());
  auto pull_batch = KeyTensorBatch(pull_tensors.size());
  for (size_t i = 0; i < push_tensors.size(); i++) {
    push_batch[i] = KeyTensor{
        static_cast<uint64_t>(push_keys[i]), std::move(push_tensors[i].detach())
    };
  }
  for (size_t i = 0; i < pull_tensors.size(); i++) {
    pull_batch[i] = KeyTensor{
        static_cast<uint64_t>(pull_keys[i]), std::move(pull_tensors[i].detach())
    };
  }
  return fworker_->ZBatchPushPull(push_batch, pull_batch, need_event, server_rank,
                                  sharded);
}

void wait(int handler, uint64_t timeout_ms = 1000) {
    fworker_->Wait(handler, timeout_ms);
}

void barrier(bool include_server, bool include_worker, bool instrance_barrier=true) {
  int node_group = 0;
  if (include_server) {
    node_group += ps::kServerGroup;
  }
  if (include_worker) {
    node_group += ps::kWorkerGroup;
  }

  if (role_ == Node::WORKER && include_worker) {
    ps::Postoffice::GetWorker(instance_id_)->DoBarrier(0, node_group, instrance_barrier);
  } else if (role_ == Node::SERVER && include_server) {
    ps::Postoffice::GetServer(instance_id_)->DoBarrier(0, node_group, instrance_barrier);
  } else {
    ps::Postoffice::Get()->Barrier(0, node_group);
  }
}


void init() {

  std::string role_str = ps::GetEnv("DMLC_ROLE", "server");
  int offset = 0;
  role_ = ps::GetRole(role_str);

  ps::Environment::Get()->find("STEPMESH_GPU", &gpu_, gpu_);
  ps::Environment::Get()->find("DMLC_GROUP_SIZE", &group_size_, group_size_);
  ps::Environment::Get()->find("DMLC_NODE_RANK", &node_rank_, node_rank_);
  ps::Environment::Get()->find("DMLC_RANK_OFFSET", &offset, offset);
  ps::Environment::Get()->find("DMLC_INSTANCE_ID", &instance_id_, gpu_ + offset);
  ps::Environment::Get()->find("DMLC_NUM_WORKER", &num_worker_, num_worker_);
  
  worker_mask_ = (1 << num_worker_) - 1;
  q_.resize(num_worker_);
  q_signal_.store(0);
  ps::StartPS(0, role_,  group_size_ * node_rank_ + gpu_ + offset, true);
  if (role_ == Node::WORKER) {
    fworker_ = new AFTensorWorker(instance_id_);
    barrier(true, true);
  } else if (role_ == Node::SERVER) {
    fserver_ = new AFTensorServer(instance_id_);
    fserver_->SetRequestHandle(RequestHandler);
    ps::RegisterExitCallback([]() { delete fserver_; });
    barrier(true, true);
  }
}

void register_recv_buffer(torch::Tensor& tensor,
                          std::vector<int>& worker_ranks,
                          std::vector<uint64_t>& push_keys) {
  fserver_->RegisterRecvTensor(tensor, worker_ranks, push_keys);
}

void stop() {
  if (role_ == Node::WORKER) {
    ps::Postoffice::GetWorker(gpu_)->DoBarrier(0,
        ps::kWorkerGroup + ps::kServerGroup + ps::kScheduler, true);
  } else if (role_ == Node::SERVER) {
    ps::Postoffice::GetServer(gpu_)->DoBarrier(0,
        ps::kWorkerGroup + ps::kServerGroup + ps::kScheduler, true);
  } else {
    ps::Postoffice::Get()->DoBarrier(0,
        ps::kWorkerGroup + ps::kServerGroup + ps::kScheduler, true);
  }

  ps::Finalize(0, role_, true);
}

std::vector<int> get_all_handlers(int handler) {
    return fworker_->GetAllHandlers(handler);
}

std::vector<uint64_t> fetch_trace(int handler) {
  auto p = fworker_->FetchTrace(handler);
  std::vector<uint64_t> vec;
  vec.push_back(p.first.start);
  vec.push_back(p.first.postsend);
  vec.push_back(p.first.postrecv);
  vec.push_back(p.first.process);
  vec.push_back(p.second.start);
  vec.push_back(p.second.postsend);
  vec.push_back(p.second.postrecv);
  vec.push_back(p.second.process);
  return vec;
}

uint64_t get_nanosecond() {
  return ps::GetNanosecond();
}


void pybind_public(py::module &m){
  m.def("init", &init, py::call_guard<py::gil_scoped_release>());
  m.def("stop", &stop, py::call_guard<py::gil_scoped_release>());

  m.def("register_recv_buffer",
        &register_recv_buffer,
        py::call_guard<py::gil_scoped_release>());

  // APIs for Attention Instances
  m.def("push_pull", &push_pull, 
    py::arg("push_tensors"),
    py::arg("push_keys"),
    py::arg("pull_tensors"),
    py::arg("pull_keys"),
    py::arg("need_event") = true,
    py::arg("sharded") = false,
    py::arg("server_rank") = py::none(),
    py::call_guard<py::none>());
  m.def("wait", &wait, 
    py::arg("handler"),
    py::arg("timeout_ms") = 10000,
    py::call_guard<py::gil_scoped_release>());

  // APIs for FFN Instances
  m.def("get_batch", &get_batch, py::call_guard<py::none>());
  m.def("respond", &respond,
        py::arg("tensors"),
        py::arg("handler"),
        py::arg("need_event") = false,
        py::call_guard<py::none>());
  m.def("respond_vec", &respond_vec, py::call_guard<py::none>());

  // fetch_trace needs gil_scoped_release
  m.def("fetch_trace", &fetch_trace, py::call_guard<py::gil_scoped_release>());
  m.def("get_all_handlers", &get_all_handlers, py::call_guard<py::none>());
  m.def("barrier", &barrier, 
    py::arg("include_server"),
    py::arg("include_client"),
    py::arg("instance_barrier") = true,
    py::call_guard<py::none>());
  m.def("get_nanosecond", &get_nanosecond, py::call_guard<py::none>());
}

#endif
