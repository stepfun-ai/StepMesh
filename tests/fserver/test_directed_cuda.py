"""Single-host CUDA/RDMA integration test. Launch with --host IP --gpus 0,1,2."""

import argparse
import os
import subprocess
import sys
import time


ROWS, WIDTH = 128, 6144


def schedule(count):
    # The first wait must complete while all other servers are still idle.
    yield [("direct", [count - 1], ROWS, 10)]
    yield [("direct", [i], ROWS, 20 + i) for i in range(count)]
    yield [("direct", [count - 1], 3, 40)]
    # A stray batch on any F will fail its next key/value check.
    yield [("sharded", list(range(count)), ROWS, 50)]
    yield [("broadcast", list(range(count)), ROWS, 70)]


def key(mode, rank):
    return {"direct": 1000 + rank, "sharded": 2000 + rank, "broadcast": 3000}[mode]


def value(mode, rank, base):
    return base if mode == "broadcast" else base + rank


def run_role():
    import torch
    import fserver_lib as mesh

    role = os.environ["DMLC_ROLE"]
    count = int(os.environ["DMLC_NUM_SERVER"])
    rank = int(os.environ["DMLC_NODE_RANK"])
    if role == "scheduler":
        mesh.init()
        mesh.stop()
        return
    torch.cuda.set_device(0)
    mesh.init()

    mapped = os.environ["STEPMESH_TEST_MAPPED"] == "1"

    class MappedBuffer:
        # Keep the pinned owner alive through PyTorch's CUDA array interface.
        def __init__(self):
            self.owner = torch.empty((ROWS, WIDTH), dtype=torch.bfloat16, pin_memory=True)
            self.__cuda_array_interface__ = {
                "data": (self.owner.data_ptr(), False),
                "shape": (self.owner.nbytes,),
                "typestr": "|u1",
                "version": 3,
            }

    def alloc():
        if not mapped:
            return torch.empty((ROWS, WIDTH), device="cuda", dtype=torch.bfloat16)
        buf = MappedBuffer()
        raw = torch.as_tensor(buf, device="cuda:0")
        if raw.data_ptr() != buf.owner.data_ptr():
            raise RuntimeError("CUDA mapped allocation was copied")
        return raw.view(torch.bfloat16).view(ROWS, WIDTH)

    if role == "server":
        buffers = {key(mode, rank): alloc() for mode in ("direct", "sharded", "broadcast")}
        for k, buf in buffers.items():
            mesh.register_recv_buffer(buf, [0], [k])
        result = alloc()
        mesh.barrier(True, True)
        seen = []
        for wave in schedule(count):
            for mode, peers, rows, base in wave:
                if rank not in peers:
                    continue
                [(handler, tensors, keys)] = mesh.get_batch()
                [x] = tensors
                k = key(mode, rank)
                assert list(keys) == [k] and x.shape == (rows, WIDTH), (rank, keys, x.shape)
                assert x.data_ptr() == buffers[k].data_ptr()
                assert torch.all(x == value(mode, rank, base)).item(), (rank, mode, base)
                if rows < ROWS:
                    # The previous full direct request filled this same F buffer.
                    previous = value(mode, rank, 20 + rank)
                    assert torch.all(buffers[k][rows:] == previous).item(), "push overrun"
                # Run the operation on the GPU, even with host-backed transport buffers.
                result[:rows].copy_(torch.add(x, rank + 1))
                mesh.respond([result[:rows]], handler, need_event=True)
                seen.append((mode, rows, base))
        print(f"F{rank} received {seen}", flush=True)
    else:
        inputs, outputs = {}, {}
        mesh.barrier(True, True)
        for invalid in (dict(server_rank=-1), dict(server_rank=count),
                        dict(server_rank=0, sharded=True)):
            try:
                mesh.push_pull([alloc()], [1], [alloc()], [2], **invalid)
            except ValueError:
                continue
            raise AssertionError(f"Accepted {invalid}")

        for wave in schedule(count):
            pending = []
            for mode, peers, rows, base in wave:
                src, dst, p, q = [], [], [], []
                for i in peers:
                    k = key(mode, i)
                    if mode != "broadcast" or i == 0:
                        if k not in inputs:
                            inputs[k] = alloc()
                        inputs[k].fill_(-2)
                        src.append(inputs[k][:rows].fill_(value(mode, i, base)))
                        p.append(k)
                    response_key = {"direct": 4000, "sharded": 5000, "broadcast": 6000}[mode] + i
                    if response_key not in outputs:
                        outputs[response_key] = alloc()
                    outputs[response_key].fill_(-1)
                    dst.append(outputs[response_key][:rows])
                    q.append(response_key)
                kwargs = {}
                if mode == "direct":
                    kwargs["server_rank"] = peers[0]
                elif mode == "sharded":
                    kwargs["sharded"] = True
                h = mesh.push_pull(src, p, dst, q, need_event=True, **kwargs)
                pending.append((h, mode, peers, dst, base))
            for h, mode, peers, dst, base in reversed(pending):
                mesh.wait(h, 30000)
                for i, y in zip(peers, dst):
                    expected = value(mode, i, base) + i + 1
                    assert torch.all(y == expected).item(), (mode, i, base, y)
                    if y.size(0) < ROWS:
                        assert torch.all(outputs[4000 + i][y.size(0):] == -1).item(), "pull overrun"
    mesh.stop()


def launch(args):
    devices = args.gpus.split(",")
    if len(devices) < 3 or any(not dev.strip() for dev in devices):
        raise ValueError("--gpus needs an A device followed by at least two F devices")
    count = len(devices) - 1
    common = dict(os.environ, STEPMESH_TEST_MAPPED=str(int(args.mapped_host)),
                  DMLC_PS_ROOT_URI=args.host, DMLC_NODE_HOST=args.host,
                  DMLC_PS_ROOT_PORT=str(args.port), DMLC_ENABLE_RDMA="ibverbs",
                  DMLC_NUM_WORKER="1", DMLC_NUM_SERVER=str(count), DMLC_GROUP_SIZE="1",
                  DMLC_INTERFACE="auto", STEPMESH_SPLIT_QP_LAG="0", STEPMESH_GPU="0",
                  DMLC_RANK_OFFSET="0", DMLC_INSTANCE_ID="0", STEPMESH_BIND_CPU_CORE="0")
    roles = [("scheduler", 0, devices[0])]
    roles.extend(("server", i, gpu) for i, gpu in enumerate(devices[1:]))
    roles.append(("worker", 0, devices[0]))
    children = {}
    deadline = time.monotonic() + args.timeout
    try:
        for role, rank, gpu in roles:
            env = dict(common, DMLC_ROLE=role, DMLC_NODE_RANK=str(rank),
                       CUDA_VISIBLE_DEVICES=gpu.strip())
            children[(role, rank)] = subprocess.Popen(
                [sys.executable, "-u", os.path.abspath(__file__), "--child"], env=env)
        while children:
            for name, proc in list(children.items()):
                code = proc.poll()
                if code is None:
                    continue
                if code:
                    raise RuntimeError(f"{name} exited with {code}")
                del children[name]
            if time.monotonic() > deadline:
                raise TimeoutError(f"Waiting on {list(children)}")
            time.sleep(0.1)
    finally:
        for proc in children.values():
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    mode = "mapped pinned host memory" if args.mapped_host else "device memory"
    print(f"PASS: 1A{count}F CUDA/RDMA ({mode}) directed, concurrent, short, sharded and broadcast")


if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        run_role()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--host", required=True, help="local RDMA interface IPv4")
        parser.add_argument("--gpus", default="0,1,2", help="A,F0,F1,...")
        parser.add_argument("--mapped-host", action="store_true",
                            help="use CUDA-mapped pinned host buffers instead of GPU memory for RDMA")
        parser.add_argument("--port", type=int, default=8123)
        parser.add_argument("--timeout", type=int, default=120)
        launch(parser.parse_args())
