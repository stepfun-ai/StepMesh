# 单 A 定向访问 F（CUDA + RDMA）

每个独立 StepMesh 组设 `DMLC_NUM_WORKER=1`、`DMLC_GROUP_SIZE=1`，
一个 scheduler、一个 A 和 N 个 F。F 的 `DMLC_NODE_RANK` 从 0 到 N−1。
每进程用 `CUDA_VISIBLE_DEVICES` 暴露一张卡，`STEPMESH_GPU=0`。
组内所有进程都要参加初始化和退出同步。只有被选中的 F 处理本次请求。
各组使用独立的 scheduler 地址或端口。

## A 端

以下示例假定 DeepEP 已在 A 侧把 token 按专家排好，且已取得各专家的有效行数。
如果 dispatch 输出仍按源 rank 排列，需要先按专家打包，并保留 combine 所需的逆映射。

```python
import fserver_lib as mesh

# send / recv 为每个本地专家预分配的连续 CUDA tensor，形状为 [capacity, hidden]。
pending = []
for slot, n in enumerate(counts):
    if n == 0:
        continue
    send[slot][:n].copy_(expert_rows[slot][:n])
    h = mesh.push_pull(
        [send[slot][:n]], [1000 + slot],
        [recv[slot][:n]], [2000 + slot],
        need_event=True, server_rank=slot,
    )
    pending.append((slot, n, h))

for slot, n, h in pending:
    mesh.wait(h, 30000)
    combine_input[slot][:n].copy_(recv[slot][:n])
# 按所用 DeepEP 接口的布局和 handle 执行 combine。
```

16A、256F 连续放置时，A 的 EP rank 为 r，负责专家 16r 到 16r+15。
例如 A3 发送专家 53 的数据，只访问本组 F5。若使用自定义映射表，按表查组内 rank。
`server_rank` 选择通信目标，key 标识缓冲区，两者相互独立。
这次请求的 push 数据和 pull 回传地址都只交给 F5。每个 push 等一次 ACK，
每个 pull 等一次写回完成，`wait` 覆盖整批。

## F 端

```python
# inbox 和 out 均为持久 CUDA 缓冲区。组内所有端完成注册后同步一次再发请求。
mesh.register_recv_buffer(inbox, [0], [1000 + slot])
mesh.barrier(True, True)  # A 端也要在首次发送前调用一次
# 在服务循环中每次处理一批
[(handler, [x], [key])] = mesh.get_batch()
assert key == 1000 + slot
y = out[:x.shape[0]]
y.copy_(local_expert(x))
mesh.respond([y], handler, need_event=True)
```

- F 端按实际请求驱动。空专家可在 A 端跳过，F 端不能按固定层数计数退出。
  如果 F 端需要层号、阶段或结束标志，应由应用携带控制信息，如使用非空帧头。
- 输入和回传区应连续、非空、单个 tensor 小于 2 GiB，最多 8 维。返回值须匹配请求的字节数、布局和类型。
  每次传有效前缀，首次按最大容量预热每个 key。复用时保持地址、维数和类型稳定。
- 同一 F 同一方向的并发请求使用不同 key 和独立缓冲区。XBO 按在途阶段分配独立槽位。
  在 A 收到结果并完成本地读取前不要复用对应槽位。F 端保留注册区和回包区。
- 不传路由参数时仍广播输入，输出按 F 排列。`sharded=True` 时输入和输出各 N 个，
  第 i 对只属于 Fi，整批等待所有 F。它与 `server_rank` 互斥。
  旧的分片原型补丁无需再应用。

## 编译和测试

在 StepMesh 根目录按 README 安装依赖，确认 PyTorch、CUDA_HOME、RDMA 和 GPUDirect RDMA 可用。
更新后所有角色需要重新编译并加载同一版本的库。

```bash
USE_CUDA=1 make af
USE_CUDA=1 python3 -m pip install -v -e . --no-build-isolation
python3 tests/fserver/test_directed_cuda.py --host "$RDMA_IP" --gpus 0,1,2
```

设置 RDMA_IP 为本机 RDMA 网卡的 IPv4 地址。GPU 列表依次为 A、F0、F1，可追加 F。
测试从单独请求最后一个 F 开始，核对每个 F 的请求序列、注册地址、有效行数及带 rank 的回传值；
覆盖并发定向请求、逆序等待、缩短输入、分片、默认广播和无效 rank。
使用默认端口 8123，可用 `--port` 更改。测试在独立进程运行，超时清理本次启动的进程。
测试不加载 DeepEP 或模型权重。

仅检查路由和预期回包数的 C++17 测试不需要 GPU。

```bash
c++ -std=c++17 -Iinclude tests/af_route_test.cc -o /tmp/af_route_test
/tmp/af_route_test
```

## CUDA 映射锁页内存测试

若网卡无法直接注册显存，可在上述联调命令追加 `--mapped-host`。
此选项只影响测试脚本。它在 A、F 两侧预分配 CUDA 可访问的锁页主机内存，
检查映射后地址与原地址一致，再用这些缓冲区进行 ibverbs RDMA 通信。
F 在 GPU 上对输入执行加法并将结果写入回包区。此模式不要求加载模型，
也不能替代 GPUDirect RDMA 性能或显存注册验证。默认仍使用 GPU 显存。

测试使用 BF16、宽度 6144 和 128 行容量。复用同一地址传 3 行时，
F 检查剩余 125 行保留上一批的值，A 检查回传区剩余部分保留哨兵值。
每个方向的有效数据量从 1572864 字节减至 36864 字节，未计协议开销。
GPU 列表允许重复设备号，以便在少量物理卡上验证多个独立 F 进程的逻辑路由。
共享机器上运行前先用 `nvidia-smi` 检查占用。
