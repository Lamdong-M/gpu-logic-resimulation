# GPU 门级逻辑重仿真

程序读取电路中间表示（IR）和输入波形（VCD），在 GPU 上计算门输出，并把各信号的状态持续时间写入 SAIF。

## 编译并运行

需要 Linux x86-64、NVIDIA GPU、CUDA Toolkit 12.x（含 `nvcc`）、与 CUDA 兼容的 G++、Bash 和 Python 3.9 以上。测试环境为 Tesla V100 16 GB、CUDA 12.6、G++ 13。

```bash
bash run.sh
```

脚本自动编译，运行仓库内的样例并与参考文件比较。看到 `PASS demo  48/48 signals` 即通过。结果在 `build/demo.saif`。已装好编译器时，这一步无需联网。

默认按本机 GPU 编译。指定编译器和架构时可用 `NVCC=/usr/local/cuda/bin/nvcc CXX=g++-13 CUDA_ARCH=sm_70 bash run.sh`。在未安装 CUDA Toolkit 的 Ubuntu 26.04 x86-64 上，可先运行 `python3 scripts/toolchain.py`，将 CUDA 12.6 和 G++ 13 下载到 `.work/`。该命令需要 curl、dpkg-deb、tar 和系统编译工具，仍需可用的 NVIDIA 驱动。

## 复现论文中的两组实验

首次运行会用 curl 下载固定版本的输入并校验 SHA-256。Rocket 预处理还需要 pyparsing。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install pyparsing==3.3.2
bash run.sh nvdla
bash run.sh rocket
```

| 电路 | 通过时的信号数 | 输出 |
| --- | ---: | --- |
| NVDLA | 140,371 | `build/nvdla.saif` |
| Rocket | 160,498 | `build/rocket.saif` |

校验按层级信号名比较统计窗口、时间单位和 T0、T1、TX+TZ，不比较 TC 和 IG。NVDLA 默认使用 [cad20-tgls](https://github.com/ceKyleLee/cad20-tgls/tree/ce6e389168646c295c5fd9616a8fddc889e178f8) 的参考输出。要使用论文中的官方 VCS 参考，先运行 `python3 scripts/fetch_golden.py`（需访问 Google Drive），再运行 `bash run.sh nvdla`。Rocket 使用[第三方镜像](https://github.com/YiwiSun/gate-level-simulator/tree/fe7c36bf9187ce021bb014272b5fa55482c5e5c1)中的 VCS 参考。

## 计时

在同一块空闲 GPU 上选择一条命令。每条命令均运行两套电路，自动预热、检查输出，打印耗时中位数，并将各轮耗时写入 `build/` 下的同名 CSV。计时从进程启动到退出，包括读入和输出，排除下载、编译、IR 生成和校验。

| 命令 | 对照方式 |
| --- | --- |
| `bash run.sh bench` | B0、B12、B13 按 6 种顺序各测一轮 |
| `bash run.sh pairs` | B12 与 B13 交替先后顺序，共 10 轮 |
| `bash run.sh ablation` | B13 全开、分别关闭四项优化、全部关闭，共 6 轮 |

B0 是加入共用修复的 [cad20-tgls](LICENSE) 基线。B12 加入波形分段和 GPU 活动时间统计。B13 是默认实现，增加总线差分、区间回收、自适应线程调度和主机端存储布局优化。`baselines/` 仅包含构建两组对照时需替换的文件。
